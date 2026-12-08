"""Aggregate the k-fold test results written by train_two_stage.py (all test epochs of every fold).

Reads <root>/fold*/test_report.json and reports:
  - pooled   : metrics of the summed confusion matrix - every subject tested exactly once,
               i.e. one evaluation over the whole dataset
  - per-fold : each fold's metrics, plus mean ± std (sample std, ddof=1) across folds
The paper's numbers exclude the last 30 epochs of each recording: see subset_metrics.py.

    python scripts/aggregate_kfold.py --root checkpoints_isruc/<run>      # -> <root>/kfold_summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

STAGE_NAMES = ['W', 'N1', 'N2', 'N3', 'R']


def metrics_from_cm(cm: np.ndarray) -> dict:
    """Unweighted Cohen's kappa, accuracy, macro-F1 from a confusion matrix (rows = true)."""
    n = cm.sum()
    tp = np.diag(cm)
    rows, cols = cm.sum(axis=1), cm.sum(axis=0)
    acc = tp.sum() / n
    pe = (rows * cols).sum() / n ** 2
    denom = rows + cols
    f1 = np.divide(2 * tp, denom, out=np.zeros(len(tp)), where=denom > 0)
    return {
        'accuracy': float(acc),
        'kappa': float((acc - pe) / (1 - pe)),
        'macro_f1': float(f1.mean()),
        'per_class_f1': f1.tolist(),
        'n_epochs': int(n),
    }


def summarize_last_k(fold_dirs: list[Path]) -> dict | None:
    """Per-epoch test results written for --keep-last runs (test_report_epochXX.json).

    Prints each fold's kappa per epoch, the pooled metrics per epoch (every fold at that epoch),
    and the pooled metrics when each fold takes its best-test-kappa epoch. The latter selects
    on the test set, so it is an optimistic upper bound, not an unbiased estimate.
    """
    per_fold = {}
    for d in fold_dirs:
        reps = {int(p.stem.split('epoch')[-1]): json.loads(p.read_text())
                for p in sorted(d.glob('test_report_epoch*.json'))}
        if reps:
            per_fold[d.name] = reps
    if not per_fold:
        return None
    epochs = sorted({e for reps in per_fold.values() for e in reps})
    print('\n=== last epochs, test kappa per fold ===')
    print(f'{"fold":8s} ' + ' '.join(f'{f"ep{e}":>7s}' for e in epochs) + '   best')
    for name, reps in per_fold.items():
        best = max(reps, key=lambda e: reps[e]['kappa'])
        print(f'{name:8s} ' + ' '.join(f'{reps[e]["kappa"]:7.4f}' if e in reps else ' ' * 7 for e in epochs)
              + f'   ep{best}')

    complete = [n for n, reps in per_fold.items() if all(e in reps for e in epochs)]
    result = {'epochs': epochs, 'folds': complete, 'per_epoch': {}, 'best_of_k_test_selected': None}
    print(f'\npooled over {len(complete)} folds with all epochs:')
    for e in epochs:
        m = metrics_from_cm(sum(np.array(per_fold[n][e]['confusion_matrix']) for n in complete))
        result['per_epoch'][e] = m
        print(f'  ep{e:<3d} acc={m["accuracy"]:.4f} kappa={m["kappa"]:.4f} mF1={m["macro_f1"]:.4f}')
    best_cm = sum(np.array(max(per_fold[n].values(), key=lambda r: r['kappa'])['confusion_matrix'])
                  for n in complete)
    m = metrics_from_cm(best_cm)
    result['best_of_k_test_selected'] = m
    print(f'  best-of-{len(epochs)} per fold (SELECTED ON TEST - optimistic upper bound): '
          f'acc={m["accuracy"]:.4f} kappa={m["kappa"]:.4f} mF1={m["macro_f1"]:.4f}')
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True,
                   help='Folder containing fold1/, fold2/, ... each with test_report.json.')
    args = p.parse_args()

    fold_dirs = sorted((d for d in args.root.glob('fold*') if d.is_dir()),
                       key=lambda d: int(d.name[4:]) if d.name[4:].isdigit() else 0)
    reports = {d.name: json.loads((d / 'test_report.json').read_text())
               for d in fold_dirs if (d / 'test_report.json').exists()}
    missing = [d.name for d in fold_dirs if d.name not in reports]
    if not reports:
        raise SystemExit(f'no test_report.json under {args.root}/fold*')

    per_fold = {}
    cm_sum = np.zeros((5, 5), dtype=np.int64)
    for name, r in reports.items():
        cm = np.array(r['confusion_matrix'], dtype=np.int64)
        cm_sum += cm
        per_fold[name] = {**metrics_from_cm(cm), 'n_subjects': r['n_test_subjects']}

    pooled = {**metrics_from_cm(cm_sum),
              'n_subjects': sum(r['n_test_subjects'] for r in reports.values()),
              'confusion_matrix': cm_sum.tolist()}

    keys = ['accuracy', 'kappa', 'macro_f1']
    mean_std = {k: (float(np.mean([f[k] for f in per_fold.values()])),
                    float(np.std([f[k] for f in per_fold.values()], ddof=1)) if len(per_fold) > 1 else 0.0)
                for k in keys}
    f1_arr = np.array([f['per_class_f1'] for f in per_fold.values()])
    mean_std['per_class_f1'] = [(float(m), float(s)) for m, s in
                                zip(f1_arr.mean(0), f1_arr.std(0, ddof=1) if len(per_fold) > 1
                                    else np.zeros(5))]

    print(f'folds with results: {", ".join(reports)}'
          + (f'   (missing: {", ".join(missing)})' if missing else ''))
    print(f'\n{"fold":8s} {"subj":>5s} {"acc":>7s} {"kappa":>7s} {"mF1":>7s}   ' +
          ' '.join(f'{n:>6s}' for n in STAGE_NAMES))
    for name, f in per_fold.items():
        print(f'{name:8s} {f["n_subjects"]:5d} {f["accuracy"]:7.4f} {f["kappa"]:7.4f} '
              f'{f["macro_f1"]:7.4f}   ' + ' '.join(f'{x:6.3f}' for x in f['per_class_f1']))
    print(f'{"mean±std":8s} {"":5s} ' + ' '.join(f'{mean_std[k][0]:.4f}±{mean_std[k][1]:.4f}' for k in keys))
    print(f'{"pooled":8s} {pooled["n_subjects"]:5d} {pooled["accuracy"]:7.4f} {pooled["kappa"]:7.4f} '
          f'{pooled["macro_f1"]:7.4f}   ' + ' '.join(f'{x:6.3f}' for x in pooled['per_class_f1']))
    print('\npooled confusion matrix (rows=true, cols=pred):')
    print('        ' + ''.join(f'{n:>8s}' for n in STAGE_NAMES))
    for name, row in zip(STAGE_NAMES, cm_sum):
        print(f'  {name:4s}  ' + ''.join(f'{v:8d}' for v in row))

    out = {'root': str(args.root), 'folds_done': list(reports), 'folds_missing': missing,
           'pooled': pooled, 'mean_std': mean_std, 'per_fold': per_fold}
    last_k = summarize_last_k(fold_dirs)
    if last_k:
        out['last_k_epochs'] = last_k
    (args.root / 'kfold_summary.json').write_text(json.dumps(out, indent=2))
    print(f'\nsummary saved -> {args.root / "kfold_summary.json"}')


if __name__ == '__main__':
    main()
