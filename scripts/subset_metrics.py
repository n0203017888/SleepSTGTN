"""Paper tables from the predictions_test.npz files written by scripts/predict_folds.py, on the evaluation
epochs of the paper (the last TAIL epochs of each recording excluded, as MSTGCN / JK-STGCN):
main results on ISRUC-S1 / ISRUC-S3, and on ISRUC-S1 the ablations, graph variants, context lengths and
the three-branch encoder. Runs without predictions_test.npz yet are listed as missing.

    python scripts/subset_metrics.py
"""
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

TAIL = 30
STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
S1 = 'checkpoints_isruc/s1_10fold_seed1_jkval_balanced_fe2stage_b50raw100_s1nocw_s2nocw_s2fd05_stgraph'
S3 = 'checkpoints_isruc/s3_10fold_seed1_balanced_fe2stage_b50raw100_s1nocw_s1aug_s2nocw_s2fd05_stgraph'
S1_VARIANTS = {
    'ablation': {'w/o temporal': S1 + '_abl_no_temporal', 'w/o spatial': S1 + '_abl_no_spatial+no_global+no_elec',
                 'w/o global node': S1 + '_abl_no_global'},
    'graph': {'fully connected': S1 + '_abl_full_mask', 'random 4-regular': S1 + '_abl_dynrand4_mask',
              'random 3-regular': S1 + '_abl_dynrand_mask'},
    'context L': {f'L = {n}': S1 + f'_L{n}' for n in (3, 5, 11, 15, 21)},
    'encoder': {'three branches': S1.replace('_s1nocw_', '_s1nocw_s1sc3_')},
}


def load(root):
    z = np.load(Path(root) / 'predictions_test.npz')
    k = z['ep'] < z['n_ep'] - TAIL
    return {key: z[key][k] for key in ('y', 'pred', 'pred_s1', 'fold')}


def line(name, y, p):
    f1 = f1_score(y, p, average=None, labels=range(5))
    return (f'{name:18s} n={len(y):6d} acc {accuracy_score(y, p):.4f} mF1 {f1.mean():.4f} '
            f'kappa {cohen_kappa_score(y, p):.4f} | F1 ' + ' '.join(f'{x:.3f}' for x in f1))


def fold_kappa(d, key='pred'):
    return np.array([cohen_kappa_score(d['y'][d['fold'] == k], d[key][d['fold'] == k]) for k in range(1, 11)])


def confusion(d):
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (d['y'], d['pred']), 1)
    return np.round(cm / cm.sum(1, keepdims=True) * 100, 1)


for name, root in (('ISRUC-S1', S1), ('ISRUC-S3', S3)):
    d = load(root)
    print(f'===== {name}: epochs per stage', dict(zip(STAGES, np.bincount(d['y'], minlength=5).tolist())),
          'total', len(d['y']))
    print(line('SleepSTGTN', d['y'], d['pred']))
    print(line('stage 1 only', d['y'], d['pred_s1']))
    print('confusion (row %, W N1 N2 N3 REM):')
    print(confusion(d))

full = load(S1)
kf = fold_kappa(full)
for table, runs in S1_VARIANTS.items():
    print(f'===== ISRUC-S1 {table}')
    print(line('SleepSTGTN', full['y'], full['pred']))
    for name, root in runs.items():
        if not (Path(root) / 'predictions_test.npz').exists():
            print(f'{name:18s} (no predictions_test.npz yet)')
            continue
        d = load(root)
        assert (d['y'] == full['y']).all()
        print(line(name, d['y'], d['pred']) + f'  (lower than full in {(fold_kappa(d) < kf).sum()}/10 folds)')
        if table == 'encoder':
            print(line('  its stage 1 only', d['y'], d['pred_s1']))
