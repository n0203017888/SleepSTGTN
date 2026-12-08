"""Re-run the saved two-stage models of a k-fold root (main model or any ablation / graph variant) on their
test subjects and save per-epoch predictions: stage 2 (pred) and the stage-1 encoder head alone (pred_s1),
with the epoch's position in its recording (ep, n_ep), so that metrics can be recomputed on any subset of
epochs (the paper excludes the last 30 epochs of each recording, see subset_metrics.py). No training; every
fold's kappa is checked against its test_report.json / test_report_featurenet.json.

    python scripts/predict_folds.py --root checkpoints_isruc/<run> [--out <root>/predictions_test.npz]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.sleepstgtn import EpochFeatureNet, SleepSTGTN
from scripts.train_two_stage import Data


@torch.no_grad()
def run_fold(fold_dir: Path, dev):
    rep = json.loads((fold_dir / 'test_report.json').read_text())
    rep1 = json.loads((fold_dir / 'test_report_featurenet.json').read_text())
    cfg = rep['config']
    split = json.loads(Path(cfg['splits_file']).read_text())
    data = Data(Path(cfg['cache_dir']), split, dev)
    if cfg.get('raw_scale'):
        data.X /= cfg['raw_scale_value']
    te = data.sets['test']
    fnet = EpochFeatureNet(n_scales=cfg.get('s1_scales', 2), fs=data.X.shape[-1] // 30).to(dev).eval()
    fnet.load_state_dict(torch.load(fold_dir / 'featurenet_best.pt', map_location=dev)['model'])
    with torch.autocast('cuda', dtype=torch.bfloat16):
        p1 = torch.cat([fnet(data.batch(te['g'][i:i + 512])).float().argmax(1) for i in range(0, len(te['g']), 512)])
    F = torch.cat([fnet.get_feature(data.batch(slice(i, i + 1024))) for i in range(0, len(data.X), 1024)]
                  + [fnet.get_feature(torch.zeros(1, *data.X.shape[1:], device=dev))])
    del data.X
    L = cfg['context_size']
    ctx = data.context('test', L, len(F) - 1)
    model = SleepSTGTN(context_size=L, feat_dropout=cfg['s2_feat_dropout'], ablate=tuple(cfg.get('s2_ablate') or ()),
                       feat_dim=F.shape[-1]).to(dev).eval()
    model.load_state_dict(torch.load(Path(rep['ckpt']), map_location=dev)['model'])
    with torch.autocast('cuda', dtype=torch.bfloat16):
        p2 = torch.cat([model(F[ctx[i:i + 512]])['epoch_logits'].float().argmax(1) for i in range(0, len(ctx), 512)])
    y = te['y'].cpu().numpy()
    p1, p2 = p1.cpu().numpy(), p2.cpu().numpy()
    k1, k2 = cohen_kappa_score(y, p1), cohen_kappa_score(y, p2)
    print(f'{fold_dir.name}: stage 2 kappa {k2:.4f} (report {rep["kappa"]:.4f}), '
          f'stage 1 kappa {k1:.4f} (report {rep1["kappa"]:.4f})', flush=True)
    return {'y': y, 'pred': p2, 'pred_s1': p1, 'ep': te['ep'].cpu().numpy(), 'n_ep': te['n'].cpu().numpy(),
            'dk': max(abs(k2 - rep['kappa']), abs(k1 - rep1['kappa']))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--folds', type=int, nargs='*', default=list(range(1, 11)))
    a = p.parse_args()
    dev = torch.device('cuda')
    res = {k: run_fold(a.root / f'fold{k}', dev) for k in a.folds}
    cat = lambda key: np.concatenate([res[k][key] for k in res])
    print(f'max |kappa - report| = {max(r["dk"] for r in res.values()):.5f}')
    np.savez_compressed(a.out or a.root / 'predictions_test.npz', y=cat('y'), pred=cat('pred'), pred_s1=cat('pred_s1'),
                        ep=cat('ep'), n_ep=cat('n_ep'),
                        fold=np.concatenate([np.full(len(res[k]['y']), k) for k in res]))


if __name__ == '__main__':
    main()
