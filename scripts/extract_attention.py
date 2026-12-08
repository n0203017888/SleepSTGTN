"""Re-run the saved two-stage models (full SleepSTGTN) of a k-fold root on their test subjects and keep, per test
epoch, the true / predicted stage, the spatial GTN attention and the temporal attention of the centre
epoch. Optionally (--feat-fold) also the stage-1 and stage-2 features of one fold, for t-SNE.
No training; the kappa of every fold is checked against its test_report.json.

    python scripts/extract_attention.py --root checkpoints_isruc/<run> --out <file>.npz [--feat-fold 7]

Output npz:
  y, pred, fold, ep (epoch index in the recording), n_ep (epochs in the recording)
  attn  (n, n_layers, N, N)  spatial attention, mean over heads; N = F3, F4, C3, C4, O1, O2, G;
                              rows = attending node, each row sums to 1 over its graph neighbours
  tattn (n, n_layers, N, L)  temporal attention of the centre epoch (query) over the L window epochs,
                              mean over heads, per node
  with --feat-fold k: feat_fold, feat_y, feat_s1 (n_k, 6*256) stage-1 features of the centre epoch,
                      feat_s2 (n_k, 64) readout feature of the centre epoch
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


def spatial_attention(mha, x, mask):
    """softmax attention of a MaskedMHA call, recomputed from its inputs: (B, heads, N, N)."""
    b, n, _ = x.shape
    q = mha.q(x).view(b, n, mha.num_heads, mha.d_attn).transpose(1, 2)
    k = mha.k(x).view(b, n, mha.num_heads, mha.d_attn).transpose(1, 2)
    a = (q @ k.transpose(-2, -1)) * mha.scale
    return torch.softmax(a.float().masked_fill(~mask, float('-inf')), dim=-1)


@torch.no_grad()
def run_fold(fold_dir: Path, dev, keep_features: bool):
    rep = json.loads((fold_dir / 'test_report.json').read_text())
    cfg = rep['config']
    assert cfg.get('s2_arch', 'stgraph') == 'stgraph' and not cfg.get('s2_ablate'), 'full SleepSTGTN expected'
    split = json.loads(Path(cfg['splits_file']).read_text())
    # only the test recordings are needed (stage-1 features are per epoch, windows stay inside a recording)
    split = {'train': [], 'val': [], 'test': split['test']}
    data = Data(Path(cfg['cache_dir']), split, dev)
    if cfg.get('raw_scale'):
        data.X /= cfg['raw_scale_value']
    fnet = EpochFeatureNet(n_scales=cfg.get('s1_scales', 2), fs=data.X.shape[-1] // 30).to(dev).eval()
    fnet.load_state_dict(torch.load(fold_dir / 'featurenet_best.pt', map_location=dev)['model'])
    F = torch.cat([fnet.get_feature(data.batch(slice(i, i + 1024))) for i in range(0, len(data.X), 1024)]
                  + [fnet.get_feature(torch.zeros(1, *data.X.shape[1:], device=dev))])
    del data.X
    L = cfg['context_size']
    ctx = data.context('test', L, len(F) - 1)
    model = SleepSTGTN(context_size=L, feat_dropout=cfg['s2_feat_dropout'], feat_dim=F.shape[-1]).to(dev).eval()
    model.load_state_dict(torch.load(Path(rep['ckpt']), map_location=dev)['model'])
    n_nodes = model.mask.shape[0]

    sp, tp, ro = [], [], []
    hooks = [blk.attn.register_forward_hook(
        lambda m, inp, out: sp.append(spatial_attention(m, inp[0].float(), inp[1])))
        for blk in model.sblocks]
    # the temporal blocks call self_attn with need_weights=False; recompute the weights from the same
    # inputs via .forward (which does not re-trigger the hook)
    hooks += [blk.self_attn.register_forward_hook(
        lambda m, args, kwargs, out: tp.append(
            m.forward(*args, need_weights=True, average_attn_weights=True)[1].float()), with_kwargs=True)
        for blk in model.tblocks]
    hooks.append(model.mq.register_forward_hook(lambda m, inp, out: ro.append(out.float())))
    preds, attns, tattns, s2 = [], [], [], []
    for i in range(0, len(ctx), 512):
        sp.clear(); tp.clear(); ro.clear()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(F[ctx[i:i + 512]])['epoch_logits']
        assert len(sp) == len(tp) == len(model.sblocks), 'attention hooks did not fire'
        preds.append(logits.float().argmax(1))
        b = logits.shape[0]
        attns.append(torch.stack([a.reshape(b, L, *a.shape[1:])[:, L // 2].mean(1) for a in sp], 1))
        # temporal weights (B*N, L, L) -> query = centre epoch -> (B, N, L)
        tattns.append(torch.stack([a.reshape(b, n_nodes, L, L)[:, :, L // 2] for a in tp], 1))
        s2.append(ro[0].reshape(b, L, -1)[:, L // 2])
    for h in hooks:
        h.remove()
    te = data.sets['test']
    y = te['y'].cpu().numpy()
    pred = torch.cat(preds).cpu().numpy()
    k = cohen_kappa_score(y, pred)
    print(f'{fold_dir.name}: kappa {k:.4f} (test_report {rep["kappa"]:.4f})', flush=True)
    out = {'y': y, 'pred': pred, 'attn': torch.cat(attns).cpu().numpy(), 'tattn': torch.cat(tattns).cpu().numpy(),
           'ep': te['ep'].cpu().numpy(), 'n_ep': te['n'].cpu().numpy(), 'kappa': k, 'ref': rep['kappa']}
    if keep_features:
        out['feat_s1'] = F[te['g']].reshape(len(y), -1).float().cpu().numpy()
        out['feat_s2'] = torch.cat(s2).cpu().numpy()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--feat-fold', type=int, default=0, help='also keep the features of this fold (t-SNE)')
    a = p.parse_args()
    dev = torch.device('cuda')
    folds = sorted(int(d.name[4:]) for d in a.root.glob('fold*') if (d / 'test_report.json').exists())
    print(f'folds: {folds}', flush=True)
    res = {}
    for k in folds:
        res[k] = run_fold(a.root / f'fold{k}', dev, k == a.feat_fold)
        torch.cuda.empty_cache()
    cat = lambda key: np.concatenate([res[k][key] for k in res])
    y, pred = cat('y'), cat('pred')
    print(f'pooled kappa {cohen_kappa_score(y, pred):.4f}; max |fold kappa - test_report| = '
          f'{max(abs(r["kappa"] - r["ref"]) for r in res.values()):.5f}')
    extra = {}
    if a.feat_fold:
        r = res[a.feat_fold]
        extra = {'feat_fold': a.feat_fold, 'feat_y': r['y'], 'feat_s1': r['feat_s1'].astype(np.float16),
                 'feat_s2': r['feat_s2'].astype(np.float32)}
    np.savez_compressed(a.out, y=y, pred=pred, fold=np.concatenate([np.full(len(res[k]['y']), k) for k in res]),
                        ep=cat('ep'), n_ep=cat('n_ep'), attn=cat('attn'), tattn=cat('tattn'), **extra)


if __name__ == '__main__':
    main()
