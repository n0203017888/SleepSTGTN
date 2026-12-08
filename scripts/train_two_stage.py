"""Two-stage training of SleepSTGTN (models/sleepstgtn.py) on one fold, then test.

Stage 1  EpochFeatureNet on single epochs (recipe of the JK-STGCN FeatureNet: Adam 2e-4, batch 64,
         80 epochs, L2 1e-3 on the first-layer kernels), cross-entropy; checkpoint = best val kappa
         (no val subjects -> last epoch) -> featurenet_best.pt. Its own test score is written to
         test_report_featurenet.json (the "encoder only" row of the ablation).
Stage 2  features of every epoch of every recording from the frozen stage-1 encoder, then SleepSTGTN
         on context windows of --context-size epochs centred on the scored epoch (a zero-signal
         feature outside the recording): AdamW, cosine schedule with warmup, best val kappa
         -> best.pt -> test_report.json; the last --keep-last epochs are also tested
         (test_report_epochXX.json).
Samples are the labelled epochs of the cache index (datasets/isruc.py). The whole split is held on
the GPU in fp16.

Paper settings (run_isruc.ps1 passes them):
    python scripts/train_two_stage.py --cache-dir C:/cache_isruc_s1_b50raw100 \
        --splits-file splits_isruc/s1/10fold_seed1_jkval/fold1.json --ckpt-dir <root>/fold1 \
        --raw-scale --s1-no-class-weights --s2-no-class-weights --s2-feat-dropout 0.5
    ISRUC-S3: + --s1-augment
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.sleepstgtn import ABLATIONS, EpochFeatureNet, SleepSTGTN
from utils.scheduler import cosine_warmup_scheduler

STAGES = ['W', 'N1', 'N2', 'N3', 'R']


def metrics(y, p) -> dict:
    return {'accuracy': accuracy_score(y, p), 'kappa': cohen_kappa_score(y, p),
            'macro_f1': f1_score(y, p, average='macro', labels=range(5), zero_division=0),
            'per_class_f1': f1_score(y, p, average=None, labels=range(5), zero_division=0).tolist(),
            'confusion_matrix': confusion_matrix(y, p, labels=range(5)).tolist(), 'n_samples': len(y)}


def fmt(m: dict) -> str:
    return (f'kappa={m["kappa"]:.4f} acc={m["accuracy"]:.4f} mF1={m["macro_f1"]:.4f} F1[W/N1/N2/N3/R]='
            + '/'.join(f'{x:.3f}' for x in m['per_class_f1']))


class Data:
    """All epochs of the split's recordings on the GPU + the labelled sample index per subset."""

    def __init__(self, cache: Path, split: dict, dev):
        idx = np.load(cache / 'index.npz', allow_pickle=False)
        rids = sorted(set(split['train']) | set(split['val']) | set(split['test']))
        maps, self.start, self.n = [], {}, {}
        off = 0
        for r in rids:
            a = np.load(cache / f'{r}_signal.npy', mmap_mode='r')          # (n_epochs, 6, 30 * fs)
            maps.append(a)
            self.start[r], self.n[r] = off, len(a)
            off += len(a)
        self.dev = dev
        X = torch.empty(off, *maps[0].shape[1:], dtype=torch.float16)      # filled in place: no 2nd copy
        for r, a in zip(rids, maps):
            X[self.start[r]:self.start[r] + len(a)] = torch.from_numpy(np.asarray(a, dtype=np.float16))
        self.X = X.to(dev)                                                 # (N_all, 6, 30 * fs) fp16
        del X, maps
        self.sets = {}
        for name in ('train', 'val', 'test'):
            keep = np.isin(idx['record_ids'], split[name])
            rec, ep = idx['record_ids'][keep], idx['epoch_idx'][keep].astype(np.int64)
            g = np.array([self.start[r] for r in rec], dtype=np.int64) + ep
            n = np.array([self.n[r] for r in rec], dtype=np.int64)
            self.sets[name] = {'g': torch.from_numpy(g).to(dev), 'ep': torch.from_numpy(ep).to(dev),
                               'n': torch.from_numpy(n).to(dev),
                               'y': torch.from_numpy(idx['labels'][keep].astype(np.int64)).to(dev),
                               'subjects': len(set(rec.tolist()))}

    def batch(self, rows) -> torch.Tensor:
        """signals of `rows` (index tensor or slice) as float32."""
        return self.X[rows].float()

    def context(self, name: str, L: int, pad_row: int) -> torch.Tensor:
        """(n_samples, L) row indices into the feature table; out-of-recording -> pad_row."""
        s = self.sets[name]
        d = torch.arange(L, device=s['g'].device) - L // 2
        pos = s['ep'][:, None] + d
        ok = (pos >= 0) & (pos < s['n'][:, None])
        return torch.where(ok, s['g'][:, None] + d, torch.full_like(pos, pad_row))


@torch.no_grad()
def predict(fn, n: int, bs: int = 512) -> torch.Tensor:
    return torch.cat([fn(slice(i, i + bs)).float().argmax(1) for i in range(0, n, bs)])


def augment(x: torch.Tensor, fs: int = 100) -> torch.Tensor:
    """Stage-1 training augmentation of a batch (B, C, T) of scaled EEG, on the GPU (ISRUC-S3):
    per-channel amplitude scaling 0.8-1.2, circular time shift up to +-1 s, Gaussian noise
    (sd 0.05), and with probability 0.5 a zeroed segment of up to 1.5 s (all channels)."""
    b, c, t = x.shape
    x = x * torch.empty(b, c, 1, device=x.device).uniform_(0.8, 1.2)
    shift = torch.randint(-fs, fs + 1, (b,), device=x.device)
    idx = (torch.arange(t, device=x.device)[None] - shift[:, None]) % t
    x = torch.gather(x, 2, idx[:, None].expand(b, c, t))
    x = x + 0.05 * torch.randn_like(x)
    length = torch.randint(0, 3 * fs // 2 + 1, (b,), device=x.device) * (torch.rand(b, device=x.device) < 0.5)
    start = (torch.rand(b, device=x.device) * (t - length)).long()
    pos = torch.arange(t, device=x.device)[None]
    keep = ~((pos >= start[:, None]) & (pos < (start + length)[:, None]))
    return x * keep[:, None]


def run_stage1(a, data: Data, cw, dev, has_val: bool):
    out = a.ckpt_dir / 'featurenet_best.pt'
    model = EpochFeatureNet(n_scales=a.s1_scales, fs=a.fs).to(dev)
    if out.exists():
        model.load_state_dict(torch.load(out, map_location=dev)['model'])
        print(f'stage 1: {out} exists, skipped', flush=True)
        return model
    tr, va = data.sets['train'], data.sets['val']
    opt = torch.optim.Adam(model.parameters(), lr=a.s1_lr)
    ce = nn.CrossEntropyLoss(weight=cw)
    best, hist = -1.0, []
    for ep in range(a.s1_epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(tr['g']), device=dev)
        loss_sum = torch.zeros((), device=dev)
        for i in range(0, len(perm) - a.s1_batch + 1, a.s1_batch):             # drop_last
            b = perm[i:i + a.s1_batch]
            x = data.batch(tr['g'][b])
            if a.s1_augment:
                x = augment(x, a.fs)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = ce(model(x).float(), tr['y'][b])
            loss = loss + a.s1_l2 * sum(w.pow(2).sum() for w in model.first_conv_weights())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            loss_sum += loss.detach() * len(b)
        rec = {'epoch': ep, 'train_loss': (loss_sum / len(perm)).item()}
        model.eval()
        if has_val:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                p = predict(lambda s: model(data.batch(va['g'][s])), len(va['g']))
            rec['val'] = metrics(va['y'].cpu().numpy(), p.cpu().numpy())
        hist.append(rec)
        better = (not has_val) or rec['val']['kappa'] > best
        if better:
            best = rec['val']['kappa'] if has_val else float('nan')
            torch.save({'model': model.state_dict(), 'epoch': ep, 'best_val_kappa': best}, out)
        print(f'[stage1] ep {ep:2d} loss={rec["train_loss"]:.4f}  '
              + (f'val {fmt(rec["val"])}' if has_val else '') + ('  *best*' if better else '')
              + f'  {time.time() - t0:.0f}s', flush=True)
    (a.ckpt_dir / 'featurenet_history.json').write_text(json.dumps(hist, indent=1))
    model.load_state_dict(torch.load(out, map_location=dev)['model'])
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache-dir', type=Path, required=True)
    p.add_argument('--splits-file', type=Path, required=True)
    p.add_argument('--ckpt-dir', type=Path, required=True)
    p.add_argument('--context-size', type=int, default=7, help='epochs per context window L (odd)')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--raw-scale', action='store_true',
                   help='cache without z-score (datasets/isruc.py --no-zscore): divide all signals by one '
                        'global scale (std of 5000 random training epochs), keeping between-subject amplitude')
    p.add_argument('--no-class-weights', dest='class_weights', action='store_false', default=True,
                   help='default: balanced class weights from the training labels (both stages)')
    p.add_argument('--s1-no-class-weights', action='store_true', help='stage 1 without class weights')
    p.add_argument('--s1-epochs', type=int, default=80)
    p.add_argument('--s1-batch', type=int, default=64)
    p.add_argument('--s1-lr', type=float, default=2e-4)
    p.add_argument('--s1-l2', type=float, default=1e-3)
    p.add_argument('--s1-augment', action='store_true',
                   help='stage-1 training augmentation (amplitude scaling, time shift, noise, time mask)')
    p.add_argument('--s1-scales', type=int, choices=[2, 3], default=2,
                   help='stage-1 CNN branches: 2 = 0.5 s + 4 s kernels (256-d), 3 = + a 2 s kernel branch (384-d)')
    p.add_argument('--s2-no-class-weights', action='store_true', help='stage 2 without class weights')
    p.add_argument('--s2-feat-dropout', type=float, default=0.1,
                   help='dropout on the frozen stage-1 features before the per-electrode projection')
    p.add_argument('--s2-ablate', nargs='*', choices=ABLATIONS, default=[],
                   help='stage-2 ablations / graph variants, see models/sleepstgtn.py')
    p.add_argument('--s2-epochs', type=int, default=20)
    p.add_argument('--s2-batch', type=int, default=64)
    p.add_argument('--s2-lr', type=float, default=1e-4)
    p.add_argument('--s2-wd', type=float, default=0.05)
    p.add_argument('--s2-warmup', type=int, default=3)
    p.add_argument('--keep-last', type=int, default=5)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device('cuda')
    a.ckpt_dir.mkdir(parents=True, exist_ok=True)
    split = json.loads(a.splits_file.read_text())
    assert not set(split['test']) & (set(split['train']) | set(split['val']))
    has_val = len(split['val']) > 0
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    print(f'config : {config}', flush=True)

    t0 = time.time()
    data = Data(a.cache_dir, split, dev)
    a.fs = config['fs'] = data.X.shape[-1] // 30        # 3000 samples -> 100 Hz, 6000 -> 200 Hz
    print(f'sampling rate {a.fs} Hz ({data.X.shape[-1]} samples per epoch)', flush=True)
    if a.raw_scale:                     # amplitude-kept cache (uV): ONE global scale from training epochs
        g = data.sets['train']['g']
        pick = g[torch.randperm(len(g), generator=torch.Generator().manual_seed(0))[:5000].to(g.device)]
        scale = data.batch(pick).std().item()
        data.X /= scale
        config['raw_scale_value'] = scale
        print(f'raw amplitude: divided by the training-epoch std {scale:.3f}', flush=True)
    print(f'loaded {data.X.shape[0]:,} epochs to GPU in {time.time() - t0:.0f}s; samples '
          + ', '.join(f'{k}={len(v["g"]):,} ({v["subjects"]} subj)' for k, v in data.sets.items()), flush=True)
    cw = None
    if a.class_weights:
        w = compute_class_weight('balanced', classes=np.arange(5), y=data.sets['train']['y'].cpu().numpy())
        cw = torch.tensor(w, dtype=torch.float32, device=dev)
        print('class weights: ' + ' '.join(f'{s}={x:.3f}' for s, x in zip(STAGES, w)), flush=True)

    # ---- stage 1 --------------------------------------------------------------------------
    fnet = run_stage1(a, data, None if a.s1_no_class_weights else cw, dev, has_val)
    fnet.eval()
    te = data.sets['test']
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        p1 = predict(lambda s: fnet(data.batch(te['g'][s])), len(te['g']))
    m1 = metrics(te['y'].cpu().numpy(), p1.cpu().numpy())
    (a.ckpt_dir / 'test_report_featurenet.json').write_text(json.dumps(
        {**m1, 'n_test_subjects': te['subjects'], 'note': 'stage-1 encoder alone, single epoch'}, indent=2))
    print(f'[stage1] TEST (encoder alone) {fmt(m1)}', flush=True)

    # ---- features -------------------------------------------------------------------------
    with torch.no_grad():
        F = torch.cat([fnet.get_feature(data.batch(slice(i, i + 1024))) for i in range(0, len(data.X), 1024)]
                      + [fnet.get_feature(torch.zeros(1, *data.X.shape[1:], device=dev))])   # last row = pad
    pad = len(F) - 1
    del data.X; torch.cuda.empty_cache()
    ctx = {k: data.context(k, a.context_size, pad) for k in ('train', 'val', 'test')}
    print(f'features {tuple(F.shape)}', flush=True)

    # ---- stage 2 --------------------------------------------------------------------------
    torch.manual_seed(a.seed)
    model = SleepSTGTN(context_size=a.context_size, feat_dropout=a.s2_feat_dropout, ablate=tuple(a.s2_ablate),
                       feat_dim=fnet.feat_dim).to(dev)
    print(f'stage 2 params: {sum(q.numel() for q in model.parameters()):,}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.s2_lr, weight_decay=a.s2_wd)
    tr = data.sets['train']
    steps = len(tr['g']) // a.s2_batch
    sched = cosine_warmup_scheduler(opt, a.s2_epochs * steps, a.s2_warmup * steps)
    ce = nn.CrossEntropyLoss(weight=None if a.s2_no_class_weights else cw)
    run = lambda name: (lambda s: model(F[ctx[name][s]])['epoch_logits'])

    @torch.no_grad()
    def infer(name):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return predict(run(name), len(ctx[name])).cpu().numpy()

    best, hist, keep = -1.0, [], {}
    for ep in range(a.s2_epochs):
        t1 = time.time()
        model.train()
        perm = torch.randperm(len(tr['g']), device=dev)
        loss_sum = torch.zeros((), device=dev)
        for i in range(steps):
            b = perm[i * a.s2_batch:(i + 1) * a.s2_batch]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(F[ctx['train'][b]])
            loss = ce(out['epoch_logits'].float(), tr['y'][b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            loss_sum += loss.detach()
        model.eval()
        rec = {'epoch': ep, 'train': {'loss_mean': (loss_sum / steps).item()}, 'val': None,
               'lr_end': opt.param_groups[0]['lr'], 'time_s': 0}
        if has_val:
            rec['val'] = metrics(data.sets['val']['y'].cpu().numpy(), infer('val'))
        better = (not has_val) or rec['val']['kappa'] > best
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if better:
            best = rec['val']['kappa'] if has_val else float('nan')
            torch.save({'model': state, 'epoch': ep, 'best_val_kappa': best}, a.ckpt_dir / 'best.pt')
        if ep >= a.s2_epochs - a.keep_last:
            keep[ep] = state
        rec['time_s'] = round(time.time() - t1, 1)
        hist.append(rec)
        print(f'[stage2] ep {ep:2d} loss={rec["train"]["loss_mean"]:.4f}  '
              + (f'val {fmt(rec["val"])}' if has_val else '') + ('  *best*' if better else '')
              + f'  {rec["time_s"]}s', flush=True)
    (a.ckpt_dir / 'history.json').write_text(json.dumps({'best_val_kappa': best, 'history': hist}, indent=1))

    # ---- test -----------------------------------------------------------------------------
    def test(state, epoch, suffix):
        model.load_state_dict(state)
        model.eval()
        m = metrics(te['y'].cpu().numpy(), infer('test'))
        rep = {'ckpt': str(a.ckpt_dir / 'best.pt') if not suffix else f'stage-2 epoch {epoch}', 'epoch': epoch,
               'splits_file': str(a.splits_file), 'config': config, 'n_test_subjects': te['subjects'],
               'n_test_epochs': m['n_samples'], **m}
        (a.ckpt_dir / f'test_report{suffix}.json').write_text(json.dumps(rep, indent=2))
        return m

    for ep, st in keep.items():
        test(st, ep, f'_epoch{ep}')
    b = torch.load(a.ckpt_dir / 'best.pt', map_location=dev)
    m = test(b['model'], b['epoch'], '')
    print(f'\nTEST (stage 2, epoch {b["epoch"]}, val kappa {b["best_val_kappa"]:.4f}) {fmt(m)}', flush=True)
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
