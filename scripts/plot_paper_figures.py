"""Paper figures from the outputs of scripts/extract_attention.py (attention_test.npz) and
scripts/predict_folds.py (predictions_test.npz):
  confusion_matrix.pdf       : pooled row-normalised confusion matrices, ISRUC-S1 and ISRUC-S3
  confusion_ablation_s1.pdf  : confusion matrices of the ablation variants (ISRUC-S1)
  attention_s1.pdf           : mean spatial attention per edge of the scalp-topology graph and sleep stage
  global_attention_s1.pdf    : attention of the global node over the electrodes per stage and layer
  temporal_attention_s1.pdf  : temporal attention of the centre epoch per stage and layer
  tsne_s1.pdf                : t-SNE of stage-1 / stage-2 features of one ISRUC-S1 fold
  hypnogram_s1.pdf           : expert vs predicted hypnogram of one ISRUC-S1 test subject
All use the evaluation epochs of the paper: the last TAIL epochs of each recording are excluded.
--subgroup S3 writes the attention figures of ISRUC-S3 instead (*_s3).

    python scripts/plot_paper_figures.py --out-dir <dir>                   # all figures
    python scripts/plot_paper_figures.py --out-dir <dir> --only hypnogram
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOTS = {   # paper runs (run_isruc.ps1 defaults), EEG at 100 Hz
    'ISRUC-S1': 'checkpoints_isruc/s1_10fold_seed1_jkval_balanced_fe2stage_b50raw100_s1nocw_s2nocw_s2fd05_stgraph',
    'ISRUC-S3': 'checkpoints_isruc/s3_10fold_seed1_balanced_fe2stage_b50raw100_s1nocw_s1aug_s2nocw_s2fd05_stgraph'}
STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
ELEC = ['F3', 'F4', 'C3', 'C4', 'O1', 'O2']
EDGES = [(0, 1), (2, 3), (4, 5), (0, 2), (2, 4), (1, 3), (3, 5), (0, 4), (1, 5)]
POS = {0: (0, 2), 1: (1, 2), 2: (0, 1), 3: (1, 1), 4: (0, 0), 5: (1, 0)}      # top view, nose up
BLUE = ['#f5f9fe', '#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
# diverging around uniform attention (0.2): blue = below, red = above, gray midpoint dark enough for lines
EDGE_DIV = ['#0d366b', '#1c5cab', '#3987e5', '#86b6ef', '#c8c7c1', '#f0a3a2', '#e66767', '#c43535', '#7f1d1d']
UNIFORM = 0.2
INK, MUTED = '#1f1f1d', '#6b6b66'
TAIL = 30                                   # last epochs of each recording not evaluated (as MSTGCN)


def keep(ep, n_ep, sub: str = 'S1'):
    """evaluated epochs: all but the last TAIL epochs of each recording"""
    return ep < n_ep - TAIL


def attn_file(sub: str) -> Path:
    return Path(ROOTS[f'ISRUC-{sub}']) / 'attention_test.npz'

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'stix', 'font.size': 9,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK})


def confusion(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list('seq', BLUE)
    for ax, (name, root) in zip(axes, ROOTS.items()):
        z = np.load(Path(root) / 'attention_test.npz')
        k = keep(z['ep'], z['n_ep'])
        cm = np.zeros((5, 5), int)
        np.add.at(cm, (z['y'][k], z['pred'][k]), 1)
        pct = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
        for i in range(5):
            for j in range(5):
                c = 'white' if pct[i, j] > 55 else INK
                ax.text(j, i - 0.12, f'{pct[i, j]:.1f}', ha='center', va='center', color=c, fontsize=9,
                        fontweight='bold' if i == j else 'normal')
                ax.text(j, i + 0.22, f'({cm[i, j]:,})', ha='center', va='center', color=c, fontsize=6.5)
        ax.set_xticks(range(5), STAGES); ax.set_yticks(range(5), STAGES)
        ax.set_xlabel('Predicted stage'); ax.set_ylabel('Expert stage')
        ax.set_title(name, fontsize=10, color=INK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.savefig(out / 'confusion_matrix.pdf'); fig.savefig(out / 'confusion_matrix.png', dpi=200)
    plt.close(fig)


ABL_VARIANTS = [('Encoder only (stage 1)', '', 'pred_s1'), ('w/o temporal', '_abl_no_temporal', 'pred'),
                ('w/o spatial', '_abl_no_spatial+no_global+no_elec', 'pred'),
                ('w/o global node', '_abl_no_global', 'pred'), ('SleepSTGTN', '', 'pred')]


def ablation_confusion(out: Path):
    """Pooled row-normalised confusion matrices of the ablation variants (ISRUC-S1), from the
    predictions_test.npz of scripts/predict_folds.py."""
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.95), constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list('seq', BLUE)
    for ax, (name, sfx, key) in zip(axes, ABL_VARIANTS):
        z = np.load(Path(ROOTS['ISRUC-S1'] + sfx) / 'predictions_test.npz')
        k = keep(z['ep'], z['n_ep'])
        cm = np.zeros((5, 5), int)
        np.add.at(cm, (z['y'][k], z[key][k]), 1)
        pct = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f'{pct[i, j]:.1f}', ha='center', va='center', fontsize=5.8,
                        color='white' if pct[i, j] > 55 else INK, fontweight='bold' if i == j else 'normal')
        ax.set_xticks(range(5), STAGES, fontsize=6.5)
        ax.set_yticks(range(5), STAGES if ax is axes[0] else [''] * 5, fontsize=6.5)
        ax.set_xlabel('Predicted', fontsize=7)
        if ax is axes[0]:
            ax.set_ylabel('Expert', fontsize=7)
        ax.set_title(name, fontsize=7.5, color=INK)
        ax.tick_params(length=0, pad=1.5)
        for s in ax.spines.values():
            s.set_visible(False)
        print(f'{name:24s} recall', np.round(np.diag(pct), 1))
    fig.savefig(out / 'confusion_ablation_s1.pdf'); fig.savefig(out / 'confusion_ablation_s1.png', dpi=200)
    plt.close(fig)


def attention(out: Path, sub: str = 'S1'):
    z = np.load(attn_file(sub))
    k = keep(z['ep'], z['n_ep'], sub)
    from matplotlib.patches import FancyArrowPatch
    A, y = z['attn'][k].mean(1), z['y'][k]                     # mean over the two GTN layers
    # directed: D[s, i, j] = attention of electrode i to its neighbour j (i takes information from j),
    # drawn as an arrow j -> i (direction of the information flow)
    D = np.array([A[y == s].mean(0) for s in range(5)])
    vals = np.array([[D[s, i, j] for i, j in EDGES + [(b, a) for a, b in EDGES]] for s in range(5)])
    selfw = np.array([np.diag(D[s])[:6] for s in range(5)])  # self-loops: fill colour of the electrodes
    allv = np.concatenate([vals, selfw], axis=1)
    span = max(UNIFORM - allv.min(), allv.max() - UNIFORM)
    span = np.ceil(span / 0.05 - 1e-9) * 0.05                  # round up so that the end ticks are labelled
    norm = TwoSlopeNorm(vcenter=UNIFORM, vmin=UNIFORM - span, vmax=UNIFORM + span)
    cmap = LinearSegmentedColormap.from_list('edge', EDGE_DIV)
    # arc3 bends an arrow to its left for rad > 0, so the two directions of an edge lie on opposite
    # sides; the long F3-O1 / F4-O2 edges keep both arrows outside the montage (inner and outer arc)
    RAD = {(4, 0): -0.32, (0, 4): 0.52, (5, 1): 0.32, (1, 5): -0.52}
    fig, axes = plt.subplots(1, 6, figsize=(7.2, 1.8), gridspec_kw={'width_ratios': [1] * 5 + [0.12]})
    for ax, s in zip(axes[:5], range(5)):
        for i, j in EDGES:
            for src, dst in ((j, i), (i, j)):
                w = D[s, dst, src]
                ax.add_patch(FancyArrowPatch(POS[src], POS[dst], connectionstyle=f'arc3,rad={RAD.get((src, dst), 0.22)}',
                                             arrowstyle='-|>', mutation_scale=7, lw=0.5 + 3.2 * norm(w),
                                             color=cmap(norm(w)), shrinkA=10, shrinkB=10, zorder=1))
        for n, (x, y) in POS.items():
            v = norm(selfw[s, n])
            ax.scatter(x, y, s=300, c=[cmap(v)], edgecolors=INK, linewidths=1, zorder=2)
            ax.text(x, y, ELEC[n], ha='center', va='center', fontsize=7, color=INK, zorder=3)
        ax.set_title(STAGES[s], fontsize=10, color=INK)
        ax.set_xlim(-0.8, 1.8); ax.set_ylim(-0.3, 2.3); ax.set_aspect('equal'); ax.axis('off')
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=axes[5],
                      ticks=np.linspace(UNIFORM - span, UNIFORM + span, int(round(2 * span / 0.05)) + 1))
    cb.ax.set_yticklabels([f'{t:.2f}' for t in np.linspace(UNIFORM - span, UNIFORM + span, int(round(2 * span / 0.05)) + 1)])
    cb.set_label('Mean attention', fontsize=8); cb.ax.tick_params(labelsize=7, length=2)
    cb.ax.axhline(UNIFORM, color=INK, lw=0.8)
    cb.outline.set_visible(False)
    fig.subplots_adjust(left=0.01, right=0.93, top=0.88, bottom=0.02, wspace=0.05)
    fig.savefig(out / f'attention_{sub.lower()}.pdf'); fig.savefig(out / f'attention_{sub.lower()}.png', dpi=200)
    plt.close(fig)
    print('directed edge weights, "a<-b" = attention of a to b (rows W..REM):')
    print('     ' + ' '.join(f'{ELEC[a]}<-{ELEC[b]:3s}' for a, b in EDGES + [(b, a) for a, b in EDGES]))
    print(np.round(vals, 3))
    print('self-attention (rows W..REM, cols F3..O2):')
    print(np.round(selfw, 3))


def global_node(out: Path, sub: str = 'S1'):
    """Attention of the global node over the six electrodes and itself, per stage and GTN layer
    (centre epoch of every test window); diverging around uniform attention (1/7)."""
    z = np.load(attn_file(sub))
    k = keep(z['ep'], z['n_ep'], sub)
    A, y = z['attn'][k], z['y'][k]
    G = np.array([[A[y == s][:, l, 6, :].mean(0) for s in range(5)] for l in range(2)])   # (2, 5, 7)
    u = 1 / 7
    span = np.abs(G - u).max()
    norm = TwoSlopeNorm(vcenter=u, vmin=u - span, vmax=u + span)
    cmap = LinearSegmentedColormap.from_list('edge', EDGE_DIV)
    pos = {n: (1.8 * x, y) for n, (x, y) in POS.items()}       # montage widened so that C3-G-C4 stays visible
    gx, gy = 0.9, 1                                            # global node in the middle of the montage
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.7), gridspec_kw={'width_ratios': [1] * 5 + [0.1]})
    for l in range(2):
        for s, ax in enumerate(axes[l, :5]):
            for n, (px, py) in pos.items():
                w = G[l, s, n]
                ax.plot([gx, px], [gy, py], color=cmap(norm(w)), lw=0.8 + 8 * norm(w), solid_capstyle='round', zorder=1)
                ax.scatter(px, py, s=330, c='white', edgecolors=INK, linewidths=1, zorder=2)
                ax.text(px, py, ELEC[n], ha='center', va='center', fontsize=7.5, color=INK, zorder=3)
            # self-attention of the global node as its fill colour
            ax.scatter(gx, gy, s=330, c=[cmap(norm(G[l, s, 6]))], marker='s', edgecolors=INK, linewidths=1, zorder=2)
            ax.text(gx, gy, 'G', ha='center', va='center', fontsize=7.5, color='white', fontweight='bold', zorder=3)
            if l == 0:
                ax.set_title(STAGES[s], fontsize=10, color=INK)
            if s == 0:
                ax.text(-0.6, 1, f'Layer {l + 1}', rotation=90, ha='center', va='center', fontsize=10, color=INK)
            ax.set_xlim(-0.35, 2.15); ax.set_ylim(-0.35, 2.35); ax.set_aspect('equal'); ax.axis('off')
    gs = axes[0, 5].get_gridspec()
    for ax in axes[:, 5]:
        ax.remove()
    cax = fig.add_subplot(gs[:, 5])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label('Attention of the global node', fontsize=8); cb.ax.tick_params(labelsize=7, length=2)
    cb.ax.axhline(u, color=INK, lw=0.8)
    cb.outline.set_visible(False)
    # top margin leaves room for the stage titles (they were clipped with top=0.93 at height 2.5)
    fig.subplots_adjust(left=0.04, right=0.92, top=0.89, bottom=0.02, wspace=0.08, hspace=0.04)
    fig.savefig(out / f'global_attention_{sub.lower()}.pdf', bbox_inches='tight', pad_inches=0.03)
    fig.savefig(out / f'global_attention_{sub.lower()}.png', dpi=200, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print('electrodes -> global node (rows W..REM, cols F3..O2), layer 1 / layer 2:')
    for l in range(2):
        print(np.round([A[y == s][:, l, :6, 6].mean(0) for s in range(5)], 3))


STAGE_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']   # categorical slots 1-5


def temporal(out: Path, sub: str = 'S1'):
    """Temporal attention of the centre epoch over the window, per stage and layer; windows that reach
    beyond the recording (padding) are excluded."""
    z = np.load(attn_file(sub))
    inner = (z['ep'] >= 3) & (z['ep'] <= z['n_ep'] - 4) & keep(z['ep'], z['n_ep'], sub)
    T, y = z['tattn'], z['y']
    off = np.arange(-3, 4)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True, constrained_layout=True)
    for l, ax in enumerate(axes):
        ax.axhline(1 / 7, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=0)
        for s in range(5):
            m = T[(y == s) & inner, l].mean((0, 1))
            ax.plot(off, m, color=STAGE_COLORS[s], lw=2, marker='o', ms=4, label=STAGES[s],
                    markeredgecolor='white', markeredgewidth=0.8)
        ax.set_xticks(off, ['$t-3$', '$t-2$', '$t-1$', '$t$', '$t+1$', '$t+2$', '$t+3$'])
        ax.set_title(f'Layer {l + 1}', fontsize=10, color=INK)
        ax.grid(axis='y', color='#e4e3df', lw=0.6); ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2)
    axes[0].set_ylabel('Attention of epoch $t$')
    axes[1].legend(frameon=False, fontsize=8, loc='upper right', ncol=1, handlelength=1.6)
    fig.savefig(out / f'temporal_attention_{sub.lower()}.pdf')
    fig.savefig(out / f'temporal_attention_{sub.lower()}.png', dpi=200)
    plt.close(fig)
    for l in range(2):
        print(f'layer {l + 1}:')
        for s in range(5):
            print(f'  {STAGES[s]:4s}', np.round(T[(y == s) & inner, l].mean((0, 1)), 3))


def tsne(out: Path):
    """t-SNE of the stage-1 features (6 x 256, concatenated) and the stage-2 readout features (64) of the
    test epochs of one ISRUC-S1 fold, plus the silhouette score in the (standardised, PCA-50) feature space."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    z = np.load(Path(ROOTS['ISRUC-S1']) / 'attention_test.npz')
    f = z['fold'] == z['feat_fold']                             # same epoch order as the stored features
    k = keep(z['ep'][f], z['n_ep'][f])
    y = z['feat_y'][k]
    print(f'fold {int(z["feat_fold"])}: {len(y)} evaluated test epochs')
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), constrained_layout=True)
    for ax, key, title in zip(axes, ('feat_s1', 'feat_s2'), ('Multi-scale encoder (stage 1)', 'SleepSTGTN (stage 2)')):
        x = StandardScaler().fit_transform(z[key][k].astype(np.float32))
        x = PCA(n_components=min(50, x.shape[1]), random_state=0).fit_transform(x)
        sil = silhouette_score(x, y, sample_size=5000, random_state=0)
        e = TSNE(n_components=2, perplexity=30, init='pca', random_state=0).fit_transform(x)
        order = np.random.default_rng(0).permutation(len(y))            # no class drawn entirely on top
        ax.scatter(e[order, 0], e[order, 1], c=np.array(STAGE_COLORS)[y[order]], s=2.5, linewidths=0, alpha=0.7,
                   rasterized=True)
        for s in range(5):                                               # direct label at the class median
            cx, cy = np.median(e[y == s], axis=0)
            ax.text(cx, cy, STAGES[s], fontsize=9, fontweight='bold', color=INK, ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=STAGE_COLORS[s], lw=1.2, alpha=0.9))
        ax.set_title(f'{title}\nsilhouette = {sil:.3f}', fontsize=9.5, color=INK)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color('#d6d5d0')
        print(f'{key}: silhouette {sil:.4f}')
    fig.savefig(out / 'tsne_s1.pdf', dpi=300); fig.savefig(out / 'tsne_s1.png', dpi=200)
    plt.close(fig)


def hypnogram(out: Path, record: str = 'isruc_s1_62'):
    """Expert vs SleepSTGTN hypnogram of one ISRUC-S1 test recording (evaluated epochs only), from
    predictions_test.npz (scripts/predict_folds.py); disagreeing epochs marked in red."""
    import json
    root = Path(ROOTS['ISRUC-S1'])
    z = np.load(root / 'predictions_test.npz')
    rec = []                                     # record id of every test epoch, in the order of predict_folds.py
    for k in range(1, 11):
        cfg = json.loads((root / f'fold{k}' / 'test_report.json').read_text())['config']
        ids = np.load(Path(cfg['cache_dir']) / 'index.npz')['record_ids']
        rec.append(ids[np.isin(ids, json.loads(Path(cfg['splits_file']).read_text())['test'])])
    rec = np.concatenate(rec)
    assert len(rec) == len(z['y'])
    m = (rec == record) & keep(z['ep'], z['n_ep'])
    y, p = z['y'][m], z['pred'][m]
    level = np.array([4, 2, 1, 0, 3])            # W, N1, N2, N3, REM -> height (W top, REM, N1, N2, N3 bottom)
    h = np.arange(len(y) + 1) / 120              # epoch start times in hours, plus the end of the last epoch
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 2.9), sharex=True, constrained_layout=True)
    for ax, lab, name in ((axes[0], y, 'Expert'), (axes[1], p, 'SleepSTGTN')):
        ax.step(h, np.r_[level[lab], level[lab[-1]]], where='post', color=INK, lw=0.8)
        ax.set_yticks([4, 3, 2, 1, 0], ['W', 'REM', 'N1', 'N2', 'N3'])
        ax.set_ylim(-0.5, 4.5)
        ax.set_title(name, fontsize=9, color=INK, loc='left')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    wrong = y != p
    axes[1].scatter(h[:-1][wrong] + 1 / 240, level[p[wrong]], s=5, color='#c43535', linewidths=0, zorder=3)
    axes[1].set_xlabel('Time (h)')
    axes[1].set_xlim(0, h[-1])
    print(f'{record}: {len(y)} epochs, {wrong.sum()} disagreements')
    fig.savefig(out / 'hypnogram_s1.pdf'); fig.savefig(out / 'hypnogram_s1.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--only', nargs='*', default=['confusion', 'ablation_confusion', 'attention', 'global_node',
                                                 'temporal', 'tsne', 'hypnogram'])
    p.add_argument('--subgroup', choices=['S1', 'S3'], default='S1', help='for attention, global_node, temporal')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name in a.only:
        if name in ('attention', 'global_node', 'temporal'):
            globals()[name](a.out_dir, a.subgroup)
        else:
            globals()[name](a.out_dir)
