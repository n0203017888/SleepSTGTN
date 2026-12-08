"""SleepSTGTN: spatio-temporal graph transformer network with a scalp-topology graph for EEG-based
sleep staging. Trained in two stages by scripts/train_two_stage.py.

Stage 1  EpochFeatureNet: one 30-s epoch of the 6 EEG channels (B, 6, 30 * fs) -> one feature vector
         per electrode (B, 6, 256) from a CNN shared by all electrodes (two branches with 0.5-s and
         4-s first kernels, the FeatureNet of MSTGCN / JK-STGCN), trained alone on single epochs
         with its own classifier head.
Stage 2  SleepSTGTN: frozen stage-1 features of L context epochs (B, L, 6, 256). The nodes are the
         L epochs x (6 electrodes + 1 global node). Each of the two layers is
           spatial : a graph transformer block over the nodes of one epoch, attention masked to the
                     scalp-topology graph (the global node is connected to every electrode), then
           temporal: a Transformer encoder layer over the L epochs of every node.
         A multi-query readout per epoch gives the epoch embedding, and the centre epoch is
         classified.

Electrode (node) order everywhere: F3, F4, C3, C4, O1, O2 (each referenced to the contralateral
mastoid). The state-dict keys are those of the training runs, so their checkpoints load as they are.
"""
from __future__ import annotations

import itertools
import math

import torch
from torch import nn

ELECTRODES = ('F3', 'F4', 'C3', 'C4', 'O1', 'O2')
# Scalp-topology graph: neighbours in the 3 x 2 layout of the electrodes (left-right pairs, the
# frontal-central-occipital chain of each hemisphere) plus the frontal-occipital edge of each
# hemisphere. Every electrode has degree 3 (nine edges), graph diameter 2.
#     F3 - F4
#     |    |
#     C3 - C4      + F3-O1, F4-O2
#     |    |
#     O1 - O2
SCALP_EDGES = [(0, 1), (2, 3), (4, 5),          # left-right pairs (F, C, O)
               (0, 2), (2, 4),                  # left chain  F3-C3-O1
               (1, 3), (3, 5),                  # right chain F4-C4-O2
               (0, 4), (1, 5)]                  # frontal-occipital (F3-O1, F4-O2)
GRAPHS = ('scalp_topology', 'fully_connected')
FEAT_DIM = 256
# stage-2 ablations / graph variants of the paper
ABLATIONS = ('no_spatial',     # drop the spatial blocks (nodes only meet in the readout)
             'no_temporal',    # drop the temporal blocks (no cross-epoch modelling)
             'no_elec',        # no electrode embedding
             'no_global',      # no global node (6 nodes per epoch)
             'full_mask',      # fully connected electrode graph instead of the scalp-topology graph
             'dynrand_mask',   # a random 3-regular graph per 30-s epoch (uniform over all 70)
             'dynrand4_mask')  # a random 4-regular graph per 30-s epoch (uniform over all 15)


# --------------------------------------------------------------------------- #
# Electrode graph -> attention mask
# --------------------------------------------------------------------------- #

def electrode_adjacency(graph: str = 'scalp_topology', n: int = 6) -> torch.Tensor:
    """Boolean (n, n) adjacency of the electrode graph, without self-loops."""
    if graph not in GRAPHS:
        raise ValueError(f'graph must be one of {GRAPHS}, got {graph!r}')
    if graph == 'fully_connected':
        adj = torch.ones(n, n, dtype=torch.bool)
        adj.fill_diagonal_(False)
        return adj
    if n != len(ELECTRODES):
        raise ValueError(f'the scalp-topology graph is defined for the 6 electrodes {ELECTRODES}, got n={n}')
    adj = torch.zeros(n, n, dtype=torch.bool)
    for u, v in SCALP_EDGES:
        adj[u, v] = adj[v, u] = True
    return adj


def attention_mask(adj: torch.Tensor, with_global: bool = True) -> torch.Tensor:
    """(N, N) boolean attention mask: the graph plus self-loops; with_global adds a last node (the
    global node) connected to every electrode in both directions. True = may attend."""
    n = adj.shape[0]
    mask = torch.zeros(n + 1, n + 1, dtype=torch.bool)
    mask[:n, :n] = adj | torch.eye(n, dtype=torch.bool)
    mask[n, :] = True
    mask[:, n] = True
    return mask if with_global else mask[:n, :n].contiguous()


def regular_mask_bank(n: int, deg: int, with_global: bool) -> torch.Tensor:
    """(K, N, N) attention masks of all labelled deg-regular graphs on n electrodes (n = 6: K = 70 for
    deg 3, K = 15 for deg 4), self-loops included, global node connected to all when present."""
    bank = []
    for es in itertools.combinations(itertools.combinations(range(n), 2), deg * n // 2):
        adj = torch.eye(n, dtype=torch.bool)
        for u, v in es:
            adj[u, v] = adj[v, u] = True
        if (adj.sum(1) == deg + 1).all():
            m = torch.ones(n + 1, n + 1, dtype=torch.bool)
            m[:n, :n] = adj
            bank.append(m if with_global else m[:n, :n].contiguous())
    return torch.stack(bank)


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #

class MaskedMHA(nn.Module):
    """Multi-head self-attention restricted by a boolean (N, N) connectivity mask (or a
    (B, 1, N, N) mask per sample)."""

    def __init__(self, d_model: int, num_heads: int, d_attn: int):
        super().__init__()
        self.num_heads, self.d_attn = num_heads, d_attn
        self.q = nn.Linear(d_model, num_heads * d_attn)
        self.k = nn.Linear(d_model, num_heads * d_attn)
        self.v = nn.Linear(d_model, num_heads * d_attn)
        self.out = nn.Linear(num_heads * d_attn, d_model)
        self.scale = 1.0 / math.sqrt(d_attn)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = (m(x).view(b, n, self.num_heads, self.d_attn).transpose(1, 2) for m in (self.q, self.k, self.v))
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn.masked_fill(~mask, float('-inf')), dim=-1)
        return self.out((attn @ v).transpose(1, 2).reshape(b, n, self.num_heads * self.d_attn))


class GTNBlock(nn.Module):
    """Pre-LN graph transformer block: masked multi-head attention + FFN, both with a residual."""

    def __init__(self, d_model: int, num_heads: int, d_attn: int, d_ffn: int | None = None):
        super().__init__()
        d_ffn = d_ffn or 4 * d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MaskedMHA(d_model, num_heads, d_attn)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ffn), nn.GELU(), nn.Linear(d_ffn, d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask)
        return x + self.ffn(self.ln2(x))


class MultiQueryReadout(nn.Module):
    """K learnable queries cross-attend over the nodes of one epoch (electrodes + global node); the K
    outputs are concatenated and projected back to d_model. (B, N, d) -> (B, d)."""

    def __init__(self, d_model: int = 64, n_queries: int = 6, num_heads: int = 4):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(n_queries, d_model))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.norm = nn.LayerNorm(d_model)          # the blocks are Pre-LN: their output is not normalised
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.proj = nn.Linear(n_queries * d_model, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        kv = self.norm(h)
        q = self.queries.unsqueeze(0).expand(h.shape[0], -1, -1)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        return self.proj(out.flatten(1))


# --------------------------------------------------------------------------- #
# Stage 1: multi-scale CNN encoder
# --------------------------------------------------------------------------- #

def _bn_act(c):
    return [nn.BatchNorm1d(c), nn.ReLU()]


class EpochFeatureNet(nn.Module):
    """Stage-1 encoder. Input (B, n_eeg, 30 * fs); get_feature -> (B, n_eeg, feat_dim); forward -> (B, 5).

    fs 100 (paper): first kernels 50 / 400 samples, i.e. the FeatureNet of MSTGCN / JK-STGCN;
    fs 200: every first-layer kernel / stride doubled, so each layer covers the same seconds.
    n_scales 2 (paper): small 0.5-s + large 4-s branch, feat_dim 256.
    n_scales 3: + a middle branch with a 2-s kernel, feat_dim 384 (Discussion, encoder capacity).
    """

    def __init__(self, n_eeg: int = 6, dropout: float = 0.5, num_classes: int = 5, n_scales: int = 2,
                 fs: int = 100):
        super().__init__()
        if n_scales not in (2, 3):
            raise ValueError(f'n_scales must be 2 or 3, got {n_scales}')
        if fs not in (100, 200):
            raise ValueError(f'fs must be 100 or 200 Hz, got {fs}')
        r = fs // 100                                                 # first-layer kernel/stride scale
        self.n_eeg, self.fs = n_eeg, fs
        self.feat_dim = FEAT_DIM if n_scales == 2 else FEAT_DIM + 128
        self.small = nn.Sequential(                                   # 0.5-s kernel: spindles, alpha, beta
            nn.Conv1d(1, 32, 50 * r, stride=6 * r), *_bn_act(32),     # 492 steps
            nn.MaxPool1d(16, 16), nn.Dropout(dropout),                # 30
            nn.Conv1d(32, 64, 8, padding='same'), *_bn_act(64),
            nn.Conv1d(64, 64, 8, padding='same'), *_bn_act(64),
            nn.Conv1d(64, 64, 8, padding='same'), *_bn_act(64),
            nn.MaxPool1d(8, 8), nn.Flatten(),                         # 3 x 64 = 192
        )
        self.large = nn.Sequential(                                   # 4-s kernel: delta, slow waves
            nn.Conv1d(1, 64, 400 * r, stride=50 * r), *_bn_act(64),   # 53
            nn.MaxPool1d(8, 8), nn.Dropout(dropout),                  # 6
            nn.Conv1d(64, 64, 6, padding='same'), *_bn_act(64),
            nn.Conv1d(64, 64, 6, padding='same'), *_bn_act(64),
            nn.Conv1d(64, 64, 6, padding='same'), *_bn_act(64),
            nn.MaxPool1d(4, 4), nn.Flatten(),                         # 1 x 64 = 64
        )
        self.middle = nn.Sequential(                                  # 2-s kernel: theta, K-complexes
            nn.Conv1d(1, 64, 200 * r, stride=25 * r), *_bn_act(64),   # 113
            nn.MaxPool1d(8, 8), nn.Dropout(dropout),                  # 14
            nn.Conv1d(64, 64, 7, padding='same'), *_bn_act(64),
            nn.Conv1d(64, 64, 7, padding='same'), *_bn_act(64),
            nn.Conv1d(64, 64, 7, padding='same'), *_bn_act(64),
            nn.MaxPool1d(7, 7), nn.Flatten(),                         # 2 x 64 = 128
        ) if n_scales == 3 else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_eeg * self.feat_dim, 64),
                                  nn.Linear(64, num_classes))

    def first_conv_weights(self) -> list:
        """first-layer kernels of every branch (the stage-1 L2 penalty)"""
        return [br[0].weight for br in (self.small, self.middle, self.large) if br is not None]

    def get_feature(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        x = x.reshape(b * c, 1, t)
        parts = [self.small(x)] + ([self.middle(x)] if self.middle is not None else []) + [self.large(x)]
        return torch.cat(parts, dim=1).reshape(b, c, self.feat_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.get_feature(x).flatten(1))


# --------------------------------------------------------------------------- #
# Stage 2: spatio-temporal graph transformer
# --------------------------------------------------------------------------- #

class SleepSTGTN(nn.Module):
    """Stage-2 model on frozen stage-1 features.
    Input (B, L, n_eeg, feat_dim) -> {'epoch_logits': (B, 5) centre epoch, 'seq_logits': (B, L, 5)}."""

    def __init__(self, n_eeg: int = 6, context_size: int = 7, feat_dim: int = FEAT_DIM, d_node: int = 64,
                 feat_dropout: float = 0.5, n_layers: int = 2, sp_heads: int = 4, sp_d_attn: int = 64,
                 seq_heads: int = 4, seq_d_ffn: int = 128, seq_dropout: float = 0.1, readout_queries: int = 6,
                 num_classes: int = 5, ablate: tuple = ()):
        super().__init__()
        ablate = tuple(ablate)
        if set(ablate) - set(ABLATIONS):
            raise ValueError(f'ablate must be a subset of {ABLATIONS}, got {ablate}')
        self.ablate = ablate
        self.n_eeg, self.feat_dim = n_eeg, feat_dim
        with_global = 'no_global' not in ablate
        # (the creation order of the parameters is that of the training runs: same init per seed)
        self.proj = nn.Sequential(nn.Dropout(feat_dropout), nn.Linear(feat_dim, d_node))
        self.elec = nn.Parameter(torch.zeros(n_eeg, d_node))          # electrode embedding
        nn.init.trunc_normal_(self.elec, std=0.02)
        self.mq = MultiQueryReadout(d_model=d_node, n_queries=readout_queries, num_heads=sp_heads)
        self.sblocks = nn.ModuleList([GTNBlock(d_node, sp_heads, sp_d_attn) for _ in range(n_layers)])
        graph = 'fully_connected' if 'full_mask' in ablate else 'scalp_topology'
        self.register_buffer('mask', attention_mask(electrode_adjacency(graph, n_eeg), with_global))
        if 'dynrand_mask' in ablate or 'dynrand4_mask' in ablate:
            self.register_buffer('mask_bank', regular_mask_bank(n_eeg, 4 if 'dynrand4_mask' in ablate else 3,
                                                                with_global))
        self.tpos = nn.Parameter(torch.zeros(context_size, d_node))   # epoch position in the window
        nn.init.trunc_normal_(self.tpos, std=0.02)
        self.tblocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d_node, nhead=seq_heads, dim_feedforward=seq_d_ffn,
                                       dropout=seq_dropout, activation='gelu', batch_first=True, norm_first=True)
            for _ in range(n_layers)])
        self.head = nn.Linear(d_node, num_classes)

    def forward(self, f: torch.Tensor) -> dict:
        b, l = f.shape[:2]
        h = self.proj(f.reshape(b * l, self.n_eeg, self.feat_dim))     # (B*L, n_eeg, d)
        if 'no_elec' not in self.ablate:
            h = h + self.elec
        if 'no_global' not in self.ablate:
            h = torch.cat([h, h.mean(dim=1, keepdim=True)], dim=1)     # + global node (mean init)
        n, d = h.shape[1:]
        h = (h.reshape(b, l, n, d) + self.tpos[None, :, None]).reshape(b * l, n, d)
        mask = self.mask
        if hasattr(self, 'mask_bank'):                                 # one random graph per 30-s epoch
            k = len(self.mask_bank)
            if self.training:                                          # redrawn at every step
                idx = torch.randint(k, (b * l,), device=h.device)
            else:                                                      # fixed per epoch: hash of its features
                bits = f.reshape(b * l, -1).float().view(torch.int32).long()
                idx = (bits * torch.arange(1, bits.shape[1] + 1, device=h.device)).sum(1) % k
            mask = self.mask_bank[idx].unsqueeze(1)                    # (B*L, 1, N, N), all heads
        for sb, tb in zip(self.sblocks, self.tblocks):
            if 'no_spatial' not in self.ablate:
                h = sb(h, mask)                                        # within each epoch
            if 'no_temporal' not in self.ablate:
                h = h.reshape(b, l, n, d).transpose(1, 2).reshape(b * n, l, d)
                h = tb(h)                                              # across the L epochs, per node
                h = h.reshape(b, n, l, d).transpose(1, 2).reshape(b * l, n, d)
        logits = self.head(self.mq(h).reshape(b, l, -1))               # (B, L, 5)
        return {'epoch_logits': logits[:, l // 2], 'seq_logits': logits}
