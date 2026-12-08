"""ISRUC-Sleep cache builder (subgroups 1 and 3) for SleepSTGTN.

Paper preprocessing (the defaults): 6 EEG channels F3, F4, C3, C4, O1, O2 referenced to the
contralateral mastoid (ISRUC names them -A1/-A2 or -M1/-M2), 50 Hz notch, 0.3-50 Hz 4th-order
zero-phase Butterworth bandpass, polyphase resampling 200 -> 100 Hz, per-channel mean removed
(amplitude kept in uV; train_two_stage.py --raw-scale divides by one training-set scale), 30-s epochs.
Labels from scorer 1 (<sid>_1.txt): 0 W, 1 N1, 2 N2, 3 N3, 5 REM -> 4.
Subjects that do not have all 6 referenced EEG channels are skipped and listed (in subgroup 1:
subject 8 without F3/F4 and subject 40 with unreferenced channels).

Cache format: per subject {rid}_signal.npy (n_epochs, 6, 30 * fs) float32 + {rid}_labels.npy int8,
plus index.npz (record_ids, epoch_idx, labels) of the labelled epochs.

One-time cache build (D:/ISRUC_SLEEP/Data_of_Subgroup_<g>/Subject_<n>/ = the extracted ISRUC files):
    python -m datasets.isruc --subgroup 1 --out-dir C:/cache_isruc_s1_b50raw100
    python -m datasets.isruc --subgroup 3 --out-dir C:/cache_isruc_s3_b50raw100
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt
from tqdm import tqdm

FS = 200                              # ISRUC EEG sampling rate
EPOCH_SEC = 30
EEG_BAND = (0.3, 50.0)
NOTCH = 50.0                          # power line (Portugal)
FS_OUT = 100
# target order F3-M2, F4-M1, C3-M2, C4-M1, O1-M2, O2-M1 (= models/sleepstgtn.py ELECTRODES)
TARGET_CHANNELS = [('F3-A2', 'F3-M2'), ('F4-A1', 'F4-M1'), ('C3-A2', 'C3-M2'),
                   ('C4-A1', 'C4-M1'), ('O1-A2', 'O1-M2'), ('O2-A1', 'O2-M1')]
ISRUC_TO_LABEL = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}


def _bandpass(sig: np.ndarray, lo: float, hi: float, fs: int = FS, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass along the last axis."""
    sos = butter(order, [lo, hi], btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, sig, axis=-1).astype(np.float32)


def read_edf(path: Path, wanted: list[str]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Minimal EDF reader (ISRUC .rec files mix sampling rates, which wfdb.read_edf rejects).
    Returns {label: physical signal (float64)} and {label: sampling rate} for ``wanted``."""
    raw = path.read_bytes()
    ns = int(raw[252:256])
    n_rec = int(raw[236:244])
    rec_dur = float(raw[244:252])
    hdr = raw[256:256 + ns * 256]

    def field(offset: int, width: int) -> list[str]:
        return [hdr[offset + i * width: offset + (i + 1) * width].decode('latin1').strip()
                for i in range(ns)]

    # per-signal header layout: label16 transducer80 dim8 pmin8 pmax8 dmin8 dmax8 prefilt80 nsamp8 res32
    labels = field(0, 16)
    o = ns * (16 + 80 + 8)
    pmin = np.array(field(o, 8), float); o += ns * 8
    pmax = np.array(field(o, 8), float); o += ns * 8
    dmin = np.array(field(o, 8), float); o += ns * 8
    dmax = np.array(field(o, 8), float); o += ns * 8 + ns * 80
    nsamp = np.array(field(o, 8), int)

    data = np.frombuffer(raw, dtype='<i2', offset=256 + ns * 256)
    rec_len = int(nsamp.sum())
    if n_rec <= 0:                       # -1 = unknown in the header
        n_rec = len(data) // rec_len
    data = data[:n_rec * rec_len].reshape(n_rec, rec_len)
    starts = np.concatenate([[0], np.cumsum(nsamp)])
    out, fs = {}, {}
    for name in wanted:
        i = labels.index(name)
        d = data[:, starts[i]:starts[i + 1]].reshape(-1).astype(np.float64)
        out[name] = (d - dmin[i]) * (pmax[i] - pmin[i]) / (dmax[i] - dmin[i]) + pmin[i]
        fs[name] = nsamp[i] / rec_dur
    return out, fs


def _notch(sig: np.ndarray, f0: float, fs: int = FS, q: float = 30.0) -> np.ndarray:
    """Zero-phase IIR notch at f0 Hz along the last axis (power-line noise)."""
    b, a = iirnotch(f0, q, fs)
    return filtfilt(b, a, sig, axis=-1).astype(np.float32)


def _process_subject(sub_dir: Path, rid: str, out_dir: Path, band=EEG_BAND, notch: float | None = NOTCH,
                     zscore: bool = False, fs_out: int = FS_OUT) -> tuple[np.ndarray | None, str]:
    """Returns (per-epoch labels, '') or (None, reason) if the subject is skipped."""
    sid = sub_dir.name.split('_')[1]
    rec_path = sub_dir / f'{sid}.rec'
    with rec_path.open('rb') as f:
        ns = int(f.read(256)[252:256])
        lab_field = f.read(ns * 16)
    names = [lab_field[i * 16:(i + 1) * 16].decode('latin1').strip() for i in range(ns)]
    chosen = []
    for alts in TARGET_CHANNELS:
        hit = [a for a in alts if a in names]
        if not hit:
            return None, f'missing {alts[0]} (channels: {names[:12]})'
        chosen.append(hit[0])

    sigs, fs = read_edf(rec_path, chosen)
    if any(f != FS for f in fs.values()):
        return None, f'EEG sampling rate {fs} != {FS}'
    sig = np.stack([sigs[c] for c in chosen]).astype(np.float32)          # (6, T)
    if notch:
        sig = _notch(sig, notch)
    sig = _bandpass(sig, *band)
    if fs_out != FS:                        # polyphase resampling (anti-aliasing FIR) of the whole recording
        sig = resample_poly(sig, fs_out, FS, axis=-1).astype(np.float32)
    epoch_len = fs_out * EPOCH_SEC
    if zscore:
        sig = (sig - sig.mean(axis=1, keepdims=True)) / (sig.std(axis=1, keepdims=True) + 1e-6)
    else:                                   # keep the amplitude (uV); only remove the per-channel offset
        sig = (sig - sig.mean(axis=1, keepdims=True)).astype(np.float32)

    raw_lab = np.loadtxt(sub_dir / f'{sid}_1.txt', dtype=int)
    n_epochs = min(sig.shape[1] // epoch_len, len(raw_lab))
    sig = sig[:, :n_epochs * epoch_len].reshape(6, n_epochs, epoch_len).transpose(1, 0, 2)
    labels = np.array([ISRUC_TO_LABEL.get(int(v), -1) for v in raw_lab[:n_epochs]], dtype=np.int8)

    np.save(out_dir / f'{rid}_signal.npy', np.ascontiguousarray(sig))
    np.save(out_dir / f'{rid}_labels.npy', labels)
    return labels, ''


def build_cache(data_root: Path, subgroup: int, out_dir: Path, band=EEG_BAND, notch: float | None = NOTCH,
                zscore: bool = False, fs_out: int = FS_OUT) -> None:
    print(f'bandpass {band[0]}-{band[1]} Hz' + (f', notch {notch} Hz' if notch else '')
          + (', whole-recording z-score' if zscore else ', amplitude kept (uV)')
          + (f', resampled {FS} -> {fs_out} Hz' if fs_out != FS else ''))
    out_dir.mkdir(parents=True, exist_ok=True)
    gdir = data_root / f'Data_of_Subgroup_{subgroup}'
    subs = sorted((d for d in gdir.iterdir() if d.is_dir() and d.name.startswith('Subject_')),
                  key=lambda d: int(d.name.split('_')[1]))
    rec_arr, ep_arr, lab_arr, skipped = [], [], [], []
    for d in tqdm(subs, desc=f'ISRUC S{subgroup}'):
        rid = f'isruc_s{subgroup}_{d.name.split("_")[1]}'
        labels, reason = _process_subject(d, rid, out_dir, band, notch, zscore, fs_out)
        if labels is None:
            skipped.append(f'{rid}: {reason}')
            continue
        keep = labels >= 0
        rec_arr.extend([rid] * int(keep.sum()))
        ep_arr.extend(np.flatnonzero(keep).tolist())
        lab_arr.extend(labels[keep].tolist())
    np.savez(out_dir / 'index.npz', record_ids=np.array(rec_arr),
             epoch_idx=np.array(ep_arr, dtype=np.int32), labels=np.array(lab_arr, dtype=np.int8))
    print(f'wrote {len(lab_arr)} epochs from {len(subs) - len(skipped)} subjects '
          f'({len(skipped)} skipped) -> {out_dir / "index.npz"}')
    for s in skipped:
        print('  skipped', s)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=Path, default=Path('D:/ISRUC_SLEEP'))
    p.add_argument('--subgroup', type=int, choices=[1, 3], required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--band', type=float, nargs=2, default=list(EEG_BAND), metavar=('LO', 'HI'),
                   help='bandpass in Hz (default 0.3-50)')
    p.add_argument('--notch', type=float, default=NOTCH,
                   help='power-line notch in Hz before the bandpass (default 50; 0 = none)')
    p.add_argument('--zscore', action='store_true',
                   help='whole-recording per-channel z-score (default: amplitude kept, only the mean removed)')
    p.add_argument('--resample', type=int, default=FS_OUT, choices=[100, FS],
                   help=f'output sampling rate in Hz after filtering (default {FS_OUT})')
    args = p.parse_args()
    build_cache(args.data_root, args.subgroup, args.out_dir, tuple(args.band), args.notch, args.zscore,
                args.resample)
