"""Data ingestion: LSWMD.pkl parsing, synthetic wafer generation, resizing, leak-free splits.

Output of :func:`build_dataset` is a :class:`WaferDataset` with

* ``maps``  - uint8 array (N, 64, 64), codes 0 outside / 1 pass / 2 fail
* ``meta``  - DataFrame (lotName, waferIndex, label, label_name, yield + GDBC stats, ...)

``label == -1`` marks unlabeled wafers (empty ``failureType``), which are *kept* for
self-supervised pretraining instead of being discarded.
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import yield_metrics as ym
from .config import (CLASS_TO_ID, CLASSES, FAIL, ID_TO_CLASS, N_CLASSES, OUTSIDE, PASS, PROCESSED_DIR, SEED,
                     UNLABELED, DataConfig)

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- dataset
@dataclass
class WaferDataset:
    maps: np.ndarray          # (N, S, S) uint8 die codes
    meta: pd.DataFrame

    def __len__(self) -> int:
        return len(self.meta)

    @property
    def labeled_idx(self) -> np.ndarray:
        return np.flatnonzero(self.meta["label"].to_numpy() != UNLABELED)

    @property
    def unlabeled_idx(self) -> np.ndarray:
        return np.flatnonzero(self.meta["label"].to_numpy() == UNLABELED)

    def save(self, tag: str, out_dir: Path = PROCESSED_DIR) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / f"{tag}_maps.npz", maps=self.maps)
        self.meta.to_parquet(out_dir / f"{tag}_meta.parquet", index=False)

    @staticmethod
    def load(tag: str, out_dir: Path = PROCESSED_DIR) -> "WaferDataset":
        mp, meta = out_dir / f"{tag}_maps.npz", out_dir / f"{tag}_meta.parquet"
        if not mp.exists() or not meta.exists():
            raise FileNotFoundError(f"No processed data for '{tag}' in {out_dir}. Run `python main.py ingest` first.")
        return WaferDataset(np.load(mp)["maps"], pd.read_parquet(meta))


def codes_to_channels(codes: np.ndarray) -> np.ndarray:
    """(…, H, W) die codes -> (…, 3, H, W) float32 ``[is_wafer_mask, is_pass_die, is_fail_die]``."""
    codes = np.asarray(codes)
    return np.stack([codes > OUTSIDE, codes == PASS, codes == FAIL], axis=-3).astype(np.float32)


# ----------------------------------------------------------------------------- resizing
def _bin_edges(n_src: int, n_dst: int) -> Tuple[np.ndarray, np.ndarray]:
    lo = np.floor(np.arange(n_dst) * n_src / n_dst).astype(int)
    hi = np.ceil(np.arange(1, n_dst + 1) * n_src / n_dst).astype(int)
    hi = np.minimum(np.maximum(hi, lo + 1), n_src)
    lo = np.minimum(lo, hi - 1)
    return lo, hi


def _box_sums(a: np.ndarray, rl, rh, cl, ch) -> np.ndarray:
    ii = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return ii[rh][:, ch] - ii[rl][:, ch] - ii[rh][:, cl] + ii[rl][:, cl]


def resize_wafer(wafer: np.ndarray, size: int = 64, fail_bias: float = 0.3) -> np.ndarray:
    """Resize a die map to ``size x size`` *without blurring the wafer boundary*.

    Each output pixel covers a box of source dies (box >= 1 px, so upsampling is
    nearest-neighbour).  Counts are taken with an integral image (exact area
    statistics) and thresholded, so the output stays strictly categorical:

    * wafer pixel  <=> >= 50% of the box is on-wafer (majority vote -> sharp edge)
    * fail pixel   <=> fails make up >= ``fail_bias`` of the box's valid dies
      (< 0.5 keeps 1-die-wide scratches alive when down-sampling)
    """
    w = np.asarray(wafer)
    h0, w0 = w.shape
    rl, rh = _bin_edges(h0, size)
    cl, ch = _bin_edges(w0, size)
    valid = _box_sums((w > OUTSIDE).astype(np.float64), rl, rh, cl, ch)
    fail = _box_sums((w == FAIL).astype(np.float64), rl, rh, cl, ch)
    area = (rh - rl)[:, None] * (ch - cl)[None, :]
    on = valid >= 0.5 * area
    is_fail = on & (fail >= fail_bias * np.maximum(valid, 1e-9))
    out = np.zeros((size, size), dtype=np.uint8)
    out[on] = PASS
    out[is_fail] = FAIL
    return out


# ----------------------------------------------------------------------------- LSWMD parsing
class _CompatUnpickler(pickle.Unpickler):
    """Best-effort loader for the legacy pandas pickle shipped with LSWMD.pkl."""

    def find_class(self, module: str, name: str):
        if module.startswith("pandas.indexes"):
            module = module.replace("pandas.indexes", "pandas.core.indexes")
        return super().find_class(module, name)


def load_lswmd(path: Path) -> pd.DataFrame:
    """Load LSWMD.pkl (pandas pickle; falls back to a compat unpickler for old pandas versions)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/raw/README.md (or use --synthetic).")
    try:
        df = pd.read_pickle(path)
    except Exception as exc:  # old pandas internals
        log.warning("pd.read_pickle failed (%s); trying legacy-compat unpickler", exc)
        try:
            with open(path, "rb") as f:
                df = _CompatUnpickler(f, encoding="latin1").load()
        except Exception as exc2:
            raise RuntimeError(
                "Could not unpickle LSWMD.pkl with this pandas version. Re-save it once in an environment "
                "with an old pandas (e.g. pandas==1.5: `pd.read_pickle('LSWMD.pkl').to_pickle('LSWMD_v2.pkl')`) "
                "and point --pkl at the converted file."
            ) from exc2
    missing = {"waferMap", "lotName", "failureType"} - set(df.columns)
    if missing:
        raise ValueError(f"LSWMD frame is missing columns: {sorted(missing)}")
    return df


def parse_nested_label(x) -> Optional[str]:
    """Unwrap ``array([['Center']], dtype=object)`` / ``array([])`` / str / NaN -> canonical class name or None."""
    while isinstance(x, (np.ndarray, list, tuple)):
        if len(x) == 0:
            return None
        x = x.ravel()[0] if isinstance(x, np.ndarray) else x[0]
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x).strip()
    if not s:
        return None
    lut = {c.lower(): c for c in CLASSES}
    return lut.get(s.lower(), s)  # unknown strings are returned verbatim and rejected by the caller


def parse_train_test(x) -> Optional[str]:
    return parse_nested_label(x) if not isinstance(x, str) else x  # 'Training'/'Test' strings pass through


def _is_valid_map(wm, min_dim: int) -> bool:
    if not isinstance(wm, np.ndarray) or wm.ndim != 2:
        return False
    if wm.shape[0] < min_dim or wm.shape[1] < min_dim:
        return False
    return bool((wm == PASS).any() or (wm == FAIL).any())


def build_dataset(df: pd.DataFrame, cfg: Optional[DataConfig] = None) -> WaferDataset:
    """Sanitise a raw LSWMD-schema frame into a :class:`WaferDataset`.

    Corrupted maps (not 2-D, < min_dim, no valid dies) and rows with an unknown label string
    are dropped.  Wafers with empty ``failureType`` become unlabeled (label -1) and are retained.
    """
    cfg = cfg or DataConfig()
    maps, rows, dropped_bad, dropped_label = [], [], 0, 0
    has = {c: c in df.columns for c in ("waferIndex", "trianTestLabel", "dieSize", "trueLabel", "subtype")}
    for i, (wm, lot, ft) in enumerate(zip(df["waferMap"], df["lotName"], df["failureType"])):
        if not _is_valid_map(wm, cfg.min_wafer_dim):
            dropped_bad += 1
            continue
        name = parse_nested_label(ft)
        if name is not None and name not in CLASS_TO_ID:
            dropped_label += 1
            continue
        wm = np.asarray(wm)
        st = ym.wafer_stats(wm)  # yield + GDBC on the *native-resolution* map
        row = {
            "lotName": str(lot),
            "waferIndex": float(df["waferIndex"].iat[i]) if has["waferIndex"] and pd.notna(df["waferIndex"].iat[i]) else float(i),
            "label": CLASS_TO_ID[name] if name else UNLABELED,
            "label_name": name,
            "official_split": parse_train_test(df["trianTestLabel"].iat[i]) if has["trianTestLabel"] else None,
            "die_size": float(df["dieSize"].iat[i]) if has["dieSize"] else float(wm.size),
            "true_label": df["trueLabel"].iat[i] if has["trueLabel"] else None,   # synthetic-only ground truth
            "subtype": df["subtype"].iat[i] if has["subtype"] else None,          # synthetic-only sub-defect truth
            **st,
        }
        rows.append(row)
        maps.append(resize_wafer(wm, cfg.img_size, cfg.fail_bias))
    if dropped_bad or dropped_label:
        log.info("dropped %d corrupted maps and %d unknown-label rows", dropped_bad, dropped_label)
    meta = pd.DataFrame(rows)
    meta = ym.add_adjusted_yield(meta)
    meta["idx"] = np.arange(len(meta))
    return WaferDataset(np.stack(maps).astype(np.uint8), meta)


# ----------------------------------------------------------------------------- splitting
def make_splits(meta: pd.DataFrame, cfg: Optional[DataConfig] = None, seed: int = SEED) -> dict:
    """Lot-grouped, class-stratified train/val/test split of the *labeled* wafers.

    Returns ``{"train": idx, "val": idx, "test": idx}`` (indices into ``meta``) and
    asserts that no ``lotName`` appears in more than one split.
    """
    cfg = cfg or DataConfig()
    y_all, g_all = meta["label"].to_numpy(), meta["lotName"].to_numpy()
    idx = np.flatnonzero(y_all != UNLABELED)

    def first_fold(ix: np.ndarray, frac: float, s: int) -> Tuple[np.ndarray, np.ndarray]:
        k = max(2, int(round(1.0 / frac)))
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=s)
        rest, held = next(sgkf.split(ix, y_all[ix], g_all[ix]))
        return ix[rest], ix[held]

    trainval, test = first_fold(idx, cfg.test_frac, seed)
    train, val = first_fold(trainval, cfg.val_frac / (1.0 - cfg.test_frac), seed + 1)
    splits = {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}
    lots = {k: set(meta.loc[v, "lotName"]) for k, v in splits.items()}
    assert not (lots["train"] & lots["val"] or lots["train"] & lots["test"] or lots["val"] & lots["test"]), \
        "lot leakage between splits"
    return splits


def ssl_pool_indices(ds: WaferDataset, splits: dict) -> np.ndarray:
    """Wafers usable for label-free MAE pretraining: all unlabeled + train/val wafers (labels ignored).

    Test wafers *and every wafer from a test lot* are excluded so pretraining never sees test lots.
    """
    test_lots = set(ds.meta.loc[splits["test"], "lotName"])
    keep = ~ds.meta["lotName"].isin(test_lots).to_numpy()
    return np.flatnonzero(keep)


def subsample_stratified(y: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    """Positions of a class-stratified subsample with >= 1 wafer per present class."""
    if frac >= 1.0:
        return np.arange(len(y))
    pick = []
    for c in np.unique(y):
        pos = np.flatnonzero(y == c)
        n = max(1, int(round(frac * len(pos))))
        pick.append(rng.choice(pos, size=min(n, len(pos)), replace=False))
    return np.sort(np.concatenate(pick))


# ----------------------------------------------------------------------------- synthetic generator
SYN_PRIOR = {  # labeled-class mixture (flattened vs. WM-811K so rare classes still appear)
    "none": 0.70, "Edge-Ring": 0.07, "Edge-Loc": 0.05, "Center": 0.05, "Loc": 0.04,
    "Scratch": 0.04, "Random": 0.025, "Donut": 0.025, "Near-full": 0.02,
}
SYN_EXCURSION_CLASSES = ("Edge-Ring", "Center", "Scratch", "Edge-Loc", "Donut")


def _wafer_grid(size: int):
    c = (size - 1) / 2.0
    R = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    u, v = (xx - c) / R, (yy - c) / R
    return u, v, np.hypot(u, v), np.arctan2(v, u), R


def generate_synthetic_wafer(defect: str, rng: np.random.Generator, size: Optional[int] = None
                             ) -> Tuple[np.ndarray, Optional[str]]:
    """One synthetic wafer map (codes 0/1/2) with the given defect pattern, plus sub-type tag.

    Sub-types (used to validate unsupervised discovery): Edge-Ring ``thin``/``thick``,
    Scratch ``single``/``multi``.
    """
    size = int(size or rng.integers(28, 65))
    u, v, r, th, R = _wafer_grid(size)
    wafer = r <= 1.0
    P = np.full((size, size), rng.uniform(0.005, 0.04))
    sub: Optional[str] = None
    if defect == "Center":
        P += rng.uniform(0.6, 0.9) * np.exp(-(r ** 2) / (2 * rng.uniform(0.15, 0.3) ** 2))
    elif defect == "Donut":
        r0 = rng.uniform(0.35, 0.6)
        P += rng.uniform(0.7, 0.9) * np.exp(-((r - r0) ** 2) / (2 * rng.uniform(0.06, 0.1) ** 2))
    elif defect == "Edge-Ring":
        sub = "thin" if rng.random() < 0.5 else "thick"
        t = rng.uniform(0.07, 0.11) if sub == "thin" else rng.uniform(0.22, 0.32)
        P += rng.uniform(0.7, 0.9) * (r > 1.0 - t)
    elif defect == "Edge-Loc":
        t, w, t0 = rng.uniform(0.1, 0.22), np.deg2rad(rng.uniform(25, 60)), rng.uniform(-np.pi, np.pi)
        dth = np.abs(np.angle(np.exp(1j * (th - t0))))
        P += rng.uniform(0.7, 0.9) * ((r > 1.0 - t) & (dth < w))
    elif defect == "Loc":
        r0, a0 = rng.uniform(0.2, 0.7), rng.uniform(-np.pi, np.pi)
        d2 = (u - r0 * np.cos(a0)) ** 2 + (v - r0 * np.sin(a0)) ** 2
        P += rng.uniform(0.6, 0.9) * np.exp(-d2 / (2 * rng.uniform(0.08, 0.15) ** 2))
    elif defect == "Scratch":
        n = 1 if rng.random() < 0.5 else int(rng.integers(3, 6))
        sub = "single" if n == 1 else "multi"
        base_ang = rng.uniform(0, np.pi)
        for _ in range(n):
            ang = base_ang + (0.0 if n == 1 else rng.normal(0, 0.12))  # multi: near-parallel bundle
            px, py = rng.uniform(-0.6, 0.6, 2)
            if n > 1:
                px, py = px + rng.normal(0, 0.12), py + rng.normal(0, 0.12)
            d, e = np.cos(ang), np.sin(ang)
            dist = np.abs((u - px) * e - (v - py) * d)
            along = (u - px) * d + (v - py) * e
            L = rng.uniform(0.6, 1.2)
            P += 0.9 * ((dist < max(0.045, 0.9 / R)) & (np.abs(along) < L))
    elif defect == "Random":
        P += rng.uniform(0.15, 0.35)
    elif defect == "Near-full":
        P += rng.uniform(0.75, 0.95)
    elif defect != "none":
        raise ValueError(f"unknown defect {defect}")
    fail = rng.random((size, size)) < np.clip(P, 0, 0.98)
    out = np.zeros((size, size), dtype=np.uint8)
    out[wafer] = PASS
    out[wafer & fail] = FAIL
    return out, sub


def generate_synthetic_dataset(n_labeled: int = 3000, n_unlabeled: int = 4000, seed: int = SEED,
                               lot_size: int = 25) -> pd.DataFrame:
    """LSWMD-schema DataFrame of synthetic wafers grouped in lots with injected excursions.

    Each lot gets wafers ``1..lot_size``; ~12% of lots carry an excursion (5-12 consecutive wafers of the
    same defect).  Labeled and unlabeled wafers live in disjoint lots (``lotL*`` / ``lotU*``).  Unlabeled
    rows have an empty ``failureType`` but keep ``trueLabel``/``subtype`` for validation only.
    """
    rng = np.random.default_rng(seed)
    names, probs = list(SYN_PRIOR), np.array(list(SYN_PRIOR.values()))
    probs = probs / probs.sum()
    rows = []
    for prefix, n, labeled in (("lotL", n_labeled, True), ("lotU", n_unlabeled, False)):
        n_lots = int(np.ceil(n / lot_size))
        made = 0
        for lot in range(1, n_lots + 1):
            k = min(lot_size, n - made)
            exc_cls, exc_rng = None, range(0)
            if rng.random() < 0.12 and k >= 16:
                exc_cls = str(rng.choice(SYN_EXCURSION_CLASSES))
                n_exc = int(rng.integers(5, 13))
                s = int(rng.integers(0, k - n_exc + 1))
                exc_rng = range(s, s + n_exc)
            for w in range(k):
                cls = exc_cls if (exc_cls and w in exc_rng) else str(rng.choice(names, p=probs))
                wm, sub = generate_synthetic_wafer(cls, rng)
                ft = np.array([[cls]], dtype=object) if labeled else np.array([], dtype=object)
                rows.append({
                    "waferMap": wm, "dieSize": float(wm.size), "lotName": f"{prefix}{lot}",
                    "waferIndex": float(w + 1),
                    "trianTestLabel": np.array([["Training"]], dtype=object) if labeled else np.array([], dtype=object),
                    "failureType": ft, "trueLabel": cls, "subtype": sub,
                })
            made += k
    return pd.DataFrame(rows)


def ingest(synthetic: bool, pkl: Optional[Path] = None, cfg: Optional[DataConfig] = None, seed: int = SEED,
           n_labeled: int = 3000, n_unlabeled: int = 4000) -> WaferDataset:
    """Top-level: raw (or synthetic) -> sanitised :class:`WaferDataset`."""
    df = generate_synthetic_dataset(n_labeled, n_unlabeled, seed) if synthetic else load_lswmd(pkl)
    ds = build_dataset(df, cfg)
    log.info("wafers: %d labeled / %d unlabeled", len(ds.labeled_idx), len(ds.unlabeled_idx))
    return ds
