"""Electrical yield, Good-Die-in-Bad-Cluster (GDBC) screening and lot excursion detection.

Die codes: 0 = outside wafer, 1 = passing die, 2 = failing die.

GDBC: a *passing* die whose valid neighbourhood (k x k window, centre excluded,
off-wafer pixels ignored) is dominated (> ``thr``) by failing dies.  Such dies pass
final test but sit in a damaged region, so they are statistically more likely to
fail in the field (latent defects).  Fabs screen them out ("good die in bad
cluster" / "bad neighbourhood" rules) at the cost of some yield.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from .config import FAIL, OUTSIDE, PASS


def wafer_yield(wafer: np.ndarray) -> float:
    """Electrical yield ``pass / (pass + fail)`` of one wafer map (NaN if no dies)."""
    n_pass = int((wafer == PASS).sum())
    n_fail = int((wafer == FAIL).sum())
    tot = n_pass + n_fail
    return float(n_pass / tot) if tot else float("nan")


def _neighbour_counts(maps: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Integer counts of valid and failing neighbours in a k x k window (centre excluded)."""
    if k % 2 != 1 or k < 3:
        raise ValueError("window size k must be odd and >= 3")
    kern = np.ones((k, k), dtype=np.float32)
    kern[k // 2, k // 2] = 0.0
    kern = kern.reshape((1,) * (maps.ndim - 2) + (k, k))
    valid = (maps > OUTSIDE).astype(np.float32)
    fail = (maps == FAIL).astype(np.float32)
    n_valid = np.rint(ndimage.convolve(valid, kern, mode="constant", cval=0.0)).astype(np.int32)
    n_fail = np.rint(ndimage.convolve(fail, kern, mode="constant", cval=0.0)).astype(np.int32)
    return n_valid, n_fail


def gdbc_mask(maps: np.ndarray, k: int = 3, thr: float = 0.5, min_valid_neighbors: int = 1) -> np.ndarray:
    """Boolean mask of passing dies where > ``thr`` of valid neighbours failed.

    Works on a single (H, W) map or a batch (N, H, W).  Uses exact integer
    arithmetic (``n_fail > thr * n_valid``) so 4/8 neighbours is *not* flagged at thr=0.5.
    """
    maps = np.asarray(maps)
    n_valid, n_fail = _neighbour_counts(maps, k)
    return (maps == PASS) & (n_valid >= min_valid_neighbors) & (n_fail > thr * n_valid)


def wafer_stats(wafer: np.ndarray, thr: float = 0.5, min_valid_neighbors: int = 1) -> Dict[str, float]:
    """Yield + GDBC counts for one wafer (3x3, 5x5 and their union)."""
    g3 = gdbc_mask(wafer, 3, thr, min_valid_neighbors)
    g5 = gdbc_mask(wafer, 5, thr, min_valid_neighbors)
    n_pass = int((wafer == PASS).sum())
    n_fail = int((wafer == FAIL).sum())
    tot = n_pass + n_fail
    return {
        "n_pass": n_pass,
        "n_fail": n_fail,
        "raw_yield": n_pass / tot if tot else float("nan"),
        "n_gdbc3": int(g3.sum()),
        "n_gdbc5": int(g5.sum()),
        "n_gdbc": int((g3 | g5).sum()),
    }


def add_adjusted_yield(meta: pd.DataFrame) -> pd.DataFrame:
    """Append ``adjusted_reliable_yield`` (+3x3/5x5 variants) to a meta frame holding GDBC counts."""
    out = meta.copy()
    tot = (out["n_pass"] + out["n_fail"]).replace(0, np.nan)
    out["adjusted_reliable_yield"] = (out["n_pass"] - out["n_gdbc"]) / tot
    out["adjusted_yield_3x3"] = (out["n_pass"] - out["n_gdbc3"]) / tot
    out["adjusted_yield_5x5"] = (out["n_pass"] - out["n_gdbc5"]) / tot
    return out


def class_yield_table(meta: pd.DataFrame, label_col: str = "label_name") -> pd.DataFrame:
    """Per-defect-class raw electrical yield vs GDBC-adjusted reliable yield."""
    m = add_adjusted_yield(meta)
    m = m[m[label_col].notna()]
    g = m.groupby(label_col)
    tab = pd.DataFrame({
        "n_wafers": g.size(),
        "raw_electrical_yield": g["raw_yield"].mean(),
        "adjusted_reliable_yield": g["adjusted_reliable_yield"].mean(),
        "gdbc_dies_per_wafer": g["n_gdbc"].mean(),
        "gdbc_share_of_passing": g["n_gdbc"].sum() / g["n_pass"].sum().replace(0, np.nan),
    })
    tab["latent_yield_loss_pts"] = 100.0 * (tab["raw_electrical_yield"] - tab["adjusted_reliable_yield"])
    return tab.sort_values("latent_yield_loss_pts", ascending=False)


# --------------------------------------------------------------------------- lots
def _longest_run(flags: np.ndarray) -> Tuple[int, int]:
    """(length, start index) of the longest run of True in a 1-D boolean array."""
    best = cur = 0
    best_start = start = 0
    for i, f in enumerate(flags):
        if f:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    return best, best_start


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank, idx in zip(range(n, 0, -1), order[::-1]):
        prev = min(prev, p[idx] * n / rank)
        adj[idx] = prev
    return adj


def lot_excursions(
    df: pd.DataFrame,
    defect_col: str = "is_defect",
    lot_col: str = "lotName",
    order_col: str = "waferIndex",
    class_col: Optional[str] = "pred_name",
    min_run: Optional[int] = None,
    alpha: float = 0.05,
    baseline: Optional[float] = None,
) -> pd.DataFrame:
    """Flag lot-level excursions from per-wafer defect indicators.

    A lot is an excursion if either
      * its defect count is significantly above the fab baseline rate
        (one-sided binomial test, Benjamini-Hochberg FDR ``alpha``), or
      * it contains a run of >= ``min_run`` consecutive defective wafers (by ``order_col``). By default
        ``min_run`` is the shortest run whose chance under the baseline, ``p0**run * lot_size``, is < 0.002.
    The baseline is the *median* lot defect rate (robust to the excursions themselves).
    """
    rows = []
    for lot, g in df.groupby(lot_col, sort=False):
        g = g.sort_values(order_col)
        flags = g[defect_col].to_numpy(dtype=bool)
        run, start = _longest_run(flags)
        dom = None
        if class_col and flags.any():
            dom = g.loc[g[defect_col].astype(bool), class_col].mode().iloc[0]
        rows.append({
            lot_col: lot, "n_wafers": len(g), "n_defect": int(flags.sum()),
            "defect_rate": float(flags.mean()), "longest_run": run,
            "run_start_wafer": int(g[order_col].iloc[start]) if run else None,
            "dominant_class": dom,
        })
    lots = pd.DataFrame(rows)
    if lots.empty:
        return lots
    p0 = baseline if baseline is not None else float(np.clip(lots["defect_rate"].median(), 0.02, 0.5))
    pvals = np.array([
        stats.binomtest(int(r.n_defect), int(r.n_wafers), p0, alternative="greater").pvalue
        for r in lots.itertuples()
    ])
    if min_run is None:
        min_run = max(4, int(np.ceil(np.log(0.002 / max(1, lots["n_wafers"].median())) / np.log(p0))))
    lots["baseline_rate"] = p0
    lots["min_run"] = min_run
    lots["p_value"] = pvals
    lots["q_value"] = _bh(pvals)
    lots["rate_flag"] = (lots["q_value"] < alpha) & (lots["defect_rate"] > p0)
    lots["run_flag"] = lots["longest_run"] >= min_run
    lots["excursion"] = lots["rate_flag"] | lots["run_flag"]
    return lots
