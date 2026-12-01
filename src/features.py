"""Interpretable spatial features for the tabular (LightGBM) baseline.

All features are computed on the (64, 64) die-code maps (0 outside / 1 pass / 2 fail):

* ``ring_k``      fail density in K concentric rings (normalised radius)  -> Center / Donut / Edge-Ring
* ``sector_k``    fail density in 8 angular sectors of the outer band     -> Edge-Loc
* Radon features  directional peakiness of the fail map                   -> Scratch
* connected-component statistics (count, largest share, eccentricity)     -> Loc / Scratch / Random
* centroid offset of the fail mass relative to the wafer centre           -> Loc / Edge-Loc
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.measure import regionprops
from skimage.transform import radon

from .config import FAIL, OUTSIDE

N_RINGS = 8
N_SECTORS = 8
_ANGLES = np.arange(0.0, 180.0, 6.0)  # 30 projection angles


def feature_names() -> List[str]:
    return (["fail_rate", "n_valid"]
            + [f"ring_{i}" for i in range(N_RINGS)]
            + [f"sector_{i}" for i in range(N_SECTORS)] + ["sector_max", "sector_contrast"]
            + ["radon_peak_ratio", "radon_angle_var", "radon_peak_over_mean"]
            + ["n_components", "largest_cc_share", "largest_cc_eccentricity", "largest_cc_solidity",
               "mean_cc_area"]
            + ["centroid_dx", "centroid_dy", "centroid_offset", "fail_radius_mean", "fail_radius_std"])


def wafer_features(codes: np.ndarray) -> np.ndarray:
    """Feature vector (see :func:`feature_names`) for one (H, W) die-code map."""
    valid = codes > OUTSIDE
    fail = codes == FAIL
    n_valid, n_fail = int(valid.sum()), int(fail.sum())
    h, w = codes.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = yy[valid].mean(), xx[valid].mean()
    rr = np.hypot(yy - cy, xx - cx)
    rmax = max(rr[valid].max(), 1e-6)
    rn = rr / rmax
    th = np.arctan2(yy - cy, xx - cx)

    f = [n_fail / max(n_valid, 1), float(n_valid)]
    edges = np.linspace(0, 1.0 + 1e-9, N_RINGS + 1)
    for i in range(N_RINGS):
        m = valid & (rn >= edges[i]) & (rn < edges[i + 1])
        f.append(fail[m].mean() if m.any() else 0.0)

    band = valid & (rn > 0.7)
    sec = np.minimum(((th + np.pi) / (2 * np.pi) * N_SECTORS).astype(int), N_SECTORS - 1)
    dens = [fail[band & (sec == s)].mean() if (band & (sec == s)).any() else 0.0 for s in range(N_SECTORS)]
    f += dens + [max(dens), max(dens) - float(np.mean(dens))]

    if n_fail:
        sino = radon((fail & valid).astype(np.float32), theta=_ANGLES, circle=False)
        per_angle = sino.max(axis=0)
        f += [sino.max() / n_fail, float(per_angle.var() / (per_angle.mean() ** 2 + 1e-9)),
              float(per_angle.max() / (per_angle.mean() + 1e-9))]
    else:
        f += [0.0, 0.0, 0.0]

    if n_fail:
        lab, n_cc = ndimage.label(fail, structure=np.ones((3, 3)))
        props = regionprops(lab)
        big = max(props, key=lambda p: p.area)
        f += [n_cc, big.area / n_fail, float(big.eccentricity), float(big.solidity),
              float(np.mean([p.area for p in props]))]
        fy, fx = yy[fail], xx[fail]
        dx, dy = (fx.mean() - cx) / rmax, (fy.mean() - cy) / rmax
        fr = rn[fail]
        f += [dx, dy, float(np.hypot(dx, dy)), float(fr.mean()), float(fr.std())]
    else:
        f += [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    return np.asarray(f, dtype=np.float32)


def extract_features(maps: np.ndarray) -> pd.DataFrame:
    """Feature table for a batch of (N, H, W) die-code maps."""
    X = np.stack([wafer_features(m) for m in maps]) if len(maps) else np.zeros((0, len(feature_names())))
    return pd.DataFrame(X, columns=feature_names())
