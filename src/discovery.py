"""Unsupervised sub-defect discovery on MAE latent embeddings (PCA -> UMAP -> HDBSCAN)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from .config import DiscoveryConfig
from .ssl_mae import WaferEncoder, codes_to_tensor, get_device

log = logging.getLogger(__name__)
_WARNED = False


@torch.no_grad()
def embed(encoder: WaferEncoder, maps: np.ndarray, device: Optional[str] = None, bs: int = 512) -> np.ndarray:
    """Global MAE-encoder embeddings (N, dim) for die-code maps."""
    dev = get_device(device)
    encoder = encoder.to(dev).eval()
    out = [encoder(codes_to_tensor(torch.from_numpy(maps[i:i + bs]).to(dev))).float().cpu().numpy()
           for i in range(0, len(maps), bs)]
    return np.concatenate(out) if out else np.zeros((0, encoder.cfg.dim), np.float32)


def _reduce(z: np.ndarray, n_dims: int, neighbors: int, seed: int, method: str = "auto") -> np.ndarray:
    """Dimensionality reduction; UMAP if installed (and method != 'pca'), else PCA."""
    n_dims = min(n_dims, z.shape[1], max(1, len(z) - 1))
    if method in ("auto", "umap"):
        try:
            import umap  # optional dependency
            return umap.UMAP(n_components=n_dims, n_neighbors=min(neighbors, max(2, len(z) - 1)), min_dist=0.0,
                             random_state=seed).fit_transform(z)
        except Exception as exc:  # ImportError, numba issues on new Pythons, ...
            if method == "umap":
                raise
            global _WARNED
            if not _WARNED:
                log.info("UMAP unavailable (%s); using PCA projection instead", type(exc).__name__)
                _WARNED = True
    return PCA(n_components=n_dims, random_state=seed).fit_transform(z)


def _hdbscan(x: np.ndarray, min_cluster_size: int, min_samples: int) -> np.ndarray:
    """HDBSCAN labels (-1 = noise); prefers the ``hdbscan`` package, falls back to scikit-learn's."""
    min_cluster_size = max(2, min(min_cluster_size, len(x) // 2 if len(x) >= 4 else 2))
    try:
        import hdbscan
        return hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples).fit_predict(x)
    except ImportError:
        from sklearn.cluster import HDBSCAN
        return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min(min_samples, len(x) - 1), copy=True).fit_predict(x)


def _prototypes(x: np.ndarray, labels: np.ndarray, k: int = 3) -> Dict[int, List[int]]:
    """Per cluster: indices of the ``k`` members closest to the cluster centroid."""
    out = {}
    for c in sorted(set(labels) - {-1}):
        idx = np.flatnonzero(labels == c)
        d = np.linalg.norm(x[idx] - x[idx].mean(0), axis=1)
        out[int(c)] = [int(i) for i in idx[np.argsort(d)[:k]]]
    return out


@dataclass
class DiscoveryResult:
    indices: np.ndarray                    # positions (into the full dataset) of the sampled wafers
    xy: np.ndarray                         # (n, 2) projection for plotting
    clusters: np.ndarray                   # (n,) global cluster ids (-1 noise)
    prototypes: Dict[int, List[int]]       # cluster -> positions in ``indices`` of medoid-like wafers
    cluster_table: pd.DataFrame            # per cluster: size + known-label composition
    sub: Dict[str, dict] = field(default_factory=dict)   # focus class -> {"indices","xy","clusters","prototypes","table"}
    metrics: Dict[str, float] = field(default_factory=dict)


def discover(emb: np.ndarray, indices: np.ndarray, label_names: np.ndarray, cfg: Optional[DiscoveryConfig] = None,
             seed: int = 42, subtype: Optional[np.ndarray] = None, method: str = "auto") -> DiscoveryResult:
    """Cluster embeddings globally and *within* broad classes to surface sub-defect families.

    Parameters
    ----------
    emb, indices, label_names : embeddings of a wafer sample, their dataset positions and (possibly
        predicted/known, possibly None/NaN) class names.
    subtype : optional ground-truth sub-types (synthetic only) used just to report adjusted Rand index.
    """
    cfg = cfg or DiscoveryConfig()
    z = StandardScaler().fit_transform(emb)
    z = PCA(n_components=min(cfg.pca_dim, z.shape[1], len(z) - 1), random_state=seed).fit_transform(z)
    xy = _reduce(z, 2, cfg.umap_neighbors, seed, method)
    zc = _reduce(z, 10, cfg.umap_neighbors, seed, method)
    clusters = _hdbscan(zc, cfg.min_cluster_size, cfg.min_samples)
    names = pd.Series(label_names).fillna("unlabeled").to_numpy()

    tab = pd.crosstab(clusters, names)
    tab.insert(0, "size", tab.sum(axis=1))
    tab.index.name = "cluster"
    res = DiscoveryResult(indices, xy, clusters, _prototypes(zc, clusters), tab)
    res.metrics = {"n_clusters": int(len(set(clusters) - {-1})), "noise_fraction": float((clusters == -1).mean())}

    for cname in cfg.focus_classes:
        pos = np.flatnonzero(names == cname)
        if len(pos) < 2 * cfg.sub_min_cluster_size:
            continue
        zs = _reduce(z[pos], 10, cfg.umap_neighbors, seed, method)
        sub = _hdbscan(zs, cfg.sub_min_cluster_size, cfg.min_samples)
        res.sub[cname] = {
            "pos": pos, "xy": _reduce(z[pos], 2, cfg.umap_neighbors, seed, method), "clusters": sub,
            "prototypes": _prototypes(zs, sub), "table": pd.Series(sub).value_counts().rename_axis("sub_cluster").to_frame("size"),
        }
        res.metrics[f"{cname}_n_subclusters"] = int(len(set(sub) - {-1}))
        if subtype is not None:
            st = pd.Series(subtype[pos]).fillna("na").to_numpy()
            keep = sub != -1
            if keep.sum() > 1 and len(set(st[keep])) > 1:
                res.metrics[f"{cname}_subtype_ARI"] = float(adjusted_rand_score(st[keep], sub[keep]))
    return res
