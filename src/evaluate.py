"""Evaluation: lot-grouped metrics, label-efficiency sweep and lot-excursion scoring."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix, f1_score)

from . import features as feat
from . import ingest as ig
from . import models as md
from .config import CLASSES, N_CLASSES, NONE_ID, Config
from .ssl_mae import WaferMAE
from .yield_metrics import lot_excursions

log = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, proba: np.ndarray) -> Dict[str, float]:
    """Macro/weighted F1, macro average precision (PR-AUC) over the classes present in ``y_true``."""
    pred = proba.argmax(1)
    present = np.unique(y_true)
    ap = [average_precision_score((y_true == c).astype(int), proba[:, c]) for c in present]
    return {
        "macro_f1": float(f1_score(y_true, pred, average="macro", labels=present, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", labels=present, zero_division=0)),
        "macro_ap": float(np.mean(ap)),
        "accuracy": float((pred == y_true).mean()),
    }


def per_class_report(y_true: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    rep = classification_report(y_true, proba.argmax(1), labels=list(range(N_CLASSES)), target_names=list(CLASSES),
                                output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T


def confusion(y_true: np.ndarray, proba: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, proba.argmax(1), labels=list(range(N_CLASSES)))


def label_efficiency(ds: ig.WaferDataset, splits: dict, mae: WaferMAE, cfg: Config, epochs: int,
                     device: Optional[str] = None, with_lgbm: bool = True):
    """Macro-F1 vs label fraction for SSL-pretrained vs random-init (and LightGBM).

    Subsamples are class-stratified wafers of the *train* split only; validation (model selection) uses the
    val split and all numbers are reported on the lot-disjoint test split.  Returns
    ``(results_df, full_models, test_proba)`` where ``full_models`` are the 100% SSL / scratch classifiers.
    """
    y = ds.meta["label"].to_numpy()
    tr, va, te = splits["train"], splits["val"], splits["test"]
    Xtr = Xva = Xte = None
    if with_lgbm:
        Xtr, Xva, Xte = (feat.extract_features(ds.maps[i]) for i in (tr, va, te))
    rows, full, test_proba = [], {}, {}
    for seed_i in range(cfg.ev.n_seeds):
        seed = cfg.seed + seed_i
        rng = np.random.default_rng(seed)
        for frac in cfg.ev.fractions:
            sel = ig.subsample_stratified(y[tr], frac, rng)
            ids = tr[sel]
            variants = {"ssl_pretrained": mae, "random_init": None}
            for name, init in variants.items():
                model, _ = md.finetune(ds.maps[ids], y[ids], ds.maps[va], y[va], mae=init, mae_cfg=cfg.mae, cfg=cfg.ft,
                                       epochs=epochs, device=device, seed=seed)
                p = md.predict_proba(model, ds.maps[te])
                rows.append({"fraction": frac, "init": name, "seed": seed, "n_train": len(ids), **compute_metrics(y[te], p)})
                log.info("frac=%.2f %-15s macroF1=%.3f", frac, name, rows[-1]["macro_f1"])
                if frac >= 1.0 and seed_i == 0:
                    full[name], test_proba[name] = model, p
            if with_lgbm:
                b = md.LGBMBaseline(seed=seed).fit(Xtr.iloc[sel], y[ids], Xva, y[va])
                p = b.predict_proba(Xte)
                rows.append({"fraction": frac, "init": "lightgbm_features", "seed": seed, "n_train": len(ids),
                             **compute_metrics(y[te], p)})
                if frac >= 1.0 and seed_i == 0:
                    full["lightgbm_features"], test_proba["lightgbm_features"] = b, p
    return pd.DataFrame(rows), full, test_proba


def score_excursions(ds: ig.WaferDataset, splits: dict, model: md.WaferClassifier, max_unlabeled: int = 20000,
                     seed: int = 42, min_run: Optional[int] = None):
    """Lot excursion detection on wafers the classifier never trained on (test lots + unlabeled wafers).

    Per-wafer ``is_defect`` = predicted class != ``none``; lots are then tested for elevated defect rate and
    consecutive defect runs (see :func:`yield_metrics.lot_excursions`).  Returns ``(wafer_df, lot_df)``.
    """
    rng = np.random.default_rng(seed)
    un = ds.unlabeled_idx
    if len(un) > max_unlabeled:
        un = np.sort(rng.choice(un, max_unlabeled, replace=False))
    idx = np.concatenate([splits["test"], un])
    proba = md.predict_proba(model, ds.maps[idx])
    pred = proba.argmax(1)
    w = ds.meta.loc[idx, ["lotName", "waferIndex", "label_name", "true_label", "raw_yield"]].copy()
    w["pred"] = pred
    w["pred_name"] = [CLASSES[i] for i in pred]
    w["is_defect"] = pred != NONE_ID
    if w["true_label"].notna().any():
        w["true_defect"] = w["true_label"].fillna("none") != "none"
    lots = lot_excursions(w, min_run=min_run)
    if "true_defect" in w:  # synthetic: how well do predicted labels reproduce the oracle-label excursions?
        oracle = lot_excursions(w.assign(is_defect=w["true_defect"]), min_run=min_run)
        lots["oracle_excursion"] = lots["lotName"].map(oracle.set_index("lotName")["excursion"])
    return w, lots
