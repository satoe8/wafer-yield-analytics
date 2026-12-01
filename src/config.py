"""Central configuration: paths, class mappings, seeds and hyper-parameters."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
DEFAULT_PKL = RAW_DIR / "LSWMD.pkl"

# 9 WM-811K classes.  "none" is the defect-free (background-pattern) class.
CLASSES: Tuple[str, ...] = (
    "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
    "Random", "Scratch", "Near-full", "none",
)
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
ID_TO_CLASS = {i: c for c, i in CLASS_TO_ID.items()}
N_CLASSES = len(CLASSES)
NONE_ID = CLASS_TO_ID["none"]
UNLABELED = -1  # label id used for wafers with an empty failureType

# Die codes in raw WM-811K maps and in our (H, W) uint8 maps.
OUTSIDE, PASS, FAIL = 0, 1, 2


def dataset_tag(synthetic: bool) -> str:
    return "synthetic" if synthetic else "lswmd"


def artifact_dir(tag: str) -> Path:
    p = ARTIFACT_DIR / tag
    p.mkdir(parents=True, exist_ok=True)
    return p


def seed_everything(seed: int = SEED) -> None:
    """Seed python, numpy and torch (if installed) for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


@dataclass
class DataConfig:
    img_size: int = 64
    min_wafer_dim: int = 10          # drop maps smaller than 10x10
    fail_bias: float = 0.3           # resize: output die fails if >=30% of valid source dies in the bin failed
    test_frac: float = 0.15
    val_frac: float = 0.15


@dataclass
class MAEConfig:
    img_size: int = 64
    patch: int = 8
    dim: int = 128
    depth: int = 4
    heads: int = 4
    dec_dim: int = 96
    dec_depth: int = 2
    mask_ratio: float = 0.6
    fail_weight: float = 4.0         # up-weights sparse fail pixels in the reconstruction CE
    lr: float = 1.5e-3
    weight_decay: float = 0.05
    batch_size: int = 256


@dataclass
class FinetuneConfig:
    epochs: int = 20
    lr: float = 5e-4
    encoder_lr_mult: float = 0.5     # layer-wise LR damping for the pretrained encoder
    weight_decay: float = 0.05
    batch_size: int = 128
    focal_gamma: float = 2.0
    min_steps: int = 60              # floor on optimiser steps so 1% runs are not degenerate
    max_class_weight: float = 20.0


@dataclass
class DiscoveryConfig:
    n_sample: int = 20000
    pca_dim: int = 32
    umap_neighbors: int = 15
    min_cluster_size: int = 25
    min_samples: int = 5
    sub_min_cluster_size: int = 12
    focus_classes: Tuple[str, ...] = ("Edge-Ring", "Scratch")


@dataclass
class EvalConfig:
    fractions: Tuple[float, ...] = (0.01, 0.05, 0.10, 1.00)
    n_seeds: int = 1


@dataclass
class Config:
    seed: int = SEED
    data: DataConfig = field(default_factory=DataConfig)
    mae: MAEConfig = field(default_factory=MAEConfig)
    ft: FinetuneConfig = field(default_factory=FinetuneConfig)
    disc: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    ev: EvalConfig = field(default_factory=EvalConfig)
