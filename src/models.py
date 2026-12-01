"""Supervised models: SSL-pretrained ViT classifier (+ Grad-CAM / attention rollout) and LightGBM baseline."""
from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from .config import N_CLASSES, FinetuneConfig, MAEConfig
from .ssl_mae import WaferEncoder, WaferMAE, augment_d4, codes_to_tensor, get_device

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- losses / weights
def inverse_frequency_weights(y: np.ndarray, n_classes: int = N_CLASSES, max_w: float = 20.0) -> np.ndarray:
    """Inverse-frequency class weights (mean over present classes = 1, clipped); absent classes get 0."""
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    w = np.zeros(n_classes)
    present = cnt > 0
    w[present] = cnt[present].sum() / (present.sum() * cnt[present])
    w = np.minimum(w, max_w)
    return (w / w[present].mean()) * present if present.any() else w


class FocalLoss(nn.Module):
    """Multi-class focal loss with per-class (alpha) weights: -alpha_y (1-p_y)^gamma log p_y."""

    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, -1).gather(1, y[:, None])[:, 0]
        loss = -((1 - logp.exp()).clamp(min=0) ** self.gamma) * logp
        if self.weight is not None:
            loss = loss * self.weight[y]
        return loss.mean()


# ----------------------------------------------------------------------------- classifier
class WaferClassifier(nn.Module):
    """MAE encoder + linear head on the mean-pooled valid-patch embedding."""

    def __init__(self, cfg: Optional[MAEConfig] = None, n_classes: int = N_CLASSES):
        super().__init__()
        self.cfg = cfg or MAEConfig()
        self.encoder = WaferEncoder(self.cfg)
        self.head = nn.Sequential(nn.LayerNorm(self.cfg.dim), nn.Dropout(0.1), nn.Linear(self.cfg.dim, n_classes))

    def load_encoder(self, mae: WaferMAE) -> "WaferClassifier":
        self.encoder.load_state_dict(mae.encoder.state_dict())
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def _predict_logits(model: nn.Module, maps: np.ndarray, device: torch.device, bs: int = 512) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(maps), bs):
            x = codes_to_tensor(torch.from_numpy(maps[i:i + bs]).to(device))
            out.append(model(x).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, N_CLASSES))


def predict_proba(model: nn.Module, maps: np.ndarray, device: Optional[torch.device] = None) -> np.ndarray:
    device = device or next(model.parameters()).device
    lg = _predict_logits(model, maps, device)
    e = np.exp(lg - lg.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def finetune(train_maps: np.ndarray, train_y: np.ndarray, val_maps: np.ndarray, val_y: np.ndarray,
             mae: Optional[WaferMAE] = None, mae_cfg: Optional[MAEConfig] = None,
             cfg: Optional[FinetuneConfig] = None, epochs: Optional[int] = None, device: Optional[str] = None,
             seed: int = 42) -> Tuple[WaferClassifier, List[dict]]:
    """Fine-tune a classifier; ``mae=None`` trains the same architecture from random init.

    Focal loss with inverse-frequency weights.  The optimiser-step budget is
    ``max(epochs * steps_per_epoch, cfg.min_steps)`` so tiny label fractions still get enough updates.
    The checkpoint with the best validation macro-F1 is returned.
    """
    cfg = cfg or FinetuneConfig()
    epochs = epochs or cfg.epochs
    dev = get_device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mae_cfg = mae.cfg if mae is not None else (mae_cfg or MAEConfig())
    model = WaferClassifier(mae_cfg).to(dev)
    if mae is not None:
        model.load_encoder(mae)

    w = torch.tensor(inverse_frequency_weights(train_y, max_w=cfg.max_class_weight), dtype=torch.float32, device=dev)
    crit = FocalLoss(w, cfg.focal_gamma).to(dev)
    bs = min(cfg.batch_size, len(train_y))
    spe = max(1, math.ceil(len(train_y) / bs))
    total = max(epochs * spe, cfg.min_steps)
    n_epochs = math.ceil(total / spe)
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": cfg.lr * (cfg.encoder_lr_mult if mae is not None else 1.0)},
        {"params": model.head.parameters(), "lr": cfg.lr},
    ], weight_decay=cfg.weight_decay)
    base = [g["lr"] for g in opt.param_groups]
    warm = max(1, int(0.1 * total))
    use_amp = dev.type == "cuda"
    best, best_state, hist, step = -1.0, None, [], 0
    for ep in range(n_epochs):
        model.train()
        perm = rng.permutation(len(train_y))
        losses = []
        for i in range(0, len(perm), bs):
            if step >= total:
                break
            ids = np.sort(perm[i:i + bs])
            if len(ids) < 2:      # avoid degenerate 1-sample batches
                continue
            f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * f
            x = augment_d4(codes_to_tensor(torch.from_numpy(train_maps[ids]).to(dev)))
            y = torch.from_numpy(train_y[ids]).long().to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            step += 1
        pred = _predict_logits(model, val_maps, dev).argmax(1) if len(val_y) else np.zeros(0, int)
        vf1 = f1_score(val_y, pred, average="macro", labels=np.unique(val_y), zero_division=0) if len(val_y) else 0.0
        hist.append({"epoch": ep + 1, "loss": float(np.mean(losses)) if losses else float("nan"), "val_macro_f1": float(vf1)})
        if vf1 > best:
            best, best_state = vf1, copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), hist


def save_classifier(model: WaferClassifier, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": model.cfg.__dict__, "state": model.state_dict()}, path)


def load_classifier(path: Path, device: Optional[str] = None) -> WaferClassifier:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = WaferClassifier(MAEConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    return m.to(get_device(device)).eval()


# ----------------------------------------------------------------------------- explainability
class GradCAM:
    """Grad-CAM over the final transformer block's patch tokens (8x8 grid, upsampled to 64x64).

    ``cam_k = ReLU( sum_d  mean_tokens(dL/dA_d) * A_d )`` for target logit ``k``; the map is masked to the
    wafer and min-max normalised per wafer.
    """

    def __init__(self, model: WaferClassifier):
        self.model = model
        self._act: Optional[torch.Tensor] = None
        self._grad: Optional[torch.Tensor] = None
        self._h = model.encoder.blocks[-1].register_forward_hook(self._fwd)

    def _fwd(self, _m, _i, out: torch.Tensor) -> None:
        self._act = out
        out.register_hook(lambda g: setattr(self, "_grad", g))

    def close(self) -> None:
        self._h.remove()

    def __call__(self, x: torch.Tensor, target: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(cams (B,H,W) in [0,1], predicted class (B,))`` (``target`` defaults to the prediction)."""
        self.model.eval()
        with torch.enable_grad():
            x = x.clone().requires_grad_(False)
            logits = self.model(x)
            pred = logits.argmax(1)
            tgt = pred if target is None else target
            self.model.zero_grad(set_to_none=True)
            logits.gather(1, tgt[:, None]).sum().backward()
        a, g = self._act.detach(), self._grad.detach()            # (B, N, D)
        alpha = g.mean(1, keepdim=True)
        cam = F.relu((alpha * a).sum(-1))                          # (B, N)
        return self._finalise(cam, x), pred.detach()

    def _finalise(self, cam: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        grid, size = self.model.encoder.grid, x.shape[-1]
        cam = F.interpolate(cam.reshape(-1, 1, grid, grid), size=(size, size), mode="bilinear", align_corners=False)[:, 0]
        cam = cam * x[:, 0]
        mx = cam.flatten(1).max(1).values.clamp(min=1e-8)
        return cam / mx[:, None, None]


@torch.no_grad()
def attention_rollout(model: WaferClassifier, x: torch.Tensor) -> torch.Tensor:
    """Attention rollout (Abnar & Zuidema): residual-augmented attention products, averaged over query tokens."""
    model.eval()
    attns = []
    for b in model.encoder.blocks:
        b.attn.store_attn = True
    try:
        model.encoder.forward_tokens(x)
        for b in model.encoder.blocks:
            attns.append(b.attn.last_attn.mean(1))                  # (B, N, N) head-averaged
    finally:
        for b in model.encoder.blocks:
            b.attn.store_attn, b.attn.last_attn = False, None
    N = attns[0].shape[-1]
    eye = torch.eye(N, device=x.device)[None]
    roll = eye
    for a in attns:
        a = a + eye
        a = a / a.sum(-1, keepdim=True)
        roll = a @ roll
    imp = roll.mean(1)                                              # (B, N) importance of each token
    grid, size = model.encoder.grid, x.shape[-1]
    m = F.interpolate(imp.reshape(-1, 1, grid, grid), size=(size, size), mode="bilinear", align_corners=False)[:, 0] * x[:, 0]
    return m / m.flatten(1).max(1).values.clamp(min=1e-8)[:, None, None]


def explain(model: WaferClassifier, maps: np.ndarray, target: Optional[np.ndarray] = None,
            device: Optional[torch.device] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Grad-CAM heatmaps (N, 64, 64) and predicted classes for die-code maps."""
    device = device or next(model.parameters()).device
    cam = GradCAM(model)
    try:
        x = codes_to_tensor(torch.from_numpy(maps).to(device))
        t = None if target is None else torch.as_tensor(target, device=device).long()
        c, p = cam(x, t)
    finally:
        cam.close()
    return c.cpu().numpy(), p.cpu().numpy()


# ----------------------------------------------------------------------------- LightGBM baseline
class LGBMBaseline:
    """Class-weighted LightGBM on interpretable features; ``predict_proba`` returns (N, N_CLASSES)."""

    def __init__(self, n_estimators: int = 300, seed: int = 42):
        import lightgbm as lgb
        self.model = lgb.LGBMClassifier(
            n_estimators=n_estimators, learning_rate=0.05, num_leaves=15, min_child_samples=3,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
            random_state=seed, verbose=-1, n_jobs=-1, deterministic=True, force_row_wise=True)

    def fit(self, X, y, Xv=None, yv=None) -> "LGBMBaseline":
        import lightgbm as lgb
        kw = {}
        if Xv is not None and len(yv) and set(np.unique(yv)) <= set(np.unique(y)):
            kw = {"eval_X": Xv, "eval_y": yv, "callbacks": [lgb.early_stopping(30, verbose=False)]}
        try:
            self.model.fit(X, y, **kw)
        except TypeError:  # lightgbm < 4.7 spells it eval_set
            if kw:
                kw = {"eval_set": [(Xv, yv)], "callbacks": kw["callbacks"]}
            self.model.fit(X, y, **kw)
        return self

    def predict_proba(self, X) -> np.ndarray:
        p = self.model.predict_proba(X)
        out = np.zeros((len(X), N_CLASSES))
        out[:, self.model.classes_] = p
        return out

    @property
    def feature_importance(self) -> np.ndarray:
        return self.model.booster_.feature_importance("gain")
