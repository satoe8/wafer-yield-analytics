"""Masked Autoencoder (MAE) for wafer maps, pretrained on unlabeled WM-811K wafers.

Input is the (3, 64, 64) tensor ``[is_wafer_mask, is_pass_die, is_fail_die]`` split into 8x8 patches
(64 tokens).  Pretraining:

1. 60% of the *valid* patches (patches that touch the wafer) are masked per wafer; background-only
   patches are never shown to the encoder (they carry no information).
2. The encoder sees only the visible tokens (ragged sets handled with a key-padding mask).
3. A light decoder re-inserts mask tokens and predicts, for every pixel, P(pass) vs P(fail).
4. Loss = cross-entropy over pixels that are (a) inside masked patches and (b) inside the wafer
   (``is_wafer_mask == 1``).  Fail pixels are up-weighted since they are sparse.

The same :class:`WaferEncoder` is reused by the classifier in :mod:`models` (full, un-masked input).
"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FAIL, OUTSIDE, PASS, MAEConfig

log = logging.getLogger(__name__)


def get_device(pref: Optional[str] = None) -> torch.device:
    if pref and pref != "auto":
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def codes_to_tensor(codes: torch.Tensor) -> torch.Tensor:
    """(N, H, W) uint8 die codes -> (N, 3, H, W) float ``[is_wafer, is_pass, is_fail]``."""
    return torch.stack([codes > OUTSIDE, codes == PASS, codes == FAIL], dim=1).float()


def augment_d4(x: torch.Tensor) -> torch.Tensor:
    """Random dihedral-group (flip/rot90) augmentation; wafers are rotation/reflection symmetric."""
    k = int(torch.randint(0, 4, (1,)))
    x = torch.rot90(x, k, dims=(-2, -1))
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=(-1,))
    return x


# ----------------------------------------------------------------------------- transformer blocks
def sincos_pos_embed(dim: int, grid: int) -> torch.Tensor:
    """Fixed 2-D sin-cos positional embedding, shape (grid*grid, dim)."""
    assert dim % 4 == 0
    gy, gx = torch.meshgrid(torch.arange(grid, dtype=torch.float32), torch.arange(grid, dtype=torch.float32),
                            indexing="ij")

    def one(pos: torch.Tensor, d: int) -> torch.Tensor:
        omega = 1.0 / (10000 ** (torch.arange(d // 2, dtype=torch.float32) / (d / 2)))
        out = pos.reshape(-1, 1) * omega[None]
        return torch.cat([out.sin(), out.cos()], dim=1)

    return torch.cat([one(gy, dim // 2), one(gx, dim // 2)], dim=1)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.last_attn: Optional[torch.Tensor] = None
        self.store_attn = False

    def forward(self, x: torch.Tensor, key_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        mask = None if key_mask is None else key_mask[:, None, None, :]  # True = may attend
        if self.store_attn:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.h)
            if mask is not None:
                att = att.masked_fill(~mask, float("-inf"))
            att = att.softmax(-1)
            self.last_attn = att
            out = att @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x: torch.Tensor, key_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.n1(x), key_mask)
        return x + self.mlp(self.n2(x))


class WaferEncoder(nn.Module):
    """ViT encoder over 8x8 wafer patches (mean-pooled over valid patches for global embeddings)."""

    def __init__(self, cfg: MAEConfig):
        super().__init__()
        self.cfg = cfg
        self.grid = cfg.img_size // cfg.patch
        self.patch_embed = nn.Conv2d(3, cfg.dim, cfg.patch, cfg.patch)
        self.register_buffer("pos", sincos_pos_embed(cfg.dim, self.grid)[None], persistent=False)
        self.blocks = nn.ModuleList([Block(cfg.dim, cfg.heads) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(cfg.dim)

    def patchify_valid(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N) bool: patch touches the wafer."""
        p = self.cfg.patch
        return F.max_pool2d(x[:, :1], p, p).flatten(1) > 0.5

    def embed_tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos

    def run_blocks(self, t: torch.Tensor, key_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for b in self.blocks:
            t = b(t, key_mask)
        return self.norm(t)

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """All 64 tokens, no masking: (B, N, dim)."""
        return self.run_blocks(self.embed_tokens(x))

    def pool(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        w = valid.float().unsqueeze(-1)
        return (tokens * w).sum(1) / w.sum(1).clamp(min=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Global embedding (B, dim)."""
        return self.pool(self.forward_tokens(x), self.patchify_valid(x))


# ----------------------------------------------------------------------------- MAE
class WaferMAE(nn.Module):
    """Masked autoencoder: encoder on visible patches + light decoder predicting pass/fail per pixel."""

    def __init__(self, cfg: Optional[MAEConfig] = None):
        super().__init__()
        self.cfg = cfg = cfg or MAEConfig()
        self.encoder = WaferEncoder(cfg)
        N = self.encoder.grid ** 2
        self.dec_embed = nn.Linear(cfg.dim, cfg.dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.dec_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.register_buffer("dec_pos", sincos_pos_embed(cfg.dec_dim, self.encoder.grid)[None], persistent=False)
        self.dec_blocks = nn.ModuleList([Block(cfg.dec_dim, max(1, cfg.heads // 2)) for _ in range(cfg.dec_depth)])
        self.dec_norm = nn.LayerNorm(cfg.dec_dim)
        self.dec_pred = nn.Linear(cfg.dec_dim, cfg.patch * cfg.patch * 2)  # per-pixel (pass, fail) logits
        self.n_patches = N

    # -- masking
    def random_mask(self, valid: torch.Tensor, generator: Optional[torch.Generator] = None
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mask ``mask_ratio`` of the valid patches of every wafer.

        Returns ``(ids_keep (B,K), keep_valid (B,K) bool, masked (B,N) bool)``.
        """
        B, N = valid.shape
        noise = torch.rand(B, N, device=valid.device, generator=generator)
        noise = noise + 2.0 * (~valid).float()                 # background patches sort last
        order = noise.argsort(1)
        n_valid = valid.sum(1)
        n_mask = torch.round(self.cfg.mask_ratio * n_valid.float()).long()
        n_keep = (n_valid - n_mask).clamp(min=1)
        K = int(n_keep.max())
        ids_keep = order[:, :K]
        keep_valid = torch.arange(K, device=valid.device)[None] < n_keep[:, None]
        masked = valid.clone()
        masked.scatter_(1, ids_keep, torch.where(keep_valid, torch.zeros_like(keep_valid), masked.gather(1, ids_keep)))
        return ids_keep, keep_valid, masked

    def forward_encoder(self, x: torch.Tensor, ids_keep: torch.Tensor, keep_valid: torch.Tensor) -> torch.Tensor:
        t = self.encoder.embed_tokens(x)
        t = t.gather(1, ids_keep[..., None].expand(-1, -1, t.shape[-1]))
        return self.encoder.run_blocks(t, keep_valid)

    def forward_decoder(self, enc: torch.Tensor, ids_keep: torch.Tensor, keep_valid: torch.Tensor) -> torch.Tensor:
        B = enc.shape[0]
        vis = self.dec_embed(enc)
        vis = torch.where(keep_valid[..., None], vis, self.mask_token.expand_as(vis))
        full = self.mask_token.expand(B, self.n_patches, -1).clone()
        full = full.scatter(1, ids_keep[..., None].expand(-1, -1, vis.shape[-1]), vis)
        full = full + self.dec_pos
        for b in self.dec_blocks:
            full = b(full)
        return self.dec_pred(self.dec_norm(full))  # (B, N, p*p*2)

    def unpatchify(self, pred: torch.Tensor) -> torch.Tensor:
        """(B, N, p*p*2) -> (B, 2, H, W) logits."""
        B, N, _ = pred.shape
        g, p = self.encoder.grid, self.cfg.patch
        x = pred.reshape(B, g, g, p, p, 2)
        return x.permute(0, 5, 1, 3, 2, 4).reshape(B, 2, g * p, g * p)

    def pixel_mask(self, masked: torch.Tensor) -> torch.Tensor:
        """(B, N) per-patch bool -> (B, H, W) per-pixel bool."""
        g = self.encoder.grid
        m = masked.reshape(-1, 1, g, g).float()
        return F.interpolate(m, scale_factor=self.cfg.patch, mode="nearest")[:, 0] > 0.5

    def loss_fn(self, logits: torch.Tensor, x: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        """Masked CE restricted to is_wafer_mask==1 pixels of masked patches."""
        pix_masked = self.pixel_mask(masked).float()
        wafer = x[:, 0]
        sel = (pix_masked * wafer) > 0.5
        target = x[:, 2].long()                                 # 0 = pass, 1 = fail
        ce = F.cross_entropy(logits, target, reduction="none")
        w = torch.where(target == 1, torch.full_like(ce, self.cfg.fail_weight), torch.ones_like(ce))
        return (ce * w * sel).sum() / (w * sel).sum().clamp(min=1.0)

    def forward(self, x: torch.Tensor, generator: Optional[torch.Generator] = None):
        """Returns ``(loss, logits (B,2,H,W), masked (B,N) bool)``."""
        valid = self.encoder.patchify_valid(x)
        ids_keep, keep_valid, masked = self.random_mask(valid, generator)
        enc = self.forward_encoder(x, ids_keep, keep_valid)
        logits = self.unpatchify(self.forward_decoder(enc, ids_keep, keep_valid))
        return self.loss_fn(logits, x, masked), logits, masked

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor, seed: int = 0) -> Dict[str, torch.Tensor]:
        """Visual check: original / masked input / reconstruction (die codes 0,1,2) for a batch."""
        was = self.training
        self.eval()
        g = torch.Generator(device=x.device).manual_seed(seed)
        _, logits, masked = self(x, g)
        pix_masked = self.pixel_mask(masked)
        wafer = x[:, 0] > 0.5
        pred_fail = logits.argmax(1) == 1
        orig = (x[:, 1] + 2 * x[:, 2]).round()
        shown = torch.where(pix_masked, torch.full_like(orig, 3.0), orig)   # 3 = hidden patch
        recon = torch.where(pix_masked & wafer, torch.where(pred_fail, 2.0, 1.0).to(orig.dtype), orig)
        prob_fail = logits.softmax(1)[:, 1] * wafer
        if was:
            self.train()
        return {"original": orig, "masked": shown, "recon": recon, "prob_fail": prob_fail,
                "pix_masked": pix_masked}


# ----------------------------------------------------------------------------- pretraining loop
def _batches(n: int, bs: int, rng: np.random.Generator):
    perm = rng.permutation(n)
    for i in range(0, n - bs + 1 if n >= bs else 1, bs):
        yield perm[i:i + bs]


def pretrain_mae(maps: np.ndarray, cfg: Optional[MAEConfig] = None, epochs: int = 20, device: Optional[str] = None,
                 ckpt: Optional[Path] = None, seed: int = 42, max_steps: Optional[int] = None) -> Tuple[WaferMAE, List[dict]]:
    """Self-supervised MAE pretraining on (N, 64, 64) uint8 die-code maps (no labels used)."""
    cfg = cfg or MAEConfig()
    dev = get_device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = WaferMAE(cfg).to(dev)
    bs = min(cfg.batch_size, len(maps))
    steps_per_epoch = max(1, len(maps) // bs)
    total = epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    use_amp = dev.type == "cuda"
    hist: List[dict] = []
    step = 0
    log.info("MAE pretrain: %d wafers, %d epochs, device=%s, params=%.2fM", len(maps), epochs, dev,
             sum(p.numel() for p in model.parameters()) / 1e6)
    for ep in range(epochs):
        model.train()
        t0, losses = time.time(), []
        for ids in _batches(len(maps), bs, rng):
            x = codes_to_tensor(torch.from_numpy(maps[np.sort(ids)]).to(dev))
            x = augment_d4(x)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, _, _ = model(x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
            step += 1
            if max_steps and step >= max_steps:
                break
        hist.append({"epoch": ep + 1, "loss": float(np.mean(losses)), "seconds": time.time() - t0})
        log.info("  epoch %d/%d  loss %.4f  (%.1fs)", ep + 1, epochs, hist[-1]["loss"], hist[-1]["seconds"])
        if max_steps and step >= max_steps:
            break
    if ckpt:
        save_checkpoint(model, cfg, hist, ckpt)
    return model, hist


def save_checkpoint(model: WaferMAE, cfg: MAEConfig, hist: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg.__dict__, "state": model.state_dict(), "history": hist}, path)


def load_mae(path: Path, device: Optional[str] = None) -> Tuple[WaferMAE, List[dict]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = WaferMAE(MAEConfig(**ck["cfg"]))
    model.load_state_dict(ck["state"])
    return model.to(get_device(device)).eval(), ck.get("history", [])
