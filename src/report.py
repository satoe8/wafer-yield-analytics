"""Self-contained HTML + Markdown engineering report with embedded base64 PNG diagnostics (200 dpi)."""
from __future__ import annotations

import base64
import html
import io
import json
import logging
import pickle
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap

from . import models as md
from . import yield_metrics as ym
from .config import CLASSES, N_CLASSES, REPORT_DIR
from .ingest import WaferDataset, make_splits
from .ssl_mae import codes_to_tensor, get_device, load_mae

log = logging.getLogger(__name__)
DPI = 200
# Okabe-Ito (colour-blind safe)
C_BLUE, C_ORANGE, C_GREEN, C_RED, C_GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7f7f7f"
DIE_CMAP = ListedColormap(["#f2f2f2", "#56B4E9", "#9b1c1c", "#bdbdbd"])  # outside, pass, fail, hidden patch
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _show(ax, m, title: Optional[str] = None, **kw) -> None:
    ax.imshow(m, cmap=DIE_CMAP, vmin=0, vmax=3, interpolation="nearest", **kw)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8)


# ----------------------------------------------------------------------------- figures
def fig_pretrain(hist: List[dict]) -> Optional[str]:
    if not hist:
        return None
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    ax.plot([h["epoch"] for h in hist], [h["loss"] for h in hist], "-o", color=C_BLUE, ms=3)
    ax.set_xlabel("epoch"); ax.set_ylabel("masked CE (wafer pixels)"); ax.set_title("MAE pretraining loss")
    return _b64(fig)


def fig_gallery(ds: WaferDataset, per_class: int = 3, seed: int = 42) -> str:
    rng = np.random.default_rng(seed)
    names = ds.meta["label_name"].to_numpy()
    fig, axes = plt.subplots(per_class, N_CLASSES, figsize=(1.45 * N_CLASSES, 1.5 * per_class + 0.4))
    for j, c in enumerate(CLASSES):
        pos = np.flatnonzero(names == c)
        pick = rng.choice(pos, min(per_class, len(pos)), replace=False) if len(pos) else []
        for i in range(per_class):
            ax = axes[i, j]
            if i < len(pick):
                _show(ax, ds.maps[pick[i]], c if i == 0 else None)
            else:
                ax.axis("off")
    fig.suptitle("Labeled wafer gallery (pass = blue, fail = red)", y=1.0)
    return _b64(fig)


def fig_recon(ds: WaferDataset, mae, n: int = 8, seed: int = 42) -> str:
    rng = np.random.default_rng(seed)
    names = ds.meta["label_name"].to_numpy()
    cands = [c for c in CLASSES if (names == c).any()]
    pick = [int(rng.choice(np.flatnonzero(names == cands[i % len(cands)]))) for i in range(n)]
    dev = next(mae.parameters()).device
    x = codes_to_tensor(torch.from_numpy(ds.maps[pick]).to(dev))
    r = mae.reconstruct(x, seed=seed)
    fig, axes = plt.subplots(3, n, figsize=(1.45 * n, 4.9))
    for j in range(n):
        _show(axes[0, j], r["original"][j].cpu().numpy(), names[pick[j]])
        _show(axes[1, j], r["masked"][j].cpu().numpy())
        _show(axes[2, j], r["recon"][j].cpu().numpy())
    for i, t in enumerate(["Original", "Masked (60%)", "Reconstructed"]):
        axes[i, 0].set_ylabel(t, fontsize=9)
    fig.suptitle("MAE reconstruction check (grey = hidden patches)", y=0.99)
    return _b64(fig)


def fig_yield(tab: pd.DataFrame) -> str:
    t = tab.sort_values("raw_electrical_yield")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(t) + 1.2))
    ax.barh(y + 0.2, 100 * t["raw_electrical_yield"], 0.4, color=C_BLUE, label="Raw electrical yield")
    ax.barh(y - 0.2, 100 * t["adjusted_reliable_yield"], 0.4, color=C_ORANGE, label="GDBC-adjusted reliable yield")
    for yi, (_, r) in zip(y, t.iterrows()):
        ax.text(max(100 * r["raw_electrical_yield"], 1) + 1, yi, f"-{r['latent_yield_loss_pts']:.1f} pts", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(t.index); ax.set_xlim(0, 118); ax.set_xlabel("mean wafer yield (%)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_title("Raw vs latent-reliability-adjusted yield by defect class")
    return _b64(fig)


def fig_gradcam(ds: WaferDataset, model, test_idx: np.ndarray, classes=("Scratch", "Edge-Ring", "Donut"), k: int = 3) -> Optional[str]:
    dev = next(model.parameters()).device
    names = ds.meta["label_name"].to_numpy()
    rows = []
    for c in classes:
        pos = test_idx[names[test_idx] == c]
        if len(pos) == 0:
            pos = np.flatnonzero(names == c)   # class absent from test split: fall back to any labeled wafer
        if len(pos) == 0:
            continue
        pred = md.predict_proba(model, ds.maps[pos]).argmax(1)
        ok = pos[pred == CLASSES.index(c)]
        rest = pos[pred != CLASSES.index(c)]
        rows.append((c, np.concatenate([ok, rest])[:k]))
    if not rows:
        return None
    fig, axes = plt.subplots(len(rows), 2 * k, figsize=(1.7 * 2 * k, 1.8 * len(rows) + 0.3), squeeze=False)
    for i, (c, ids) in enumerate(rows):
        cam, pred = md.explain(model, ds.maps[ids], device=dev)
        for j in range(k):
            a0, a1 = axes[i, 2 * j], axes[i, 2 * j + 1]
            if j >= len(ids):
                a0.axis("off"); a1.axis("off"); continue
            m = ds.maps[ids[j]]
            _show(a0, m, f"true: {c}" if j == 0 else None)
            _show(a1, m, f"pred: {CLASSES[pred[j]]}")
            heat = np.where(m > 0, cam[j], np.nan)
            a1.imshow(heat, cmap="magma", alpha=0.6, vmin=0, vmax=1, interpolation="bilinear")
        axes[i, 0].set_ylabel(c, fontsize=9)
    fig.suptitle("Grad-CAM root-cause attribution (left: wafer, right: overlay; brighter = more influence)", y=1.0, fontsize=9)
    return _b64(fig)


def fig_label_eff(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    style = {"ssl_pretrained": ("SSL-pretrained MAE", C_BLUE, "-o"), "random_init": ("Random init (scratch)", C_ORANGE, "-s"),
             "lightgbm_features": ("LightGBM (domain features)", C_GREEN, "--^")}
    for k, (lab, col, st) in style.items():
        d = df[df["init"] == k]
        if d.empty:
            continue
        g = d.groupby("fraction")["macro_f1"].agg(["mean", "std"]).fillna(0)
        ax.plot(100 * g.index, g["mean"], st, color=col, label=lab, ms=4)
        ax.fill_between(100 * g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=col, alpha=0.15)
    ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 100]); ax.set_xticklabels(["1%", "5%", "10%", "100%"])
    ax.set_xlabel("labeled training wafers"); ax.set_ylabel("test macro-F1"); ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8); ax.set_title("Label efficiency (lot-disjoint test set)")
    return _b64(fig)


def fig_confusion(cm: np.ndarray, title: str) -> str:
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES)); ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right"); ax.set_yticklabels(CLASSES)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised")
    return _b64(fig)


def fig_excursions(wafers: pd.DataFrame, lots: pd.DataFrame, max_lots: int = 40, seed: int = 42) -> str:
    flagged = lots[lots["excursion"]]["lotName"].tolist()
    normal = lots[~lots["excursion"]]["lotName"].tolist()
    rng = np.random.default_rng(seed)
    show = flagged[: max_lots * 2 // 3] + list(rng.choice(normal, min(len(normal), max_lots - min(len(flagged), max_lots * 2 // 3)), replace=False)) if normal else flagged[:max_lots]
    L = lots.set_index("lotName").loc[show]
    L = L.assign(_o=[int("".join(ch for ch in s if ch.isdigit()) or 0) for s in L.index]).sort_values(["_o"])
    wmax = int(wafers["waferIndex"].max())
    M = np.full((len(L), wmax), np.nan)
    for i, lot in enumerate(L.index):
        g = wafers[wafers["lotName"] == lot]
        M[i, g["waferIndex"].astype(int).to_numpy() - 1] = g["is_defect"].astype(float).to_numpy()
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(9.5, 0.2 * len(L) + 1.8), gridspec_kw={"width_ratios": [1.5, 1]}, sharey=True)
    a0.imshow(M, aspect="auto", cmap=ListedColormap(["#d9e8f5", C_RED]), vmin=0, vmax=1, interpolation="nearest")
    for i, (lot, r) in enumerate(L.iterrows()):
        if r["run_flag"] and r["run_start_wafer"] is not None:
            a0.add_patch(plt.Rectangle((r["run_start_wafer"] - 1.5, i - 0.5), r["longest_run"], 1, fill=False, ec="black", lw=1.2))
    a0.set_yticks(range(len(L))); a0.set_yticklabels(L.index, fontsize=6)
    a0.set_xlabel("wafer index within lot (orange = predicted defect, box = longest run)"); a0.set_title("Consecutive-wafer defect pattern")
    cols = [C_RED if e else C_GREY for e in L["excursion"]]
    a1.barh(range(len(L)), 100 * L["defect_rate"], color=cols)
    a1.axvline(100 * L["baseline_rate"].iloc[0], color="black", ls="--", lw=1)
    a1.text(100 * L["baseline_rate"].iloc[0] + 1, -0.9, "baseline", fontsize=7)
    a1.set_xlabel("lot defect rate (%)"); a1.set_title("Lot defect rate (orange = flagged excursion)")
    a0.invert_yaxis()
    return _b64(fig)


def fig_discovery(res) -> str:
    n = 1 + len(res.sub)
    fig, axes = plt.subplots(1, n, figsize=(4.3 * n, 3.8), squeeze=False)
    ax = axes[0, 0]
    ax.scatter(*res.xy[res.clusters == -1].T, s=3, c="#cccccc")
    m = res.clusters != -1
    ax.scatter(*res.xy[m].T, s=4, c=res.clusters[m], cmap="tab20")
    ax.set_title(f"All sampled wafers: {res.metrics['n_clusters']} HDBSCAN clusters"); ax.set_xticks([]); ax.set_yticks([])
    for a, (c, s) in zip(axes[0, 1:], res.sub.items()):
        sm_ = s["clusters"] != -1
        a.scatter(*s["xy"][~sm_].T, s=5, c="#cccccc")
        a.scatter(*s["xy"][sm_].T, s=6, c=s["clusters"][sm_], cmap="tab10")
        a.set_title(f"{c}: {len(set(s['clusters']) - {-1})} sub-clusters"); a.set_xticks([]); a.set_yticks([])
    return _b64(fig)


def fig_prototypes(ds: WaferDataset, res, max_clusters: int = 5, per: int = 3) -> Optional[str]:
    rows = []
    for c, s in res.sub.items():
        for k, protos in list(s["prototypes"].items())[:max_clusters]:
            rows.append((f"{c} / sub {k} (n={int((s['clusters'] == k).sum())})", [res.indices[s["pos"][p]] for p in protos[:per]]))
    if not rows:
        return None
    fig, axes = plt.subplots(len(rows), per, figsize=(1.5 * per + 2.6, 1.45 * len(rows)), squeeze=False)
    for i, (lab, ids) in enumerate(rows):
        for j in range(per):
            if j < len(ids):
                _show(axes[i, j], ds.maps[ids[j]])
            else:
                axes[i, j].axis("off")
        axes[i, 0].set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=7)
    fig.suptitle("Prototype wafers of discovered sub-clusters", y=1.0, fontsize=9)
    return _b64(fig)


# ----------------------------------------------------------------------------- tables
def _md_table(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    d = df.reset_index()
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    body = "".join("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |\n"
                   for r in d.itertuples(index=False))
    return head + body


def _html_table(df: pd.DataFrame) -> str:
    return df.reset_index().to_html(index=False, float_format=lambda v: f"{v:.3f}", border=0, classes="t")


CSS = """body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#1b1f23;line-height:1.5}
h1{margin-bottom:.2rem}h2{border-bottom:1px solid #ddd;padding-bottom:.2rem;margin-top:2.2rem}img{max-width:100%;height:auto}
table.t{border-collapse:collapse;font-size:.85rem}table.t th,table.t td{padding:.25rem .7rem;border-bottom:1px solid #e3e3e3;text-align:right}
table.t th:first-child,table.t td:first-child{text-align:left}.note{background:#fff7e6;border-left:4px solid #E69F00;padding:.5rem .8rem}
.cap{color:#555;font-size:.9rem}code{background:#f3f3f3;padding:0 .25rem}"""


# ----------------------------------------------------------------------------- assembly
def build_report(tag: str, art_dir: Path, out_dir: Path = REPORT_DIR, processed_dir: Optional[Path] = None,
                 device: Optional[str] = None, synthetic: bool = False) -> Tuple[Path, Path]:
    """Assemble ``yield_analytics_report.{html,md}`` from the artifacts written by the pipeline stages."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = WaferDataset.load(tag) if processed_dir is None else WaferDataset.load(tag, processed_dir)
    metrics = json.loads((art_dir / "metrics.json").read_text()) if (art_dir / "metrics.json").exists() else {}
    splits = make_splits(ds.meta)
    dev = get_device(device)
    sections: List[Tuple[str, str, Optional[str], Optional[pd.DataFrame]]] = []  # (title, caption, png_b64, table)

    hist = json.loads((art_dir / "pretrain_history.json").read_text()) if (art_dir / "pretrain_history.json").exists() else []
    sections.append(("Wafer gallery (9 classes)", "Representative labeled wafers for every WM-811K class, rendered from the 64x64 die-code tensors.",
                     fig_gallery(ds), None))
    if (art_dir / "mae.pt").exists():
        mae, h2 = load_mae(art_dir / "mae.pt", device)
        sections.append(("MAE reconstruction visual check",
                         "Original vs. 60%-masked input vs. MAE reconstruction. Reconstruction is shown only on hidden patches, restricted to on-wafer dies.",
                         fig_recon(ds, mae), None))
        hist = hist or h2
        p = fig_pretrain(hist)
        if p:
            sections.append(("MAE pretraining curve", "Masked cross-entropy restricted to `is_wafer_mask == 1` pixels of hidden patches.", p, None))

    ytab = ym.class_yield_table(ds.meta)
    sections.append(("Raw yield vs GDBC-adjusted reliable yield",
                     "Passing dies with >50% failing valid neighbours in a 3x3 or 5x5 window (Good-Die-in-Bad-Cluster) are removed from the reliable yield; "
                     "the annotation is the latent yield loss in percentage points.", fig_yield(ytab),
                     ytab[["n_wafers", "raw_electrical_yield", "adjusted_reliable_yield", "latent_yield_loss_pts", "gdbc_dies_per_wafer"]]))

    clf_path = art_dir / "clf_ssl_pretrained.pt"
    if clf_path.exists():
        clf = md.load_classifier(clf_path, device)
        g = fig_gradcam(ds, clf, splits["test"])
        if g:
            sections.append(("Grad-CAM root-cause attribution",
                             "Grad-CAM on the last transformer block (8x8 patch grid upsampled to die resolution) for the SSL-fine-tuned classifier. "
                             "Bright regions drive the predicted class.", g, None))

    le_path = art_dir / "label_efficiency.csv"
    if le_path.exists():
        le = pd.read_csv(le_path)
        sections.append(("Label-efficiency learning curve", "Test macro-F1 when fine-tuning on 1/5/10/100% of the labeled training wafers (lot-disjoint test set).",
                         fig_label_eff(le), le.pivot_table(index="fraction", columns="init", values="macro_f1")))
    ev_path = art_dir / "test_eval.npz"
    if ev_path.exists():
        ev = np.load(ev_path)
        from .evaluate import confusion
        cm = confusion(ev["y_true"], ev["proba_ssl_pretrained"])
        sections.append(("Confusion matrix (SSL-pretrained, 100% labels)", "Counts annotated; colours are row-normalised recall.",
                         fig_confusion(cm, "SSL-pretrained, test set"), None))

    if (art_dir / "excursion_lots.parquet").exists():
        lots = pd.read_parquet(art_dir / "excursion_lots.parquet")
        wafers = pd.read_parquet(art_dir / "excursion_wafers.parquet")
        cap = (f"Wafers never used for training (test lots + unlabeled) are classified; a lot is flagged if its defect rate is significantly above the "
               f"median baseline ({lots['baseline_rate'].iloc[0]:.0%}, BH-FDR 0.05) or it has >= {int(lots['min_run'].iloc[0])} consecutive defective wafers. "
               f"{int(lots['excursion'].sum())} of {len(lots)} lots flagged.")
        top = lots[lots["excursion"]].sort_values("defect_rate", ascending=False).head(8)[
            ["lotName", "n_wafers", "defect_rate", "longest_run", "dominant_class", "q_value"]].set_index("lotName")
        sections.append(("Lot-level excursion timeline", cap, fig_excursions(wafers, lots), top))

    if (art_dir / "discovery.pkl").exists():
        res = pickle.loads((art_dir / "discovery.pkl").read_bytes())
        sections.append(("Unsupervised sub-defect discovery", "UMAP/PCA + HDBSCAN on MAE embeddings. Metrics: "
                         + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in res.metrics.items()),
                         fig_discovery(res), None))
        pr = fig_prototypes(ds, res)
        if pr:
            sections.append(("Discovered sub-cluster prototypes", "Wafers closest to each sub-cluster centroid.", pr, None))

    title = "Wafer Defect, SSL Representation & Yield Analytics Report"
    banner = ("Synthetic data: numbers are illustrative of pipeline behaviour, not of WM-811K performance." if synthetic or tag == "synthetic" else "")
    summary = metrics.get("summary_table")
    bench = pd.DataFrame(summary).set_index("model") if summary else None

    # ---- HTML
    h = [f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS}</style></head><body>",
         f"<h1>{html.escape(title)}</h1><p class='cap'>Generated {date.today()} &middot; dataset <code>{tag}</code> &middot; "
         f"{len(ds):,} wafers ({len(ds.labeled_idx):,} labeled / {len(ds.unlabeled_idx):,} unlabeled)</p>"]
    if banner:
        h.append(f"<p class='note'>{banner}</p>")
    if bench is not None:
        h.append("<h2>Benchmark (test set, 100% labels)</h2>" + _html_table(bench))
    m = [f"# {title}\n\nGenerated {date.today()} · dataset `{tag}` · {len(ds):,} wafers ({len(ds.labeled_idx):,} labeled / {len(ds.unlabeled_idx):,} unlabeled)\n"]
    if banner:
        m.append(f"> **{banner}**\n")
    if bench is not None:
        m.append("## Benchmark (test set, 100% labels)\n\n" + _md_table(bench) + "\n")
    for t, cap, png, tab in sections:
        h.append(f"<h2>{html.escape(t)}</h2><p class='cap'>{html.escape(cap)}</p>")
        m.append(f"## {t}\n\n{cap}\n")
        if png:
            h.append(f"<img alt='{html.escape(t)}' src='data:image/png;base64,{png}'>")
            m.append(f"![{t}](data:image/png;base64,{png})\n")
        if tab is not None:
            h.append(_html_table(tab)); m.append(_md_table(tab) + "\n")
    h.append("</body></html>")
    hp, mp = out_dir / "yield_analytics_report.html", out_dir / "yield_analytics_report.md"
    hp.write_text("\n".join(h), encoding="utf-8")
    mp.write_text("\n".join(m), encoding="utf-8")
    log.info("report written: %s", hp)
    return hp, mp
