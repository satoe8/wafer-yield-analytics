"""Pipeline tests. Everything uses the synthetic generator - LSWMD.pkl is NOT required."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src import config as C
from src import features as feat
from src import ingest as ig
from src import models as md
from src import ssl_mae as sm
from src import yield_metrics as ym

SMALL = C.MAEConfig(dim=32, depth=1, heads=2, dec_dim=32, dec_depth=1, batch_size=64)


@pytest.fixture(scope="module")
def ds() -> ig.WaferDataset:
    return ig.ingest(True, n_labeled=500, n_unlabeled=300, seed=42)


# ----------------------------------------------------------------------------- synthetic generation / ingest
def test_synthetic_wafer_all_classes_valid():
    rng = np.random.default_rng(0)
    for c in C.CLASSES:
        wm, _ = ig.generate_synthetic_wafer(c, rng)
        assert wm.ndim == 2 and set(np.unique(wm)) <= {0, 1, 2}
        assert (wm > 0).sum() > 100
    # patterns are really different: Near-full fails far more than none; Center fails near the middle
    f = lambda c: np.mean([(ig.generate_synthetic_wafer(c, rng, 48)[0] == 2).mean() for _ in range(10)])
    assert f("Near-full") > 0.6 > 0.2 > f("none")


def test_synthetic_determinism():
    a = ig.generate_synthetic_dataset(60, 30, seed=1)
    b = ig.generate_synthetic_dataset(60, 30, seed=1)
    assert all(np.array_equal(x, y) for x, y in zip(a["waferMap"], b["waferMap"]))


def test_dataset_schema_and_unlabeled_retained(ds):
    assert ds.maps.shape[1:] == (64, 64) and ds.maps.dtype == np.uint8
    assert len(ds.unlabeled_idx) == 300 and len(ds.labeled_idx) == 500
    assert (ds.meta.loc[ds.unlabeled_idx, "label"] == C.UNLABELED).all()
    assert set(ds.meta.label_name.dropna()) <= set(C.CLASSES)
    ch = ig.codes_to_channels(ds.maps[:2])
    assert ch.shape == (2, 3, 64, 64)
    assert np.array_equal(ch[:, 0], ch[:, 1] + ch[:, 2])          # mask = pass + fail


def test_nested_label_parsing():
    assert ig.parse_nested_label(np.array([["Center"]], dtype=object)) == "Center"
    assert ig.parse_nested_label(np.array([], dtype=object)) is None
    assert ig.parse_nested_label(np.array([["none"]], dtype=object)) == "none"
    assert ig.parse_nested_label(float("nan")) is None


def test_corrupted_maps_filtered():
    good, _ = ig.generate_synthetic_wafer("none", np.random.default_rng(0), 40)
    lab = np.array([["none"]], dtype=object)
    df = pd.DataFrame({
        "waferMap": [good, np.ones((5, 5), int), np.zeros((30, 30), int), np.array([1, 2, 3]), good],
        "lotName": list("abcde"), "failureType": [lab, lab, lab, lab, np.array([["Bogus"]], dtype=object)],
    })
    out = ig.build_dataset(df)
    assert len(out) == 1 and out.meta.lotName.iloc[0] == "a"   # tiny, empty, 1-D and unknown-label rows dropped


def test_resize_keeps_boundary_sharp_and_scratch():
    wm, _ = ig.generate_synthetic_wafer("Scratch", np.random.default_rng(3), 100)
    out = ig.resize_wafer(wm, 64)
    assert set(np.unique(out)) <= {0, 1, 2}                      # strictly categorical: no blur
    ratio = (out > 0).mean() / (wm > 0).mean()
    assert 0.95 < ratio < 1.05                                    # wafer area preserved
    assert (out == 2).sum() > 20                                  # thin scratch survives down-sampling
    up = ig.resize_wafer(np.array([[1, 2], [2, 1]] * 6)[:12, :2].repeat(6, 1)[:, :12], 64)
    assert up.shape == (64, 64)


def test_lot_grouped_splits_no_leakage(ds):
    sp = ig.make_splits(ds.meta)
    lots = {k: set(ds.meta.loc[v, "lotName"]) for k, v in sp.items()}
    assert not (lots["train"] & lots["val"]) and not (lots["train"] & lots["test"]) and not (lots["val"] & lots["test"])
    assert all(len(v) > 0 for v in sp.values())
    assert (ds.meta.loc[np.concatenate(list(sp.values())), "label"] != C.UNLABELED).all()
    pool = ig.ssl_pool_indices(ds, sp)
    assert not set(pool) & set(sp["test"])                        # SSL never sees test wafers/lots


def test_stratified_subsample_keeps_every_class():
    y = np.repeat(np.arange(5), [200, 100, 50, 10, 3])
    pick = ig.subsample_stratified(y, 0.01, np.random.default_rng(0))
    assert set(y[pick]) == set(range(5))


# ----------------------------------------------------------------------------- yield / GDBC
def test_wafer_yield():
    w = np.array([[0, 1, 1], [1, 2, 0], [2, 1, 1]])
    assert ym.wafer_yield(w) == pytest.approx(5 / 7)


def test_gdbc_math_3x3():
    # centre pass die surrounded by 8 valid dies: 5 fail (62.5%) -> flagged; 4 fail (50%) -> NOT flagged (strict >)
    w = np.ones((5, 5), int)
    w[1, 1] = w[1, 2] = w[1, 3] = w[2, 1] = w[2, 3] = 2
    assert ym.gdbc_mask(w, 3)[2, 2]
    w[2, 3] = 1
    assert not ym.gdbc_mask(w, 3)[2, 2]
    assert not ym.gdbc_mask(w, 3)[1, 1]                           # failing dies are never "good dies"


def test_gdbc_ignores_off_wafer_pixels_and_5x5():
    w = np.zeros((7, 7), int)
    w[3, 3] = 1; w[3, 4] = 2                                      # 1 valid neighbour, failed -> 100% -> flagged
    assert ym.gdbc_mask(w, 3)[3, 3]
    assert not ym.gdbc_mask(w, 3, min_valid_neighbors=2)[3, 3]
    big = np.ones((9, 9), int); big[2:7, 2:7] = 2; big[4, 4] = 1  # 24/24 neighbours failed in 5x5
    assert ym.gdbc_mask(big, 5)[4, 4] and ym.gdbc_mask(big, 3)[4, 4]


def test_gdbc_batch_equals_single():
    rng = np.random.default_rng(0)
    maps = rng.integers(0, 3, (4, 16, 16))
    batch = ym.gdbc_mask(maps, 5)
    assert all(np.array_equal(batch[i], ym.gdbc_mask(maps[i], 5)) for i in range(4))


def test_adjusted_yield_never_exceeds_raw(ds):
    m = ym.add_adjusted_yield(ds.meta)
    assert (m.adjusted_reliable_yield <= m.raw_yield + 1e-12).all()
    tab = ym.class_yield_table(ds.meta)
    assert (tab.raw_electrical_yield >= tab.adjusted_reliable_yield).all()
    assert tab.loc["Near-full", "raw_electrical_yield"] < tab.loc["none", "raw_electrical_yield"]
    assert tab.loc["Edge-Ring", "latent_yield_loss_pts"] > tab.loc["none", "latent_yield_loss_pts"]


def test_lot_excursion_detection():
    rows = []
    rng = np.random.default_rng(0)
    for lot in range(30):
        flags = rng.random(25) < 0.1
        if lot == 7:
            flags[5:13] = True
        rows += [{"lotName": f"l{lot}", "waferIndex": i + 1, "is_defect": bool(f), "pred_name": "Edge-Ring"} for i, f in enumerate(flags)]
    lots = ym.lot_excursions(pd.DataFrame(rows))
    assert lots.loc[lots.lotName == "l7", "excursion"].item()
    assert lots.loc[lots.lotName == "l7", "longest_run"].item() >= 8
    assert lots.excursion.sum() <= 3


# ----------------------------------------------------------------------------- features
def test_features_shape_and_signal():
    rng = np.random.default_rng(0)
    names = feat.feature_names()
    ring = feat.wafer_features(ig.resize_wafer(ig.generate_synthetic_wafer("Edge-Ring", rng, 50)[0]))
    ctr = feat.wafer_features(ig.resize_wafer(ig.generate_synthetic_wafer("Center", rng, 50)[0]))
    scr = feat.wafer_features(ig.resize_wafer(ig.generate_synthetic_wafer("Scratch", rng, 50)[0]))
    nn_ = feat.wafer_features(ig.resize_wafer(ig.generate_synthetic_wafer("none", rng, 50)[0]))
    assert len(ring) == len(names) and np.isfinite(ring).all() and np.isfinite(nn_).all()
    i = names.index
    assert ring[i("ring_7")] > ring[i("ring_0")] and ctr[i("ring_0")] > ctr[i("ring_7")]
    # Scratch = anisotropic (directional) fail mass; average over several wafers to avoid single-sample flukes
    def mean_feat(cls: str, name: str) -> float:
        return float(np.mean([feat.wafer_features(ig.resize_wafer(ig.generate_synthetic_wafer(cls, rng, 50)[0]))[i(name)]
                              for _ in range(8)]))
    for name in ("radon_angle_var", "radon_peak_over_mean", "largest_cc_eccentricity"):
        assert mean_feat("Scratch", name) > mean_feat("Center", name)
    assert np.isfinite(scr).all()


# ----------------------------------------------------------------------------- MAE
def _batch(ds, n=8):
    return sm.codes_to_tensor(torch.from_numpy(ds.maps[:n]))


def test_mae_forward_loss_and_masking(ds):
    torch.manual_seed(0)
    mae = sm.WaferMAE(SMALL)
    x = _batch(ds)
    loss, logits, masked = mae(x)
    assert logits.shape == (8, 2, 64, 64) and masked.shape == (8, 64)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() > 0
    valid = mae.encoder.patchify_valid(x)
    frac = masked.sum(1).float() / valid.sum(1).float()
    assert (masked & ~valid).sum() == 0                             # only valid patches are masked
    assert torch.allclose(frac, torch.full_like(frac, 0.6), atol=0.06)
    loss.backward()
    assert all(p.grad is not None for p in mae.encoder.parameters())


def test_mae_loss_restricted_to_wafer_pixels(ds):
    mae = sm.WaferMAE(SMALL)
    x = _batch(ds, 4)
    masked = torch.ones(4, 64, dtype=torch.bool)
    base = torch.randn(4, 2, 64, 64)
    l1 = mae.loss_fn(base, x, masked)
    corrupted = base.clone()
    outside = (x[:, 0] == 0)[:, None].expand_as(base)
    corrupted[outside] = 1e3 * torch.randn(int(outside.sum()))     # garbage predictions off-wafer
    assert torch.allclose(l1, mae.loss_fn(corrupted, x, masked))
    corrupted[:, 1] = base[:, 1] + 5 * (x[:, 0] == 1)                # shift fail-logit on-wafer (changes softmax)
    assert not torch.allclose(l1, mae.loss_fn(corrupted, x, masked))


def test_mae_pretrain_reduces_loss_and_checkpoints(ds, tmp_path):
    cfg = C.MAEConfig(**{**SMALL.__dict__, "lr": 3e-3})
    model, hist = sm.pretrain_mae(ds.maps, cfg, epochs=4, device="cpu", ckpt=tmp_path / "mae.pt")
    assert len(hist) == 4 and hist[-1]["loss"] < hist[0]["loss"]
    loaded, _ = sm.load_mae(tmp_path / "mae.pt", "cpu")
    x = _batch(ds, 2)
    a, b = model.eval().encoder(x.to(next(model.parameters()).device)), loaded.encoder(x)
    assert torch.allclose(a.cpu(), b.cpu(), atol=1e-5)


def test_mae_reconstruct_outputs(ds):
    r = sm.WaferMAE(SMALL).reconstruct(_batch(ds, 3))
    assert r["original"].shape == r["masked"].shape == r["recon"].shape == (3, 64, 64)
    assert set(r["masked"].unique().tolist()) <= {0.0, 1.0, 2.0, 3.0}
    wafer = _batch(ds, 3)[:, 0] == 0
    assert (r["recon"][wafer] == 0).all()                           # never paints outside the wafer


# ----------------------------------------------------------------------------- classifier / Grad-CAM
def test_focal_loss_and_weights():
    y = np.array([0] * 90 + [1] * 9 + [2])
    w = md.inverse_frequency_weights(y, 4)
    assert w[2] > w[1] > w[0] and w[3] == 0
    fl = md.FocalLoss(torch.tensor(w, dtype=torch.float32), gamma=2.0)
    lg = torch.tensor([[5.0, 0, 0, 0], [0, 5.0, 0, 0]])
    easy, hard = fl(lg, torch.tensor([0, 1])), fl(lg, torch.tensor([1, 0]))
    assert hard > easy >= 0


def test_gradcam_and_rollout_shapes(ds):
    clf = md.WaferClassifier(SMALL).load_encoder(sm.WaferMAE(SMALL))
    cam, pred = md.explain(clf, ds.maps[:5])
    assert cam.shape == (5, 64, 64) and pred.shape == (5,)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6
    assert (cam[ds.maps[:5] == 0] == 0).all()                       # zero outside the wafer
    cam_t, _ = md.explain(clf, ds.maps[:5], target=np.full(5, 3))   # explicit target class
    assert cam_t.shape == (5, 64, 64)
    roll = md.attention_rollout(clf, _batch(ds, 3))
    assert roll.shape == (3, 64, 64) and roll.max() <= 1 + 1e-6


def test_finetune_learns_and_lgbm_baseline(ds):
    sp = ig.make_splits(ds.meta)
    y = ds.meta.label.to_numpy()
    tr, va, te = sp["train"], sp["val"], sp["test"]
    mae, _ = sm.pretrain_mae(ds.maps[ds.unlabeled_idx], SMALL, epochs=2, device="cpu")
    model, hist = md.finetune(ds.maps[tr], y[tr], ds.maps[va], y[va], mae=mae, cfg=C.FinetuneConfig(epochs=3, min_steps=20),
                              epochs=3, device="cpu")
    p = md.predict_proba(model, ds.maps[te])
    assert p.shape == (len(te), C.N_CLASSES) and np.allclose(p.sum(1), 1, atol=1e-4)
    assert (p.argmax(1) == y[te]).mean() > 0.4                       # well above 1/9 chance, even after ~3 epochs
    X = [feat.extract_features(ds.maps[i]) for i in (tr, va, te)]
    b = md.LGBMBaseline(n_estimators=60).fit(X[0], y[tr], X[1], y[va])
    pb = b.predict_proba(X[2])
    assert pb.shape == (len(te), C.N_CLASSES) and (pb.argmax(1) == y[te]).mean() > 0.8


# ----------------------------------------------------------------------------- discovery + report (end-to-end, tiny)
def test_discovery_and_report_generation(ds, tmp_path):
    import json

    from src import discovery as dc
    from src import evaluate as ev
    from src import report as rp

    cfg = C.Config()
    cfg.mae = SMALL
    cfg.ev = C.EvalConfig((0.1, 1.0), 1)
    cfg.ft = C.FinetuneConfig(epochs=2, min_steps=10)
    cfg.disc = C.DiscoveryConfig(n_sample=300, pca_dim=8, min_cluster_size=10, sub_min_cluster_size=6, focus_classes=("Edge-Ring",))
    ds.save("unit", tmp_path)
    art = tmp_path / "art"
    art.mkdir()
    sp = ig.make_splits(ds.meta)
    mae, hist = sm.pretrain_mae(ds.maps, SMALL, epochs=2, device="cpu", ckpt=art / "mae.pt")
    (art / "pretrain_history.json").write_text(json.dumps(hist))

    df, full, proba = ev.label_efficiency(ds, sp, mae, cfg, epochs=2, device="cpu")
    assert set(df["init"]) == {"ssl_pretrained", "random_init", "lightgbm_features"} and len(df) == 6
    assert df["macro_f1"].between(0, 1).all()
    df.to_csv(art / "label_efficiency.csv", index=False)
    md.save_classifier(full["ssl_pretrained"], art / "clf_ssl_pretrained.pt")
    y = ds.meta.label.to_numpy()
    np.savez(art / "test_eval.npz", y_true=y[sp["test"]], **{f"proba_{k}": v for k, v in proba.items()})
    wafers, lots = ev.score_excursions(ds, sp, full["ssl_pretrained"])
    wafers.to_parquet(art / "excursion_wafers.parquet"); lots.to_parquet(art / "excursion_lots.parquet")
    (art / "metrics.json").write_text(json.dumps({"summary_table": {"model": ["ssl_pretrained"], "macro_f1": [0.5]}}))

    idx = np.arange(0, len(ds), 3)[:300]
    names = ds.meta.loc[idx, "true_label"].to_numpy(dtype=object)
    res = dc.discover(dc.embed(mae.encoder, ds.maps[idx], "cpu"), idx, names, cfg.disc, subtype=ds.meta.loc[idx, "subtype"].to_numpy(dtype=object), method="pca")
    assert res.xy.shape == (len(idx), 2) and res.clusters.shape == (len(idx),)
    import pickle
    (art / "discovery.pkl").write_bytes(pickle.dumps(res))

    html_p, md_p = rp.build_report("unit", art, tmp_path / "reports", processed_dir=tmp_path, device="cpu", synthetic=True)
    html, md_txt = html_p.read_text(encoding="utf-8"), md_p.read_text(encoding="utf-8")
    assert html.count("data:image/png;base64,") >= 8 and md_txt.count("data:image/png;base64,") >= 8
    for needle in ("Grad-CAM", "GDBC", "Label-efficiency", "Confusion matrix", "excursion", "reconstruction"):
        assert needle in html and needle in md_txt
    assert "<img" in html and "src='http" not in html
