#!/usr/bin/env python
"""CLI entrypoint: ``python main.py {ingest,pretrain,train,discover,report,all} [--synthetic] ...``"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src import discovery as dc
from src import evaluate as ev
from src import ingest as ig
from src import models as md
from src import report as rp
from src import ssl_mae as sm

log = logging.getLogger("main")


def get_data(args, force: bool = False) -> ig.WaferDataset:
    tag = C.dataset_tag(args.synthetic)
    try:
        if force:
            raise FileNotFoundError
        return ig.WaferDataset.load(tag)
    except FileNotFoundError:
        return stage_ingest(args)


def stage_ingest(args) -> ig.WaferDataset:
    t = time.time()
    tag = C.dataset_tag(args.synthetic)
    ds = ig.ingest(args.synthetic, Path(args.pkl), C.DataConfig(), args.seed, args.n_labeled, args.n_unlabeled)
    ds.save(tag)
    log.info("ingest: %d wafers (%d labeled, %d unlabeled) -> data/processed/%s_* in %.1fs",
             len(ds), len(ds.labeled_idx), len(ds.unlabeled_idx), tag, time.time() - t)
    return ds


def stage_pretrain(args, ds: ig.WaferDataset, cfg: C.Config) -> None:
    art = C.artifact_dir(C.dataset_tag(args.synthetic))
    splits = ig.make_splits(ds.meta, cfg.data, args.seed)
    pool = ig.ssl_pool_indices(ds, splits)
    if args.max_ssl and len(pool) > args.max_ssl:
        pool = np.sort(np.random.default_rng(args.seed).choice(pool, args.max_ssl, replace=False))
    log.info("MAE pretraining on %d wafers (labels ignored, test lots excluded)", len(pool))
    _, hist = sm.pretrain_mae(ds.maps[pool], cfg.mae, args.ssl_epochs, args.device, art / "mae.pt", args.seed)
    (art / "pretrain_history.json").write_text(json.dumps(hist, indent=1))


def stage_train(args, ds: ig.WaferDataset, cfg: C.Config) -> None:
    art = C.artifact_dir(C.dataset_tag(args.synthetic))
    if not (art / "mae.pt").exists():
        sys.exit("No pretrained MAE found - run `python main.py pretrain` first.")
    mae, _ = sm.load_mae(art / "mae.pt", args.device)
    cfg.mae = mae.cfg  # random-init baseline must use the exact same architecture as the pretrained encoder
    splits = ig.make_splits(ds.meta, cfg.data, args.seed)
    y =ds.meta["label"].to_numpy()
    log.info("splits (lot-grouped): %s", {k: len(v) for k, v in splits.items()})
    df, full, proba = ev.label_efficiency(ds, splits, mae, cfg, args.epochs, args.device)
    df.to_csv(art / "label_efficiency.csv", index=False)
    md.save_classifier(full["ssl_pretrained"], art / "clf_ssl_pretrained.pt")
    md.save_classifier(full["random_init"], art / "clf_random_init.pt")
    te = splits["test"]
    np.savez(art / "test_eval.npz", y_true=y[te], test_idx=te, **{f"proba_{k}": v for k, v in proba.items()})

    top = df[df["fraction"] >= 1.0].groupby("init")[["macro_f1", "weighted_f1", "macro_ap", "accuracy"]].mean().reset_index()
    top = top.rename(columns={"init": "model"})
    metrics = {
        "summary_table": top.to_dict(orient="list"),
        "per_class_ssl": ev.per_class_report(y[te], proba["ssl_pretrained"]).to_dict(),
        "splits": {k: int(len(v)) for k, v in splits.items()},
    }
    wafers, lots = ev.score_excursions(ds, splits, full["ssl_pretrained"], seed=args.seed)
    wafers.to_parquet(art / "excursion_wafers.parquet")
    lots.to_parquet(art / "excursion_lots.parquet")
    metrics["excursion"] = {"n_lots": int(len(lots)), "n_flagged": int(lots["excursion"].sum())}
    if "oracle_excursion" in lots:
        a, b = lots["excursion"].astype(bool), lots["oracle_excursion"].astype(bool)
        metrics["excursion"]["agreement_with_oracle_labels"] = float((a == b).mean())
        metrics["excursion"]["recall_vs_oracle"] = float((a & b).sum() / max(1, b.sum()))
    (art / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    print("\nLabel-efficiency (test macro-F1):")
    print(df.pivot_table(index="fraction", columns="init", values="macro_f1").round(3).to_string())
    print("\nExcursions:", metrics["excursion"])


def stage_discover(args, ds: ig.WaferDataset, cfg: C.Config) -> None:
    art = C.artifact_dir(C.dataset_tag(args.synthetic))
    mae, _ = sm.load_mae(art / "mae.pt", args.device)
    splits = ig.make_splits(ds.meta, cfg.data, args.seed)
    pool = ig.ssl_pool_indices(ds, splits)
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(pool, min(cfg.disc.n_sample, len(pool)), replace=False))
    emb = dc.embed(mae.encoder, ds.maps[idx], args.device)
    names = ds.meta.loc[idx, "label_name"].to_numpy(dtype=object)
    clf_path = art / "clf_ssl_pretrained.pt"
    if clf_path.exists():  # unlabeled wafers get *predicted* class names so we can sub-cluster within broad classes
        pred = md.predict_proba(md.load_classifier(clf_path, args.device), ds.maps[idx]).argmax(1)
        names = np.where(pd.isna(names), np.array([C.CLASSES[i] for i in pred], dtype=object), names)
    sub = ds.meta.loc[idx, "subtype"].to_numpy(dtype=object) if ds.meta["subtype"].notna().any() else None
    res = dc.discover(emb, idx, names, cfg.disc, args.seed, sub)
    (art / "discovery.pkl").write_bytes(pickle.dumps(res))
    log.info("discovery: %s", res.metrics)
    print("\nDiscovery metrics:", res.metrics)


def stage_report(args, ds=None) -> None:
    tag = C.dataset_tag(args.synthetic)
    hp, mp = rp.build_report(tag, C.artifact_dir(tag), Path(args.report_dir), device=args.device, synthetic=args.synthetic)
    print(f"\nReport: {hp}\n        {mp}")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wafer defect / SSL / yield analytics pipeline (WM-811K)")
    p.add_argument("command", choices=["ingest", "pretrain", "train", "discover", "report", "all"])
    p.add_argument("--synthetic", action="store_true", help="use the synthetic wafer generator instead of LSWMD.pkl")
    p.add_argument("--pkl", default=str(C.DEFAULT_PKL), help="path to LSWMD.pkl")
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0")
    p.add_argument("--ssl-epochs", type=int, default=20, help="MAE pretraining epochs")
    p.add_argument("--epochs", type=int, default=20, help="fine-tuning epochs")
    p.add_argument("--max-ssl", type=int, default=None, help="cap on wafers used for MAE pretraining")
    p.add_argument("--n-labeled", type=int, default=3000, help="synthetic: labeled wafers")
    p.add_argument("--n-unlabeled", type=int, default=4000, help="synthetic: unlabeled wafers")
    p.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.10, 1.0])
    p.add_argument("--seeds", type=int, default=1, help="repeats per label-fraction (different subsamples/inits)")
    p.add_argument("--mae-dim", type=int, default=None, help="override encoder width")
    p.add_argument("--mae-depth", type=int, default=None, help="override encoder depth")
    p.add_argument("--batch-size", type=int, default=None, help="override MAE pretraining batch size")
    p.add_argument("--report-dir", default=str(C.REPORT_DIR))
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    C.seed_everything(args.seed)
    cfg = C.Config(seed=args.seed)
    cfg.ev = C.EvalConfig(tuple(args.fractions), args.seeds)
    cfg.ft.epochs = args.epochs
    if args.mae_dim:
        cfg.mae.dim = args.mae_dim
    if args.mae_depth:
        cfg.mae.depth = args.mae_depth
    if args.batch_size:
        cfg.mae.batch_size = args.batch_size
    cmd = args.command
    if cmd == "ingest":
        stage_ingest(args)
    elif cmd == "report":
        stage_report(args)
    elif cmd == "all":
        ds = stage_ingest(args)
        stage_pretrain(args, ds, cfg)
        stage_train(args, ds, cfg)
        stage_discover(args, ds, cfg)
        stage_report(args)
    else:
        ds = get_data(args)
        {"pretrain": stage_pretrain, "train": stage_train, "discover": stage_discover}[cmd](args, ds, cfg)


if __name__ == "__main__":
    main()
