# Wafer Yield Analytics: self-supervised defect representation + latent-reliability screening

A modular, CLI-driven pipeline on **WM-811K** that mirrors a high-volume-manufacturing (HVM) yield workflow
instead of a plain supervised CNN notebook (which discards the ~78% unlabeled wafers and treats every lost die as equal).

| Capability | What it does | Module |
|---|---|---|
| **MAE pretraining** | Masked autoencoder on 8x8 patches of the 3x64x64 wafer tensor; masks 60% of *valid* patches; masked CE restricted to on-wafer pixels. Uses the ~638k **unlabeled** wafers | `ssl_mae.py` |
| **Low-label fine-tuning** | SSL encoder + head, focal loss + inverse-frequency weights; evaluated at 1/5/10/100% labels vs. random init vs. LightGBM | `models.py`, `evaluate.py` |
| **GDBC screening** | Flags *passing* dies with >50% failing valid neighbours (3x3 and 5x5) -> `adjusted_reliable_yield` vs `raw_electrical_yield` per class | `yield_metrics.py` |
| **Grad-CAM / rollout** | Spatial root-cause heatmaps for any predicted class | `models.py` |
| **Lot excursions** | Binomial rate test (BH-FDR) + consecutive-wafer run test per lot | `yield_metrics.py`, `evaluate.py` |
| **Discovery** | PCA/UMAP + HDBSCAN on MAE embeddings, globally and within broad classes; saves prototype wafers | `discovery.py` |
| **Report** | Self-contained HTML + Markdown with 200-dpi embedded base64 plots | `report.py` |

## Fab domain background

* **Wafer map**: grid of dies; each is *outside* (0), *pass* (1) or *fail* (2) at electrical probe. Spatial failure
  signatures point to process root causes: `Edge-Ring` (etch/CMP/edge bead), `Center`/`Donut` (deposition, spin/thermal
  non-uniformity), `Scratch` (handling/CMP slurry), `Loc`/`Edge-Loc` (local particles, litho), `Random` (contamination), `Near-full` (gross process failure).
* **Electrical yield** = pass / (pass + fail). It misses **latent** risk: dies that passed but sit inside a damaged region are
  more likely to fail in the field. Fabs apply *good-die-in-bad-cluster* (GDBC / "bad neighbourhood") rules, trading yield for reliability. Here a
  passing die is flagged when more than 50% of its valid k x k neighbours failed (k = 3 and 5; off-wafer pixels ignored; centre excluded; the strict `>`
  uses exact integer counts, so 4 of 8 is *not* flagged). `adjusted_reliable_yield = (pass - flagged) / (pass + fail)`.
  GDBC is computed on the **native-resolution** map during ingest (not the resized tensor).
* **Lot excursion**: a lot whose defect rate is abnormally high or has a run of consecutive defective wafers (a process event, not noise). Baseline is the median lot rate.

## Architecture

```
LSWMD.pkl / --synthetic
      |  ingest.py  (parse nested labels, drop corrupt maps, area-exact categorical resize -> 3x64x64,
      |              native-res yield + GDBC stats, lot-grouped StratifiedGroupKFold splits)
      v
 labeled (172k) ----------------------------+---> features.py -> LightGBM baseline
 unlabeled (638k) + train/val wafers --> ssl_mae.py (MAE, no labels, test lots excluded) --> mae.pt
                                              |--> models.py: fine-tune + Grad-CAM  --> evaluate.py (label efficiency, F1/PR-AUC, excursions)
                                              '--> discovery.py: embeddings -> UMAP/PCA -> HDBSCAN -> prototypes
                                                                      all --> report.py -> reports/yield_analytics_report.{html,md}
```

Leak control: splits are grouped by `lotName`; test lots (all their wafers, labeled or not) are excluded from MAE pretraining; model selection uses the val split only; label-fraction subsamples are drawn from the train split only.

Resize: each 64x64 output pixel covers a box of source dies; wafer = majority on-wafer, fail = >=30% of valid dies in the box failed (a threshold below 50% so 1-die scratches survive down-sampling). Output is strictly categorical, so the wafer edge is never blurred.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                                   # 23 tests, no dataset needed
python main.py all --synthetic --ssl-epochs 2 --epochs 2    # ~35 s smoke run
python main.py all --synthetic --ssl-epochs 60 --epochs 20  # ~1 min on a GPU; SSL gains visible
open reports/yield_analytics_report.html
```

Stages can be run individually: `python main.py {ingest,pretrain,train,discover,report} [--synthetic]`. Useful flags: `--device cuda|cpu`, `--ssl-epochs`, `--epochs`, `--max-ssl N`,
`--fractions 0.01 0.05 0.1 1.0`, `--seeds K` (repeat each label fraction, report mean +/- std), `--mae-dim/--mae-depth`, `--pkl PATH`. Seed is 42 everywhere (`--seed`).

## Full-scale WM-811K on an NVIDIA GPU

1. Get the data (see [`data/raw/README.md`](data/raw/README.md)) -> `data/raw/LSWMD.pkl`.
2. Install a CUDA build of PyTorch (https://pytorch.org/get-started/locally), then `pip install -r requirements.txt`. Optional: `pip install umap-learn hdbscan` for UMAP (PCA projection is used otherwise).
3. Run (processed uint8 maps ~3.3 GB in RAM; ingest of 811k maps takes a few minutes, single process):

```bash
python main.py ingest
python main.py pretrain --ssl-epochs 100 --mae-dim 192 --mae-depth 6 --batch-size 512   # unlabeled pool is bf16-autocast on CUDA
python main.py train    --epochs 30 --seeds 3
python main.py discover
python main.py report
```
Tip: start with `--max-ssl 100000 --ssl-epochs 20` to sanity check timing. Pretraining uses ~2.6 GB of host RAM for maps and minimal VRAM at this model size.
Note: the LightGBM feature extraction runs on the train/val/test splits only (single-process, a few minutes for ~170k wafers).

## Benchmark (real WM-811K, seed 42, lot-disjoint test set)

Source: `reports/yield_analytics_report.md` (generated 2026-11-30; 811,454 wafers = 172,948 labeled / 638,506 unlabeled; one seed per fraction).

**Label efficiency** - test macro-F1 when fine-tuning on 1/5/10/100% of the labeled training wafers:

| labels | SSL-pretrained MAE | Random init | LightGBM (domain features) |
|---|---|---|---|
| 1%   | 0.654 | 0.438 | **0.658** |
| 5%   | 0.760 | 0.595 | **0.776** |
| 10%  | 0.781 | 0.658 | **0.803** |
| 100% | **0.838** | 0.750 | 0.787 |

SSL pretraining beats random init at every fraction (+0.22 macro-F1 at 1% labels, +0.09 at 100%). It only overtakes the hand-crafted LightGBM baseline with the full label set;
at 1-10% labels LightGBM is slightly ahead (0.4-2.2 points; single seed, so treat gaps this small as within noise).

**100% labels, full metrics:**

| model | macro-F1 | weighted-F1 | macro-AP | accuracy |
|---|---|---|---|---|
| LightGBM features | 0.787 | 0.941 | 0.886 | 0.932 |
| Random init | 0.750 | 0.924 | 0.837 | 0.904 |
| SSL-pretrained | **0.838** | **0.957** | **0.919** | **0.952** |

**GDBC latent yield loss** (passing dies with >50% failing valid neighbours, 3x3 and 5x5), by class, sorted by loss:

| class | wafers | raw yield | adjusted reliable yield | latent loss (pts) |
|---|---|---|---|---|
| Random | 866 | 0.519 | 0.332 | 18.73 |
| Near-full | 149 | 0.123 | 0.029 | 9.42 |
| Donut | 555 | 0.723 | 0.675 | 4.80 |
| Center | 4294 | 0.768 | 0.735 | 3.21 |
| Edge-Loc | 5189 | 0.817 | 0.794 | 2.34 |
| Loc | 3593 | 0.850 | 0.831 | 1.88 |
| Edge-Ring | 9680 | 0.849 | 0.836 | 1.23 |
| Scratch | 1193 | 0.899 | 0.891 | 0.80 |
| none | 147429 | 0.894 | 0.889 | 0.51 |

`Random` loses the most reliable yield (18.7 pts, ~210 GDBC dies/wafer); even defect-free (`none`) wafers lose 0.5 pts.

**Lot excursions (BH-FDR 0.05, baseline 2%, or >= 4 consecutive defective wafers):** 1,079 of 16,260 lots flagged, using predicted classes on wafers never used for training
(test lots + unlabeled). Top flagged lots are small (2-3 wafer) lots with defect rate 1.0 and q <= 0.007, dominated by `Edge-Loc` (and `Random` for lot44730); see the report for the full table.

**Discovery (UMAP/PCA + HDBSCAN on MAE embeddings):** 223 clusters, noise fraction 0.08; within broad classes, `Edge-Ring` splits into 18 sub-clusters and `Scratch` into 28.

Caveats: single seed (use `--seeds` for mean +/- std); excursion flags rely on predicted classes and many flagged lots are tiny, so they are screening leads, not confirmed process events.
The synthetic generator (`--synthetic`) remains for smoke tests only; its numbers are not representative of real fab data and are no longer reported here.

## Layout

```
main.py  src/{config,ingest,yield_metrics,features,ssl_mae,models,discovery,evaluate,report}.py
tests/test_pipeline.py     data/{raw,processed}     artifacts/<tag>/ (checkpoints, csv)     reports/
```
`src/__init__.py` is the package marker. Unit tests cover the synthetic generator, resize, leak-free splits, GDBC math, MAE forward/loss/masking, Grad-CAM/rollout shapes, LightGBM, excursion logic and report generation.

## Limitations / notes

* GDBC thresholds (50%, 3x3/5x5) follow the common rule of thumb; real screening limits are product-specific. `min_valid_neighbors` (default 1) can be raised so edge dies with 1-2 neighbours are not flagged on thin evidence.
* Grad-CAM acts on the final 8x8 token grid, so heatmaps are coarse (bilinearly upsampled). `attention_rollout` is provided as an alternative view.
* Excursion detection runs on wafers the classifier never trained on (test lots + unlabeled wafers, capped at 20k) using *predicted* classes.
* Rotation/flip augmentation assumes defect semantics are orientation-invariant; wafer notch orientation is discarded.
