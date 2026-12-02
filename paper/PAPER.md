# Self-Supervised Masked Autoencoding and Native-Resolution Good-Die-in-Bad-Cluster Screening for Semiconductor Wafer Yield Analytics

*Markdown mirror of [`main.tex`](main.tex). Every number comes from the run artifacts in `artifacts/lswmd/` and `reports/yield_analytics_report.md`, or from the defaults in `src/config.py`.*

---

## Abstract

Wafer-map analytics on the public WM-811K dataset are usually framed as supervised image classification. That framing leaves out three things that matter in high-volume manufacturing. First, 78.7% of the wafers carry no label. Second, wafers from the same lot share process signatures, so wafer-level random splits can overstate accuracy. Third, electrical yield counts every passing die as good, even when the die sits inside a failing cluster. We present an open, modular pipeline that addresses each gap. (i) Ingestion keeps all 811,454 valid wafers (172,948 labeled, 638,506 unlabeled). It builds lot-grouped, class-stratified splits and resizes maps to 64×64 with a categorical, area-exact rule. (ii) A 2.96M-parameter Vision-Transformer masked autoencoder (MAE) is pretrained on 776,155 wafers from non-test lots. Its loss is a cross-entropy over hidden, on-wafer pixels only. (iii) A native-resolution Good-Die-in-Bad-Cluster (GDBC) screen uses exact integer neighbour counts to compute a reliability-adjusted yield. On the lot-disjoint test set (three seeds), the fine-tuned MAE reaches **0.838 macro-F1** and **95.2% accuracy**, against 0.787 for a LightGBM domain-feature baseline and 0.750 for random initialisation. With 1% of the labels, pretraining adds **21.5 macro-F1 points** over random initialisation, though it does not beat LightGBM there. GDBC screening shows up to **18.7 percentage points** of latent yield loss (*Random* class). A Benjamini–Hochberg excursion test flags **1,079 of 16,260** held-out lots, and HDBSCAN on MAE embeddings finds **223 clusters**.

**Keywords:** wafer map, WM-811K, self-supervised learning, masked autoencoder, yield, reliability screening, good die in bad cluster, excursion detection, HDBSCAN

---

## I. Introduction

After front-end processing, every die on a wafer is electrically probed, which gives a *wafer map*: a grid in which each die is off-wafer, passing, or failing. Failing dies are seldom scattered uniformly. They form spatial signatures that process engineers read as fingerprints of root causes. WM-811K [1] labels nine such classes:

- *Center* and *Donut*: commonly associated with radial non-uniformity in deposition, spin-coat or thermal steps.
- *Edge-Ring*: associated with edge-exclusion, etch and CMP uniformity, or edge-bead effects.
- *Edge-Loc* and *Loc*: associated with localized particles or lithography issues.
- *Scratch*: associated with wafer handling or CMP slurry.
- *Random*: associated with diffuse contamination.
- *Near-full*: associated with gross process failure.
- *none*: no recognized pattern.

![Wafer gallery](figures/wafer_gallery.png)
*Fig. 1. Labeled WM-811K wafers for all nine classes, rendered from the 64×64 categorical die-code tensors produced by the ingestion stage (pass = blue, fail = red).*

Automated classification of these signatures has been studied extensively on WM-811K [1], [12], [14], [15]. Three gaps between the common formulation and the needs of a high-volume-manufacturing (HVM) yield organization motivate this work:

- **(a) Unlabeled data.** After filtering, 638,506 of the 811,454 wafers (78.7%) have an empty failure-type field. A purely supervised pipeline discards them, although they are the bulk of the fab's own data.
- **(b) Lot-level leakage.** Wafers of one lot share tools, recipes and time windows, and often share a spatial signature. A wafer-level random split puts sibling wafers on both sides of the train/test boundary. Test accuracy then measures recognition of a lot that was seen in training, not generalization to a new lot.
- **(c) Latent reliability risk.** Electrical yield counts every passing die as good. A die that passes but is surrounded by failing neighbours is more likely to carry a latent defect. Industrial *good-die-in-bad-cluster* (GDBC) or "bad-neighbourhood" rules screen such dies, and per-die yield ignores them.

**Contributions.**

- A **leak-controlled ingestion and split protocol**. Splits are grouped by `lotName` and stratified by class. Every wafer from a test lot, labeled or not, is excluded from self-supervised pretraining. Resizing is categorical and area-exact, so wafer edges stay sharp and one-die-wide scratches survive downsampling.
- A **wafer-specific masked autoencoder**. A 2.96M-parameter ViT-MAE masks 60% of the *valid* (on-wafer) patches and is trained with a cross-entropy restricted to hidden on-wafer pixels. It is pretrained on 776,155 wafers. We evaluate it in a 1/5/10/100% label-efficiency study over three seeds against random initialization and a LightGBM domain-feature baseline.
- A **native-resolution GDBC screen**. It uses exact integer neighbour counts in 3×3 and 5×5 windows and reports per-class *latent yield loss*, the gap between raw electrical yield and reliability-adjusted yield.
- **Fab-facing analytics** built on the learned representation: Grad-CAM and attention-rollout attribution, Benjamini–Hochberg-controlled lot-excursion detection with a consecutive-wafer run test, and UMAP + HDBSCAN sub-defect discovery. All of them are produced by one reproducible report stage.

---

## II. Related Work

**Hand-crafted spatial features.** Wu *et al.* [1] released WM-811K together with a feature set that combines Radon-transform projections, geometric descriptors of the most salient failure region, and density features, used with a support-vector classifier. Later work combined such features in ensembles of classical learners [14]. Gradient-boosted decision trees (GBDT) [4] suit these tabular descriptors well. They train fast, cope with class imbalance through re-weighting, and their feature importances can be read by engineers. Our LightGBM baseline follows this tradition.

**Supervised deep models.** Convolutional networks trained directly on wafer maps [12] remove the need for feature engineering and extend to mixed-type patterns [13], [16]. Vision Transformers [9] treat the map as a sequence of patches. Supervised models of either kind still depend on the labeled subset and are usually evaluated on wafer-level splits.

**Self-supervised wafer representations.** Contrastive pretraining has been applied to wafer bin maps to reduce labeling cost [15], building on general frameworks such as SimCLR [11]. Masked autoencoders (MAE) [2] reconstruct randomly masked image patches from a sparse set of visible patches and need no hand-designed augmentation invariances. Wafer maps differ from natural images in two ways. They are categorical (off/pass/fail), and a large fraction of each 64×64 canvas lies outside the wafer. We therefore restrict both masking and the reconstruction loss to the wafer itself.

**Explainability, excursion control and discovery.** Grad-CAM [3] and attention rollout [10] give spatial attributions for convolutional and transformer classifiers. Lot-level monitoring uses statistical tests, and testing thousands of lots at once requires multiple-comparison control such as the Benjamini–Hochberg false discovery rate (FDR) [6]. Density-based hierarchical clustering (HDBSCAN [5]) on a UMAP [7] projection finds clusters of varying density and leaves outliers as noise. These properties suit the search for sub-families within a broad defect class.

---

## III. System Architecture and Methodology

The pipeline is exposed as `python main.py {ingest, pretrain, train, discover, report}`. The global seed is 42.

```
LSWMD.pkl (811,457 maps)
   |  ingest.py: parse labels, drop 3 corrupt maps, native-res yield + GDBC,
   |             64x64 categorical resize, lot-grouped splits
   v
811,454 wafers: 172,948 labeled / 638,506 unlabeled
   |---> features.py -> LightGBM baseline
   '---> ssl_mae.py: MAE on 776,155 non-test-lot wafers --> mae.pt
              |--> models.py: fine-tune + Grad-CAM --> evaluate.py (label efficiency, excursions)
              '--> discovery.py: embeddings -> UMAP -> HDBSCAN -> prototypes
                                     all --> report.py -> reports/yield_analytics_report.{html,md}
```
*Fig. 2. Pipeline data flow. The test lots never enter MAE pretraining, and model selection uses only the validation split.*

### A. Leak-Free Data Ingestion and Categorical Area-Preserving Resizing (`src/ingest.py`)

**Parsing and filtering.** `LSWMD.pkl` holds 811,457 wafer maps with die codes 0 (off-wafer), 1 (pass) and 2 (fail). The `failureType` field is a nested object array (e.g. `array([['Center']])`). It is recursively unwrapped and matched case-insensitively against the nine class names. A map is dropped if it is not two-dimensional, if either side is shorter than 10 dies, or if it has no passing or failing die. Rows with an unrecognized label string are also dropped. Three maps were removed, leaving **811,454 wafers**. Of these, **172,948** are labeled. The other **638,506** have an empty label and are kept with label −1 for self-supervised learning.

**Lot-grouped splits.** Only labeled wafers are split. We use scikit-learn's `StratifiedGroupKFold` [17] with groups = `lotName`, stratification on the class, and `shuffle=True`. The first fold of a k = round(1/0.15) = 7 split (seed 42) is the test set. The first fold of a k = round(1/(0.15/0.85)) = 6 split of the remainder (seed 43) is the validation set. The result is **123,540 train / 24,711 val / 24,697 test** wafers. An assertion in `make_splits` checks that no `lotName` appears in more than one split.

**SSL pool.** The self-supervised pool contains every wafer, labeled or not, whose lot does *not* appear in the test split. The 1,544 test lots contain 35,299 wafers (24,697 labeled and 10,602 unlabeled), and all of them are excluded. This leaves **776,155** wafers for pretraining. Labels are never read during pretraining.

**Categorical area-exact resize.** Wafer maps vary in size, so each is mapped to 64×64. Output row *r* covers source rows $[\lfloor rH/64\rfloor, \lceil (r+1)H/64\rceil)$, with at least one row per box; columns are handled the same way. Box sums of the on-wafer indicator $v$ and fail indicator $f$ come from an integral image, so they are exact. For box $B$:

$$\text{on-wafer}(B) \iff \textstyle\sum_B v \ge 0.5\,|B|, \qquad \text{fail}(B) \iff \text{on-wafer}(B) \wedge \textstyle\sum_B f \ge 0.3 \sum_B v.$$

The output stays strictly categorical (no interpolation), so the wafer edge is never blurred. The fail threshold of 0.3 is below a majority, so a one-die-wide scratch that covers only part of a box still survives downsampling. Each map becomes a (3, 64, 64) tensor `[is_wafer_mask, is_pass_die, is_fail_die]`. Yield and GDBC statistics are computed on the **native-resolution** map *before* resizing.

### B. Native-Resolution GDBC Latent Reliability Screening (`src/yield_metrics.py`)

With $N_\text{pass}$ and $N_\text{fail}$ the numbers of passing and failing dies, the raw electrical yield is

$$Y_\text{raw} = \frac{N_\text{pass}}{N_\text{pass} + N_\text{fail}}.$$

For $k \in \{3, 5\}$, let $\mathcal{W}_k(i)$ be the $k\times k$ neighbourhood of die $i$ **excluding $i$ itself**. Positions beyond the array boundary count as off-wafer (zero padding). The neighbour counts are

$$n_v^{(k)}(i) = \sum_{j\in\mathcal{W}_k(i)} \mathbb{1}[c(j)>0], \qquad n_f^{(k)}(i) = \sum_{j\in\mathcal{W}_k(i)} \mathbb{1}[c(j)=2].$$

Both are computed by convolution with a centre-zeroed all-ones kernel and rounded to integers. A die is flagged in window $k$ when

$$c(i)=1 \;\wedge\; n_v^{(k)}(i) \ge m \;\wedge\; n_f^{(k)}(i) > \tau\, n_v^{(k)}(i), \qquad \tau = 0.5,\; m = \texttt{min\_valid\_neighbors} = 1.$$

The comparison is strict and uses integer counts. A die with exactly 4 of 8 failing neighbours is therefore **not** flagged. Off-wafer neighbours are left out of both counts. The final flag is $G = G^{(3)} \cup G^{(5)}$ with $N_\text{GDBC} = |G|$, and

$$Y_\text{rel} = \frac{N_\text{pass} - N_\text{GDBC}}{N_\text{pass} + N_\text{fail}}.$$

The per-class latent yield loss is $100\,(\overline{Y_\text{raw}} - \overline{Y_\text{rel}})$ percentage points.

```python
# Listing 1. Exact-integer GDBC screening (src/yield_metrics.py, excerpt)
def _neighbour_counts(maps, k):
    """Integer counts of valid and failing neighbours in a k x k window (centre excluded)."""
    kern = np.ones((k, k), dtype=np.float32)
    kern[k // 2, k // 2] = 0.0
    kern = kern.reshape((1,) * (maps.ndim - 2) + (k, k))
    valid = (maps > OUTSIDE).astype(np.float32)
    fail = (maps == FAIL).astype(np.float32)
    n_valid = np.rint(ndimage.convolve(valid, kern, mode="constant", cval=0.0)).astype(np.int32)
    n_fail = np.rint(ndimage.convolve(fail, kern, mode="constant", cval=0.0)).astype(np.int32)
    return n_valid, n_fail

def gdbc_mask(maps, k=3, thr=0.5, min_valid_neighbors=1):
    maps = np.asarray(maps)
    n_valid, n_fail = _neighbour_counts(maps, k)
    return (maps == PASS) & (n_valid >= min_valid_neighbors) & (n_fail > thr * n_valid)  # strict: 4/8 not flagged
```

### C. Self-Supervised Masked Autoencoder (`src/ssl_mae.py`)

- **Encoder.** The input is split into 8×8 patches, giving 64 tokens. A strided convolution embeds each patch into $d = 192$ dimensions, and a fixed 2-D sine–cosine positional embedding is added. The encoder has 6 pre-norm transformer blocks (4 heads, MLP ratio 4, GELU) and a final LayerNorm. A patch is *valid* if any of its pixels is on the wafer.
- **Valid-patch masking.** $n_m = \mathrm{round}(0.6\,n_v)$ of the $n_v$ valid patches are masked, and $\max(1, n_v - n_m)$ stay visible. Background-only patches are never shown to the encoder. A key-padding mask handles the ragged batch.
- **Decoder.** The encoder output is projected to 96 dimensions and a learned mask token is inserted at every non-visible position. Two transformer blocks (2 heads) and a linear layer predict 8·8·2 (pass, fail) logits per patch.
- **On-wafer masked loss.** $S$ is the set of pixels that lie in a masked patch and have `is_wafer_mask == 1`. Fail pixels get weight $w_p = 4$ (`fail_weight`), all others 1:

$$\mathcal{L}_\text{MAE} = \frac{\sum_{p\in S} w_p\,\ell_p}{\max\left(1, \sum_{p\in S} w_p\right)}.$$

```python
# Listing 2. Valid-patch masking and on-wafer masked loss (src/ssl_mae.py, excerpt)
def random_mask(self, valid, generator=None):
    B, N = valid.shape
    noise = torch.rand(B, N, device=valid.device, generator=generator)
    noise = noise + 2.0 * (~valid).float()                 # background patches sort last
    order = noise.argsort(1)
    n_valid = valid.sum(1)
    n_mask = torch.round(self.cfg.mask_ratio * n_valid.float()).long()
    n_keep = (n_valid - n_mask).clamp(min=1)
    ...

def loss_fn(self, logits, x, masked):
    """Masked CE restricted to is_wafer_mask==1 pixels of masked patches."""
    pix_masked = self.pixel_mask(masked).float()
    wafer = x[:, 0]
    sel = (pix_masked * wafer) > 0.5
    target = x[:, 2].long()                                 # 0 = pass, 1 = fail
    ce = F.cross_entropy(logits, target, reduction="none")
    w = torch.where(target == 1, torch.full_like(ce, self.cfg.fail_weight), torch.ones_like(ce))
    return (ce * w * sel).sum() / (w * sel).sum().clamp(min=1.0)
```

**Optimization.**

- **Optimizer:** AdamW, learning rate 1.5e-3, β = (0.9, 0.95), weight decay 0.05.
- **Schedule:** linear warm-up over the first 10% of steps, then cosine decay.
- **Training:** gradient clipping at 1.0, batch size 512, **100 epochs**, random D4 (rot90/flip) augmentation, `bfloat16` autocast on CUDA.
- **Loss curve:** the masked loss fell from 0.5017 (epoch 1) to 0.3646 (epoch 100). The recorded epoch times sum to 5,459 s (about 91 min).

*Table. MAE checkpoint parameters (`artifacts/lswmd/mae.pt`).*

| Component | Parameters |
|---|---:|
| Encoder (d=192, depth 6, 4 heads) | 2,706,624 |
| Decoder (d=96, depth 2, 2 heads) | 254,912 |
| **Total** | **2,961,536** |

![MAE reconstruction](figures/mae_reconstruction.png)
![MAE pretraining curve](figures/mae_pretrain_curve.png)
*Fig. 3. (a) MAE reconstruction check: original, 60%-masked input (grey = hidden patches) and reconstruction, which is shown only on hidden on-wafer pixels. (b) Masked on-wafer cross-entropy over 100 pretraining epochs.*

### D. Downstream Classifiers, Attribution, Excursion Detection and Discovery (`src/features.py`, `src/models.py`, `src/evaluate.py`, `src/discovery.py`)

**LightGBM domain-feature baseline.** The 33 features are:

- fail rate and on-wafer die count;
- fail density in 8 concentric rings;
- fail density in 8 outer-band (r > 0.7) angular sectors, plus their maximum and contrast;
- 3 Radon statistics over 30 angles;
- 5 connected-component statistics;
- 5 fail-centroid and radial statistics.

The classifier is LightGBM [4] with 300 trees, learning rate 0.05, 15 leaves, `min_child_samples=3`, 0.8 row and column subsampling, balanced class weights, and early stopping after 30 rounds on the validation split.

**Fine-tuning.** The classifier reuses the encoder with full, unmasked input. It mean-pools the tokens of valid patches and applies a head of LayerNorm, Dropout(0.1) and a 9-way linear layer. The loss is a focal loss [8] with γ = 2,

$$\mathcal{L}_\text{FT} = -\frac{1}{B}\sum_b \alpha_{y_b}(1-p_{b,y_b})^\gamma \log p_{b,y_b},$$

with inverse-frequency weights $\alpha_c \propto \min(N/(C_\text{present}\,n_c), 20)$, normalized to mean 1.

- **Optimizer:** AdamW, base learning rate 5e-4, weight decay 0.05, batch size 128, gradient clipping at 1.0. The pretrained encoder gets a damped learning rate (0.5×).
- **Schedule:** 10% warm-up, then cosine decay, with D4 augmentation.
- **Step budget:** $\max(\text{epochs}\times\text{steps/epoch}, 60)$. The 60-step floor matters at 1% labels, where an epoch has only 10 steps.
- **Model selection:** after each epoch the model is scored by validation macro-F1, and the best checkpoint is kept.
- **Random-init control:** the same architecture and schedule, with no encoder learning-rate damping.

**Grad-CAM and attention rollout.** Grad-CAM [3] hooks the last transformer block. For target logit $k$, $\mathrm{cam}_k = \mathrm{ReLU}(\sum_d \bar g_d A_{:,d})$ on the 8×8 token grid. The map is bilinearly upsampled to 64×64, masked to the wafer, and max-normalized. Attention rollout [10] (identity-augmented, row-normalized, head-averaged) is available as an alternative view.

**Lot excursion detection.** Excursions are scored on the 24,697 test wafers plus a seeded sample of 20,000 unlabeled wafers, **44,697 wafers in 16,260 lots**. A wafer counts as defective if the 100%-label SSL classifier predicts anything other than *none*.

1. The baseline is $p_0 = \mathrm{clip}(\text{median lot defect rate}, 0.02, 0.5)$. In this run $p_0 = 0.02$.
2. A one-sided binomial test $P(X \ge x \mid n, p_0)$ is run per lot, with Benjamini–Hochberg adjustment [6]. A lot gets a rate flag if $q < 0.05$ and $x/n > p_0$.
3. A lot gets a run flag if its longest run of consecutive defective wafers (by `waferIndex`) is at least $r_\min = \max(4, \lceil \log(0.002/\tilde n)/\log p_0\rceil)$. In this run $r_\min = 4$.

A lot is an excursion if either flag is set.

**Sub-defect discovery.**

- **Sample:** 20,000 wafers drawn from the SSL pool (no test lots).
- **Projection:** mean-pooled MAE embeddings (d = 192) are standardized, reduced to 32 dimensions with PCA, then projected with UMAP [7] (15 neighbours, `min_dist=0`) to 10-D for clustering and 2-D for plotting.
- **Clustering:** HDBSCAN [5] with `min_cluster_size=25` and `min_samples=5`.
- **Sub-clustering:** the same procedure runs inside *Edge-Ring* and *Scratch* with `min_cluster_size=12`. Class names come from the label where one exists and the classifier's prediction otherwise.
- **Prototypes:** for each cluster, the three members nearest the centroid are saved.

---

## IV. Experimental Setup and Results

### A. Setup

- **Run:** a single end-to-end run on the full WM-811K pickle (tag `lswmd`). The MAE was pretrained once (seed 42).
- **Seeds:** fine-tuning is repeated for seeds 42, 43 and 44. Each seed draws a different class-stratified subsample of the train split (1,236 / 6,177 / 12,356 / 123,540 wafers) and uses a different initialization.
- **Evaluation:** model selection uses only the validation split. All metrics are on the 24,697-wafer lot-disjoint test split and are means over the three seeds.
- **Fine-tuning epochs:** this is a command-line argument (`--epochs`) that is not stored in the run artifacts, so it is not reported.
- **Software:** PyTorch 2.15.0, LightGBM 4.7.0, scikit-learn 1.9.1, umap-learn 0.6.0. The standalone `hdbscan` package is not installed, so scikit-learn's HDBSCAN is used.
- **GPU:** NVIDIA GeForce RTX 3070.

### B. Full-Label Benchmark

*Table I. Lot-disjoint test benchmark at 100% labels (mean of seeds 42–44; 24,697 test wafers).*

| Model | Macro-F1 | Weighted-F1 | Macro-AP | Accuracy |
|---|---:|---:|---:|---:|
| `lightgbm_features` | 0.787 | 0.941 | 0.886 | 93.2% |
| `random_init` | 0.750 | 0.924 | 0.837 | 90.4% |
| `ssl_pretrained` | **0.838** | **0.957** | **0.919** | **95.2%** |

The SSL-pretrained classifier leads on every metric. Its macro-F1 is 0.051 above LightGBM and 0.088 above the same architecture trained from scratch. Pretraining also reduces seed variance. The macro-F1 standard deviation is 0.003 for SSL and 0.014 for random init, and the accuracy standard deviation is 0.0007 versus 0.038.

*Table. Per-class test performance of the seed-42 SSL classifier (100% labels).*

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Center | 614 | 0.790 | 0.967 | 0.870 |
| Donut | 80 | 0.852 | 0.863 | 0.857 |
| Edge-Loc | 741 | 0.670 | 0.903 | 0.769 |
| Edge-Ring | 1,383 | 0.963 | 0.979 | 0.971 |
| Loc | 513 | 0.557 | 0.815 | 0.661 |
| Random | 124 | 0.891 | 0.984 | 0.935 |
| Scratch | 171 | 0.421 | 0.778 | 0.546 |
| Near-full | 21 | 1.000 | 0.905 | 0.950 |
| none | 21,050 | 0.996 | 0.958 | 0.977 |
| Macro avg | 24,697 | 0.793 | 0.906 | 0.837 |

*Scratch* and *Loc* are the weakest classes. For both, recall is well above precision, which matches the focal loss and inverse-frequency weights.

![Confusion matrix](figures/confusion_matrix.png)
*Fig. 4. Test confusion matrix, SSL-pretrained classifier (seed 42, 100% labels). Counts are annotated; colours show row-normalized recall.*

### C. Label-Efficiency Ablation

*Table II. Test macro-F1 and macro-AP, mean ± sample std over seeds 42, 43, 44.*

| Labels | n_train | SSL-pretrained F1 | Random init F1 | LightGBM F1 | SSL-pretrained AP | Random init AP | LightGBM AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1% | 1,236 | 0.654 ± 0.043 | 0.438 ± 0.029 | **0.658 ± 0.021** | 0.697 ± 0.043 | 0.526 ± 0.027 | **0.708 ± 0.026** |
| 5% | 6,177 | 0.760 ± 0.005 | 0.595 ± 0.021 | **0.776 ± 0.015** | 0.816 ± 0.011 | 0.698 ± 0.005 | **0.829 ± 0.016** |
| 10% | 12,356 | 0.781 ± 0.016 | 0.658 ± 0.025 | **0.803 ± 0.014** | 0.840 ± 0.003 | 0.753 ± 0.020 | **0.855 ± 0.007** |
| 100% | 123,540 | **0.838 ± 0.003** | 0.750 ± 0.014 | 0.787 ± 0.005 | **0.919 ± 0.004** | 0.837 ± 0.010 | 0.886 ± 0.001 |

![Label efficiency](figures/label_efficiency.png)
*Fig. 5. Test macro-F1 against label fraction (lot-disjoint test set).*

**MAE pretraining beats random initialization at every label fraction.** The mean macro-F1 gain is +0.215 at 1% labels, +0.165 at 5%, +0.123 at 10% and +0.088 at 100%.

**Against LightGBM, the picture is mixed.** LightGBM has the higher mean macro-F1 at 1%, 5% and 10% labels, by 0.005, 0.016 and 0.022. At 1% the gap is smaller than either standard deviation. The SSL model leads only at 100% labels (+0.051). LightGBM peaks at 10% (0.803) and dips slightly at 100% (0.787). In the low-label regime, the 33 hand-designed features are as informative as the fine-tuned MAE embedding. The learned representation pulls ahead only once enough labels are available to adapt the encoder.

### D. Raw versus GDBC-Adjusted Reliable Yield

*Table III. Per-class raw vs. GDBC-adjusted reliable yield (172,948 labeled wafers, native resolution, 3×3 ∪ 5×5, τ = 0.5, m = 1).*

| Class | Wafers | Raw yield | Adjusted reliable yield | Latent loss (pts) | GDBC dies / wafer |
|---|---:|---:|---:|---:|---:|
| Random | 866 | 0.519 | 0.332 | 18.729 | 210.114 |
| Near-full | 149 | 0.123 | 0.029 | 9.415 | 76.570 |
| Donut | 555 | 0.723 | 0.675 | 4.802 | 61.002 |
| Center | 4,294 | 0.768 | 0.735 | 3.209 | 21.616 |
| Edge-Loc | 5,189 | 0.817 | 0.794 | 2.336 | 21.684 |
| Loc | 3,593 | 0.850 | 0.831 | 1.884 | 17.063 |
| Edge-Ring | 9,680 | 0.849 | 0.836 | 1.226 | 19.806 |
| Scratch | 1,193 | 0.899 | 0.891 | 0.799 | 8.579 |
| none | 147,429 | 0.894 | 0.889 | 0.505 | 3.522 |

![GDBC yield](figures/gdbc_yield.png)
*Fig. 6. Raw vs. GDBC-adjusted reliable yield by class; the annotation gives the latent loss in percentage points.*

- **Random** loses the most, **18.729 points**, with 210.1 GDBC dies per wafer.
- **Near-full** loses 9.415 points. Its flagged dies make up 75.3% of its few remaining passing dies.
- **Donut** and **Center** lose 3–5 points.
- **Edge and local patterns** lose 1–2.5 points, and **Scratch** 0.8 points.
- **none** wafers still lose 0.505 points (3.5 GDBC dies per wafer).

Over all 811,454 wafers, mean raw yield is 0.903 and mean adjusted yield is 0.893. Of the 8,382,340 flagged dies, 6,819,016 are flagged by the 3×3 window and 4,744,599 by the 5×5 window.

### E. Explainability

![Grad-CAM](figures/gradcam.png)
*Fig. 7. Grad-CAM on test wafers (wafer / overlay pairs). Brighter regions influenced the prediction more.*

Attribution falls on the annular fail region for *Donut*, on the periphery for *Edge-Ring*, and on segments of the linear track for *Scratch*. The heatmaps are coarse because they come from the 8×8 token grid.

### F. Lot Excursion Analysis

![Excursion timeline](figures/excursion_timeline.png)
*Fig. 8. Left: predicted-defect wafers (orange) by wafer index, with the longest run boxed. Right: lot defect rate against the 2% baseline (orange = flagged).*

**1,079 of 16,260 lots (6.6%)** are flagged, and 20.6% of the 44,697 scored wafers are predicted defective.

- **Which test flags them:** all 1,079 lots pass the BH-FDR rate test. The 184 lots with a run of at least 4 consecutive defective wafers are a subset, so no lot is flagged by the run test alone.
- **Lot size:** flagged lots range from 2 to 25 wafers (median 3).
- **Dominant predicted class:** Edge-Loc 343, Center 246, Edge-Ring 159, Scratch 143, Loc 102, Random 52, Near-full 18, Donut 16.
- **Strongest excursions:** full 25-wafer lots in which every wafer is predicted defective (q = 1.5×10⁻⁴⁰), mostly Edge-Ring (e.g. lots 2150, 2437, 2495, 2513, 2514, 2523, 2524).

The median lot in the scored set has one wafer, because the unlabeled wafers are subsampled. Many flagged lots are therefore small all-defective 2–3-wafer lots and should be treated as screening leads, not confirmed events.

### G. Unsupervised Sub-Defect Discovery

![Discovery](figures/discovery_umap.png)
*Fig. 9. UMAP of MAE embeddings coloured by HDBSCAN cluster: all 20,000 sampled wafers (223 clusters), and separate sub-clustering inside Edge-Ring (18) and Scratch (28).*

- **Global clustering:** HDBSCAN finds **223 clusters** and labels 7.85% of the wafers as noise. Non-noise cluster sizes range from 25 to 1,423 wafers (median 49).
- **Edge-Ring:** **18 sub-clusters** (599 wafers, 7.3% noise).
- **Scratch:** **28 sub-clusters** (922 wafers, 8.9% noise).

Prototype wafers are in [`figures/discovery_prototypes.png`](figures/discovery_prototypes.png). WM-811K has no sub-type ground truth, so these counts describe how the embedding is structured. They are not a validated taxonomy, and they depend on the HDBSCAN minimum cluster size.

---

## V. Limitations, Engineering Trade-offs and Future Work

- **Orientation invariance.** D4 augmentation assumes that a defect's class does not depend on its orientation, and the wafer notch is discarded. Orientation-specific causes, such as a handling robot entering from one side or a scanner-field signature, cannot be told apart.
- **Coarse attribution.** Grad-CAM acts on an 8×8 token grid. Each cell spans 8×8 resized pixels, which is many native dies, so the heatmaps localize regions, not individual dies.
- **Heuristic GDBC thresholds.** The 50% threshold and the 3×3/5×5 windows are a rule of thumb. Real limits are product-specific and should be calibrated against burn-in, HTOL or field-return data, which WM-811K lacks. Latent yield loss is therefore an indicator of exposure, not a measured reliability loss. With m = 1, edge dies can be flagged on thin evidence.
- **Evaluation scope.** The study uses one pretraining seed, three fine-tuning seeds and one public dataset, in which 85.2% of labeled wafers are *none*. There is no wafer-level random-split ablation, so the size of the leakage effect is not quantified here. Excursions rely on predicted labels.
- **Future work.**
  - Mixed-defect superposition: multi-label heads and MAE pretraining on mixed-type data [16].
  - Calibrating GDBC rules against reliability outcomes.
  - Notch-aware augmentation.
  - Using discovered sub-clusters as weak labels for active learning.

---

## VI. Conclusion

We described a reproducible wafer-yield analytics pipeline for WM-811K. It keeps the 78.7% of wafers that have no label, keeps test lots out of every training stage, and treats electrical yield as an upper bound on reliable yield. The 2.96M-parameter wafer MAE, pretrained on 776,155 non-test-lot wafers, reaches 0.838 macro-F1 and 95.2% accuracy at full labels. It beats random initialization at every label fraction (+21.5 points at 1%), while a LightGBM feature baseline remains competitive, and slightly ahead, at 1–10% labels. Native-resolution GDBC screening puts latent yield loss at up to 18.7 percentage points per class. The same representation supports Grad-CAM attribution, FDR-controlled excursion screening (1,079 of 16,260 lots flagged) and density-based sub-defect discovery (223 clusters).

---

## References

1. M.-J. Wu, J.-S. R. Jang, and J.-L. Chen, "Wafer map failure pattern recognition and similarity ranking for large-scale data sets," *IEEE Trans. Semicond. Manuf.*, vol. 28, no. 1, pp. 1–12, 2015.
2. K. He, X. Chen, S. Xie, Y. Li, P. Dollár, and R. Girshick, "Masked autoencoders are scalable vision learners," in *Proc. IEEE/CVF CVPR*, 2022, pp. 16000–16009.
3. R. R. Selvaraju *et al.*, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE ICCV*, 2017, pp. 618–626.
4. G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," in *Proc. NeurIPS*, vol. 30, 2017, pp. 3146–3154.
5. R. J. G. B. Campello, D. Moulavi, and J. Sander, "Density-based clustering based on hierarchical density estimates," in *Proc. PAKDD*, LNCS 7819, 2013, pp. 160–172.
6. Y. Benjamini and Y. Hochberg, "Controlling the false discovery rate: A practical and powerful approach to multiple testing," *J. R. Stat. Soc. B*, vol. 57, no. 1, pp. 289–300, 1995.
7. L. McInnes, J. Healy, and J. Melville, "UMAP: Uniform manifold approximation and projection for dimension reduction," arXiv:1802.03426, 2018.
8. T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in *Proc. IEEE ICCV*, 2017, pp. 2980–2988.
9. A. Dosovitskiy *et al.*, "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proc. ICLR*, 2021.
10. S. Abnar and W. Zuidema, "Quantifying attention flow in transformers," in *Proc. ACL*, 2020, pp. 4190–4197.
11. T. Chen, S. Kornblith, M. Norouzi, and G. Hinton, "A simple framework for contrastive learning of visual representations," in *Proc. ICML*, PMLR 119, 2020, pp. 1597–1607.
12. T. Nakazawa and D. V. Kulkarni, "Wafer map defect pattern classification and image retrieval using convolutional neural network," *IEEE Trans. Semicond. Manuf.*, vol. 31, no. 2, pp. 309–314, 2018.
13. K. Kyeong and H. Kim, "Classification of mixed-type defect patterns in wafer bin maps using convolutional neural networks," *IEEE Trans. Semicond. Manuf.*, vol. 31, no. 3, pp. 395–402, 2018.
14. M. Saqlain, B. Jargalsaikhan, and J. Y. Lee, "A voting ensemble classifier for wafer map defect patterns identification in semiconductor manufacturing," *IEEE Trans. Semicond. Manuf.*, vol. 32, no. 2, pp. 171–182, 2019.
15. H. Kahng and S. B. Kim, "Self-supervised representation learning for wafer bin map defect pattern classification," *IEEE Trans. Semicond. Manuf.*, vol. 34, no. 1, pp. 74–86, 2021.
16. J. Wang, C. Xu, Z. Yang, J. Zhang, and X. Li, "Deformable convolutional networks for efficient mixed-type wafer defect pattern recognition," *IEEE Trans. Semicond. Manuf.*, vol. 33, no. 4, pp. 587–596, 2020.
17. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
