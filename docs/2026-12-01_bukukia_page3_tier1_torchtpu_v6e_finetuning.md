# Fine-Tuning PP-OCRv6 on Buku KIA Page 3 + Tier 1 Health Indicators (`v6e-1`)

**Date:** December 1, 2026 *(Training completed November 30, 2026)*  
**Strategy Reference:** [`2026-11-30_tier1_health_indicators_training_strategy.md`](file:///mnt/data/ocrtorch/docs/2026-11-30_tier1_health_indicators_training_strategy.md)  
**Hardware:** Google Cloud TPU `v6e-1` (`device=tpu`, `compile_backend=tpu`)  
**Environment:** `torch-tpu` (Python `3.11`, `libtpu 0.0.52`, PJRT API `0.117` / framework `0.116`)  
**Model:** `PP_OCRv6MediumRec` (`18,710` classes, `34.5M` params), initialized from [`artifacts/ppocrv6_medium_rec.pt`](file:///mnt/data/ocrtorch/artifacts/ppocrv6_medium_rec.pt)  
**Dataset:** `bukukia_page3_tier1` (`10` fields across `26,095` crops from `1,319` unique source pages)

---

## Executive Summary

Expanding fine-tuning of `PP_OCRv6MediumRec` from the original **3 fields** (`dates`, `blood_pressure`, `hemoglobin`) to **10 fields** (adding the **7 Tier 1 health indicators**: `weight`, `lila`, `fe_tablets`, `uterine_height`, `fetal_heartbeat`, `tetanus`, `height`) on TPU `v6e-1` completed all 30 epochs in **1,321.57 seconds (~22.03 minutes)** with strong generalization and zero overfitting:

- **Held-Out Test (`5,257` crops, all 10 fields):** Reduced Character Error Rate (CER) from **`35.07%`** (zero-shot) to **`11.10%`** (**-23.97 pp**), and lifted Normalized Exact Match from **`33.29%`** to **`75.88%`** (**+42.59 pp**).
- **Validation (`3,255` crops, all 10 fields):** Reduced CER from **`36.40%`** (zero-shot) to **`11.50%`** (Epoch 25 `best_model.pt`; Epoch 30 reached `11.49%`), and lifted Normalized Exact Match from **`32.66%`** to **`74.69%`** (peaking at **`75.08%`** at Epoch 21).
- **3-Field Core vs. 7-Field Tier 1:** On the held-out test set, the original 3-field subset (`2,258` crops) achieved **`5.14%` CER / `78.39%` Norm EM** (vs. `4.00%` CER / `80.59%` Norm EM in the dedicated 3-field run), while the 7 new Tier 1 fields (`2,999` crops) dropped from **`44.80%`** zero-shot CER to **`17.50%` CER / `73.99%` Norm EM**.
- **Top & Bottleneck Fields:** `height` (**`3.96%` CER / `91.89%` Norm EM**), `blood_pressure` (**`3.86%` CER / `84.56%` Norm EM**), and `lila` (**`8.61%` CER / `80.86%` Norm EM**) lead accuracy, while `fetal_heartbeat` (**`27.53%` CER / `47.39%` Norm EM**) and `fe_tablets` (**`26.65%` CER / `77.71%` Norm EM**) account for most remaining character errors due to multi-token clinical notes and leaked free-text counseling phrases.

---

## 1. Dataset & Cleaning Summary

From [`data/manifests/bukukia_page3_tier1/split_metadata.json`](file:///mnt/data/ocrtorch/data/manifests/bukukia_page3_tier1/split_metadata.json), crops were prepared by [`scripts/prepare_bukukia_tier1.py`](file:///mnt/data/ocrtorch/scripts/prepare_bukukia_tier1.py) and grouped strictly by `task_id + uuid` (`seed=140`, `val_fraction=0.15`) so no source page leaks across splits:

### 1.1 Cleaning & Filtering Breakdown
- **`annotations.json` Tier 1 extraction:** `14,540` kept; `7,418` placeholders dropped; `242` unassigned tasks dropped; `195` missing images dropped.
- **`45`-UUID batch (`dataset_fine_tunning/`):** `422` Tier 1 crops kept (`10` excluded symbols, `81` placeholders dropped) + `216` 3-field crops kept.
- **Final manifest pass (`allpages`):** `1` OOV-char row, `1` excluded-symbol row, and `5` placeholder rows dropped.
- **Final total:** **`26,095` valid crops** across **`1,319` unique source pages** (`897` train / `158` val / `264` test).

### 1.2 Per-Field Split Counts

| Field | Train | Validation | Test (Held-out) | Total |
| :--- | ---: | ---: | ---: | ---: |
| `dates` | 4,452 | 803 | 1,347 | **6,602** |
| `blood_pressure` | 2,735 | 486 | 803 | **4,024** |
| `weight` | 2,185 | 419 | 661 | **3,265** |
| `fe_tablets` | 1,785 | 340 | 525 | **2,650** |
| `lila` | 1,671 | 330 | 512 | **2,513** |
| `uterine_height` | 1,648 | 303 | 485 | **2,436** |
| `fetal_heartbeat` | 1,580 | 285 | 479 | **2,344** |
| `tetanus` | 678 | 127 | 189 | **994** |
| `height` | 508 | 104 | 148 | **760** |
| `hemoglobin` | 341 | 58 | 108 | **507** |
| **Total** | **17,583** | **3,255** | **5,257** | **26,095** |

---

## 2. Training Configuration & Anti-Forgetting Setup

Training ran on TPU `v6e-1` using hybrid `bfloat16` autocast (`float32` master weights & AdamW states) with [`configs/bukukia_page3_tpu_v6e.yaml`](file:///mnt/data/ocrtorch/configs/bukukia_page3_tpu_v6e.yaml):

| Parameter | Value | Role |
| :--- | :---: | :--- |
| Initialization | `artifacts/ppocrv6_medium_rec.pt` | Fresh fine-tune from base weights (`18,710` classes) |
| `device` / `amp_dtype` | `tpu` / `torch.bfloat16` | Hybrid `bfloat16` MXU compute + `float32` master weights |
| `batch_size` / `drop_last` | `64` / `true` | Static `[64, 3, 48, 320]` shapes; `max_target_len=40` |
| `epochs` / `patience` | `30` / `6` | Linear warmup (`3` epochs) + cosine decay (`min_lr=1.0e-6`) |
| `lr` / `backbone_lr_scale` | `2.0e-5` / `0.1` | Neck & CTC head peak at `2.0e-5`; `PPLCNetV4` backbone peaks at `2.0e-6` |
| `l2_sp_weight` | `5.0e-4` | L2-SP anchor penalty toward pretrained weights |
| `protect_unseen_ctc` | `true` | Freezes gradients on unseen CTC rows (`79 / 18,710` active token IDs) |
| `balance_fields` / `alpha` | `true` / `0.5` | Inverse-frequency square-root field sampling |

---

## 3. Held-Out Test Evaluation (Zero-Shot vs. Fine-Tuned)

Evaluated across all `5,257` crops in [`test.jsonl`](file:///mnt/data/ocrtorch/data/manifests/bukukia_page3_tier1/test.jsonl), comparing [`zeroshot_test_predictions.csv`](file:///mnt/data/ocrtorch/artifacts/checkpoints/bukukia_page3_tier1_tpu_v6e/zeroshot_test_predictions.csv) against [`finetuned_test_predictions.csv`](file:///mnt/data/ocrtorch/artifacts/checkpoints/bukukia_page3_tier1_tpu_v6e/finetuned_test_predictions.csv) via [`ocrtorch.domain.metrics`](file:///mnt/data/ocrtorch/src/ocrtorch/domain/metrics.py):

![Per-Field Test Performance](figures/fig7_tier1_per_field_performance.png)

### 3.1 Overall & Subset Comparison

| Subset | Crops | Zero-Shot CER | Fine-Tuned CER | Zero-Shot Norm EM | Fine-Tuned Norm EM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All 10 Fields (Overall)** | **5,257** | 35.07% | **11.10%** *(-23.97 pp)* | 33.29% | **75.88%** *(+42.59 pp)* |
| — Existing 3 Fields (`dates`, `blood_pressure`, `hemoglobin`) | 2,258 | 26.02% | **5.14%** *(-20.88 pp)* | 28.21% | **78.39%** *(+50.18 pp)* |
| — New 7 Tier 1 Fields | 2,999 | 44.80% | **17.50%** *(-27.30 pp)* | 37.11% | **73.99%** *(+36.88 pp)* |

### 3.2 Per-Field Held-Out Test Breakdown

| Field | Test Crops | Zero-Shot CER | Fine-Tuned CER | Δ CER | Zero-Shot Norm EM | Fine-Tuned Norm EM | Δ Norm EM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `blood_pressure` | 803 | 25.44% | **3.86%** | -21.58 pp | 34.25% | **84.56%** | +50.31 pp |
| `height` | 148 | 16.94% | **3.96%** | -12.97 pp | 57.43% | **91.89%** | +34.46 pp |
| `dates` | 1,347 | 26.19% | **5.62%** | -20.56 pp | 24.80% | **74.83%** | +50.04 pp |
| `weight` | 661 | 32.49% | **8.03%** | -24.45 pp | 29.80% | **79.43%** | +49.62 pp |
| `hemoglobin` | 108 | 28.80% | **8.53%** | -20.28 pp | 25.93% | **76.85%** | +50.93 pp |
| `lila` | 512 | 31.37% | **8.61%** | -22.76 pp | 39.84% | **80.86%** | +41.02 pp |
| `uterine_height` | 485 | 44.17% | **16.45%** | -27.72 pp | 34.64% | **74.43%** | +39.79 pp |
| `tetanus` | 189 | 57.37% | **19.69%** | -37.68 pp | 24.34% | **78.31%** | +53.97 pp |
| `fe_tablets` | 525 | 41.38% | **26.65%** | -14.73 pp | 60.38% | **77.71%** | +17.33 pp |
| `fetal_heartbeat` | 479 | 66.18% | **27.53%** | -38.64 pp | 20.04% | **47.39%** | +27.35 pp |

### 3.3 Cross-Run Comparison (3-Field Baseline vs. 10-Field Tier 1)
Compared to the dedicated 3-field run in [`2026-11-24_bukukia_page3_torchtpu_v6e_finetuning.md`](file:///mnt/data/ocrtorch/docs/2026-11-24_bukukia_page3_torchtpu_v6e_finetuning.md) (`4.00%` test CER / `80.59%` Norm EM on `2,215` crops), the 3-field subset in this 10-field model sees a modest trade-off (**`+1.14 pp` CER**, **`-2.20 pp` Norm EM**: `5.14%` CER / `78.39%` Norm EM on `2,258` crops):
- `blood_pressure`: `3.10%` → `3.86%` CER (`86.91%` → `84.56%` Norm EM)
- `dates`: `4.34%` → `5.62%` CER (`76.64%` → `74.83%` Norm EM)
- `hemoglobin`: `6.13%` → `8.53%` CER (`82.86%` → `76.85%` Norm EM)

This slight capacity dilution is expected when expanding from `29` to `79` active CTC tokens and allocating `~57%` of training crops to 7 new, noisier clinical fields under the same 30-epoch budget.

---

## 4. Full 30-Epoch Training Trajectory

Zero-shot validation baseline before Epoch 1: **1.7861** Val Loss, **36.40%** CER, **32.66%** Norm Exact Match.  
*(Note: `Backbone LR` reflects `param_groups[0]` with `backbone_lr_scale=0.1`; neck & CTC head LR is `10×` higher, peaking at `2.00e-5` at Epoch 3.)*

![Training Convergence](figures/fig6_tier1_finetuning_convergence.png)

| Epoch | Backbone LR | Train Loss | Val Loss | Val CER | Norm Exact Match | Time (s) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `6.67e-07` | 0.9513 | 0.7595 | 23.37% | 55.42% | 83.4 | Best *(incl. XLA compile)* |
| 2 | `1.33e-06` | 0.6604 | 0.6011 | 19.74% | 63.26% | 41.0 | Best |
| 3 | `2.00e-06` | 0.5278 | 0.5208 | 17.57% | 66.64% | 41.7 | Best |
| 4 | `2.00e-06` | 0.4718 | 0.4861 | 16.18% | 68.51% | 43.5 | Best |
| 5 | `1.99e-06` | 0.4267 | 0.4545 | 15.77% | 69.80% | 42.0 | Best |
| 6 | `1.97e-06` | 0.3908 | 0.4351 | 14.96% | 70.75% | 40.5 | Best |
| 7 | `1.94e-06` | 0.3711 | 0.4279 | 14.33% | 71.83% | 41.8 | Best |
| 8 | `1.90e-06` | 0.3427 | 0.4193 | 13.92% | 71.86% | 42.0 | Best |
| 9 | `1.84e-06` | 0.3229 | 0.4017 | 13.68% | 72.57% | 43.5 | Best |
| 10 | `1.78e-06` | 0.3116 | 0.4018 | 13.37% | 73.36% | 40.1 | Best |
| 11 | `1.70e-06` | 0.2985 | 0.3977 | 13.02% | 73.58% | 38.3 | Best |
| 12 | `1.62e-06` | 0.2934 | 0.3947 | 12.73% | 73.58% | 41.7 | Best |
| 13 | `1.53e-06` | 0.2778 | 0.3897 | 12.64% | 73.58% | 40.8 | Best |
| 14 | `1.43e-06` | 0.2632 | 0.3881 | 12.61% | 73.86% | 44.9 | Best |
| 15 | `1.32e-06` | 0.2504 | 0.3890 | 12.35% | 74.44% | 41.3 | Best |
| 16 | `1.21e-06` | 0.2592 | 0.3865 | 12.37% | 74.25% | 42.2 | Patience 1/6 |
| 17 | `1.11e-06` | 0.2387 | 0.3854 | 12.09% | 74.16% | 40.1 | Best |
| 18 | `9.95e-07` | 0.2443 | 0.3899 | 12.04% | 74.38% | 38.6 | Best |
| 19 | `8.85e-07` | 0.2389 | 0.3828 | 11.89% | 74.47% | 40.2 | Best |
| 20 | `7.78e-07` | 0.2327 | 0.3855 | 11.87% | 74.35% | 42.4 | Best |
| 21 | `6.74e-07` | 0.2249 | 0.3849 | 11.55% | **75.08%** | 42.8 | Best |
| 22 | `5.75e-07` | 0.2219 | 0.3849 | 11.81% | 74.53% | 39.1 | Patience 1/6 |
| 23 | `4.83e-07` | 0.2198 | **0.3827** | 11.79% | 74.69% | 43.0 | Patience 2/6 |
| 24 | `3.98e-07` | 0.2139 | 0.3848 | 11.64% | 74.75% | 39.9 | Patience 3/6 |
| **25** | `3.22e-07` | 0.2138 | 0.3864 | **11.50%** | 74.69% | 41.8 | **Best (Selected)** |
| 26 | `2.56e-07` | 0.2058 | 0.3859 | 11.56% | 74.96% | 41.3 | Patience 1/6 |
| 27 | `2.01e-07` | 0.2228 | 0.3870 | 11.51% | 74.99% | 41.7 | Patience 2/6 |
| 28 | `1.57e-07` | 0.2121 | 0.3845 | 11.58% | 74.81% | 40.9 | Patience 3/6 |
| 29 | `1.26e-07` | 0.2044 | 0.3841 | 11.51% | 74.75% | 42.1 | Patience 4/6 |
| 30 | `1.06e-07` | 0.2120 | 0.3845 | 11.49% | 75.02% | 40.7 | Patience 5/6 |

---

## 5. Error Analysis & Next Steps

Inspecting the `5,257` fine-tuned test predictions reveals four clear, actionable error patterns:

1. **Decimal Separator (`.` vs. `,`) & Unit Spacing Formatting:**
   - A large fraction of exact-match errors on numeric fields are purely punctuation/spacing differences (`11.5` vs `11,5`, `69.4` vs `69,4`, `16cm` vs `16 cm`):
     - `hemoglobin`: `11 / 25` errors (**44.0%**)
     - `weight`: `26 / 136` errors (**19.1%**)
     - `uterine_height`: `23 / 124` errors (**18.5%**)
     - `lila`: `12 / 98` errors (**12.2%**)
   - **Action:** Normalize decimal separators (`.` ↔ `,`) and unit spacing in downstream post-processing/evaluation for numeric clinical fields.

2. **Leaked Long Free-Text Phrases in `fe_tablets`:**
   - `fe_tablets` achieves **`77.71%` Norm EM** yet has **`26.65%` CER**. The high CER is driven by long counseling/KIE strings leaking into `fe_tablets` segments (e.g., `'KIE tanda bahaya persalinan'`, `'KIE tanda persalianan'`), where single misread crops incur `16–24` character edits.
   - **Action:** Filter or separate free-text counseling notes from `fe_tablets` segments during manifest preparation.

3. **Multi-Token Clinical Notation in `fetal_heartbeat`:**
   - `fetal_heartbeat` is the hardest field (**`27.53%` CER / `47.39%` Norm EM**) because annotations mix standalone numbers (`146`), polarity symbols (`+`, `(-)`), and compound shorthand (`'Ball (+) (+) Djj (+) 136 x/m'`, `'djj (+) 160 x/m ball'`), often exceeding tight crop widths or `max_target_len=40` effective readability.
   - **Action:** Review `fetal_heartbeat` bounding-box padding and consider splitting or canonicalizing compound `djj`/`ball` annotations.

4. **Cross-Column Segment Alignment Noise (`tetanus`, `uterine_height`):**
   - Occasional labels from adjacent table columns appear in `tetanus` (`'114 x/m'`, `'37 cm Lp= 120 c'`, `'kc (+) 145 x/m'`) and `height` (`'149 Kg'`).
   - **Action:** Audit segment-ID mappings in `annotations.json` for `bukukia2023_page1` vs `bukukia2024_page96` templates on outlier lengths/units.

---

## 6. TPU `v6e-1` Runtime & XLA Compilation Stats

- **Epoch timing:** Epoch 1 took **`83.39s`** (including initial XLA/StableHLO graph compilation), after which Epochs 2–30 averaged **`41.38s` per epoch** (`38.29s`–`44.95s`) across `274` training batches + `50` validation batches per epoch.
- **XLA compilation cache:** Logged **`11,031,395`** cache requests with **`11,030,877` hits (99.9%)** and **`518`** compilations.

---

## 7. Artifacts

- **Checkpoint directory:** [`artifacts/checkpoints/bukukia_page3_tier1_tpu_v6e/`](file:///mnt/data/ocrtorch/artifacts/checkpoints/bukukia_page3_tier1_tpu_v6e)
  - Best weights: [`best_model.pt`](file:///mnt/data/ocrtorch/artifacts/checkpoints/bukukia_page3_tier1_tpu_v6e/best_model.pt)
  - Latest weights: [`latest_model.pt`](file:///mnt/data/ocrtorch/artifacts/checkpoints/bukukia_page3_tier1_tpu_v6e/latest_model.pt)
  - Logs & summary: [`train.log`](file:///mnt/data/ocrtorch/artifacts/checkpoints/bukukia_page3_tier1_tpu_v6e/train.log), [`training_summary.json`](file:///mnt/data/ocrtorch/artifacts/checkpoints/bukukia_page3_tier1_tpu_v6e/training_summary.json)
  - Test predictions: [`zeroshot_test_predictions.csv`](file:///mnt/data/ocrtorch/artifacts/checkpoints/bukukia_page3_tier1_tpu_v6e/zeroshot_test_predictions.csv), [`finetuned_test_predictions.csv`](file:///mnt/data/ocrtorch/artifacts/checkpoints/bukukia_page3_tier1_tpu_v6e/finetuned_test_predictions.csv)
