# Training Strategy: Buku KIA Page 3 + Tier 1 Health Indicators (`PP-OCRv6`)

**Date:** November 30, 2026  
**Target Model:** `PP_OCRv6MediumRec` (`18,710` classes, `34.5M` params), initialized from [`artifacts/ppocrv6_medium_rec.pt`](file:///mnt/data/ocrtorch/artifacts/ppocrv6_medium_rec.pt)  
**Target Hardware:** Google Cloud TPU `v6e-1` (`configs/bukukia_page3_tpu_v6e.yaml`)  
**Dataset Sources:**
- `gs://bunda-ocr-pipeline-koneksi/labeled_dataset/page3/` (`annotations.json` + `images/`, `1,511` tasks)
- `gs://bunda-ocr-pipeline-koneksi/dataset_fine_tunning/` (`split_assignments.csv`, existing 3 fields + `45`-UUID Tier 1 batch)

---

## Executive Summary

The previous fine-tuning run ([`2026-11-24_bukukia_page3_torchtpu_v6e_finetuning.md`](file:///mnt/data/ocrtorch/docs/2026-11-24_bukukia_page3_torchtpu_v6e_finetuning.md)) trained `PP_OCRv6MediumRec` on **3 fields** (`dates`, `blood_pressure`, `hemoglobin`; `10,917` crops across `1,269` source tasks) and reduced held-out test CER from `24.93%` to **`4.00%`** (`80.59%` Normalized Exact Match).

Inspection of `gs://bunda-ocr-pipeline-koneksi/labeled_dataset/page3/annotations.json` (`1,511` tasks, `63,702` boxes, `53,396` non-empty boxes) reveals that the **7 Tier 1 health indicators** (`weight`, `lila`, `fe_tablets`, `uterine_height`, `fetal_heartbeat`, `tetanus`, `height`) are **already annotated** across `bukukia2023_page1_segment*` and `bukukia2024_page96_segment*`, yielding **`17,295` assigned Tier 1 crops** (`17,298` total incl. 3 unassigned) on top of the `10,917` existing 3-field crops—plus **`446` additional Tier 1 crops** (`45` UUIDs) in `dataset_fine_tunning/`.

Key decisions for this run:
1. **Extract Tier 1 crops from `labeled_dataset/page3/annotations.json`** alongside the `45`-UUID batch in `dataset_fine_tunning/`, expanding total training/eval data from `10,917` to **`~28,650` valid crops** across **10 fields** (`1,314` unique source pages).
2. **Initialize from the base pretrained checkpoint** (`artifacts/ppocrv6_medium_rec.pt`) with `L2-SP` regularization anchored to the original PaddleOCR weights.
3. **Clean labels deterministically** by stripping placeholder tokens (including `'1'`, `'-'`, `'null'`), **normalizing obvious character typos** (e.g., Cyrillic `ВT` → `BT`, subscript `TT₂` → `TT2`), and **excluding ditto/symbol-only rows** (`↑`, `⑤`, `V̲`).
4. **Preserve strict source-page grouping** across `train` / `val` / `test` (`task_id` via `split_assignments.csv` for `annotations.json`; `uuid` for the `45`-UUID batch) so no document leaks across splits.

---

## 1. Field Selection & Segment Mapping

### 1.1 Segment-to-Field Mapping in `labeled_dataset/page3/annotations.json`

The `1,511` tasks in `annotations.json` use template-specific segment labels (`bukukia2023_page1_segment*` and `bukukia2024_page96_segment*`):

| Tier 1 Field | `bukukia2023_page1` Segments | `bukukia2024_page96` Segments |
| :--- | :--- | :--- |
| `weight` | `4, 23, 39, 55, 73` | `3, 22, 38, 54, 72, 91` |
| `height` | `5` | `4` |
| `lila` | `6, 24, 40, 56, 74` | `5, 23, 39, 55, 73, 92` |
| `uterine_height` | `8, 26, 42, 58, 76, 99` | `7, 25, 41, 57, 75, 94` |
| `fetal_heartbeat` | `9, 27, 43, 59, 77, 80, 100` | `8, 26, 42, 58, 76, 95` |
| `tetanus` | `10, 28, 44` | `9, 27, 43, 59, 77, 96` |
| `fe_tablets` | `13, 31, 47, 63, 65, 82, 84, 104` | `12, 30, 46, 62, 80, 99, 101` |

### 1.2 Deferred / Excluded Categories
The remaining categories are deferred for now:
- **Small / sparse / symbol-heavy:** `blood_glucose`, `protein_urine`, `usg`, `triple_elimination`, `doctor_screening`, `case_management`, `blood_type`.
- **Non-health-indicator / free-text:** `facility`, `counseling`.

---

## 2. Training, Validation, and Test Split Summary (Metadata-Backed)

### 2.1 Existing 3 Fields (`split_summary.json` + `split_metadata.json`)

From `gs://bunda-ocr-pipeline-koneksi/dataset_fine_tunning/split_summary.json` and [`2026-11-24_bukukia_page3_torchtpu_v6e_finetuning.md`](file:///mnt/data/ocrtorch/docs/2026-11-24_bukukia_page3_torchtpu_v6e_finetuning.md) (`seed=140`, `80:20` train/test, `val_fraction=0.15`):

| Field | Train | Validation | Test (Held-out) | Total Crops |
| :--- | ---: | ---: | ---: | ---: |
| `dates` | 4,381 | 787 | 1,323 | **6,491** |
| `blood_pressure` | 2,681 | 470 | 787 | **3,938** |
| `hemoglobin` | 327 | 56 | 105 | **488** |
| **Subtotal (Existing 3)** | **7,389** | **1,313** | **2,215** | **10,917** |

*(Unique tasks: `863` train / `152` val / `254` test = `1,269` tasks.)*

### 2.2 Tier 1 Fields from `labeled_dataset/page3/annotations.json`

Using the **exact same `task_id` split** from `split_assignments.csv` (`seed=140`, `val_fraction=0.15`), after filtering placeholders (`""`, `"-"`, `"--"`, `"---"`, `"null"`, `"none"`, `"n/a"`, `"na"`, `"."`, `"1"`):

| Field | Unique Tasks | Train | Validation | Test (Held-out) | Unassigned | Total Valid |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `weight` | 1,187 | 2,558 | 475 | 761 | 1 | **3,795** |
| `lila` | 1,155 | 1,964 | 382 | 594 | 0 | **2,940** |
| `fe_tablets` | 923 | 1,974 | 370 | 576 | 0 | **2,920** |
| `uterine_height` | 985 | 1,947 | 346 | 567 | 0 | **2,860** |
| `fetal_heartbeat` | 928 | 1,923 | 330 | 569 | 0 | **2,822** |
| `tetanus` | 768 | 755 | 138 | 208 | 0 | **1,101** |
| `height` | 855 | 577 | 113 | 168 | 2 | **860** |
| **Subtotal (Tier 1 `annotations.json`)** | — | **11,698** | **2,154** | **3,443** | **3** | **17,298** |

### 2.3 Additional Tier 1 Batch (`dataset_fine_tunning/`, 45 UUIDs)

The unsplit UUID-prefixed Tier 1 folders in `gs://bunda-ocr-pipeline-koneksi/dataset_fine_tunning/` contribute **446** additional valid crops (`weight`: 95, `lila`: 82, `fe_tablets`: 78, `uterine_height`: 73, `tetanus`: 42, `height`: 40, `fetal_heartbeat`: 36) across **45 unique UUIDs**. Splitting by UUID (`seed=140`, `80:20` train_val:test, `val_fraction=0.15`) yields **31 train / 5 val / 9 test UUIDs** (~305 / ~50 / ~91 crops).

### 2.4 Combined 10-Field Split Overview

| Split | Source Pages (`task_id` + `uuid`) | Existing 3 Fields | Tier 1 (`annotations.json`) | Tier 1 (`45` UUIDs, est.) | Combined Total *(est.)* |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **Train** | 894 (`863` + `31`) | 7,389 | 11,698 | ~305 | **~19,392** |
| **Validation** | 157 (`152` + `5`) | 1,313 | 2,154 | ~50 | **~3,517** |
| **Test (Held-out)** | 263 (`254` + `9`) | 2,215 | 3,443 | ~91 | **~5,749** |
| **Total** | **1,314** | **10,917** | **17,295** *(assigned)* | **446** *(~436 cleaned)* | **~28,650** |

---

## 3. Data Cleaning & Normalization Rules

1. **Placeholder Exclusion:** Drop rows where `value.strip().lower()` is in `{"", "-", "--", "---", "null", "none", "n/a", "na", ".", "1"}`. *(Note: `'1'` appears frequently in `annotations.json` as an annotation artifact; verify/filter it consistently.)*
2. **Obvious Character Typo Normalization:**
   - Replace Cyrillic `В` (`U+0412`) with Latin `B` (e.g., `'ВT'` → `'BT'`).
   - Replace Unicode subscript digits with ASCII digits (e.g., `'TT₂'` → `'TT2'`).
3. **Ditto & Symbol-Only Row Exclusion:**
   - Exclude rows containing ditto arrows (`'↑'`, `'↓'`) or garbled annotation symbols (`'⑤'`, `'V̲'`).
   - Verify all target characters exist in `inference.yml` (`char_to_id`) and filter or log any out-of-vocabulary characters before training.
4. **Crop Extraction Geometry:** Match the original `dataset_fine_tunning/summary.json` convention when cropping from `labeled_dataset/page3/images/`: **8 px padding at `2480×3509`** reference resolution (scaled proportionally for other page sizes).

---

## 4. Training Configuration & Anti-Forgetting Strategy

### 4.1 Base Hyperparameters ([`configs/bukukia_page3_tpu_v6e.yaml`](file:///mnt/data/ocrtorch/configs/bukukia_page3_tpu_v6e.yaml))

| Parameter | Value | Rationale |
| :--- | :---: | :--- |
| Initialization | `artifacts/ppocrv6_medium_rec.pt` | Fresh fine-tune from base weights prevents drift on `dates`/`blood_pressure`/`hemoglobin` |
| `device` / `bf16` | `tpu` / `true` | Hybrid `bfloat16` autocast with `float32` master weights & AdamW states |
| `batch_size` / `drop_last` | `64` / `true` | Static `[64, 3, 48, 320]` shapes (`~303` steps/epoch) |
| `max_target_len` | `40` | Covers all Tier 1 labels (verify/truncate any rare outlier > 40 chars) |
| `epochs` / `patience` | `30` / `6` | Linear warmup (`3` epochs) + cosine decay (`min_lr=1.0e-6`) |
| `lr` / `backbone_lr_scale` | `2.0e-5` / `0.1` | Neck & CTC head at `2.0e-5`; `PPLCNetV4` backbone at `2.0e-6` |
| `l2_sp_weight` | `5.0e-4` | Anchors weights toward pretrained `ppocrv6_medium_rec.pt` |
| `protect_unseen_ctc` | `true` | Freezes gradients on unseen CTC vocabulary rows |
| `balance_fields` / `balance_alpha` | `true` / `0.5` | Inverse-square-root field balancing across the 10 fields (`327` to `4,381` train crops) |

With `annotations.json` included, even the smallest Tier 1 field (`height`, `577` train crops) has **more training samples than `hemoglobin` (`327` train crops)**, eliminating tiny-sample overfitting risk under `balance_alpha: 0.5`.

---

## 5. Required Code & Pipeline Updates (Next Execution Step)

1. **Tier 1 Crop Export Script:** Write a script (or extend `scripts/`) to crop `bukukia2023_page1_segment*` and `bukukia2024_page96_segment*` boxes from `labeled_dataset/page3/annotations.json` + `images/` with 8 px padding at `2480×3509`, applying the cleaning rules above and assigning `train` / `val` / `test` via `split_assignments.csv`.
2. **[`scripts/prepare_bukukia_page3.py`](file:///mnt/data/ocrtorch/scripts/prepare_bukukia_page3.py):** Extend `FIELDS` to all 10 fields and merge the `45`-UUID batch from `dataset_fine_tunning/`.
3. **[`src/ocrtorch/pipeline/engine.py`](file:///mnt/data/ocrtorch/src/ocrtorch/pipeline/engine.py#L24):** Expand `PAGE3_TARGET_FIELDS` to include the 7 Tier 1 fields if using field-routed end-to-end inference.

---

## 6. Verification & Evaluation Criteria

Evaluate `best_model.pt` on the held-out test set (`~5,749` crops) using `ocrtorch-evaluate` and report **per-field CER** and **Normalized Exact Match**:
1. **No regression on original 3 fields:** Overall CER on `dates` + `blood_pressure` + `hemoglobin` remains at or below **`4.00%`** (`80.59%` Norm EM).
2. **Zero-shot vs. fine-tuned lift on Tier 1:** Verify CER and Norm EM gains across all 7 Tier 1 fields compared to zero-shot `ppocrv6_medium_rec.pt`.
3. **No overfitting:** Track `val_loss` vs. `train_loss` and confirm validation and held-out test metrics align across all 10 fields.
