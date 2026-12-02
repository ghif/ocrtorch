"""Prepare 10-field (first 3 fields + 7 Tier 1 health indicators) JSONL manifests for Buku KIA page 3."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import re

from PIL import Image

from ocrtorch.data.dataset import load_character_table
from scripts.prepare_bukukia_page3 import (
    FIELDS as BASE_FIELDS,
    collect_split_rows,
    load_split_assignments,
    stratified_task_split,
    write_jsonl,
)

TIER1_FIELDS = (
    "weight",
    "lila",
    "fe_tablets",
    "uterine_height",
    "fetal_heartbeat",
    "tetanus",
    "height",
)
ALL_FIELDS = BASE_FIELDS + TIER1_FIELDS

PLACEHOLDERS = frozenset({"", "-", "--", "---", "null", "none", "n/a", "na", ".", "1"})
EXCLUDED_SYMBOLS = ("↑", "↓", "⑤", "\u0332")

ALL_PAGES_3FIELD_MAP = {
    "tanggal_periksa": "dates",
    "tekanan_darah": "blood_pressure",
    "tes_lab_hemoglobin_hb": "hemoglobin",
}


def _build_segment_to_field() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for s in (4, 23, 39, 55, 73):
        mapping[f"bukukia2023_page1_segment{s}"] = "weight"
    mapping["bukukia2023_page1_segment5"] = "height"
    for s in (6, 24, 40, 56, 74):
        mapping[f"bukukia2023_page1_segment{s}"] = "lila"
    for s in (8, 26, 42, 58, 76, 99):
        mapping[f"bukukia2023_page1_segment{s}"] = "uterine_height"
    for s in (9, 27, 43, 59, 77, 80, 100):
        mapping[f"bukukia2023_page1_segment{s}"] = "fetal_heartbeat"
    for s in (10, 28, 44):
        mapping[f"bukukia2023_page1_segment{s}"] = "tetanus"
    for s in (13, 31, 47, 63, 65, 82, 84, 104):
        mapping[f"bukukia2023_page1_segment{s}"] = "fe_tablets"

    for s in (3, 22, 38, 54, 72, 91):
        mapping[f"bukukia2024_page96_segment{s}"] = "weight"
    mapping["bukukia2024_page96_segment4"] = "height"
    for s in (5, 23, 39, 55, 73, 92):
        mapping[f"bukukia2024_page96_segment{s}"] = "lila"
    for s in (7, 25, 41, 57, 75, 94):
        mapping[f"bukukia2024_page96_segment{s}"] = "uterine_height"
    for s in (8, 26, 42, 58, 76, 95):
        mapping[f"bukukia2024_page96_segment{s}"] = "fetal_heartbeat"
    for s in (9, 27, 43, 59, 77, 96):
        mapping[f"bukukia2024_page96_segment{s}"] = "tetanus"
    for s in (12, 30, 46, 62, 80, 99, 101):
        mapping[f"bukukia2024_page96_segment{s}"] = "fe_tablets"
    return mapping


SEGMENT_TO_FIELD = _build_segment_to_field()


def clean_label(text: str, allowed_chars: set[str] | None = None) -> tuple[str | None, str | None]:
    """Normalize typos and filter placeholders, ditto/symbol-only rows, and OOV targets."""
    val = " ".join(text.strip().split())
    if val.lower() in PLACEHOLDERS:
        return None, "placeholder"
    if any(sym in val for sym in EXCLUDED_SYMBOLS):
        return None, "excluded_symbol"
    # Normalize obvious character typos (Cyrillic B/T, subscript 2)
    val = val.replace("\u0412", "B").replace("\u0422", "T").replace("\u2082", "2")
    if allowed_chars is not None:
        if any(ch not in allowed_chars for ch in val):
            return None, "oov_char"
    return val, None


def crop_annotations_tier1(
    annotations_path: Path,
    images_dir: Path,
    crops_out_dir: Path,
    assignments: dict[str, dict[str, str]],
    allowed_chars: set[str] | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]], Counter]:
    """Crop Tier 1 boxes from labeled_dataset/page3/annotations.json and assign train_val/test."""
    tasks = json.loads(annotations_path.read_text(encoding="utf-8"))
    train_val_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []
    stats: Counter = Counter()

    for task in tasks:
        tid = str(task.get("task_id", "")).strip()
        meta = assignments.get(tid)
        if meta is None:
            stats["ann_unassigned_task"] += 1
            continue

        rel_img = task.get("image", "")
        img_path = images_dir / Path(rel_img).name
        if not img_path.is_file():
            stats["ann_missing_image"] += 1
            continue

        # Pre-filter boxes before opening image
        candidate_boxes: list[tuple[int, dict, str, str]] = []
        for idx, box in enumerate(task.get("boxes", [])):
            field = SEGMENT_TO_FIELD.get(box.get("label", ""))
            if field is None:
                continue
            cleaned, reason = clean_label(box.get("text") or "", allowed_chars=allowed_chars)
            if cleaned is None:
                stats[f"ann_drop_{reason}"] += 1
                continue
            candidate_boxes.append((idx, box, field, cleaned))

        if not candidate_boxes:
            continue

        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            img_w, img_h = im_rgb.size
            pad = max(1, int(round(8.0 * max(img_w / 2480.0, img_h / 3509.0))))

            for idx, box, field, cleaned in candidate_boxes:
                x = int(box["x"])
                y = int(box["y"])
                w = int(box["w"])
                h = int(box["h"])
                if w <= 0 or h <= 0:
                    stats["ann_drop_empty_box"] += 1
                    continue
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(img_w, x + w + pad)
                y2 = min(img_h, y + h + pad)
                if x2 <= x1 or y2 <= y1:
                    stats["ann_drop_empty_box"] += 1
                    continue

                out_path = (crops_out_dir / field / f"task{tid}_seg{idx:03d}.png").resolve()
                if not out_path.is_file():
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    im_rgb.crop((x1, y1, x2, y2)).save(out_path)

                row = {
                    "image": str(out_path),
                    "text": cleaned,
                    "field": field,
                    "task_id": tid,
                    "source_id": f"task:{tid}",
                    "template_family": meta.get("template_family", ""),
                }
                if meta["split"] == "test_set":
                    test_rows.append(row)
                else:
                    train_val_rows.append(row)
                stats["ann_kept"] += 1

    return train_val_rows, test_rows, stats


def collect_uuid_rows(
    dataset_dir: Path,
    all_pages_dir: Path | None,
    allowed_chars: set[str] | None = None,
) -> tuple[list[dict[str, str]], Counter]:
    """Collect Tier 1 UUID rows from dataset_fine_tunning/ and optional 3-field UUID rows from all_pages_page3/."""
    rows: list[dict[str, str]] = []
    stats: Counter = Counter()

    for field in TIER1_FIELDS:
        field_dir = dataset_dir / field
        labels_path = field_dir / "labels.csv"
        if not labels_path.is_file():
            continue
        with labels_path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rel_img = r["image_path"].strip()
                cleaned, reason = clean_label(r["value"], allowed_chars=allowed_chars)
                if cleaned is None:
                    stats[f"uuid_drop_{reason}"] += 1
                    continue
                img_path = (field_dir / rel_img).resolve()
                if not img_path.is_file():
                    stats["uuid_missing_image"] += 1
                    continue
                uid = rel_img.split("__")[0]
                rows.append(
                    {
                        "image": str(img_path),
                        "text": cleaned,
                        "field": field,
                        "task_id": uid,
                        "source_id": f"uuid:{uid}",
                        "template_family": "uuid_batch",
                    }
                )
                stats["uuid_tier1_kept"] += 1

    if all_pages_dir is not None and (all_pages_dir / "labels.csv").is_file():
        crops_dir = all_pages_dir / "crops"
        with (all_pages_dir / "labels.csv").open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                raw_field = r.get("field", "")
                base_field = re.sub(r"^trimester_\d+_", "", raw_field)
                base_field = re.sub(r"_kunjungan_ke_\d+$", "", base_field)
                mapped_field = ALL_PAGES_3FIELD_MAP.get(base_field)
                if mapped_field is None:
                    continue
                cleaned, reason = clean_label(r.get("value", ""), allowed_chars=allowed_chars)
                if cleaned is None:
                    stats[f"allpages_drop_{reason}"] += 1
                    continue
                img_name = Path(r["image_path"].strip()).name
                img_path = (crops_dir / img_name).resolve()
                if not img_path.is_file():
                    stats["allpages_missing_image"] += 1
                    continue
                uid = r.get("image_id", "").strip() or img_name.split("_")[1]
                rows.append(
                    {
                        "image": str(img_path),
                        "text": cleaned,
                        "field": mapped_field,
                        "task_id": uid,
                        "source_id": f"uuid:{uid}",
                        "template_family": "uuid_batch",
                    }
                )
                stats["uuid_3field_kept"] += 1

    return rows, stats


def split_uuid_rows(
    uuid_rows: list[dict[str, str]],
    test_fraction: float = 0.20,
    val_fraction: float = 0.15,
    seed: int = 140,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Deterministically split UUID-grouped rows into train, val, and test with zero UUID overlap."""
    uids = sorted({r["source_id"] for r in uuid_rows})
    rng = random.Random(seed)
    rng.shuffle(uids)

    n_test = max(1, int(round(len(uids) * test_fraction))) if len(uids) > 2 else 0
    test_uids = set(uids[:n_test])
    train_val_uids = uids[n_test:]

    n_val = max(1, int(round(len(train_val_uids) * val_fraction))) if len(train_val_uids) > 1 else 0
    val_uids = set(train_val_uids[:n_val])

    train_out = [r for r in uuid_rows if r["source_id"] not in test_uids and r["source_id"] not in val_uids]
    val_out = [r for r in uuid_rows if r["source_id"] in val_uids]
    test_out = [r for r in uuid_rows if r["source_id"] in test_uids]
    return train_out, val_out, test_out


def summarize_rows(rows: list[dict[str, str]]) -> dict:
    """Compute per-field and unique-source counts."""
    by_field: dict[str, int] = defaultdict(int)
    sources: set[str] = set()
    for r in rows:
        by_field[r["field"]] += 1
        sources.add(r["source_id"])
    return {
        "total": len(rows),
        "unique_sources": len(sources),
        "by_field": dict(sorted(by_field.items())),
    }


def prepare_tier1_manifests(
    dataset_dir: Path,
    output_dir: Path,
    annotations_path: Path | None = None,
    images_dir: Path | None = None,
    crops_out_dir: Path | None = None,
    all_pages_dir: Path | None = None,
    inference_yaml: Path | None = None,
    val_fraction: float = 0.15,
    seed: int = 140,
) -> dict:
    """Build combined 10-field train.jsonl, val.jsonl, test.jsonl, and split_metadata.json."""
    allowed_chars: set[str] | None = None
    if inference_yaml is not None and inference_yaml.is_file():
        _, char_to_id = load_character_table(inference_yaml)
        allowed_chars = set(char_to_id.keys())

    assignments = load_split_assignments(dataset_dir / "split_assignments.csv")

    # 1. Existing 3 fields from dataset_fine_tunning/{train_set,test_set}
    base_train_val = collect_split_rows(dataset_dir, "train_set", assignments)
    base_test = collect_split_rows(dataset_dir, "test_set", assignments)
    for r in base_train_val:
        r["source_id"] = f"task:{r['task_id']}"
    for r in base_test:
        r["source_id"] = f"task:{r['task_id']}"

    # 2. Tier 1 crops from labeled_dataset/page3/annotations.json
    ann_stats: Counter = Counter()
    if annotations_path is not None and annotations_path.is_file():
        assert images_dir is not None and crops_out_dir is not None
        ann_train_val, ann_test, ann_stats = crop_annotations_tier1(
            annotations_path=annotations_path,
            images_dir=images_dir,
            crops_out_dir=crops_out_dir,
            assignments=assignments,
            allowed_chars=allowed_chars,
        )
        base_train_val.extend(ann_train_val)
        base_test.extend(ann_test)

    task_train, task_val = stratified_task_split(
        base_train_val,
        assignments=assignments,
        val_fraction=val_fraction,
        seed=seed,
    )

    # 3. UUID-keyed rows (45-UUID Tier 1 + optional all_pages_page3 3-field rows)
    uuid_rows, uuid_stats = collect_uuid_rows(
        dataset_dir=dataset_dir,
        all_pages_dir=all_pages_dir,
        allowed_chars=allowed_chars,
    )
    uuid_train, uuid_val, uuid_test = split_uuid_rows(
        uuid_rows,
        test_fraction=0.20,
        val_fraction=val_fraction,
        seed=seed,
    )

    train_rows = task_train + uuid_train
    val_rows = task_val + uuid_val
    test_rows = base_test + uuid_test

    # Verify zero source_id overlap across all three splits
    train_src = {r["source_id"] for r in train_rows}
    val_src = {r["source_id"] for r in val_rows}
    test_src = {r["source_id"] for r in test_rows}
    assert not (train_src & val_src), "Source leakage between train and val!"
    assert not (train_src & test_src), "Source leakage between train and test!"
    assert not (val_src & test_src), "Source leakage between val and test!"

    write_jsonl(output_dir / "train.jsonl", train_rows)
    write_jsonl(output_dir / "val.jsonl", val_rows)
    write_jsonl(output_dir / "test.jsonl", test_rows)

    metadata = {
        "dataset": "bukukia_page3_tier1",
        "fields": list(ALL_FIELDS),
        "seed": seed,
        "val_fraction": val_fraction,
        "split_unit": "task_id + uuid",
        "cleaning_stats": {**dict(ann_stats), **dict(uuid_stats)},
        "train": summarize_rows(train_rows),
        "val": summarize_rows(val_rows),
        "test": summarize_rows(test_rows),
    }
    (output_dir / "split_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 10-field Buku KIA page 3 + Tier 1 JSONL manifests")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/manifests/bukukia_page3_tier1"))
    parser.add_argument("--annotations-json", type=Path, default=None)
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--crops-out-dir", type=Path, default=None)
    parser.add_argument("--all-pages-dir", type=Path, default=None)
    parser.add_argument("--inference-yaml", type=Path, default=Path("artifacts/inference.yml"))
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=140)
    args = parser.parse_args()

    metadata = prepare_tier1_manifests(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        annotations_path=args.annotations_json,
        images_dir=args.images_dir,
        crops_out_dir=args.crops_out_dir,
        all_pages_dir=args.all_pages_dir,
        inference_yaml=args.inference_yaml,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
