"""Tests for 10-field Buku KIA page 3 + Tier 1 manifest preparation and label cleaning."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

from scripts.prepare_bukukia_tier1 import clean_label, prepare_tier1_manifests


def _write_img(path: Path, size: tuple[int, int] = (200, 100)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(255, 255, 255)).save(path)


def test_clean_label_rules():
    assert clean_label("  ") == (None, "placeholder")
    assert clean_label("-") == (None, "placeholder")
    assert clean_label("null") == (None, "placeholder")
    assert clean_label("1") == (None, "placeholder")
    assert clean_label("↑") == (None, "excluded_symbol")
    assert clean_label("⑤ 5") == (None, "excluded_symbol")
    assert clean_label("kep V\u0332 140") == (None, "excluded_symbol")
    assert clean_label("\u0412T") == ("BT", None)
    assert clean_label("TT\u2082") == ("TT2", None)
    assert clean_label("42,8 kg") == ("42,8 kg", None)
    assert clean_label("abc", allowed_chars={"a", "b"}) == (None, "oov_char")


def test_prepare_tier1_manifests_no_leakage(tmp_path):
    ds_dir = tmp_path / "dataset_fine_tunning"
    ds_dir.mkdir()

    # 5 train tasks + 1 test task
    assignments = []
    for i in range(1, 6):
        assignments.append({
            "task_id": str(1000 + i),
            "split": "train_set",
            "template_family": "bukukia2024_page96",
            "has_hemoglobin": "True" if i == 1 else "False",
        })
    assignments.append({
        "task_id": "1006",
        "split": "test_set",
        "template_family": "bukukia2024_page96",
        "has_hemoglobin": "False",
    })
    with (ds_dir / "split_assignments.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task_id", "split", "template_family", "has_hemoglobin"])
        w.writeheader()
        w.writerows(assignments)

    for split_name, tids in (("train_set", range(1001, 1006)), ("test_set", [1006])):
        for field in ("dates", "blood_pressure", "hemoglobin"):
            rows = []
            for tid in tids:
                fname = f"task{tid}_box000.png"
                _write_img(ds_dir / split_name / field / fname, (64, 24))
                rows.append({"image_path": fname, "value": "12/05/25"})
            with (ds_dir / split_name / field / "labels.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["image_path", "value"])
                w.writeheader()
                w.writerows(rows)

    # Tier 1 UUID batch (5 UUIDs)
    for uid_idx in range(1, 6):
        uid = f"00000000-0000-0000-0000-00000000000{uid_idx}"
        fname = f"{uid}__trimester_1_berat_badan_kunjungan_ke_1.png"
        _write_img(ds_dir / "weight" / fname, (64, 24))
        mode = "w" if uid_idx == 1 else "a"
        with (ds_dir / "weight" / "labels.csv").open(mode, encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image_path", "value"])
            if uid_idx == 1:
                w.writeheader()
            w.writerow({"image_path": fname, "value": "55 kg"})

    # annotations.json Tier 1 crop
    img_dir = tmp_path / "images"
    _write_img(img_dir / "page3_1001.png", (400, 400))
    ann_path = tmp_path / "annotations.json"
    ann_path.write_text(
        json.dumps([
            {
                "task_id": 1001,
                "image": "images/page3_1001.png",
                "boxes": [
                    {"label": "bukukia2024_page96_segment3", "text": "48,5 kg", "x": 10, "y": 10, "w": 50, "h": 20},
                    {"label": "bukukia2024_page96_segment7", "text": "\u0412T", "x": 10, "y": 40, "w": 50, "h": 20},
                    {"label": "bukukia2024_page96_segment9", "text": "1", "x": 10, "y": 70, "w": 50, "h": 20},
                ],
            }
        ]),
        encoding="utf-8",
    )

    out_dir = tmp_path / "manifests"
    meta = prepare_tier1_manifests(
        dataset_dir=ds_dir,
        output_dir=out_dir,
        annotations_path=ann_path,
        images_dir=img_dir,
        crops_out_dir=tmp_path / "ann_crops",
        inference_yaml=None,
        val_fraction=0.2,
        seed=140,
    )
    assert meta["train"]["total"] > 0
    assert meta["val"]["total"] > 0
    assert meta["test"]["total"] > 0

    train_srcs = {json.loads(l)["source_id"] for l in (out_dir / "train.jsonl").read_text().splitlines()}
    val_srcs = {json.loads(l)["source_id"] for l in (out_dir / "val.jsonl").read_text().splitlines()}
    test_srcs = {json.loads(l)["source_id"] for l in (out_dir / "test.jsonl").read_text().splitlines()}
    assert not (train_srcs & val_srcs)
    assert not (train_srcs & test_srcs)
    assert not (val_srcs & test_srcs)
