"""CLI for running the PP-OCRv6 detection + routed recognition pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from PIL import Image

from ocrtorch.cli.train import get_default_device
from ocrtorch.pipeline.engine import PAGE3_TARGET_FIELDS, OCRPipeline, RoutedOCRRecognizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run PP-OCRv6 end-to-end or crop-level OCR")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--image", type=Path, help="Input full-page image or single crop image")
    source_group.add_argument("--input-dir", type=Path, help="Directory of page images for batch inference")
    parser.add_argument("--inference-yaml", type=Path, required=True, help="Path to Paddle inference.yml")
    parser.add_argument(
        "--det-checkpoint",
        type=Path,
        default=Path("artifacts/ppocrv6_medium_det.pt"),
        help="Path to PP-OCRv6 detection .pt checkpoint",
    )
    parser.add_argument(
        "--rec-checkpoint",
        type=Path,
        default=Path("artifacts/ppocrv6_medium_rec.pt"),
        help="Path to pretrained base recognition .pt checkpoint",
    )
    parser.add_argument(
        "--page3-checkpoint",
        type=Path,
        default=None,
        help="Optional fine-tuned recognition .pt checkpoint for page3 target fields",
    )
    parser.add_argument("--page-id", type=str, default=None, help="Page identifier (e.g. 'page3')")
    parser.add_argument(
        "--field",
        type=str,
        default=None,
        help="Field name for --crop-only mode (e.g. 'dates', 'blood_pressure', 'hemoglobin')",
    )
    parser.add_argument(
        "--crop-only",
        action="store_true",
        help="Skip detection and run recognition directly on --image as a single crop",
    )
    parser.add_argument(
        "--roi-json",
        type=Path,
        default=None,
        help="Optional JSON mapping field names to normalized [x1, y1, x2, y2] ROI boxes",
    )
    parser.add_argument(
        "--route-all-page3",
        action="store_true",
        help="Route all detected boxes on page3 to --page3-checkpoint when --roi-json is omitted",
    )
    parser.add_argument(
        "--target-fields",
        type=str,
        default=None,
        help="Comma-separated page3 target field names (defaults to all 10 page3 + tier1 fields)",
    )
    parser.add_argument(
        "--uvdoc",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable PaddleX UVDoc document dewarping before text detection",
    )
    parser.add_argument(
        "--uvdoc-model-dir",
        type=Path,
        default=None,
        help="Optional local UVDoc model directory (defaults to ~/.paddlex/official_models/UVDoc)",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "tpu", "mps", "cpu", "cuda"])
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save JSON predictions")
    return parser


def _parse_target_fields(raw: str | None) -> frozenset[str]:
    if not raw:
        return PAGE3_TARGET_FIELDS
    return frozenset(part.strip() for part in raw.split(",") if part.strip())


def _format_page_result(result, image_path: Path | None = None) -> dict:
    payload = {
        "mode": "full_page",
        "page_id": result.page_id,
        "t_uvdoc_ms": round(result.t_uvdoc_ms, 2),
        "t_det_ms": round(result.t_det_ms, 2),
        "t_rec_ms": round(result.t_rec_ms, 2),
        "t_total_ms": round(result.t_total_ms, 2),
        "full_text": result.full_text,
        "items": [
            {
                "index": it.index,
                "box": it.box.tolist() if it.box is not None else None,
                "det_score": round(it.det_score, 4),
                "text": it.text,
                "rec_score": round(it.rec_score, 4),
                "field": it.field,
                "model_route": it.model_route,
            }
            for it in result.items
        ],
    }
    if image_path is not None:
        payload["image"] = str(image_path)
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = get_default_device(args.device)
    target_fields = _parse_target_fields(args.target_fields)

    if args.crop_only:
        if args.image is None:
            raise ValueError("--crop-only requires --image")
        with Image.open(args.image) as im:
            pil_img = im.convert("RGB")
        recognizer = RoutedOCRRecognizer.from_checkpoints(
            base_checkpoint=args.rec_checkpoint,
            inference_yaml=args.inference_yaml,
            device=device,
            page3_checkpoint=args.page3_checkpoint,
            target_fields=target_fields,
        )
        texts, scores, routes = recognizer.recognize_crops(
            [pil_img],
            page_id=args.page_id,
            fields=[args.field],
        )
        payload = {
            "mode": "crop_only",
            "page_id": args.page_id,
            "field": args.field,
            "text": texts[0],
            "rec_score": scores[0],
            "model_route": routes[0],
        }
    else:
        roi_config = json.loads(args.roi_json.read_text(encoding="utf-8")) if args.roi_json else None
        pipeline = OCRPipeline.from_checkpoints(
            det_checkpoint=args.det_checkpoint,
            base_rec_checkpoint=args.rec_checkpoint,
            inference_yaml=args.inference_yaml,
            page3_rec_checkpoint=args.page3_checkpoint,
            device=device,
            target_fields=target_fields,
            use_uvdoc=args.uvdoc,
            uvdoc_model_dir=args.uvdoc_model_dir,
        )
        if args.input_dir is not None:
            image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
            image_paths = sorted(
                p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in image_exts
            )
            page_results = []
            for img_path in image_paths:
                with Image.open(img_path) as im:
                    pil_img = im.convert("RGB")
                page_id = args.page_id or img_path.stem
                res = pipeline.process_page(
                    pil_img,
                    page_id=page_id,
                    roi_config=roi_config,
                    route_all_page3=args.route_all_page3,
                )
                page_results.append(_format_page_result(res, image_path=img_path))
            payload = {"mode": "batch", "count": len(page_results), "pages": page_results}
        else:
            with Image.open(args.image) as im:
                pil_img = im.convert("RGB")
            result = pipeline.process_page(
                pil_img,
                page_id=args.page_id,
                roi_config=roi_config,
                route_all_page3=args.route_all_page3,
            )
            payload = _format_page_result(result)

    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
