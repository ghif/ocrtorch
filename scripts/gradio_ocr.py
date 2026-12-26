"""Minimal Gradio UI for full-page PP-OCRv6 OCR on Apple Silicon MPS."""

from __future__ import annotations

import argparse
import base64
import html
import io
from pathlib import Path
from typing import Sequence

import gradio as gr
import numpy as np
from PIL import Image

from ocrtorch.cli.train import get_default_device
from ocrtorch.pipeline.engine import OCRPageResult, OCRPipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DET_CKPT = REPO_ROOT / "artifacts" / "ppocrv6_medium_det.pt"
DEFAULT_REC_CKPT = (
    REPO_ROOT
    / "artifacts"
    / "checkpoints"
    / "finetuned_colab_tpu_hybrid_bs64_20261226"
    / "best_model.pt"
)
DEFAULT_INFERENCE_YAML = (
    Path.home() / ".paddlex" / "official_models" / "PP-OCRv6_medium_rec" / "inference.yml"
)

OVERLAY_CSS = """
<style>
.ocr-stage {
  position: relative;
  display: inline-block;
  width: 100%;
  max-width: 100%;
  line-height: 0;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  overflow: visible;
  background: #0f172a;
}
.ocr-stage img {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 8px;
}
.ocr-svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}
.ocr-poly {
  fill: rgba(16, 185, 129, 0.12);
  stroke: #10b981;
  stroke-width: 2;
  vector-effect: non-scaling-stroke;
}
.ocr-hit {
  position: absolute;
  cursor: pointer;
  border-radius: 3px;
  transition: background 0.12s ease, box-shadow 0.12s ease;
}
.ocr-hit:hover {
  background: rgba(59, 130, 246, 0.22);
  box-shadow: 0 0 0 2px #3b82f6;
  z-index: 20;
}
.ocr-tip {
  position: absolute;
  left: 0;
  padding: 5px 9px;
  border-radius: 6px;
  background: rgba(15, 23, 42, 0.94);
  color: #f8fafc;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 12px;
  line-height: 1.35;
  white-space: nowrap;
  box-shadow: 0 6px 16px rgba(0, 0, 0, 0.32);
  border: 1px solid rgba(148, 163, 184, 0.35);
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.1s ease;
  z-index: 30;
}
.ocr-tip--above {
  bottom: calc(100% + 6px);
}
.ocr-tip--below {
  top: calc(100% + 6px);
}
.ocr-hit:hover .ocr-tip {
  opacity: 1;
}
</style>
"""


def build_pipeline(
    det_checkpoint: Path = DEFAULT_DET_CKPT,
    rec_checkpoint: Path = DEFAULT_REC_CKPT,
    inference_yaml: Path = DEFAULT_INFERENCE_YAML,
    device_name: str = "mps",
) -> OCRPipeline:
    """Load the PP-OCRv6 detection + recognition pipeline onto the target device."""
    device = get_default_device(device_name)
    return OCRPipeline.from_checkpoints(
        det_checkpoint=det_checkpoint,
        base_rec_checkpoint=rec_checkpoint,
        inference_yaml=inference_yaml,
        device=device,
    )


def render_hover_overlay(image: Image.Image, result: OCRPageResult) -> str:
    """Render an interactive HTML/SVG overlay showing recognized text on box hover."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    polygons: list[str] = []
    hits: list[str] = []
    for item in result.items:
        if item.box is None:
            continue
        pts = np.asarray(item.box, dtype=np.float32).reshape((-1, 2))
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        polygons.append(f'<polygon class="ocr-poly" points="{pts_str}" />')

        x1 = float(np.clip(pts[:, 0].min(), 0.0, w))
        y1 = float(np.clip(pts[:, 1].min(), 0.0, h))
        x2 = float(np.clip(pts[:, 0].max(), 0.0, w))
        y2 = float(np.clip(pts[:, 1].max(), 0.0, h))

        left_pct = (x1 / max(w, 1)) * 100.0
        top_pct = (y1 / max(h, 1)) * 100.0
        width_pct = max(((x2 - x1) / max(w, 1)) * 100.0, 1.0)
        height_pct = max(((y2 - y1) / max(h, 1)) * 100.0, 1.0)

        tip_pos_cls = "ocr-tip--below" if top_pct < 14.0 else "ocr-tip--above"
        label = html.escape(f"[{item.index}] {item.text} ({item.rec_score:.2f})")
        hits.append(
            f'<div class="ocr-hit" style="left:{left_pct:.3f}%;top:{top_pct:.3f}%;'
            f'width:{width_pct:.3f}%;height:{height_pct:.3f}%;">'
            f'<span class="ocr-tip {tip_pos_cls}">{label}</span>'
            f"</div>"
        )

    return (
        f"{OVERLAY_CSS}"
        f'<div class="ocr-stage">'
        f'<img src="data:image/png;base64,{b64}" alt="OCR detections" />'
        f'<svg class="ocr-svg" viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
        f'{"".join(polygons)}'
        f"</svg>"
        f'{"".join(hits)}'
        f"</div>"
    )


def create_app(pipeline: OCRPipeline) -> gr.Interface:
    """Create a minimal Gradio Interface with hoverable bounding-box overlays."""

    def run_ocr(image: Image.Image | None) -> tuple[str, str]:
        if image is None:
            return "", ""
        result = pipeline.process_page(image)
        return render_hover_overlay(image, result), result.full_text

    return gr.Interface(
        fn=run_ocr,
        inputs=gr.Image(type="pil", label="Upload Image"),
        outputs=[
            gr.HTML(label="Detected Bounding Boxes (Hover for Text)"),
            gr.Textbox(label="Recognized Text", lines=10),
        ],
        title="OCRtorch PP-OCRv6 (MPS)",
        description=(
            "Upload an image to run full-page PP-OCRv6 text detection and recognition "
            "on Apple Silicon MPS. Hover over any detected box to inspect its text."
        ),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--det-checkpoint", type=Path, default=DEFAULT_DET_CKPT)
    parser.add_argument("--rec-checkpoint", type=Path, default=DEFAULT_REC_CKPT)
    parser.add_argument("--inference-yaml", type=Path, default=DEFAULT_INFERENCE_YAML)
    parser.add_argument("--device", type=str, default="mps", choices=["mps", "cpu", "cuda", "tpu", "auto"])
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    pipeline = build_pipeline(
        det_checkpoint=args.det_checkpoint,
        rec_checkpoint=args.rec_checkpoint,
        inference_yaml=args.inference_yaml,
        device_name=args.device,
    )
    app = create_app(pipeline)
    app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
