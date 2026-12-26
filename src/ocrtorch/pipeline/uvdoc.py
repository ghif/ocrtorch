"""Optional PaddleX UVDoc document dewarping preprocessor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

DEFAULT_UVDOC_DIR = Path.home() / ".paddlex" / "official_models" / "UVDoc"


class UVDocPreprocessor:
    """Lazy wrapper around PaddleX UVDoc for curved page dewarping."""

    def __init__(self, model_dir: Path | str | None = None):
        resolved_dir = Path(model_dir) if model_dir is not None else DEFAULT_UVDOC_DIR
        self.model_dir = resolved_dir if resolved_dir.is_dir() else None
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from paddlex import create_model
            except ImportError as exc:
                raise RuntimeError(
                    "PaddleX ('paddlex') is required for UVDoc dewarping. "
                    "Install paddlex or run without --uvdoc."
                ) from exc
            kwargs: dict[str, Any] = {"model_name": "UVDoc"}
            if self.model_dir is not None:
                kwargs["model_dir"] = str(self.model_dir)
            self._model = create_model(**kwargs)
        return self._model

    def dewarp(self, image_input: Image.Image | np.ndarray) -> np.ndarray:
        """Dewarp a document page image and return an RGB uint8 numpy array."""
        if isinstance(image_input, Image.Image):
            rgb_np = np.array(image_input.convert("RGB"))
        else:
            rgb_np = image_input if image_input.ndim == 3 else cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)

        # PaddleX ReadImage treats numpy arrays as BGR
        bgr_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        model = self._get_model()
        results = list(model.predict(bgr_np))
        if not results or "doctr_img" not in results[0]:
            raise RuntimeError("UVDoc did not return a 'doctr_img' output.")
        dewarped_bgr = np.asarray(results[0]["doctr_img"], dtype=np.uint8)
        return cv2.cvtColor(dewarped_bgr, cv2.COLOR_BGR2RGB)
