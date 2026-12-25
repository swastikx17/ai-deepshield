"""Lightweight offline smoke test for the cached Swin Transformer detector.

Strictly avoids downloading model weights or datasets: skips gracefully if
`Organika/sdxl-detector` is not already cached locally.
"""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["DEEPSHIELD_SKIP_WARMUP"] = "1"

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _make_deterministic_image(size: tuple[int, int] = (256, 256)) -> Image.Image:
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.clip((xx * 220) // w, 0, 255)
    g = np.clip((yy * 200) // h, 0, 255)
    b = np.where((xx - w // 2) ** 2 + (yy - h // 2) ** 2 < (min(w, h) // 4) ** 2, 220, 75)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _model_is_cached(model_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:
        return False
    cfg = try_to_load_from_cache(repo_id=model_id, filename="config.json")
    return isinstance(cfg, str) and Path(cfg).exists()


class TestCachedSwinDetectorSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model_id = "Organika/sdxl-detector"
        if not _model_is_cached(cls.model_id):
            raise unittest.SkipTest(
                f"Cached weights for '{cls.model_id}' not found locally; skipping offline smoke test."
            )

        from transformers import AutoImageProcessor, AutoModelForImageClassification
        from detector import DeepShieldDetector

        cls.detector = DeepShieldDetector(model_id=cls.model_id)
        try:
            processor = AutoImageProcessor.from_pretrained(cls.model_id, local_files_only=True)
            model = AutoModelForImageClassification.from_pretrained(
                cls.model_id, local_files_only=True
            )
        except Exception as exc:
            raise unittest.SkipTest(f"Could not load cached Swin weights offline: {exc}")

        model.to(cls.detector.device)
        model.eval()
        cls.detector.processor = processor
        cls.detector.model = model
        cls.detector.active_model_id = cls.model_id
        cls.detector.status = "ready"

    def test_cached_swin_logits_are_deterministic_and_finite(self) -> None:
        img = _make_deterministic_image((256, 256))
        logits_1 = self.detector.predict_logits(img)
        logits_2 = self.detector.predict_logits(img)

        self.assertEqual(len(logits_1), 2)
        self.assertTrue(all(math.isfinite(x) for x in logits_1))
        for a, b in zip(logits_1, logits_2):
            self.assertAlmostEqual(a, b, places=4)

    def test_cached_swin_full_analyze_pipeline(self) -> None:
        img = _make_deterministic_image((256, 256))
        result = self.detector.analyze(img)

        self.assertIn(result["verdict"], {"REAL", "AI-GENERATED", "UNCERTAIN"})
        self.assertAlmostEqual(
            result["ai_probability"] + result["real_probability"],
            100.0,
            delta=0.2,
        )
        self.assertIn("calibration", result)
        self.assertIn("NOT proof", result["explanation"]["note"])
        for key in ("gradcam_image", "heatmap_image", "ela_image", "fft_image"):
            self.assertIsInstance(result[key], Image.Image)
            self.assertEqual(result[key].mode, "RGB")


if __name__ == "__main__":
    unittest.main()
