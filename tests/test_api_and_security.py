"""Isolated backend API, upload security, EXIF, and batch tests for DeepShield.

Uses temporary SQLite DB and media directories so user data and existing
`backend/data/` files are NEVER modified or deleted.

Run with:
    python -m unittest discover -s DeepShield/tests -v
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

os.environ["DEEPSHIELD_SKIP_WARMUP"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as ds_app
import database as ds_db


def _make_png_bytes(color: tuple[int, int, int] = (90, 130, 180), size: tuple[int, int] = (240, 180)) -> bytes:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_large_exif_jpeg_bytes() -> bytes:
    arr = np.full((1700, 1700, 3), 120, dtype=np.uint8)
    arr[200:1500, 200:1500, 0] = 200
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[271] = "TestCam"
    exif[272] = "T-100"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, exif=exif.tobytes())
    return buf.getvalue()


def _fake_analyze(image: Image.Image, gradcam_alpha: float = 0.48, exif_source: Image.Image | None = None) -> dict:
    from forensics import run_forensics

    forensics_report, ela_img, fft_img = run_forensics(
        image, exif_source=exif_source if exif_source is not None else image
    )
    rgb = image.convert("RGB")
    return {
        "verdict": "UNCERTAIN",
        "risk_level": "Moderate",
        "confidence": 52.0,
        "ai_probability": 52.0,
        "real_probability": 48.0,
        "raw_ai_probability": 52.0,
        "calibration": {
            "calibrated": False,
            "temperature": 1.0,
            "source": "default_uncalibrated",
            "raw_ai_probability": 52.0,
            "uncertain_low_pct": 35.0,
            "uncertain_high_pct": 65.0,
        },
        "model_id": "mock/api-test",
        "inference_ms": 12.3,
        "gradcam_image": rgb,
        "heatmap_image": rgb,
        "ela_image": ela_img,
        "fft_image": fft_img,
        "forensics": forensics_report,
        "explanation": {
            "summary": "Mocked test result.",
            "gradcam": {"dominant_region": "center", "high_attention_percent": 10.0, "method": "Mock-CAM"},
            "calibration": {"calibrated": False, "temperature": 1.0},
            "recommendations": ["Verify externally."],
            "note": "Probabilistic estimate only — NOT proof.",
        },
    }


class TestDeepShieldAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmp.name)
        self._orig_db = ds_db.DB_PATH
        self._orig_media = ds_app.MEDIA_DIR
        ds_db.DB_PATH = tmp_path / "test_deepshield.db"
        ds_app.MEDIA_DIR = tmp_path / "media"
        ds_app.MEDIA_DIR.mkdir(parents=True, exist_ok=True)
        ds_db.init_db()
        self.client = ds_app.app.test_client()

    def tearDown(self) -> None:
        ds_db.DB_PATH = self._orig_db
        ds_app.MEDIA_DIR = self._orig_media
        self._tmp.cleanup()

    def test_security_headers_and_health(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(r.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(r.headers.get("Referrer-Policy"), "no-referrer")
        self.assertIn("calibration", r.get_json()["model"])

    def test_path_containment_blocks_sibling_prefix(self) -> None:
        parent = Path(self._tmp.name) / "media"
        sibling = Path(self._tmp.name) / "media_evil" / "secret.jpg"
        self.assertFalse(ds_app._is_within(sibling, parent))
        self.assertTrue(ds_app._is_within(parent / "ok.jpg", parent))

    def test_upload_validation(self) -> None:
        bad_ext = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(b"nope"), "bad.exe")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_ext.status_code, 400)

        corrupt = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(b"not-an-image"), "bad.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(corrupt.status_code, 400)

        empty = self.client.post(
            "/api/analyze",
            data={"image": (io.BytesIO(b""), "empty.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(empty.status_code, 400)

    def test_history_param_validation(self) -> None:
        bad = self.client.get("/api/history?limit=abc")
        self.assertEqual(bad.status_code, 400)
        clamped = self.client.get("/api/history?limit=-5&offset=-3")
        self.assertEqual(clamped.status_code, 200)
        body = clamped.get_json()
        self.assertEqual(body["limit"], 1)
        self.assertEqual(body["offset"], 0)

    def test_exif_preserved_on_large_upload_and_calibration_returned(self) -> None:
        with patch.object(ds_app.detector, "analyze", side_effect=_fake_analyze):
            r = self.client.post(
                "/api/analyze",
                data={"image": (io.BytesIO(_make_large_exif_jpeg_bytes()), "big_photo.jpg")},
                content_type="multipart/form-data",
            )
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertTrue(data["forensics"]["exif"]["camera_signature"])
        self.assertEqual(data["forensics"]["exif"]["fields"].get("Make"), "TestCam")
        self.assertEqual(data["verdict"], "UNCERTAIN")
        self.assertIn("calibration", data)
        self.assertIn("raw_ai_probability", data)

    def test_batch_analysis_fk_and_dashboard(self) -> None:
        with patch.object(ds_app.detector, "analyze", side_effect=_fake_analyze):
            r = self.client.post(
                "/api/analyze/batch",
                data={
                    "images": [
                        (io.BytesIO(_make_png_bytes((20, 40, 80))), "a.png"),
                        (io.BytesIO(_make_png_bytes((200, 40, 80))), "b.png"),
                    ]
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(r.status_code, 200)
        payload = r.get_json()
        self.assertEqual(payload["batch"]["total_images"], 2)
        self.assertEqual(payload["batch"]["uncertain_count"], 2)

        dash = self.client.get("/api/dashboard").get_json()
        self.assertEqual(dash["analytics"]["total_scans"], 2)
        self.assertEqual(dash["analytics"]["uncertain_count"], 2)


if __name__ == "__main__":
    unittest.main()
