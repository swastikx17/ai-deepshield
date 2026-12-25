"""Unit and integration tests for DeepShield calibration, robustness, and evaluation.

Run with:
    python -m unittest discover -s DeepShield/tests -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from calibration import (
    classify_probability,
    compute_brier_score,
    compute_ece,
    compute_log_loss,
    evaluate_uncertainty_bands,
    fit_temperature,
    load_calibration_config,
    softmax_with_temperature,
    summarize_calibration,
)
from evaluate_model import TRANSFORMS, check_dataset_integrity, evaluate


class _DeterministicFakeDetector:
    """Mock detector returning deterministic logits for pipeline tests (not real accuracy)."""

    model_id = "mock/test-detector"
    active_model_id = "mock/test-detector"
    ai_idx = 0
    real_idx = 1

    def load(self) -> None:
        return None

    def get_info(self) -> dict:
        return {"architecture": "MOCK", "device": "cpu", "status": "ready"}

    def predict_logits(self, image: Image.Image) -> list[float]:
        # Brighter average red channel predicts higher AI logit (deterministic test fixture only)
        mean_r = float(np.asarray(image.convert("RGB"))[:, :, 0].mean())
        ai_logit = (mean_r - 127.0) / 18.0
        real_logit = -ai_logit
        return [ai_logit, real_logit]


def _make_structured_pattern(kind: str, size: tuple[int, int] = (256, 256)) -> Image.Image:
    """Create distinct deterministic spatial patterns for perceptual-hash testing."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == "scene_a":
        # Smooth diagonal gradient + central bright disk + horizontal stripe
        r = np.clip((xx * 220) // w, 0, 255)
        g = np.clip((yy * 200) // h, 0, 255)
        b = np.where((xx - w // 2) ** 2 + (yy - h // 2) ** 2 < (min(w, h) // 4) ** 2, 240, 60)
        b[h // 5 : h // 5 + 24, :] = 200
    elif kind == "scene_b":
        # Orthogonal high-contrast quadrant blocks (maximally distinct aHash from scene_a)
        r = np.where(((xx // 64) + (yy // 64)) % 2 == 0, 240, 20)
        g = np.where(yy < h // 2, 30, 220)
        b = np.where(xx < w // 2, 230, 25)
    else:
        r = np.where(xx < w // 2, 220, 30)
        g = np.where((xx - w // 3) ** 2 + (yy - h // 3) ** 2 < 45 ** 2, 245, 40)
        b = np.clip(255 - (yy * 220) // h, 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _save_solid_png(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (96, 96)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = rgb
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


class TestCalibrationMath(unittest.TestCase):
    def test_softmax_temperature_smooths_logits(self) -> None:
        logits = np.array([[4.0, 0.0]])
        raw = softmax_with_temperature(logits, 1.0)[0, 0]
        smooth = softmax_with_temperature(logits, 3.0)[0, 0]
        self.assertGreater(raw, smooth)
        self.assertGreater(smooth, 0.5)

    def test_temperature_fitting_improves_overconfident_nll(self) -> None:
        # Deliberately overconfident logits with 20% label flips
        rng = np.random.default_rng(7)
        y = np.array([0] * 50 + [1] * 50)
        raw_logits = np.zeros((100, 2), dtype=np.float64)
        for i, label in enumerate(y):
            noisy = label if rng.random() > 0.2 else 1 - label
            if noisy == 1:
                raw_logits[i] = [6.0, -6.0]  # ai_idx=0, real_idx=1
            else:
                raw_logits[i] = [-6.0, 6.0]

        t = fit_temperature(raw_logits, y, ai_idx=0, real_idx=1)
        self.assertGreater(t, 1.5)

        p_raw = softmax_with_temperature(raw_logits, 1.0)[:, 0]
        p_cal = softmax_with_temperature(raw_logits, t)[:, 0]
        self.assertLess(compute_log_loss(y, p_cal), compute_log_loss(y, p_raw))
        ece_raw, _ = compute_ece(y, p_raw)
        ece_cal, _ = compute_ece(y, p_cal)
        self.assertLess(ece_cal, ece_raw)

    def test_brier_and_ece_perfect_predictions(self) -> None:
        y = [0, 0, 1, 1]
        p = [0.01, 0.02, 0.99, 0.98]
        ece, bins = compute_ece(y, p, n_bins=5)
        self.assertLess(ece, 0.03)
        self.assertLess(compute_brier_score(y, p), 0.001)
        self.assertEqual(len(bins), 5)

    def test_uncertainty_band_abstention(self) -> None:
        y = [0, 0, 1, 1, 0, 1]
        p = [0.05, 0.48, 0.95, 0.52, 0.10, 0.90]
        stats = evaluate_uncertainty_bands(y, p, low=0.35, high=0.65)
        self.assertEqual(stats["uncertain_count"], 2)
        self.assertEqual(stats["answered_count"], 4)
        self.assertEqual(stats["selective_accuracy"], 100.0)
        self.assertAlmostEqual(stats["coverage_pct"], 66.67, places=2)

    def test_classify_probability_respects_custom_bounds(self) -> None:
        self.assertEqual(classify_probability(0.50, 0.35, 0.65)[0], "UNCERTAIN")
        self.assertEqual(classify_probability(0.60, 0.35, 0.65)[0], "UNCERTAIN")
        self.assertEqual(classify_probability(0.80, 0.35, 0.65), ("AI-GENERATED", "High"))
        self.assertEqual(classify_probability(0.10, 0.35, 0.65), ("REAL", "Minimal"))

    def test_load_calibration_config_missing_file_uses_defaults(self) -> None:
        cfg = load_calibration_config(Path("nonexistent_calibration_file.json"))
        self.assertEqual(cfg.temperature, 1.0)
        self.assertEqual(cfg.source, "default_uncalibrated")
        self.assertEqual(cfg.status, "uncalibrated")
        self.assertFalse(cfg.applied)

    def test_load_calibration_rejects_out_of_range_temperature(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cal.json"
            for bad_t in (99.0, -1.0, 0.0, "NaN"):
                p.write_text(
                    json.dumps(
                        {
                            "temperature": bad_t,
                            "status": "validated",
                            "source": "validation_temperature_scaling",
                            "model_id": "Organika/sdxl-detector",
                        }
                    ),
                    encoding="utf-8",
                )
                cfg = load_calibration_config(p, expected_model_id="Organika/sdxl-detector")
                self.assertEqual(cfg.temperature, 1.0)
                self.assertEqual(cfg.source, "default_invalid_file")
                self.assertEqual(cfg.status, "invalid")
                self.assertFalse(cfg.applied)

    def test_load_calibration_rejects_non_finite_uncertainty_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cal.json"
            p.write_text(
                json.dumps(
                    {
                        "temperature": 1.8,
                        "uncertain_low": "NaN",
                        "uncertain_high": "inf",
                        "status": "validated",
                        "model_id": "Organika/sdxl-detector",
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_calibration_config(p, expected_model_id="Organika/sdxl-detector")
            self.assertEqual(cfg.temperature, 1.0)
            self.assertEqual(cfg.uncertain_low, 0.35)
            self.assertEqual(cfg.uncertain_high, 0.65)
            self.assertEqual(cfg.status, "invalid")
            self.assertFalse(cfg.applied)

    def test_load_calibration_rejects_model_id_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cal.json"
            p.write_text(
                json.dumps(
                    {
                        "temperature": 2.0,
                        "status": "validated",
                        "source": "validation_temperature_scaling",
                        "model_id": "other/model-v1",
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_calibration_config(p, expected_model_id="Organika/sdxl-detector")
            self.assertEqual(cfg.temperature, 1.0)
            self.assertEqual(cfg.status, "model_mismatch")
            self.assertFalse(cfg.applied)

    def test_load_calibration_blocks_boundary_hit_and_preliminary_unless_opted_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cal.json"
            # Boundary-saturated T=10.0 (even without status field, like legacy audit file)
            p.write_text(
                json.dumps({"temperature": 10.0, "source": "validation_temperature_scaling"}),
                encoding="utf-8",
            )
            cfg = load_calibration_config(p, expected_model_id="Organika/sdxl-detector")
            self.assertEqual(cfg.temperature, 1.0)
            self.assertEqual(cfg.status, "boundary_hit_ignored")
            self.assertFalse(cfg.applied)

            # Opt-in env allows explicit experimentation
            with patch.dict(os.environ, {"DEEPSHIELD_ALLOW_PRELIMINARY_CALIBRATION": "1"}):
                cfg_opt = load_calibration_config(p, expected_model_id="Organika/sdxl-detector")
                self.assertEqual(cfg_opt.temperature, 10.0)
                self.assertEqual(cfg_opt.status, "boundary_hit_override")
                self.assertTrue(cfg_opt.applied)

            # Explicit preliminary status ignored by default
            p.write_text(
                json.dumps(
                    {
                        "temperature": 1.6,
                        "status": "preliminary",
                        "model_id": "Organika/sdxl-detector",
                    }
                ),
                encoding="utf-8",
            )
            cfg_pre = load_calibration_config(p, expected_model_id="Organika/sdxl-detector")
            self.assertEqual(cfg_pre.temperature, 1.0)
            self.assertEqual(cfg_pre.status, "preliminary_ignored")
            self.assertFalse(cfg_pre.applied)

    def test_load_calibration_applies_validated_matching_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cal.json"
            p.write_text(
                json.dumps(
                    {
                        "temperature": 1.85,
                        "uncertain_low": 0.35,
                        "uncertain_high": 0.65,
                        "status": "validated",
                        "source": "validation_temperature_scaling",
                        "model_id": "Organika/sdxl-detector",
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_calibration_config(p, expected_model_id="Organika/sdxl-detector")
            self.assertEqual(cfg.temperature, 1.85)
            self.assertEqual(cfg.status, "validated")
            self.assertTrue(cfg.applied)

    def test_load_calibration_ignores_non_dict_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cal.json"
            p.write_text("[1, 2, 3]", encoding="utf-8")
            cfg = load_calibration_config(p, expected_model_id="Organika/sdxl-detector")
            self.assertEqual(cfg.temperature, 1.0)
            self.assertEqual(cfg.status, "invalid")
            self.assertFalse(cfg.applied)

    def test_existing_audit_calibration_file_not_auto_applied(self) -> None:
        audit_cal = BACKEND_DIR / "model" / "calibration.json"
        if not audit_cal.exists():
            self.skipTest("No local calibration.json present.")
        cfg = load_calibration_config(audit_cal, expected_model_id="Organika/sdxl-detector")
        self.assertFalse(cfg.applied)
        self.assertEqual(cfg.temperature, 1.0)
        self.assertIn(cfg.status, {"boundary_hit_ignored", "preliminary_ignored"})


class TestEvaluationPipeline(unittest.TestCase):
    def test_transforms_produce_valid_rgb_images(self) -> None:
        img = Image.fromarray(np.full((120, 100, 3), 140, dtype=np.uint8), mode="RGB")
        for name, fn in TRANSFORMS.items():
            out = fn(img)
            self.assertEqual(out.mode, "RGB", f"{name} did not return RGB")
            self.assertGreaterEqual(out.width, 16)
            self.assertGreaterEqual(out.height, 16)

    def test_evaluate_per_generator_robustness_and_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_dir = root / "test"
            val_dir = root / "val"

            # Synthetic fixture strictly for pipeline verification
            for i in range(4):
                _save_solid_png(val_dir / "real" / f"vr_{i}.png", (30 + i * 5, 80, 120))
                _save_solid_png(val_dir / "fake" / f"vf_{i}.png", (210 + i * 5, 80, 120))

                _save_solid_png(test_dir / "real" / f"tr_{i}.png", (20 + i * 8, 90, 110))
                _save_solid_png(test_dir / "fake" / "gen_alpha" / f"a_{i}.png", (200 + i * 8, 90, 110))
                _save_solid_png(test_dir / "fake" / "gen_beta" / f"b_{i}.png", (160 + i * 10, 90, 110))

            out_metrics = root / "metrics.json"
            out_cal = root / "calibration.json"

            report = evaluate(
                data_dir=test_dir,
                val_dir=val_dir,
                run_robustness=True,
                save_calibration=True,
                output_path=out_metrics,
                calibration_path=out_cal,
                detector_override=_DeterministicFakeDetector(),
            )

            self.assertTrue(out_metrics.exists())
            self.assertTrue(out_cal.exists())
            self.assertEqual(report["total_samples"], 12)
            self.assertEqual(report["calibration"]["validation"]["val_samples"], 8)
            self.assertTrue(report["calibration"]["calibrated"])
            self.assertEqual(len(report["per_generator"]), 2)
            gens = {r["generator"] for r in report["per_generator"]}
            self.assertEqual(gens, {"gen_alpha", "gen_beta"})
            self.assertEqual(len(report["robustness"]), len(TRANSFORMS))
            for row in report["robustness"]:
                self.assertIn("false_positive_rate", row)
                self.assertIn("false_negative_rate", row)
                self.assertGreaterEqual(row["false_positive_rate"], 0.0)
                self.assertLessEqual(row["false_positive_rate"], 100.0)
                self.assertGreaterEqual(row["false_negative_rate"], 0.0)
                self.assertLessEqual(row["false_negative_rate"], 100.0)
            for row in report["per_generator"]:
                expected_fnr = round((row["missed_as_real"] / row["samples"]) * 100.0, 2)
                self.assertAlmostEqual(row["false_negative_rate_pct"], expected_fnr, places=2)
            self.assertEqual(report["data_integrity"]["val_test_exact_overlap"], 0)
            self.assertIn("ece_pct", report["calibration"]["active"])
            self.assertIn("brier_score", report["calibration"]["active"])
            self.assertIn("log_loss", report["calibration"]["active"])

            saved_cal = json.loads(out_cal.read_text(encoding="utf-8"))
            self.assertEqual(saved_cal["source"], "validation_temperature_scaling")
            self.assertEqual(saved_cal["fitted_on"], "val")

    def test_evaluate_blocks_val_test_exact_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_dir = root / "test"
            val_dir = root / "val"
            _save_solid_png(test_dir / "real" / "r1.png", (40, 40, 40))
            _save_solid_png(test_dir / "fake" / "f1.png", (220, 40, 40))
            # Copy exact same file into val to simulate leakage
            _save_solid_png(val_dir / "real" / "r1.png", (40, 40, 40))
            _save_solid_png(val_dir / "fake" / "f2.png", (210, 50, 50))

            with self.assertRaises(ValueError) as ctx:
                evaluate(
                    data_dir=test_dir,
                    val_dir=val_dir,
                    run_robustness=False,
                    detector_override=_DeterministicFakeDetector(),
                )
            self.assertIn("leakage", str(ctx.exception).lower())

    def test_hamming_near_dup_detects_recompressed_and_resized_copies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_real = root / "test" / "real" / "orig.png"
            test_fake = root / "test" / "fake" / "gen.png"
            val_recomp = root / "val" / "real" / "recomp_q55.jpg"
            val_resized = root / "val" / "fake" / "resized_50.jpg"
            test_real.parent.mkdir(parents=True, exist_ok=True)
            test_fake.parent.mkdir(parents=True, exist_ok=True)
            val_recomp.parent.mkdir(parents=True, exist_ok=True)
            val_resized.parent.mkdir(parents=True, exist_ok=True)

            img_a = _make_structured_pattern("scene_a", (256, 256))
            img_b = _make_structured_pattern("scene_b", (256, 256))
            img_a.save(test_real, format="PNG")
            img_b.save(test_fake, format="PNG")

            # Recompressed JPEG Q=55 copy of img_a in val/ (different SHA-256)
            img_a.save(val_recomp, format="JPEG", quality=55)
            # Resized 50% JPEG copy of img_b in val/ (different SHA-256 and dimensions)
            img_b.resize((128, 128), Image.Resampling.BILINEAR).save(val_resized, format="JPEG", quality=70)

            integrity = check_dataset_integrity(
                real_files=[test_real],
                fake_files=[test_fake],
                val_files=[val_recomp, val_resized],
                near_dup_threshold=6,
            )
            self.assertEqual(integrity["val_test_exact_overlap"], 0)
            self.assertEqual(integrity["val_test_near_overlap"], 2)
            self.assertLessEqual(integrity["min_val_test_hamming"], 6)
            self.assertEqual(integrity["near_duplicate_cross_class"], 0)

            # strict_near_dups=True blocks evaluation on perceptual overlap
            with self.assertRaises(ValueError) as ctx:
                evaluate(
                    data_dir=root / "test",
                    val_dir=root / "val",
                    run_robustness=False,
                    strict_near_dups=True,
                    detector_override=_DeterministicFakeDetector(),
                )
            self.assertIn("near-duplicate", str(ctx.exception).lower())

    def test_hamming_near_dup_ignores_distinct_images_and_flags_cross_class(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_a = root / "real" / "a.png"
            fake_b = root / "fake" / "b.png"
            val_c = root / "val" / "c.png"
            real_a.parent.mkdir(parents=True, exist_ok=True)
            fake_b.parent.mkdir(parents=True, exist_ok=True)
            val_c.parent.mkdir(parents=True, exist_ok=True)

            img_a = _make_structured_pattern("scene_a", (256, 256))
            img_b = _make_structured_pattern("scene_b", (256, 256))
            img_c = _make_structured_pattern("scene_c", (256, 256))
            img_a.save(real_a, format="PNG")
            img_b.save(fake_b, format="PNG")
            img_c.save(val_c, format="PNG")

            clean = check_dataset_integrity([real_a], [fake_b], val_files=[val_c], near_dup_threshold=6)
            self.assertEqual(clean["near_duplicate_cross_class"], 0)
            self.assertEqual(clean["val_test_near_overlap"], 0)

            # Put a resized JPEG copy of real_a inside fake/ -> must trigger cross-class warning metric
            fake_copy = root / "fake" / "a_resized.jpg"
            img_a.resize((128, 128), Image.Resampling.BILINEAR).save(fake_copy, format="JPEG", quality=60)
            cross = check_dataset_integrity([real_a], [fake_b, fake_copy], near_dup_threshold=6)
            self.assertEqual(cross["duplicate_cross_class"], 0)
            self.assertEqual(cross["near_duplicate_cross_class"], 1)


if __name__ == "__main__":
    unittest.main()
