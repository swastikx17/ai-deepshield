"""Tests for reproducible dataset preparation, split integrity, manifest, and FPR/FNR."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from evaluate_model import _compute_classification_metrics, evaluate
from prepare_dataset import BACKEND_DATA_DIR, MANIFEST_FIELDS, prepare_dataset


def _make_distinct_image(idx: int, size: tuple[int, int] = (128, 128)) -> Image.Image:
    """Create visually distinct deterministic spatial patterns (distinct 64-bit aHashes)."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    # Use a deterministic PRNG per index so coarse 8x8 block intensities differ strongly
    rng = np.random.default_rng(1000 + idx)
    grid = rng.integers(10, 245, size=(8, 8, 3), dtype=np.uint8)
    small = Image.fromarray(grid, mode="RGB")
    big = small.resize((w, h), Image.Resampling.NEAREST)
    arr = np.asarray(big, dtype=np.int16)
    # Add subtle deterministic coordinate tint so PNGs differ pixel-wise
    arr[:, :, 0] = np.clip(arr[:, :, 0] + (xx % 9) - 4, 0, 255)
    arr[:, :, 1] = np.clip(arr[:, :, 1] + (yy % 9) - 4, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def _make_scene_image(size: tuple[int, int] = (256, 256)) -> Image.Image:
    """Smooth scene whose JPEG recompression stays inside the near-duplicate threshold."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.clip((xx * 220) // w, 0, 255)
    g = np.clip((yy * 200) // h, 0, 255)
    b = np.where((xx - w // 2) ** 2 + (yy - h // 2) ** 2 < (min(w, h) // 4) ** 2, 240, 60)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_assignment(root: Path) -> list[tuple[str, str, str, str]]:
    with (root / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return sorted((row["sha256"], row["split"], row["label"], row["generator"]) for row in rows)


class _StubDetector:
    model_id = "stub/eval"
    active_model_id = "stub/eval"
    ai_idx = 0
    real_idx = 1

    def load(self) -> None:
        return None

    def get_info(self) -> dict:
        return {"architecture": "STUB", "device": "cpu", "status": "ready"}

    def predict_logits(self, image: Image.Image) -> list[float]:
        # Mean intensity > 127 => AI logit > 0
        m = float(np.asarray(image.convert("RGB")).mean())
        return [(m - 127.0) / 10.0, -(m - 127.0) / 10.0]


class TestPrepareDatasetPipeline(unittest.TestCase):
    def test_val_test_only_preserves_generators_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            out = root / "prepared"

            for i in range(6):
                p = raw / "real" / f"r_{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                _make_distinct_image(i).save(p, format="PNG")
            for i in range(6):
                p = raw / "fake" / "sdxl" / f"s_{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                _make_distinct_image(100 + i).save(p, format="PNG")
            for i in range(6):
                p = raw / "fake" / "midjourney" / f"m_{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                _make_distinct_image(200 + i).save(p, format="PNG")

            report = prepare_dataset(
                input_dir=raw,
                output_dir=out,
                source_name="Defactify-Subset",
                license_name="CC BY 4.0",
                train_ratio=0.0,
                val_ratio=0.33,
                test_ratio=0.67,
                seed=42,
            )

            # Eval-only mode should NOT create train/
            self.assertFalse((out / "splits" / "train").exists())
            self.assertTrue((out / "splits" / "val").exists())
            self.assertTrue((out / "splits" / "test").exists())

            self.assertEqual(report["kept_unique_images"], 18)
            self.assertEqual(report["disjointness_check"]["cross_split_exact_overlap"], 0)
            self.assertEqual(report["disjointness_check"]["cross_split_near_overlap"], 0)
            self.assertIn("sdxl", report["split_generator_counts"]["test"])
            self.assertIn("midjourney", report["split_generator_counts"]["test"])

            # Verify manifest.csv fields & provenance
            with (out / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(list(rows[0].keys()), MANIFEST_FIELDS)
            self.assertEqual(len(rows), 18)
            self.assertTrue(all(r["source"] == "Defactify-Subset" for r in rows))
            self.assertTrue(all(r["license"] == "CC BY 4.0" for r in rows))

            # Verify evaluate_model auto-detects sibling manifest.csv and attaches provenance
            eval_report = evaluate(
                data_dir=out / "splits" / "test",
                val_dir=out / "splits" / "val",
                run_robustness=False,
                output_path=root / "metrics.json",
                detector_override=_StubDetector(),
            )
            self.assertIsNotNone(eval_report["dataset_provenance"])
            self.assertEqual(eval_report["dataset_provenance"]["sources"], ["Defactify-Subset"])
            self.assertEqual(eval_report["dataset_provenance"]["licenses"], ["CC BY 4.0"])
            self.assertIn("false_positive_rate", eval_report["metrics"])
            self.assertIn("false_negative_rate", eval_report["metrics"])

    def test_full_train_val_test_and_near_duplicate_clustering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            out = root / "prepared"

            for i in range(10):
                p = raw / "real" / f"r_{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                _make_distinct_image(300 + i).save(p, format="PNG")
            for i in range(10):
                p = raw / "fake" / "flux" / f"f_{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                _make_distinct_image(400 + i).save(p, format="PNG")

            # Add exact duplicate + JPEG-recompressed + resized copy of real/r_0.png
            orig = _make_distinct_image(300)
            orig.save(raw / "real" / "r_0_exact.png", format="PNG")
            orig.save(raw / "real" / "r_0_jpeg.jpg", format="JPEG", quality=55)
            orig.resize((64, 64), Image.Resampling.BILINEAR).save(
                raw / "real" / "r_0_resized.jpg", format="JPEG", quality=70
            )

            # Add exact cross-class conflict (identical bytes in both real/ and fake/)
            conflict_img = _make_distinct_image(999)
            conflict_img.save(raw / "real" / "conflict.png", format="PNG")
            conflict_img.save(raw / "fake" / "flux" / "conflict.png", format="PNG")

            report = prepare_dataset(
                input_dir=raw,
                output_dir=out,
                source_name="UnitTest",
                license_name="MIT",
                train_ratio=0.6,
                val_ratio=0.2,
                test_ratio=0.2,
                seed=7,
            )

            self.assertEqual(set(report["split_counts"].keys()), {"train", "val", "test"})
            self.assertEqual(report["dropped_cross_class_exact_duplicates"], 2)
            self.assertEqual(report["dropped_within_class_exact_duplicates"], 1)
            # All near-duplicate copies MUST stay in the same split -> zero cross-split leakage
            self.assertEqual(report["disjointness_check"]["cross_split_exact_overlap"], 0)
            self.assertEqual(report["disjointness_check"]["cross_split_near_overlap"], 0)

    def test_refuses_to_write_inside_backend_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            (raw / "real").mkdir(parents=True)
            (raw / "fake").mkdir(parents=True)
            _make_distinct_image(1).save(raw / "real" / "a.png")
            _make_distinct_image(2).save(raw / "fake" / "b.png")

            with self.assertRaises(ValueError):
                prepare_dataset(raw, BACKEND_DATA_DIR / "should_fail")

    def test_drops_entire_mixed_label_near_duplicate_cluster(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            out = root / "prepared"

            for i in range(4):
                p = raw / "real" / f"r_{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                _make_distinct_image(700 + i).save(p, format="PNG")
            for i in range(4):
                p = raw / "fake" / "sdxl" / f"s_{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                _make_distinct_image(800 + i).save(p, format="PNG")

            # Same picture stored as a real PNG and a recompressed AI JPEG.
            conflict = _make_scene_image()
            real_conflict = raw / "real" / "scene.png"
            fake_conflict = raw / "fake" / "sdxl" / "scene_q55.jpg"
            conflict.save(real_conflict, format="PNG")
            conflict.save(fake_conflict, format="JPEG", quality=55)
            conflict_shas = {_sha256(real_conflict), _sha256(fake_conflict)}

            report = prepare_dataset(
                input_dir=raw,
                output_dir=out,
                source_name="UnitTest",
                license_name="MIT",
                train_ratio=0.0,
                val_ratio=0.5,
                test_ratio=0.5,
                seed=3,
            )

            self.assertGreaterEqual(report["cross_class_near_duplicate_clusters"], 1)
            self.assertGreaterEqual(report["dropped_cross_class_near_duplicate_images"], 2)
            self.assertEqual(report["kept_unique_images"], 8)
            saved = json.loads((out / "dataset_integrity.json").read_text(encoding="utf-8"))
            self.assertEqual(
                saved["dropped_cross_class_near_duplicate_images"],
                report["dropped_cross_class_near_duplicate_images"],
            )

            with (out / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            manifest_shas = {row["sha256"] for row in rows}
            self.assertTrue(conflict_shas.isdisjoint(manifest_shas))

    def test_same_seed_reproduces_split_assignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            for i in range(8):
                real_path = raw / "real" / f"r_{i}.png"
                fake_path = raw / "fake" / "flux" / f"f_{i}.png"
                real_path.parent.mkdir(parents=True, exist_ok=True)
                fake_path.parent.mkdir(parents=True, exist_ok=True)
                _make_distinct_image(900 + i).save(real_path, format="PNG")
                _make_distinct_image(1000 + i).save(fake_path, format="PNG")

            first = prepare_dataset(
                input_dir=raw,
                output_dir=root / "run_a",
                source_name="UnitTest",
                license_name="MIT",
                train_ratio=0.5,
                val_ratio=0.25,
                test_ratio=0.25,
                seed=21,
            )
            second = prepare_dataset(
                input_dir=raw,
                output_dir=root / "run_b",
                source_name="UnitTest",
                license_name="MIT",
                train_ratio=0.5,
                val_ratio=0.25,
                test_ratio=0.25,
                seed=21,
            )

            self.assertEqual(_manifest_assignment(root / "run_a"), _manifest_assignment(root / "run_b"))
            self.assertEqual(first["split_counts"], second["split_counts"])

    def test_fpr_and_fnr_exact_values(self) -> None:
        # 4 real (0): probs [0.1, 0.2, 0.3, 0.8] -> TN=3, FP=1 -> FPR = 25.0%
        # 5 fake (1): probs [0.9, 0.7, 0.6, 0.4, 0.2] -> TP=3, FN=2 -> FNR = 40.0%
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.7, 0.6, 0.4, 0.2])
        res = _compute_classification_metrics(y_true, y_prob)
        self.assertEqual(res["confusion_matrix"]["tn"], 3)
        self.assertEqual(res["confusion_matrix"]["fp"], 1)
        self.assertEqual(res["confusion_matrix"]["tp"], 3)
        self.assertEqual(res["confusion_matrix"]["fn"], 2)
        self.assertAlmostEqual(res["metrics"]["false_positive_rate"], 25.0, places=2)
        self.assertAlmostEqual(res["metrics"]["false_negative_rate"], 40.0, places=2)


if __name__ == "__main__":
    unittest.main()
