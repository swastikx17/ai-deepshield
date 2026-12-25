"""Reproducible evaluation, calibration, and robustness pipeline for DeepShield.

Expected test dataset layout (flat or grouped by generator under `fake/`):
    test_dir/
      real/                  # authentic photographs
      fake/
        sdxl/                # optional per-generator subfolder
        flux/
        midjourney/
        ...                  # OR images directly inside fake/

Optional held-out validation dataset (strictly separated from test_dir):
    val_dir/
      real/
      fake/

Computes:
- Accuracy, Precision, Recall, F1-Score, ROC-AUC, FPR, FNR, Confusion Matrix, per-class report
- Per-generator breakdown (detection rate, false-negative rate, avg score, accuracy metrics)
- Transformation robustness (original, jpeg_q75, jpeg_q50, resize_50pct, gaussian_blur, center_crop_80pct)
- Calibration metrics: ECE, Brier score, log loss, reliability curve bins
- Validation-only temperature scaling (when `--val-data` is provided)
- UNCERTAIN band evaluation (coverage vs selective accuracy)
- SHA-256 exact & aHash near-duplicate data-leakage checks across classes AND val/test splits

Usage:
    python evaluate_model.py --data ./test_dataset
    python evaluate_model.py --data ./test_dataset --val-data ./val_dataset --save-calibration
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageFilter
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Allow direct execution from backend/
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_UNCERTAIN_HIGH,
    DEFAULT_UNCERTAIN_LOW,
    fit_temperature,
    is_boundary_temperature,
    softmax_with_temperature,
    summarize_calibration,
    validate_uncertain_bounds,
)
from detector import DeepShieldDetector

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
OUTPUT_PATH = Path(__file__).resolve().parent / "model" / "metrics.json"

REAL_DIR_NAMES = ("real", "Real", "REAL", "human", "authentic")
FAKE_DIR_NAMES = ("fake", "Fake", "FAKE", "ai", "artificial", "generated")
DEFAULT_NEAR_DUP_HAMMING = 6


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_ahash(path: Path, hash_size: int = 8) -> int | None:
    """Compute a 64-bit average perceptual hash to detect resized/re-saved near-duplicates."""
    try:
        with Image.open(path) as img:
            gray = img.convert("L").resize((hash_size, hash_size), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.float32)
        mean = float(np.mean(arr))
        bits = (arr >= mean).flatten()
        val = 0
        for b in bits:
            val = (val << 1) | int(bool(b))
        return val
    except Exception:
        return None


def _hamming_distance(a: int, b: int) -> int:
    """Return bit-wise Hamming distance between two integer perceptual hashes."""
    return (a ^ b).bit_count()


def _count_near_matches(
    source_hashes: list[int],
    target_hashes: list[int],
    max_distance: int,
) -> tuple[int, int | None]:
    """Count hashes in `source_hashes` within Hamming distance `max_distance` of `target_hashes`.

    Returns `(matched_count, min_hamming_distance)`.
    """
    if not source_hashes or not target_hashes:
        return 0, None
    matches = 0
    best_dist: int | None = None
    for h_src in source_hashes:
        min_d = min(_hamming_distance(h_src, h_tgt) for h_tgt in target_hashes)
        if best_dist is None or min_d < best_dist:
            best_dist = min_d
        if min_d <= max_distance:
            matches += 1
    return matches, best_dist


def collect_labeled_images(
    root: Path,
    label_names: tuple[str, ...],
    group_by_subdir: bool = False,
) -> list[tuple[Path, str]]:
    """Return deduplicated list of `(path, group_name)` tuples (safe on case-insensitive FS)."""
    results: list[tuple[Path, str]] = []
    seen: set[Path] = set()
    for name in label_names:
        sub = root / name
        if not sub.exists():
            continue
        for p in sorted(sub.rglob("*")):
            if not (p.is_file() and p.suffix.lower() in VALID_EXTS):
                continue
            resolved = p.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if group_by_subdir:
                rel = p.relative_to(sub)
                group = rel.parts[0] if len(rel.parts) > 1 else "unspecified"
            else:
                group = "real"
            results.append((p, group))
    return results


def check_dataset_integrity(
    real_files: list[Path],
    fake_files: list[Path],
    val_files: list[Path] | None = None,
    near_dup_threshold: int = DEFAULT_NEAR_DUP_HAMMING,
) -> dict[str, Any]:
    """Detect exact (SHA-256) and Hamming-distance aHash near-duplicate overlaps across splits/classes."""
    threshold = max(0, int(near_dup_threshold))
    real_sha = {_file_sha256(p) for p in real_files}
    fake_sha = {_file_sha256(p) for p in fake_files}

    real_ahash = [h for h in (_compute_ahash(p) for p in real_files) if h is not None]
    fake_ahash = [h for h in (_compute_ahash(p) for p in fake_files) if h is not None]

    cross_near_count, cross_min_dist = _count_near_matches(fake_ahash, real_ahash, threshold)

    integrity: dict[str, Any] = {
        "duplicate_cross_class": len(real_sha & fake_sha),
        "duplicate_within_class": (len(real_files) - len(real_sha)) + (len(fake_files) - len(fake_sha)),
        "near_duplicate_hamming_threshold": threshold,
        "near_duplicate_cross_class": cross_near_count,
        "min_cross_class_hamming": cross_min_dist,
        "val_test_exact_overlap": 0,
        "val_test_near_overlap": 0,
        "min_val_test_hamming": None,
    }

    if val_files:
        test_sha = real_sha | fake_sha
        test_ahash = real_ahash + fake_ahash
        val_sha = {_file_sha256(p) for p in val_files}
        val_ahash = [h for h in (_compute_ahash(p) for p in val_files) if h is not None]
        val_near_count, val_min_dist = _count_near_matches(val_ahash, test_ahash, threshold)
        integrity["val_test_exact_overlap"] = len(test_sha & val_sha)
        integrity["val_test_near_overlap"] = val_near_count
        integrity["min_val_test_hamming"] = val_min_dist

    return integrity


def _apply_jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _apply_resize_50(img: Image.Image) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    return rgb.resize((max(16, w // 2), max(16, h // 2)), Image.Resampling.BILINEAR)


def _apply_blur(img: Image.Image) -> Image.Image:
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=1.5))


def _apply_center_crop_80(img: Image.Image) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    nw, nh = max(16, int(w * 0.8)), max(16, int(h * 0.8))
    left = (w - nw) // 2
    top = (h - nh) // 2
    return rgb.crop((left, top, left + nw, top + nh))


TRANSFORMS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "original": lambda im: im.convert("RGB"),
    "jpeg_q75": lambda im: _apply_jpeg(im, 75),
    "jpeg_q50": lambda im: _apply_jpeg(im, 50),
    "resize_50pct": _apply_resize_50,
    "gaussian_blur": _apply_blur,
    "center_crop_80pct": _apply_center_crop_80,
}


def _collect_logits(
    det: DeepShieldDetector,
    samples: list[tuple[Path, int, str]],
    transform_fn: Callable[[Image.Image], Image.Image] | None = None,
    log_prefix: str = "eval",
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Run forward-only inference and return `(logits, y_true, groups, skipped)`."""
    logits_list: list[list[float]] = []
    labels_list: list[int] = []
    groups_list: list[str] = []
    skipped = 0
    total = len(samples)

    for idx, (path, label, group) in enumerate(samples, start=1):
        try:
            with Image.open(path) as img:
                proc_img = transform_fn(img) if transform_fn is not None else img.convert("RGB")
                raw_logits = det.predict_logits(proc_img)
            logits_list.append(raw_logits)
            labels_list.append(label)
            groups_list.append(group)
        except Exception as exc:
            skipped += 1
            print(f"[warn] Skipping {path.name}: {exc}")

        if idx % 20 == 0 or idx == total:
            print(f"[{log_prefix}] Processed {idx}/{total} images...")

    if not logits_list:
        raise ValueError(f"[{log_prefix}] No valid images could be evaluated.")

    return (
        np.asarray(logits_list, dtype=np.float64),
        np.asarray(labels_list, dtype=np.int64),
        groups_list,
        skipped,
    )


def _compute_classification_metrics(y_true: np.ndarray, y_prob_ai: np.ndarray) -> dict[str, Any]:
    y_pred = (y_prob_ai >= 0.5).astype(np.int64)
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_true, y_prob_ai)) if len(np.unique(y_true)) == 2 else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    fpr_pct = (fp / (fp + tn)) * 100.0 if (fp + tn) > 0 else 0.0
    fnr_pct = (fn / (fn + tp)) * 100.0 if (fn + tp) > 0 else 0.0

    return {
        "metrics": {
            "accuracy": round(acc * 100.0, 2),
            "precision": round(prec * 100.0, 2),
            "recall": round(rec * 100.0, 2),
            "f1_score": round(f1 * 100.0, 2),
            "roc_auc": round(auc * 100.0, 2),
            "false_positive_rate": round(fpr_pct, 2),
            "false_negative_rate": round(fnr_pct, 2),
        },
        "confusion_matrix": {
            "labels": ["Real", "AI-Generated"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def _compute_per_generator_breakdown(
    y_true: np.ndarray,
    y_prob_ai: np.ndarray,
    groups: list[str],
) -> list[dict[str, Any]]:
    """Compute detection rate & false-negative metrics per AI generator subfolder."""
    gen_names = sorted({g for y, g in zip(y_true, groups) if y == 1})
    real_mask = y_true == 0
    rows: list[dict[str, Any]] = []

    for gen in gen_names:
        gen_mask = np.asarray([y == 1 and g == gen for y, g in zip(y_true, groups)], dtype=bool)
        count = int(np.sum(gen_mask))
        if count == 0:
            continue
        gen_probs = y_prob_ai[gen_mask]
        detected = int(np.sum(gen_probs >= 0.5))
        det_rate = (detected / count) * 100.0
        fnr = ((count - detected) / count) * 100.0
        mean_score = float(np.mean(gen_probs)) * 100.0

        # Compute F1 / accuracy against the full real negative set when available
        balanced_acc = None
        if np.any(real_mask):
            sub_y = np.concatenate([y_true[real_mask], y_true[gen_mask]])
            sub_p = np.concatenate([y_prob_ai[real_mask], gen_probs])
            sub_pred = (sub_p >= 0.5).astype(np.int64)
            fp_rate = float(np.mean(sub_pred[: int(np.sum(real_mask))] == 1))
            tn_rate = 1.0 - fp_rate
            balanced_acc = round(((tn_rate + (detected / count)) / 2.0) * 100.0, 2)

        rows.append(
            {
                "generator": gen,
                "samples": count,
                "detected_as_ai": detected,
                "missed_as_real": count - detected,
                "detection_rate_pct": round(det_rate, 2),
                "false_negative_rate_pct": round(fnr, 2),
                "mean_ai_score_pct": round(mean_score, 2),
                "balanced_accuracy_pct": balanced_acc,
            }
        )
    return rows


def _load_manifest_provenance(manifest_path: Path | None) -> dict[str, Any] | None:
    if manifest_path is None or not manifest_path.exists():
        return None
    sources: set[str] = set()
    licenses: set[str] = set()
    splits: set[str] = set()
    rows = 0
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows += 1
            if row.get("source"):
                sources.add(row["source"])
            if row.get("license"):
                licenses.add(row["license"])
            if row.get("split"):
                splits.add(row["split"])
    return {
        "manifest_file": str(manifest_path),
        "rows": rows,
        "sources": sorted(sources),
        "licenses": sorted(licenses),
        "splits": sorted(splits),
    }


def evaluate(
    data_dir: Path,
    val_dir: Path | None = None,
    model_id: str | None = None,
    max_per_class: int | None = None,
    run_robustness: bool = True,
    uncertain_low: float = DEFAULT_UNCERTAIN_LOW,
    uncertain_high: float = DEFAULT_UNCERTAIN_HIGH,
    save_calibration: bool = False,
    output_path: Path | None = None,
    calibration_path: Path | None = None,
    allow_overlap: bool = False,
    near_dup_threshold: int = DEFAULT_NEAR_DUP_HAMMING,
    strict_near_dups: bool = False,
    manifest_path: Path | None = None,
    detector_override: Any | None = None,
) -> dict[str, Any]:
    """Run full evaluation pipeline with optional held-out validation calibration."""
    low, high = validate_uncertain_bounds(uncertain_low, uncertain_high)

    real_items = collect_labeled_images(data_dir, REAL_DIR_NAMES, group_by_subdir=False)
    fake_items = collect_labeled_images(data_dir, FAKE_DIR_NAMES, group_by_subdir=True)

    if max_per_class:
        real_items = real_items[:max_per_class]
        fake_items = fake_items[:max_per_class]

    if not real_items or not fake_items:
        raise ValueError(
            f"Expected non-empty 'real/' and 'fake/' subfolders in {data_dir}. "
            f"Found real={len(real_items)}, fake={len(fake_items)}."
        )

    val_real_items: list[tuple[Path, str]] = []
    val_fake_items: list[tuple[Path, str]] = []
    if val_dir is not None:
        if val_dir.resolve() == data_dir.resolve():
            raise ValueError("Data leakage blocked: --val-data must be a different directory from --data.")
        val_real_items = collect_labeled_images(val_dir, REAL_DIR_NAMES, group_by_subdir=False)
        val_fake_items = collect_labeled_images(val_dir, FAKE_DIR_NAMES, group_by_subdir=True)
        if not val_real_items or not val_fake_items:
            raise ValueError(
                f"Expected non-empty 'real/' and 'fake/' subfolders in val_dir={val_dir}. "
                f"Found real={len(val_real_items)}, fake={len(val_fake_items)}."
            )

    val_paths = [p for p, _ in (val_real_items + val_fake_items)] if val_dir is not None else None
    integrity = check_dataset_integrity(
        [p for p, _ in real_items],
        [p for p, _ in fake_items],
        val_files=val_paths,
        near_dup_threshold=near_dup_threshold,
    )

    if integrity["duplicate_cross_class"] > 0:
        print(f"[warn] DATA LEAKAGE: {integrity['duplicate_cross_class']} identical image(s) in BOTH real/ and fake/!")
    if integrity["near_duplicate_cross_class"] > 0:
        print(
            f"[warn] Potential cross-class near-duplicate leakage: {integrity['near_duplicate_cross_class']} "
            f"aHash match(es) within Hamming <= {integrity['near_duplicate_hamming_threshold']}."
        )
    if integrity["val_test_exact_overlap"] > 0 and not allow_overlap:
        raise ValueError(
            f"Data leakage blocked: {integrity['val_test_exact_overlap']} exact duplicate image(s) "
            "appear in both --val-data and --data."
        )
    if integrity["val_test_near_overlap"] > 0:
        msg = (
            f"Potential near-duplicate leakage: {integrity['val_test_near_overlap']} val image(s) "
            f"match test images within Hamming <= {integrity['near_duplicate_hamming_threshold']} "
            f"(min_dist={integrity['min_val_test_hamming']})."
        )
        if strict_near_dups and not allow_overlap:
            raise ValueError(f"Data leakage blocked: {msg}")
        print(f"[warn] {msg}")

    det = detector_override or (DeepShieldDetector(model_id=model_id) if model_id else DeepShieldDetector())
    det.load()

    t0 = time.perf_counter()

    # 1. Validation-only temperature scaling
    temperature = 1.0
    cal_fitted = False
    val_summary: dict[str, Any] | None = None
    if val_dir is not None:
        val_samples = [(p, 0, g) for p, g in val_real_items] + [(p, 1, g) for p, g in val_fake_items]
        val_logits, val_y, _, val_skipped = _collect_logits(det, val_samples, log_prefix="val")
        temperature = fit_temperature(val_logits, val_y, ai_idx=det.ai_idx, real_idx=det.real_idx)
        cal_fitted = True
        val_probs_raw = softmax_with_temperature(val_logits, 1.0)[:, det.ai_idx]
        val_probs_cal = softmax_with_temperature(val_logits, temperature)[:, det.ai_idx]
        val_raw_cal = summarize_calibration(val_y, val_probs_raw, uncertain_low=low, uncertain_high=high)
        val_post_cal = summarize_calibration(val_y, val_probs_cal, uncertain_low=low, uncertain_high=high)
        val_summary = {
            "val_dataset": val_dir.name,
            "val_samples": int(len(val_y)),
            "val_skipped": int(val_skipped),
            "temperature": temperature,
            "raw_ece_pct": val_raw_cal["ece_pct"],
            "calibrated_ece_pct": val_post_cal["ece_pct"],
            "raw_log_loss": val_raw_cal["log_loss"],
            "calibrated_log_loss": val_post_cal["log_loss"],
        }

        if save_calibration:
            val_auc = (
                round(float(roc_auc_score(val_y, val_probs_cal)) * 100.0, 2)
                if len(np.unique(val_y)) == 2
                else 0.0
            )
            if is_boundary_temperature(temperature):
                cal_status = "boundary_hit"
            elif val_auc < 65.0 or len(val_y) < 100:
                cal_status = "preliminary"
            else:
                cal_status = "validated"

            cal_target = calibration_path or DEFAULT_CALIBRATION_PATH
            cal_target.parent.mkdir(parents=True, exist_ok=True)
            cal_target.write_text(
                json.dumps(
                    {
                        "model_id": det.active_model_id or det.model_id,
                        "status": cal_status,
                        "temperature": temperature,
                        "uncertain_low": low,
                        "uncertain_high": high,
                        "source": "validation_temperature_scaling",
                        "fitted_on": val_dir.name,
                        "val_samples": int(len(val_y)),
                        "val_roc_auc": val_auc,
                        "val_ece_pct": val_post_cal["ece_pct"],
                        "val_log_loss": val_post_cal["log_loss"],
                        "fitted_at": datetime.now(timezone.utc).isoformat(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[eval] Saved temperature calibration (T={temperature}, status={cal_status}) to {cal_target}")

    # 2. Test evaluation on original images
    test_samples = [(p, 0, g) for p, g in real_items] + [(p, 1, g) for p, g in fake_items]
    test_logits, y_true, groups, skipped = _collect_logits(det, test_samples, log_prefix="eval")

    raw_probs_ai = softmax_with_temperature(test_logits, 1.0)[:, det.ai_idx]
    active_probs_ai = softmax_with_temperature(test_logits, temperature)[:, det.ai_idx]

    cls_block = _compute_classification_metrics(y_true, active_probs_ai)
    raw_cal_report = summarize_calibration(y_true, raw_probs_ai, uncertain_low=low, uncertain_high=high)
    active_cal_report = summarize_calibration(y_true, active_probs_ai, uncertain_low=low, uncertain_high=high)

    # ROC curve
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, active_probs_ai)
        step = max(1, len(fpr) // 40)
        roc_points = [
            {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
            for i in range(0, len(fpr), step)
        ]
        if roc_points[-1]["fpr"] != 1.0 or roc_points[-1]["tpr"] != 1.0:
            roc_points.append({"fpr": 1.0, "tpr": 1.0})
    else:
        roc_points = []

    y_pred = (active_probs_ai >= 0.5).astype(np.int64)
    cls_rep = classification_report(
        y_true, y_pred, target_names=["Real", "AI-Generated"], output_dict=True, zero_division=0
    )

    per_generator = _compute_per_generator_breakdown(y_true, active_probs_ai, groups)

    # 3. Transformation robustness suite
    robustness: list[dict[str, Any]] = []
    if run_robustness:
        orig_acc = cls_block["metrics"]["accuracy"]
        for t_name, t_fn in TRANSFORMS.items():
            if t_name == "original":
                robustness.append(
                    {
                        "transform": t_name,
                        "accuracy": orig_acc,
                        "f1_score": cls_block["metrics"]["f1_score"],
                        "roc_auc": cls_block["metrics"]["roc_auc"],
                        "false_positive_rate": cls_block["metrics"]["false_positive_rate"],
                        "false_negative_rate": cls_block["metrics"]["false_negative_rate"],
                        "ece_pct": active_cal_report["ece_pct"],
                        "delta_accuracy": 0.0,
                        "samples": int(len(y_true)),
                    }
                )
                continue
            t_logits, t_y, _, _ = _collect_logits(
                det, test_samples, transform_fn=t_fn, log_prefix=f"rob:{t_name}"
            )
            t_probs = softmax_with_temperature(t_logits, temperature)[:, det.ai_idx]
            t_cls = _compute_classification_metrics(t_y, t_probs)
            t_cal = summarize_calibration(t_y, t_probs, uncertain_low=low, uncertain_high=high)
            robustness.append(
                {
                    "transform": t_name,
                    "accuracy": t_cls["metrics"]["accuracy"],
                    "f1_score": t_cls["metrics"]["f1_score"],
                    "roc_auc": t_cls["metrics"]["roc_auc"],
                    "false_positive_rate": t_cls["metrics"]["false_positive_rate"],
                    "false_negative_rate": t_cls["metrics"]["false_negative_rate"],
                    "ece_pct": t_cal["ece_pct"],
                    "delta_accuracy": round(t_cls["metrics"]["accuracy"] - orig_acc, 2),
                    "samples": int(len(t_y)),
                }
            )

    elapsed_s = round(time.perf_counter() - t0, 2)
    info = det.get_info()

    # Auto-detect sibling manifest.csv when prepared via prepare_dataset.py (e.g. benchmark_data/splits/test)
    resolved_manifest = manifest_path
    if resolved_manifest is None:
        for candidate in (data_dir / "manifest.csv", data_dir.parent.parent / "manifest.csv"):
            if candidate.exists():
                resolved_manifest = candidate
                break
    provenance = _load_manifest_provenance(resolved_manifest)

    report: dict[str, Any] = {
        "source": "local_evaluation",
        "dataset_name": data_dir.name,
        "dataset_provenance": provenance,
        "model_id": det.active_model_id or det.model_id,
        "architecture": info.get("architecture", "Unknown"),
        "device": info.get("device", "cpu"),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_s,
        "total_samples": int(len(y_true)),
        "skipped_samples": int(skipped),
        "real_samples": int(np.sum(y_true == 0)),
        "fake_samples": int(np.sum(y_true == 1)),
        "data_integrity": integrity,
        "metrics": cls_block["metrics"],
        "confusion_matrix": cls_block["confusion_matrix"],
        "per_class": {
            "Real": {
                "precision": round(float(cls_rep["Real"]["precision"]) * 100.0, 2),
                "recall": round(float(cls_rep["Real"]["recall"]) * 100.0, 2),
                "f1_score": round(float(cls_rep["Real"]["f1-score"]) * 100.0, 2),
                "support": int(cls_rep["Real"]["support"]),
            },
            "AI-Generated": {
                "precision": round(float(cls_rep["AI-Generated"]["precision"]) * 100.0, 2),
                "recall": round(float(cls_rep["AI-Generated"]["recall"]) * 100.0, 2),
                "f1_score": round(float(cls_rep["AI-Generated"]["f1-score"]) * 100.0, 2),
                "support": int(cls_rep["AI-Generated"]["support"]),
            },
        },
        "calibration": {
            "temperature": temperature,
            "calibrated": cal_fitted,
            "validation": val_summary,
            "active": active_cal_report,
            "raw": {
                "ece": raw_cal_report["ece"],
                "ece_pct": raw_cal_report["ece_pct"],
                "brier_score": raw_cal_report["brier_score"],
                "log_loss": raw_cal_report["log_loss"],
            },
        },
        "per_generator": per_generator,
        "robustness": robustness,
        "roc_curve": roc_points,
        "disclaimer": (
            "Metrics reflect performance strictly on the evaluated dataset above. "
            "Model confidence scores are probabilistic estimates, not proof of authenticity."
        ),
    }

    target_out = output_path or OUTPUT_PATH
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval] Saved evaluation metrics to {target_out}")
    print(json.dumps(report["metrics"], indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DeepShield AI-image detector.")
    parser.add_argument("--data", type=Path, required=True, help="Test dataset path with real/ and fake/ folders")
    parser.add_argument("--val-data", type=Path, default=None, help="Held-out validation dataset for temperature scaling")
    parser.add_argument("--model", type=str, default=None, help="Optional Hugging Face model ID override")
    parser.add_argument("--max-per-class", type=int, default=None, help="Limit samples per class")
    parser.add_argument("--skip-robustness", action="store_true", help="Skip JPEG/resize/blur/crop stress tests")
    parser.add_argument("--uncertain-low", type=float, default=DEFAULT_UNCERTAIN_LOW, help="Lower UNCERTAIN threshold")
    parser.add_argument("--uncertain-high", type=float, default=DEFAULT_UNCERTAIN_HIGH, help="Upper UNCERTAIN threshold")
    parser.add_argument("--save-calibration", action="store_true", help="Save fitted T to backend/model/calibration.json")
    parser.add_argument("--output", type=Path, default=None, help="Custom output JSON path")
    parser.add_argument("--allow-overlap", action="store_true", help="Warn instead of error on val/test overlap")
    parser.add_argument(
        "--near-dup-threshold",
        type=int,
        default=DEFAULT_NEAR_DUP_HAMMING,
        help=f"Max 64-bit aHash Hamming distance for near-duplicate warnings (default: {DEFAULT_NEAR_DUP_HAMMING})",
    )
    parser.add_argument(
        "--strict-near-dups",
        action="store_true",
        help="Fail instead of warning when near-duplicate images overlap between --val-data and --data",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest.csv generated by prepare_dataset.py for provenance metadata",
    )
    args = parser.parse_args()

    evaluate(
        data_dir=args.data,
        val_dir=args.val_data,
        model_id=args.model,
        max_per_class=args.max_per_class,
        run_robustness=not args.skip_robustness,
        uncertain_low=args.uncertain_low,
        uncertain_high=args.uncertain_high,
        save_calibration=args.save_calibration,
        output_path=args.output,
        allow_overlap=args.allow_overlap,
        near_dup_threshold=args.near_dup_threshold,
        strict_near_dups=args.strict_near_dups,
        manifest_path=args.manifest,
    )


if __name__ == "__main__":
    main()
