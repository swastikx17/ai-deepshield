"""Confidence calibration, uncertainty analysis, and reliability metrics for DeepShield.

Provides:
- Validation-only temperature scaling (bounded NLL minimization).
- Expected Calibration Error (ECE) and reliability-diagram bins.
- Brier score and binary log loss.
- Selective prediction / UNCERTAIN threshold-band evaluation.
- Safe config loader for `backend/model/calibration.json` with env overrides.

All scores remain probabilistic estimates — never proof of authenticity.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parent / "model" / "calibration.json"

DEFAULT_TEMPERATURE = 1.0
DEFAULT_UNCERTAIN_LOW = 0.35
DEFAULT_UNCERTAIN_HIGH = 0.65
MIN_TEMPERATURE = 0.25
MAX_TEMPERATURE = 10.0


@dataclass(frozen=True)
class CalibrationConfig:
    temperature: float = DEFAULT_TEMPERATURE
    uncertain_low: float = DEFAULT_UNCERTAIN_LOW
    uncertain_high: float = DEFAULT_UNCERTAIN_HIGH
    source: str = "default_uncalibrated"
    status: str = "uncalibrated"
    applied: bool = False
    model_id: str | None = None
    fitted_on: str | None = None
    val_samples: int = 0
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(float(self.temperature), 4),
            "uncertain_low": round(float(self.uncertain_low), 4),
            "uncertain_high": round(float(self.uncertain_high), 4),
            "source": self.source,
            "status": self.status,
            "applied": bool(self.applied),
            "model_id": self.model_id,
            "fitted_on": self.fitted_on,
            "val_samples": int(self.val_samples),
            "reason": self.reason,
        }


def _safe_float(raw: str | None, fallback: float) -> float:
    if raw is None or not raw.strip():
        return fallback
    try:
        return float(raw.strip())
    except ValueError:
        return fallback


def validate_uncertain_bounds(low: float, high: float) -> tuple[float, float]:
    """Clamp and validate UNCERTAIN probability thresholds on [0, 1]."""
    try:
        raw_low = float(low)
        raw_high = float(high)
    except (TypeError, ValueError):
        return DEFAULT_UNCERTAIN_LOW, DEFAULT_UNCERTAIN_HIGH
    if not (np.isfinite(raw_low) and np.isfinite(raw_high)):
        return DEFAULT_UNCERTAIN_LOW, DEFAULT_UNCERTAIN_HIGH
    clamped_low = max(0.0, min(0.49, raw_low))
    clamped_high = min(1.0, max(0.51, raw_high))
    if clamped_low >= clamped_high:
        return DEFAULT_UNCERTAIN_LOW, DEFAULT_UNCERTAIN_HIGH
    return clamped_low, clamped_high


def is_boundary_temperature(temperature: float) -> bool:
    """Return True if fitted temperature saturated at either optimization bound."""
    return (
        not np.isfinite(temperature)
        or temperature >= MAX_TEMPERATURE - 1e-3
        or temperature <= MIN_TEMPERATURE + 1e-3
    )


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def load_calibration_config(
    path: Path | None = None,
    expected_model_id: str | None = None,
) -> CalibrationConfig:
    """Load calibration settings safely with validation, model-ID, and quality gates.

    Preliminary, legacy-unvalidated, or boundary-saturated calibration files are NOT
    auto-applied unless `DEEPSHIELD_ALLOW_PRELIMINARY_CALIBRATION=1` is set.
    """
    target = path or DEFAULT_CALIBRATION_PATH
    temp = DEFAULT_TEMPERATURE
    low = DEFAULT_UNCERTAIN_LOW
    high = DEFAULT_UNCERTAIN_HIGH
    source = "default_uncalibrated"
    status = "uncalibrated"
    applied = False
    file_model_id: str | None = None
    fitted_on: str | None = None
    val_samples = 0
    reason: str | None = None
    allow_prelim = _env_truthy("DEEPSHIELD_ALLOW_PRELIMINARY_CALIBRATION")

    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Calibration JSON must be an object.")

            raw_t = float(data["temperature"]) if "temperature" in data else DEFAULT_TEMPERATURE
            if not (np.isfinite(raw_t) and MIN_TEMPERATURE <= raw_t <= MAX_TEMPERATURE):
                raise ValueError(
                    f"Temperature {raw_t} outside valid range [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}]."
                )

            raw_low = float(data.get("uncertain_low", DEFAULT_UNCERTAIN_LOW))
            raw_high = float(data.get("uncertain_high", DEFAULT_UNCERTAIN_HIGH))
            if not (np.isfinite(raw_low) and np.isfinite(raw_high)):
                raise ValueError("Uncertainty bounds must be finite numbers.")
            low, high = validate_uncertain_bounds(raw_low, raw_high)

            file_model_id = str(data["model_id"]).strip() if data.get("model_id") else None
            fitted_on = data.get("fitted_on")
            val_samples = int(data.get("val_samples", 0) or 0)
            file_status = str(data.get("status", "")).strip().lower()
            file_source = str(data.get("source", "calibration_file"))

            if expected_model_id and file_model_id and file_model_id != expected_model_id:
                source = "default_uncalibrated"
                status = "model_mismatch"
                applied = False
                temp = DEFAULT_TEMPERATURE
                reason = (
                    f"Calibration fitted for '{file_model_id}' does not match active "
                    f"model '{expected_model_id}'."
                )
            elif is_boundary_temperature(raw_t) or file_status == "boundary_hit":
                if allow_prelim:
                    temp = raw_t
                    source = file_source
                    status = "boundary_hit_override"
                    applied = True
                    reason = "Boundary-saturated temperature enabled via env override."
                else:
                    temp = DEFAULT_TEMPERATURE
                    source = "default_uncalibrated"
                    status = "boundary_hit_ignored"
                    applied = False
                    reason = (
                        f"Ignoring calibration T={raw_t}: hit optimization bound "
                        f"[{MIN_TEMPERATURE}, {MAX_TEMPERATURE}]."
                    )
            elif file_status != "validated":
                if allow_prelim:
                    temp = raw_t
                    source = file_source
                    status = "preliminary_override"
                    applied = True
                    reason = "Preliminary/unvalidated calibration enabled via env override."
                else:
                    temp = DEFAULT_TEMPERATURE
                    source = "default_uncalibrated"
                    status = "preliminary_ignored"
                    applied = False
                    reason = (
                        f"Ignoring unvalidated/preliminary calibration T={raw_t} "
                        f"(status='{file_status or 'missing'}')."
                    )
            else:
                temp = raw_t
                source = file_source
                status = "validated"
                applied = True
                reason = None
        except Exception as exc:
            temp = DEFAULT_TEMPERATURE
            low = DEFAULT_UNCERTAIN_LOW
            high = DEFAULT_UNCERTAIN_HIGH
            source = "default_invalid_file"
            status = "invalid"
            applied = False
            reason = f"Invalid calibration file ignored: {exc}"

    env_temp = os.environ.get("DEEPSHIELD_TEMPERATURE")
    if env_temp is not None and env_temp.strip():
        parsed_t = _safe_float(env_temp, float("nan"))
        if np.isfinite(parsed_t) and MIN_TEMPERATURE <= parsed_t <= MAX_TEMPERATURE:
            temp = parsed_t
            source = "env_override"
            status = "env_override"
            applied = True
            reason = "Temperature overridden via DEEPSHIELD_TEMPERATURE."

    low = _safe_float(os.environ.get("DEEPSHIELD_UNCERTAIN_LOW"), low)
    high = _safe_float(os.environ.get("DEEPSHIELD_UNCERTAIN_HIGH"), high)
    low, high = validate_uncertain_bounds(low, high)

    return CalibrationConfig(
        temperature=temp,
        uncertain_low=low,
        uncertain_high=high,
        source=source,
        status=status,
        applied=applied,
        model_id=file_model_id,
        fitted_on=fitted_on,
        val_samples=val_samples,
        reason=reason,
    )


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax scaled by temperature T > 0."""
    t = max(MIN_TEMPERATURE, min(MAX_TEMPERATURE, float(temperature)))
    scaled = np.asarray(logits, dtype=np.float64) / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def fit_temperature(
    logits: np.ndarray,
    y_true: np.ndarray,
    ai_idx: int = 0,
    real_idx: int = 1,
) -> float:
    """Fit scalar temperature T on a held-out validation set by minimizing binary NLL.

    `logits` has shape (N, 2+) and `y_true` contains 0 (Real) or 1 (AI-Generated).
    """
    arr = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(y_true, dtype=np.int64)
    if arr.ndim != 2 or len(arr) < 2 or len(np.unique(labels)) < 2:
        return DEFAULT_TEMPERATURE

    pair_logits = arr[:, [real_idx, ai_idx]]

    def nll(temp: float) -> float:
        probs = softmax_with_temperature(pair_logits, temp)[:, 1]
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(labels * np.log(probs) + (1 - labels) * np.log(1.0 - probs)))

    result = minimize_scalar(nll, bounds=(MIN_TEMPERATURE, MAX_TEMPERATURE), method="bounded")
    if not result.success or not np.isfinite(result.x):
        return DEFAULT_TEMPERATURE
    return round(float(result.x), 4)


def compute_ece(
    y_true: np.ndarray | list[int],
    y_prob_ai: np.ndarray | list[float],
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) on predicted top-class confidence.

    Returns `(ece_float_0_to_1, reliability_bins)`.
    """
    labels = np.asarray(y_true, dtype=np.int64)
    p_ai = np.clip(np.asarray(y_prob_ai, dtype=np.float64), 0.0, 1.0)
    if len(labels) == 0:
        return 0.0, []

    preds = (p_ai >= 0.5).astype(np.int64)
    confidences = np.where(preds == 1, p_ai, 1.0 - p_ai)
    correct = (preds == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    n = float(len(labels))

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(confidences[mask]))
            acc = float(np.mean(correct[mask]))
            gap = abs(acc - mean_conf)
            ece += (count / n) * gap
        else:
            mean_conf = 0.0
            acc = 0.0
            gap = 0.0

        bins.append(
            {
                "range": f"{int(round(lo * 100))}-{int(round(hi * 100))}%",
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": count,
                "mean_confidence": round(mean_conf * 100.0, 2),
                "accuracy": round(acc * 100.0, 2),
                "gap": round(gap * 100.0, 2),
            }
        )

    return float(ece), bins


def compute_brier_score(y_true: np.ndarray | list[int], y_prob_ai: np.ndarray | list[float]) -> float:
    """Compute Brier score (0 is perfect, 0.25 is uninformative 50/50)."""
    labels = np.asarray(y_true, dtype=np.int64)
    p_ai = np.clip(np.asarray(y_prob_ai, dtype=np.float64), 0.0, 1.0)
    if len(labels) == 0:
        return 0.0
    return float(brier_score_loss(labels, p_ai))


def compute_log_loss(y_true: np.ndarray | list[int], y_prob_ai: np.ndarray | list[float]) -> float:
    """Compute binary cross-entropy log loss with safe clipping."""
    labels = np.asarray(y_true, dtype=np.int64)
    p_ai = np.clip(np.asarray(y_prob_ai, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if len(labels) == 0:
        return 0.0
    return float(log_loss(labels, p_ai, labels=[0, 1]))


def evaluate_uncertainty_bands(
    y_true: np.ndarray | list[int],
    y_prob_ai: np.ndarray | list[float],
    low: float = DEFAULT_UNCERTAIN_LOW,
    high: float = DEFAULT_UNCERTAIN_HIGH,
) -> dict[str, Any]:
    """Measure selective accuracy and coverage when abstaining inside `[low, high]`."""
    low, high = validate_uncertain_bounds(low, high)
    labels = np.asarray(y_true, dtype=np.int64)
    p_ai = np.clip(np.asarray(y_prob_ai, dtype=np.float64), 0.0, 1.0)
    total = len(labels)
    if total == 0:
        return {
            "uncertain_low": round(low, 2),
            "uncertain_high": round(high, 2),
            "total": 0,
            "answered_count": 0,
            "uncertain_count": 0,
            "coverage_pct": 0.0,
            "uncertain_rate_pct": 0.0,
            "selective_accuracy": None,
            "selective_f1": None,
        }

    decisive_mask = (p_ai < low) | (p_ai > high)
    answered = int(np.sum(decisive_mask))
    uncertain = total - answered

    sel_acc = None
    sel_f1 = None
    if answered > 0:
        y_sel = labels[decisive_mask]
        p_sel = (p_ai[decisive_mask] >= 0.5).astype(np.int64)
        sel_acc = round(float(accuracy_score(y_sel, p_sel)) * 100.0, 2)
        sel_f1 = round(float(f1_score(y_sel, p_sel, zero_division=0)) * 100.0, 2)

    return {
        "uncertain_low": round(low, 2),
        "uncertain_high": round(high, 2),
        "total": total,
        "answered_count": answered,
        "uncertain_count": uncertain,
        "coverage_pct": round((answered / total) * 100.0, 2),
        "uncertain_rate_pct": round((uncertain / total) * 100.0, 2),
        "selective_accuracy": sel_acc,
        "selective_f1": sel_f1,
    }


def summarize_calibration(
    y_true: np.ndarray | list[int],
    y_prob_ai: np.ndarray | list[float],
    n_bins: int = 10,
    uncertain_low: float = DEFAULT_UNCERTAIN_LOW,
    uncertain_high: float = DEFAULT_UNCERTAIN_HIGH,
) -> dict[str, Any]:
    """Compute a complete calibration report dictionary."""
    ece, bins = compute_ece(y_true, y_prob_ai, n_bins=n_bins)
    brier = compute_brier_score(y_true, y_prob_ai)
    nll = compute_log_loss(y_true, y_prob_ai)
    uncertainty = evaluate_uncertainty_bands(y_true, y_prob_ai, low=uncertain_low, high=uncertain_high)
    return {
        "ece": round(ece, 4),
        "ece_pct": round(ece * 100.0, 2),
        "brier_score": round(brier, 4),
        "log_loss": round(nll, 4),
        "reliability_bins": bins,
        "uncertainty": uncertainty,
    }


def classify_probability(
    ai_prob: float,
    uncertain_low: float = DEFAULT_UNCERTAIN_LOW,
    uncertain_high: float = DEFAULT_UNCERTAIN_HIGH,
) -> tuple[str, str]:
    """Map calibrated AI probability in [0, 1] to `(verdict, risk_level)`."""
    low, high = validate_uncertain_bounds(uncertain_low, uncertain_high)
    p = max(0.0, min(1.0, float(ai_prob)))

    if low <= p <= high:
        return "UNCERTAIN", "Moderate"
    if p > high:
        if p >= 0.88:
            return "AI-GENERATED", "Critical"
        if p >= 0.75:
            return "AI-GENERATED", "High"
        return "AI-GENERATED", "Moderate"

    real_p = 1.0 - p
    if real_p >= 0.88:
        return "REAL", "Minimal"
    if real_p >= 0.75:
        return "REAL", "Low"
    return "REAL", "Guarded"
