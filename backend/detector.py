"""Deep learning inference engine for DeepShield.

Loads a pretrained Hugging Face vision transformer/CNN AI-image detector
(default: `Organika/sdxl-detector`, Swin Transformer architecture) with real
Grad-CAM explainability and classical image forensics.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from calibration import (
    CalibrationConfig,
    classify_probability,
    load_calibration_config,
    softmax_with_temperature,
)
from forensics import run_forensics
from gradcam import generate_gradcam

DEFAULT_MODEL_ID = os.environ.get("DEEPSHIELD_MODEL_ID", "Organika/sdxl-detector")
FALLBACK_MODEL_ID = "umm-maybe/AI-image-detector"

AI_LABEL_KEYWORDS = ("artificial", "fake", "ai", "generated", "synthetic", "deepfake", "sdxl", "cgi")
REAL_LABEL_KEYWORDS = ("human", "real", "authentic", "natural", "camera", "photo")


def _infer_label_indices(id2label: dict[Any, str]) -> tuple[int, int]:
    """Identify which class index corresponds to AI-Generated vs Real."""
    ai_idx = None
    real_idx = None
    for raw_k, raw_v in id2label.items():
        idx = int(raw_k)
        label = str(raw_v).lower()
        if any(kw in label for kw in AI_LABEL_KEYWORDS):
            ai_idx = idx
        elif any(kw in label for kw in REAL_LABEL_KEYWORDS):
            real_idx = idx

    if ai_idx is None or real_idx is None:
        # Safe fallback for binary classifiers (assume index 0 = artificial, 1 = real if 2 labels)
        keys = sorted(int(k) for k in id2label.keys())
        if len(keys) >= 2:
            if ai_idx is None:
                ai_idx = keys[0] if real_idx != keys[0] else keys[1]
            if real_idx is None:
                real_idx = keys[1] if ai_idx != keys[1] else keys[0]
        else:
            ai_idx, real_idx = 0, 0
    return ai_idx, real_idx


class DeepShieldDetector:
    """Thread-safe wrapper around the deepfake/AI-generated image classification model."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        calibration_config: CalibrationConfig | None = None,
    ) -> None:
        self.model_id = model_id
        self.active_model_id: str | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None
        self.ai_idx = 0
        self.real_idx = 1
        self.status = "not_loaded"
        self.error: str | None = None
        self.load_time_s: float | None = None
        self.calibration = calibration_config or load_calibration_config(
            expected_model_id=model_id
        )
        self._lock = threading.Lock()

    def load(self) -> None:
        """Load the Hugging Face processor and model weights into memory."""
        if self.status == "ready" and self.model is not None:
            return

        with self._lock:
            if self.status == "ready" and self.model is not None:
                return

            self.status = "loading"
            self.error = None
            t0 = time.perf_counter()

            candidates = [self.model_id]
            if FALLBACK_MODEL_ID not in candidates:
                candidates.append(FALLBACK_MODEL_ID)

            last_exc: Exception | None = None
            for candidate in candidates:
                try:
                    print(f"[DeepShield] Loading model '{candidate}' on {self.device}...")
                    processor = AutoImageProcessor.from_pretrained(candidate)
                    model = AutoModelForImageClassification.from_pretrained(candidate)
                    model.to(self.device)
                    model.eval()

                    id2label = getattr(model.config, "id2label", {0: "artificial", 1: "human"})
                    self.ai_idx, self.real_idx = _infer_label_indices(id2label)
                    self.processor = processor
                    self.model = model
                    self.active_model_id = candidate
                    self.status = "ready"
                    self.load_time_s = round(time.perf_counter() - t0, 2)
                    print(
                        f"[DeepShield] Model '{candidate}' ready in {self.load_time_s}s "
                        f"(labels: {id2label}, ai_idx={self.ai_idx}, real_idx={self.real_idx})"
                    )
                    return
                except Exception as exc:
                    last_exc = exc
                    print(f"[DeepShield] Failed to load '{candidate}': {exc}")

            self.status = "error"
            self.error = str(last_exc) if last_exc else "Unknown model loading error"
            raise RuntimeError(f"Could not load DeepShield model: {self.error}")

    def get_info(self) -> dict[str, Any]:
        id2label = (
            dict(self.model.config.id2label)
            if self.model is not None and hasattr(self.model.config, "id2label")
            else {}
        )
        arch = (
            self.model.config.model_type.upper()
            if self.model is not None and hasattr(self.model.config, "model_type")
            else "Unknown"
        )
        num_params = (
            sum(p.numel() for p in self.model.parameters()) if self.model is not None else 0
        )
        return {
            "status": self.status,
            "error": self.error,
            "requested_model_id": self.model_id,
            "model_id": self.active_model_id or self.model_id,
            "architecture": arch,
            "parameters_m": round(num_params / 1e6, 2) if num_params else None,
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "labels": id2label,
            "ai_index": self.ai_idx,
            "real_index": self.real_idx,
            "load_time_s": self.load_time_s,
            "calibration": self.calibration.to_dict(),
        }

    def predict_logits(self, image: Image.Image) -> list[float]:
        """Forward-only inference returning raw model logits for calibration and evaluation."""
        self.load()
        rgb = image.convert("RGB")
        with self._lock:
            inputs = self.processor(images=rgb, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            with torch.no_grad():
                outputs = self.model(pixel_values=pixel_values)
                logits = outputs.logits[0].detach().cpu().tolist()
        return [float(x) for x in logits]

    def predict_probs(self, image: Image.Image, apply_calibration: bool = True) -> tuple[float, float]:
        """Fast forward-only prediction returning (ai_prob, real_prob) in [0, 1]."""
        logits = self.predict_logits(image)
        temp = self.calibration.temperature if apply_calibration else 1.0
        probs = softmax_with_temperature([logits], temperature=temp)[0]
        return float(probs[self.ai_idx]), float(probs[self.real_idx])

    def analyze(
        self,
        image: Image.Image,
        gradcam_alpha: float = 0.48,
        exif_source: Image.Image | None = None,
    ) -> dict[str, Any]:
        """Run full authenticity analysis: classification, Grad-CAM, and classical forensics."""
        self.load()
        t0 = time.perf_counter()
        rgb = image.convert("RGB")

        with self._lock:
            inputs = self.processor(images=rgb, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)

            with torch.no_grad():
                outputs = self.model(pixel_values=pixel_values)
                raw_logits = outputs.logits[0].detach().cpu().numpy()
                raw_probs = F.softmax(outputs.logits, dim=-1)[0]

            raw_ai_prob = float(raw_probs[self.ai_idx].item())
            cal_probs = softmax_with_temperature([raw_logits], temperature=self.calibration.temperature)[0]
            ai_prob = float(cal_probs[self.ai_idx])
            real_prob = float(cal_probs[self.real_idx])
            pred_idx = self.ai_idx if ai_prob >= real_prob else self.real_idx

            # Run real Grad-CAM on the predicted class
            gradcam_img, heatmap_img, cam_stats = generate_gradcam(
                model=self.model,
                pixel_values=pixel_values,
                target_class=pred_idx,
                original_image=rgb,
                alpha=gradcam_alpha,
            )

        # Classical image forensics (outside model lock; preserves EXIF from original upload)
        forensics_report, ela_img, fft_img = run_forensics(
            image, exif_source=exif_source if exif_source is not None else image
        )

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        ai_pct = round(ai_prob * 100.0, 2)
        real_pct = round(real_prob * 100.0, 2)
        raw_ai_pct = round(raw_ai_prob * 100.0, 2)
        top_conf = max(ai_pct, real_pct)

        verdict, risk_level = classify_probability(
            ai_prob,
            uncertain_low=self.calibration.uncertain_low,
            uncertain_high=self.calibration.uncertain_high,
        )

        cal_meta = {
            "calibrated": bool(self.calibration.applied),
            "status": self.calibration.status,
            "reason": self.calibration.reason,
            "temperature": round(float(self.calibration.temperature), 4),
            "source": self.calibration.source,
            "model_id": self.calibration.model_id,
            "raw_ai_probability": raw_ai_pct,
            "uncertain_low_pct": round(self.calibration.uncertain_low * 100.0, 1),
            "uncertain_high_pct": round(self.calibration.uncertain_high * 100.0, 1),
        }

        explanation = self._build_explanation(
            verdict=verdict,
            confidence=top_conf,
            ai_pct=ai_pct,
            cam_stats=cam_stats,
            forensics=forensics_report,
            calibration=cal_meta,
        )

        return {
            "verdict": verdict,
            "risk_level": risk_level,
            "confidence": round(top_conf, 2),
            "ai_probability": ai_pct,
            "real_probability": real_pct,
            "raw_ai_probability": raw_ai_pct,
            "calibration": cal_meta,
            "model_id": self.active_model_id or self.model_id,
            "inference_ms": inference_ms,
            "gradcam_image": gradcam_img,
            "heatmap_image": heatmap_img,
            "ela_image": ela_img,
            "fft_image": fft_img,
            "forensics": forensics_report,
            "explanation": explanation,
        }

    @staticmethod
    def _build_explanation(
        verdict: str,
        confidence: float,
        ai_pct: float,
        cam_stats: dict[str, Any],
        forensics: dict[str, Any],
        calibration: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        region = cam_stats.get("dominant_region", "center")
        high_pct = cam_stats.get("high_attention_percent", 0.0)
        method = cam_stats.get("method", "Grad-CAM")
        cal = calibration or {}
        is_cal = bool(cal.get("calibrated"))
        band_lo = cal.get("uncertain_low_pct", 35.0)
        band_hi = cal.get("uncertain_high_pct", 65.0)
        cal_phrase = (
            f"temperature-calibrated (T={cal.get('temperature', 1.0)}, status={cal.get('status', 'validated')})"
            if is_cal
            else (
                f"uncalibrated softmax — {cal.get('status', 'uncalibrated')}"
                + (f": {cal.get('reason')}" if cal.get("reason") else "")
            )
        )

        if verdict == "AI-GENERATED":
            summary = (
                f"Model score estimates a {ai_pct:.1f}% probability of AI-generation ({cal_phrase}); "
                f"this is a statistical indicator, not proof. {method} highlights decision influence "
                f"in the {region} region ({high_pct:.1f}% high-attention area)."
            )
            recommendations = [
                "Inspect fine textures (eyes, hands, hair, edges, and text) inside the highlighted Grad-CAM zones.",
                "Compare the ELA map for unusually uniform compression residuals — note social-media recompression can also cause uniformity.",
                "Cross-check source provenance, camera originals, or reverse-image search before relying on this estimate.",
            ]
        elif verdict == "REAL":
            summary = (
                f"Model score estimates a {100.0 - ai_pct:.1f}% probability of being photographic/real ({cal_phrase}); "
                f"this does not prove authenticity. {method} focused mainly on the "
                f"{region} region ({high_pct:.1f}% high-attention area)."
            )
            recommendations = [
                "No strong synthetic generation patterns were flagged by this detector.",
                "Unseen generators, heavy editing, screenshots, or compression can cause false negatives.",
                "For high-stakes verification, confirm original capture metadata and source chain.",
            ]
        else:
            summary = (
                f"Prediction is UNCERTAIN ({ai_pct:.1f}% AI probability falls within the abstention band "
                f"{band_lo:.0f}%–{band_hi:.0f}%, {cal_phrase}). Review the {region} region highlighted "
                f"by {method} alongside ELA, FFT, and source provenance manually."
            )
            recommendations = [
                "Upload the original uncompressed file rather than a screenshot or re-saved copy if available.",
                "Inspect the Error Level Analysis and FFT spectrum tabs as supplementary clues only.",
                "Verify the image source externally before drawing any conclusion.",
            ]

        return {
            "summary": summary,
            "gradcam": cam_stats,
            "calibration": cal,
            "recommendations": recommendations,
            "note": (
                "Probabilistic estimate only — NOT proof that an image is real or AI-generated. "
                "Grad-CAM visualizes regions influencing model logits and EXIF/ELA/FFT are auxiliary signals."
            ),
        }


# Singleton detector instance reused across Flask requests
detector = DeepShieldDetector()
