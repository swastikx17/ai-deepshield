"""Classical image forensics engine for DeepShield.

Provides genuine, deterministic signal-level forensic checks:
- Error Level Analysis (ELA) heatmap & compression residual score
- 2D FFT frequency spectrum visualization & high-frequency ratio
- EXIF metadata inspection (camera signature presence)
- Basic image statistics (entropy, sharpness, RGB channel correlation)
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import ExifTags, Image, ImageChops


def _turbo_colormap(values: np.ndarray) -> np.ndarray:
    """Pure NumPy approximation of a perceptual Turbo-style colormap (0..1 -> uint8 RGB)."""
    v = np.clip(values.astype(np.float32), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    # Darken very low values slightly for cleaner visual contrast
    boost = 0.2 + 0.8 * np.power(v, 0.55)
    rgb = np.stack([r * boost, g * boost, b * boost], axis=-1)
    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def compute_ela(image: Image.Image, quality: int = 90) -> tuple[Image.Image, dict[str, Any]]:
    """Compute Error Level Analysis (ELA) by recompressing as JPEG and amplifying difference."""
    rgb = image.convert("RGB")
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")

    diff = ImageChops.difference(rgb, recompressed)
    diff_arr = np.asarray(diff, dtype=np.float32)

    mean_error = float(np.mean(diff_arr))
    max_error = float(np.max(diff_arr))
    std_error = float(np.std(diff_arr))
    p95_error = float(np.percentile(diff_arr, 95))

    # Scale for clear visual inspection (cap gain to avoid noisy empty frames)
    scale = 12.0 if max_error < 18 else min(22.0, 255.0 / max(p95_error * 1.4, 1.0))
    ela_vis = np.clip(diff_arr * scale, 0.0, 255.0).astype(np.uint8)
    ela_img = Image.fromarray(ela_vis, mode="RGB")

    # Simple uniformity metric: AI images often have unusually uniform or low ELA residuals
    uniformity = round(max(0.0, min(100.0, 100.0 - std_error * 6.0)), 1)

    return ela_img, {
        "mean_error": round(mean_error, 3),
        "std_error": round(std_error, 3),
        "p95_error": round(p95_error, 3),
        "max_error": round(max_error, 2),
        "uniformity_score": uniformity,
        "quality": quality,
    }


def compute_fft_spectrum(image: Image.Image) -> tuple[Image.Image, dict[str, Any]]:
    """Compute centered 2D FFT log-magnitude spectrum and high-frequency energy ratio."""
    gray = image.convert("L")
    # Standardize size for consistent frequency statistics & fast computation
    max_side = 512
    w, h = gray.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        gray = gray.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)

    arr = np.asarray(gray, dtype=np.float32)
    # Apply Hann window to suppress boundary leakage artifacts
    win_y = np.hanning(arr.shape[0])[:, None]
    win_x = np.hanning(arr.shape[1])[None, :]
    windowed = (arr - np.mean(arr)) * (win_y * win_x)

    fft = np.fft.fft2(windowed)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.log1p(np.abs(fft_shift))

    mag_min, mag_max = float(magnitude.min()), float(magnitude.max())
    norm = (magnitude - mag_min) / max(mag_max - mag_min, 1e-6)

    # Radial frequency mask for high-frequency energy share
    cy, cx = norm.shape[0] / 2.0, norm.shape[1] / 2.0
    yy, xx = np.ogrid[: norm.shape[0], : norm.shape[1]]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = max(cy, cx, 1.0)
    high_mask = radius >= 0.45 * max_r
    mid_mask = (radius >= 0.15 * max_r) & (radius < 0.45 * max_r)
    low_mask = radius < 0.15 * max_r

    total_e = float(np.sum(norm) + 1e-6)
    high_ratio = float(np.sum(norm[high_mask]) / total_e)
    mid_ratio = float(np.sum(norm[mid_mask]) / total_e)
    low_ratio = float(np.sum(norm[low_mask]) / total_e)

    colored = _turbo_colormap(norm)
    fft_img = Image.fromarray(colored, mode="RGB")

    # Resize back to display aspect ratio gently
    fft_img = fft_img.resize((420, max(240, int(420 * h / max(w, 1)))), Image.Resampling.BILINEAR)

    return fft_img, {
        "high_freq_ratio": round(high_ratio * 100, 2),
        "mid_freq_ratio": round(mid_ratio * 100, 2),
        "low_freq_ratio": round(low_ratio * 100, 2),
        "spectral_peak": round(mag_max, 2),
    }


def extract_exif_metadata(image: Image.Image) -> dict[str, Any]:
    """Extract camera/software EXIF metadata tags if present."""
    result: dict[str, Any] = {
        "has_exif": False,
        "camera_signature": False,
        "fields": {},
        "software_flag": None,
    }
    try:
        exif = image.getexif()
        if not exif:
            return result

        interesting = {
            "Make",
            "Model",
            "Software",
            "DateTime",
            "DateTimeOriginal",
            "FocalLength",
            "ExposureTime",
            "FNumber",
            "ISOSpeedRatings",
            "LensModel",
            "Artist",
        }
        ai_keywords = (
            "midjourney",
            "stable diffusion",
            "dall-e",
            "dalle",
            "comfyui",
            "automatic1111",
            "firefly",
            "imagen",
            "flux",
            "leonardo",
            "generative",
            "sdxl",
        )

        parsed: dict[str, str] = {}
        for tag_id, value in exif.items():
            name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if name in interesting:
                sval = str(value).strip()[:120]
                if sval:
                    parsed[name] = sval
                    if name == "Software":
                        low = sval.lower()
                        for kw in ai_keywords:
                            if kw in low:
                                result["software_flag"] = sval
                                break

        result["has_exif"] = len(exif) > 0
        result["camera_signature"] = bool(parsed.get("Make") or parsed.get("Model"))
        result["fields"] = parsed
    except Exception:
        return result
    return result


def compute_image_stats(image: Image.Image) -> dict[str, Any]:
    """Compute sharpness (discrete Laplacian variance), entropy, and RGB channel stats."""
    rgb = image.convert("RGB")
    thumb = rgb.copy()
    thumb.thumbnail((512, 512), Image.Resampling.BILINEAR)
    arr = np.asarray(thumb, dtype=np.float32)

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Discrete Laplacian sharpness variance
    if gray.shape[0] > 2 and gray.shape[1] > 2:
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        sharpness = float(np.var(lap))
    else:
        sharpness = 0.0

    # Shannon entropy of grayscale histogram
    hist, _ = np.histogram(gray.flatten(), bins=256, range=(0, 255))
    probs = hist / max(hist.sum(), 1)
    probs = probs[probs > 0]
    entropy = float(-np.sum(probs * np.log2(probs)))

    # Mean RGB correlation
    r = arr[:, :, 0].flatten()
    g = arr[:, :, 1].flatten()
    b = arr[:, :, 2].flatten()
    rg = float(np.corrcoef(r, g)[0, 1]) if np.std(r) > 0 and np.std(g) > 0 else 0.0
    gb = float(np.corrcoef(g, b)[0, 1]) if np.std(g) > 0 and np.std(b) > 0 else 0.0
    rb = float(np.corrcoef(r, b)[0, 1]) if np.std(r) > 0 and np.std(b) > 0 else 0.0
    rgb_corr = (rg + gb + rb) / 3.0

    # Color saturation mean
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    sat = np.where(cmax > 0, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
    mean_sat = float(np.mean(sat) * 100.0)

    return {
        "sharpness": round(sharpness, 1),
        "entropy": round(entropy, 3),
        "rgb_correlation": round(rgb_corr, 3),
        "mean_saturation": round(mean_sat, 1),
        "brightness": round(float(np.mean(gray)), 1),
        "contrast": round(float(np.std(gray)), 1),
        "aspect_ratio": round(image.width / max(image.height, 1), 2),
        "format": image.format or "UNKNOWN",
        "mode": image.mode,
    }


def run_forensics(
    image: Image.Image,
    exif_source: Image.Image | None = None,
) -> tuple[dict[str, Any], Image.Image, Image.Image]:
    """Run all auxiliary forensic checks and return (report_dict, ela_image, fft_image).

    Pass `exif_source` when `image` was resized so original EXIF camera tags are preserved.
    """
    ela_img, ela_stats = compute_ela(image)
    fft_img, fft_stats = compute_fft_spectrum(image)
    exif_info = extract_exif_metadata(exif_source if exif_source is not None else image)
    img_stats = compute_image_stats(image)

    signals: list[dict[str, str]] = []
    if exif_info["software_flag"]:
        signals.append(
            {
                "label": "AI Software Tag Found",
                "status": "warning",
                "detail": f"EXIF Software tag mentions '{exif_info['software_flag']}'.",
            }
        )
    elif exif_info["camera_signature"]:
        make = exif_info["fields"].get("Make", "")
        model = exif_info["fields"].get("Model", "")
        signals.append(
            {
                "label": "Camera EXIF Present",
                "status": "good",
                "detail": f"Metadata references device '{(make + ' ' + model).strip()}'.",
            }
        )
    else:
        signals.append(
            {
                "label": "No Camera Metadata",
                "status": "neutral",
                "detail": "EXIF camera fields absent (common in both AI outputs and social-media/web images).",
            }
        )

    if ela_stats["std_error"] < 2.5:
        signals.append(
            {
                "label": "Very Uniform ELA Residual",
                "status": "warning",
                "detail": f"Low JPEG residual variance (std={ela_stats['std_error']}), often seen in smooth synthetic images.",
            }
        )
    else:
        signals.append(
            {
                "label": "Natural Compression Variance",
                "status": "good",
                "detail": f"ELA residual variance is std={ela_stats['std_error']} (mean={ela_stats['mean_error']}).",
            }
        )

    if fft_stats["high_freq_ratio"] < 14.0:
        signals.append(
            {
                "label": "Reduced High-Frequency Detail",
                "status": "warning",
                "detail": f"High-frequency spectrum share is {fft_stats['high_freq_ratio']}%, typical of denoised or upsampled outputs.",
            }
        )
    else:
        signals.append(
            {
                "label": "Healthy High-Frequency Energy",
                "status": "good",
                "detail": f"High-frequency spectrum share is {fft_stats['high_freq_ratio']}%.",
            }
        )

    report = {
        "ela": ela_stats,
        "fft": fft_stats,
        "exif": exif_info,
        "stats": img_stats,
        "signals": signals,
    }
    return report, ela_img, fft_img
