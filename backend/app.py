"""Flask REST API & static web server for DeepShield."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.utils import secure_filename

from database import (
    clear_all_scans,
    delete_batch,
    delete_scan,
    get_dashboard_stats,
    get_scan,
    init_db,
    list_scans,
    save_batch,
    save_scan,
)
from detector import detector

BASE_DIR = Path(__file__).resolve().parent
MEDIA_DIR = BASE_DIR / "data" / "media"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"
FRONTEND_DIST = BASE_DIR.parent / "frontend" / "dist"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
MAX_UPLOAD_MB = 15
MAX_BATCH_FILES = 20
# Guard against decompression-bomb image DoS attacks (40 MP max)
Image.MAX_IMAGE_PIXELS = 40_000_000

logger = logging.getLogger("deepshield.api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5000",
    "http://127.0.0.1:5000",
]
cors_env = os.environ.get("DEEPSHIELD_CORS_ORIGINS", "").strip()
allowed_origins = (
    [o.strip() for o in cors_env.split(",") if o.strip()] if cors_env else DEFAULT_CORS_ORIGINS
)

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024 * MAX_BATCH_FILES
CORS(app, resources={r"/api/*": {"origins": allowed_origins}})

MEDIA_DIR.mkdir(parents=True, exist_ok=True)
init_db()


@app.after_request
def _apply_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _save_image_asset(image: Image.Image, relative_name: str, fmt: str = "PNG") -> str:
    target = MEDIA_DIR / relative_name
    target.parent.mkdir(parents=True, exist_ok=True)
    if fmt.upper() == "JPEG":
        image.convert("RGB").save(target, format="JPEG", quality=92)
    else:
        image.save(target, format="PNG", optimize=True)
    return relative_name


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _remove_media_files(paths: dict[str, str | None]) -> None:
    media_root = MEDIA_DIR.resolve()
    for rel in paths.values():
        if not rel:
            continue
        full = (media_root / rel).resolve()
        if _is_within(full, media_root) and full.exists():
            try:
                full.unlink()
            except OSError:
                pass


def _process_single_upload(file_storage, batch_id: str | None = None) -> dict[str, Any]:
    raw_name = file_storage.filename or "uploaded_image.png"
    safe_name = secure_filename(raw_name) or "uploaded_image.png"
    if not _allowed_file(safe_name):
        raise ValueError(f"Unsupported file type for '{raw_name}'. Allowed: PNG, JPG, JPEG, WEBP, BMP.")

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError(f"File '{raw_name}' is empty.")
    if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File '{raw_name}' exceeds {MAX_UPLOAD_MB} MB limit.")

    try:
        opened = Image.open(io.BytesIO(raw_bytes))
        orig_format = opened.format
        # Preserve original EXIF metadata even if pixel dimensions are downscaled
        orig_exif_source = opened
        # Normalize orientation from EXIF before running model & Grad-CAM
        img = ImageOps.exif_transpose(opened)
        img.format = orig_format
    except Image.DecompressionBombError as exc:
        raise ValueError(f"Image '{raw_name}' exceeds safe pixel dimension limits (max 40 MP).") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not decode '{raw_name}' as a valid image.") from exc

    # Cap absurdly huge originals for fast Grad-CAM/ELA rendering while preserving aspect ratio
    display_img = img.convert("RGB")
    max_display_side = 1024
    if max(display_img.size) > max_display_side:
        display_img.thumbnail((max_display_side, max_display_side), Image.Resampling.LANCZOS)

    analysis_img = img if max(img.size) <= 1600 else display_img
    result = detector.analyze(analysis_img, exif_source=orig_exif_source)

    # Resize visual maps to match display image neatly
    dw, dh = display_img.size
    gradcam_disp = result["gradcam_image"].resize((dw, dh), Image.Resampling.BILINEAR)
    heatmap_disp = result["heatmap_image"].resize((dw, dh), Image.Resampling.BILINEAR)
    ela_disp = result["ela_image"].resize((dw, dh), Image.Resampling.BILINEAR)
    fft_disp = result["fft_image"]

    scan_id = uuid.uuid4().hex[:16]
    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()

    orig_rel = _save_image_asset(display_img, f"{scan_id}_orig.jpg", fmt="JPEG")
    gradcam_rel = _save_image_asset(gradcam_disp, f"{scan_id}_gradcam.jpg", fmt="JPEG")
    heatmap_rel = _save_image_asset(heatmap_disp, f"{scan_id}_heatmap.jpg", fmt="JPEG")
    ela_rel = _save_image_asset(ela_disp, f"{scan_id}_ela.jpg", fmt="JPEG")
    fft_rel = _save_image_asset(fft_disp, f"{scan_id}_fft.png", fmt="PNG")

    created_at = datetime.now(timezone.utc).isoformat()
    record = {
        "id": scan_id,
        "batch_id": batch_id,
        "filename": raw_name,
        "file_size": len(raw_bytes),
        "image_width": img.width,
        "image_height": img.height,
        "sha256": sha256_hash,
        "verdict": result["verdict"],
        "risk_level": result["risk_level"],
        "confidence": result["confidence"],
        "ai_probability": result["ai_probability"],
        "real_probability": result["real_probability"],
        "raw_ai_probability": result.get("raw_ai_probability"),
        "calibration": result.get("calibration"),
        "model_id": result["model_id"],
        "inference_ms": result["inference_ms"],
        "original_path": orig_rel,
        "gradcam_path": gradcam_rel,
        "heatmap_path": heatmap_rel,
        "ela_path": ela_rel,
        "fft_path": fft_rel,
        "forensics": result["forensics"],
        "explanation": result["explanation"],
        "created_at": created_at,
    }
    save_scan(record)

    return {
        "id": scan_id,
        "batch_id": batch_id,
        "filename": raw_name,
        "file_size": len(raw_bytes),
        "image_width": img.width,
        "image_height": img.height,
        "sha256": sha256_hash,
        "verdict": result["verdict"],
        "risk_level": result["risk_level"],
        "confidence": result["confidence"],
        "ai_probability": result["ai_probability"],
        "real_probability": result["real_probability"],
        "raw_ai_probability": result.get("raw_ai_probability"),
        "calibration": result.get("calibration"),
        "model_id": result["model_id"],
        "inference_ms": result["inference_ms"],
        "original_url": f"/api/media/{orig_rel}",
        "gradcam_url": f"/api/media/{gradcam_rel}",
        "heatmap_url": f"/api/media/{heatmap_rel}",
        "ela_url": f"/api/media/{ela_rel}",
        "fft_url": f"/api/media/{fft_rel}",
        "forensics": result["forensics"],
        "explanation": result["explanation"],
        "created_at": created_at,
    }


def _load_metrics() -> dict[str, Any]:
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "source": "not_evaluated",
        "message": (
            "No local evaluation report found yet. Run `python backend/evaluate_model.py "
            "--data <folder_with_real_and_fake>` to generate verified Accuracy, Precision, "
            "Recall, F1-Score, Confusion Matrix, and ROC Curve metrics."
        ),
        "metrics": None,
        "confusion_matrix": None,
        "roc_curve": [],
        "per_class": None,
    }


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify(
        {
            "ok": True,
            "service": "DeepShield API",
            "version": "1.0.0",
            "model": detector.get_info(),
        }
    )


@app.route("/api/model/load", methods=["POST"])
def api_model_load():
    try:
        detector.load()
        return jsonify({"ok": True, "model": detector.get_info()})
    except Exception:
        logger.exception("Model initialization failed")
        return jsonify({"ok": False, "error": "Model failed to initialize. Check server logs.", "model": detector.get_info()}), 500


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    file_obj = request.files.get("image") or request.files.get("file")
    if file_obj is None:
        return jsonify({"error": "No image uploaded. Send multipart form field 'image'."}), 400

    try:
        result = _process_single_upload(file_obj)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logger.exception("Single image analysis failed")
        return jsonify({"error": "Analysis failed due to an internal server error."}), 500


@app.route("/api/analyze/batch", methods=["POST"])
def api_analyze_batch():
    files = request.files.getlist("images") or request.files.getlist("files")
    if not files:
        return jsonify({"error": "No images uploaded. Send multipart form field 'images'."}), 400
    if len(files) > MAX_BATCH_FILES:
        return jsonify({"error": f"Maximum {MAX_BATCH_FILES} images per batch."}), 400

    batch_id = f"batch_{uuid.uuid4().hex[:12]}"
    created_at = datetime.now(timezone.utc).isoformat()
    # Create parent batch row first so SQLite foreign key constraint is satisfied
    save_batch(
        {
            "id": batch_id,
            "created_at": created_at,
            "total_images": 0,
            "real_count": 0,
            "fake_count": 0,
            "uncertain_count": 0,
            "avg_confidence": 0.0,
        }
    )

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for f in files:
        try:
            results.append(_process_single_upload(f, batch_id=batch_id))
        except Exception as exc:
            errors.append({"filename": f.filename or "unknown", "error": str(exc)})

    if not results:
        delete_batch(batch_id)
        return jsonify({"error": "All uploaded files failed analysis.", "details": errors}), 400

    real_count = sum(1 for r in results if r["verdict"] == "REAL")
    fake_count = sum(1 for r in results if r["verdict"] == "AI-GENERATED")
    uncertain_count = sum(1 for r in results if r["verdict"] == "UNCERTAIN")
    avg_conf = round(sum(r["confidence"] for r in results) / len(results), 2)

    batch_summary = {
        "id": batch_id,
        "created_at": created_at,
        "total_images": len(results),
        "failed_images": len(errors),
        "real_count": real_count,
        "fake_count": fake_count,
        "uncertain_count": uncertain_count,
        "avg_confidence": avg_conf,
    }
    save_batch(batch_summary)

    return jsonify({"batch": batch_summary, "results": results, "errors": errors})


@app.route("/api/history", methods=["GET"])
def api_history():
    try:
        raw_limit = int(request.args.get("limit", 100))
        raw_offset = int(request.args.get("offset", 0))
    except ValueError:
        return jsonify({"error": "Query parameters 'limit' and 'offset' must be integers."}), 400

    limit = max(1, min(raw_limit, 200))
    offset = max(0, raw_offset)
    verdict = request.args.get("verdict")
    search = request.args.get("search")
    items, total = list_scans(limit=limit, offset=offset, verdict=verdict, search=search)
    return jsonify({"items": items, "total": total, "limit": limit, "offset": offset})


@app.route("/api/history/<scan_id>", methods=["GET"])
def api_history_detail(scan_id: str):
    item = get_scan(scan_id)
    if not item:
        return jsonify({"error": "Scan record not found."}), 404
    return jsonify(item)


@app.route("/api/history/<scan_id>", methods=["DELETE"])
def api_history_delete(scan_id: str):
    removed = delete_scan(scan_id)
    if removed is None:
        return jsonify({"error": "Scan record not found."}), 404
    _remove_media_files(removed)
    return jsonify({"ok": True, "deleted_id": scan_id})


@app.route("/api/history", methods=["DELETE"])
def api_history_clear():
    removed_list = clear_all_scans()
    for item in removed_list:
        _remove_media_files(item)
    return jsonify({"ok": True, "deleted_count": len(removed_list)})


@app.route("/api/dashboard", methods=["GET"])
def api_dashboard():
    stats = get_dashboard_stats()
    metrics = _load_metrics()
    return jsonify(
        {
            "analytics": stats,
            "model_metrics": metrics,
            "model_info": detector.get_info(),
        }
    )


@app.route("/api/evaluate", methods=["GET"])
def api_evaluate():
    return jsonify(_load_metrics())


@app.route("/api/media/<path:filename>", methods=["GET"])
def api_media(filename: str):
    return send_from_directory(str(MEDIA_DIR), filename)


# ---------------------------------------------------------------------------
# Serve built React frontend when available
# ---------------------------------------------------------------------------

@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path: str):
    if path.startswith("api/"):
        return jsonify({"error": "API route not found."}), 404
    if FRONTEND_DIST.exists():
        dist_root = FRONTEND_DIST.resolve()
        candidate = (dist_root / path).resolve()
        if path and _is_within(candidate, dist_root) and candidate.is_file():
            return send_from_directory(str(dist_root), path)
        return send_from_directory(str(dist_root), "index.html")
    return jsonify(
        {
            "service": "DeepShield Backend API",
            "status": "running",
            "note": "Build frontend (`npm run build` in DeepShield/frontend) to serve UI here.",
        }
    )


def _warmup_model_background() -> None:
    if os.environ.get("DEEPSHIELD_SKIP_WARMUP") == "1":
        return
    try:
        detector.load()
    except Exception as exc:
        logger.warning("Background warmup skipped: %s", exc)


if __name__ == "__main__":
    host = os.environ.get("DEEPSHIELD_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 5000))
    print(f"[DeepShield] Starting server at http://{host}:{port}")
    threading.Thread(target=_warmup_model_background, daemon=True).start()
    app.run(host=host, port=port, debug=False, threaded=True)
