"""SQLite persistence layer for DeepShield scan history and batch records."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

DB_PATH = Path(__file__).resolve().parent / "data" / "deepshield.db"


@contextlib.contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS batches (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                total_images INTEGER NOT NULL,
                real_count INTEGER NOT NULL,
                fake_count INTEGER NOT NULL,
                uncertain_count INTEGER NOT NULL,
                avg_confidence REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scans (
                id TEXT PRIMARY KEY,
                batch_id TEXT,
                filename TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                verdict TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                confidence REAL NOT NULL,
                ai_probability REAL NOT NULL,
                real_probability REAL NOT NULL,
                model_id TEXT NOT NULL,
                inference_ms REAL NOT NULL,
                original_path TEXT,
                gradcam_path TEXT,
                heatmap_path TEXT,
                ela_path TEXT,
                fft_path TEXT,
                forensics_json TEXT,
                explanation_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (batch_id) REFERENCES batches(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_scans_created_at ON scans(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_scans_verdict ON scans(verdict);
            CREATE INDEX IF NOT EXISTS idx_scans_batch_id ON scans(batch_id);
            """
        )


def save_batch(batch_data: dict[str, Any]) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO batches (
                id, created_at, total_images, real_count, fake_count, uncertain_count, avg_confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                total_images = excluded.total_images,
                real_count = excluded.real_count,
                fake_count = excluded.fake_count,
                uncertain_count = excluded.uncertain_count,
                avg_confidence = excluded.avg_confidence
            """,
            (
                batch_data["id"],
                batch_data.get("created_at") or datetime.now(timezone.utc).isoformat(),
                batch_data["total_images"],
                batch_data["real_count"],
                batch_data["fake_count"],
                batch_data["uncertain_count"],
                batch_data["avg_confidence"],
            ),
        )


def delete_batch(batch_id: str) -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM batches WHERE id = ?", (batch_id,))


def save_scan(scan: dict[str, Any]) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO scans (
                id, batch_id, filename, file_size, image_width, image_height, sha256,
                verdict, risk_level, confidence, ai_probability, real_probability,
                model_id, inference_ms, original_path, gradcam_path, heatmap_path,
                ela_path, fft_path, forensics_json, explanation_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scan["id"],
                scan.get("batch_id"),
                scan["filename"],
                scan["file_size"],
                scan["image_width"],
                scan["image_height"],
                scan["sha256"],
                scan["verdict"],
                scan["risk_level"],
                scan["confidence"],
                scan["ai_probability"],
                scan["real_probability"],
                scan["model_id"],
                scan["inference_ms"],
                scan.get("original_path"),
                scan.get("gradcam_path"),
                scan.get("heatmap_path"),
                scan.get("ela_path"),
                scan.get("fft_path"),
                json.dumps(scan.get("forensics", {})),
                json.dumps(scan.get("explanation", {})),
                scan.get("created_at") or datetime.now(timezone.utc).isoformat(),
            ),
        )


def _row_to_scan_dict(row: sqlite3.Row, include_details: bool = True) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": row["id"],
        "batch_id": row["batch_id"],
        "filename": row["filename"],
        "file_size": row["file_size"],
        "image_width": row["image_width"],
        "image_height": row["image_height"],
        "sha256": row["sha256"],
        "verdict": row["verdict"],
        "risk_level": row["risk_level"],
        "confidence": row["confidence"],
        "ai_probability": row["ai_probability"],
        "real_probability": row["real_probability"],
        "model_id": row["model_id"],
        "inference_ms": row["inference_ms"],
        "original_url": f"/api/media/{row['original_path']}" if row["original_path"] else None,
        "gradcam_url": f"/api/media/{row['gradcam_path']}" if row["gradcam_path"] else None,
        "heatmap_url": f"/api/media/{row['heatmap_path']}" if row["heatmap_path"] else None,
        "ela_url": f"/api/media/{row['ela_path']}" if row["ela_path"] else None,
        "fft_url": f"/api/media/{row['fft_path']}" if row["fft_path"] else None,
        "created_at": row["created_at"],
    }
    if include_details:
        data["forensics"] = json.loads(row["forensics_json"]) if row["forensics_json"] else {}
        data["explanation"] = json.loads(row["explanation_json"]) if row["explanation_json"] else {}
    return data


def list_scans(
    limit: int = 100,
    offset: int = 0,
    verdict: Optional[str] = None,
    search: Optional[str] = None,
) -> tuple[list[dict[str, Any]], int]:
    clauses: list[str] = []
    params: list[Any] = []

    if verdict and verdict.upper() in {"REAL", "AI-GENERATED", "UNCERTAIN"}:
        clauses.append("UPPER(verdict) = ?")
        params.append(verdict.upper())

    if search:
        clauses.append("LOWER(filename) LIKE ?")
        params.append(f"%{search.lower()}%")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with get_connection() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM scans {where_sql}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT * FROM scans {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()

    return [_row_to_scan_dict(r, include_details=True) for r in rows], int(total)


def get_scan(scan_id: str) -> Optional[dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    if not row:
        return None
    return _row_to_scan_dict(row, include_details=True)


def delete_scan(scan_id: str) -> Optional[dict[str, Optional[str]]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT original_path, gradcam_path, heatmap_path, ela_path, fft_path FROM scans WHERE id = ?",
            (scan_id,),
        ).fetchone()
        if not row:
            return None
        conn.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
    return dict(row)


def clear_all_scans() -> list[dict[str, Optional[str]]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT original_path, gradcam_path, heatmap_path, ela_path, fft_path FROM scans"
        ).fetchall()
        conn.execute("DELETE FROM scans")
        conn.execute("DELETE FROM batches")
    return [dict(r) for r in rows]


def get_dashboard_stats() -> dict[str, Any]:
    with get_connection() as conn:
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                SUM(CASE WHEN UPPER(verdict) = 'REAL' THEN 1 ELSE 0 END) AS real_count,
                SUM(CASE WHEN UPPER(verdict) = 'AI-GENERATED' THEN 1 ELSE 0 END) AS fake_count,
                SUM(CASE WHEN UPPER(verdict) = 'UNCERTAIN' THEN 1 ELSE 0 END) AS uncertain_count,
                AVG(confidence) AS avg_confidence,
                AVG(inference_ms) AS avg_inference_ms
            FROM scans
            """
        ).fetchone()

        batch_count = conn.execute("SELECT COUNT(*) FROM batches").fetchone()[0]

        risk_rows = conn.execute(
            "SELECT risk_level, COUNT(*) AS cnt FROM scans GROUP BY risk_level"
        ).fetchall()

        trend_rows = conn.execute(
            """
            SELECT
                SUBSTR(created_at, 1, 10) AS day,
                COUNT(*) AS total,
                SUM(CASE WHEN UPPER(verdict) = 'REAL' THEN 1 ELSE 0 END) AS real_count,
                SUM(CASE WHEN UPPER(verdict) = 'AI-GENERATED' THEN 1 ELSE 0 END) AS fake_count
            FROM scans
            GROUP BY day
            ORDER BY day ASC
            LIMIT 30
            """
        ).fetchall()

        conf_rows = conn.execute("SELECT confidence FROM scans").fetchall()

        recent_rows = conn.execute(
            "SELECT * FROM scans ORDER BY created_at DESC LIMIT 6"
        ).fetchall()

    # Build confidence distribution histogram
    buckets = [
        {"range": "50–60%", "min": 50, "max": 60, "count": 0},
        {"range": "60–70%", "min": 60, "max": 70, "count": 0},
        {"range": "70–80%", "min": 70, "max": 80, "count": 0},
        {"range": "80–90%", "min": 80, "max": 90, "count": 0},
        {"range": "90–100%", "min": 90, "max": 100.1, "count": 0},
    ]
    for r in conf_rows:
        c = float(r["confidence"])
        for b in buckets:
            if b["min"] <= c < b["max"]:
                b["count"] += 1
                break

    return {
        "total_scans": int(totals["total_scans"] or 0),
        "real_count": int(totals["real_count"] or 0),
        "fake_count": int(totals["fake_count"] or 0),
        "uncertain_count": int(totals["uncertain_count"] or 0),
        "batch_count": int(batch_count or 0),
        "avg_confidence": round(float(totals["avg_confidence"] or 0.0), 2),
        "avg_inference_ms": round(float(totals["avg_inference_ms"] or 0.0), 1),
        "risk_distribution": {r["risk_level"]: int(r["cnt"]) for r in risk_rows},
        "confidence_distribution": [
            {"range": b["range"], "count": b["count"]} for b in buckets
        ],
        "daily_trend": [
            {
                "date": r["day"],
                "total": int(r["total"]),
                "real": int(r["real_count"] or 0),
                "ai_generated": int(r["fake_count"] or 0),
            }
            for r in trend_rows
        ],
        "recent_scans": [_row_to_scan_dict(r, include_details=False) for r in recent_rows],
    }
