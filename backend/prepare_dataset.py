"""Reproducible, leakage-safe dataset preparation pipeline for DeepShield.

Takes a raw folder containing `real/` and `fake/` (optionally grouped as
`fake/<generator>/...`), deduplicates exact (SHA-256) and near-duplicate
(64-bit aHash within Hamming distance threshold) images BEFORE splitting.
A near-duplicate cluster that contains both real and fake labels is dropped
entirely, and the removed image count is stored in `dataset_integrity.json`.
and writes balanced splits alongside `manifest.csv` and `dataset_integrity.json`.

Supports:
- Validation + Test only (default, ideal for benchmarking the existing Swin model):
    python backend/prepare_dataset.py --input ./benchmark_data/raw --output ./benchmark_data --val-ratio 0.3 --test-ratio 0.7 --train-ratio 0.0
- Full Train + Validation + Test:
    python backend/prepare_dataset.py --input ./benchmark_data/raw --output ./benchmark_data --train-ratio 0.6 --val-ratio 0.2 --test-ratio 0.2

Never writes inside `backend/data/` and never downloads datasets automatically.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_model import (
    DEFAULT_NEAR_DUP_HAMMING,
    FAKE_DIR_NAMES,
    REAL_DIR_NAMES,
    VALID_EXTS,
    collect_labeled_images,
)

BACKEND_DATA_DIR = (Path(__file__).resolve().parent / "data").resolve()

MANIFEST_FIELDS = [
    "relative_path",
    "source_path",
    "split",
    "label",
    "generator",
    "source",
    "license",
    "sha256",
    "ahash",
    "cluster_id",
]


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_ahash_hex(path: Path, hash_size: int = 8) -> tuple[int | None, str]:
    try:
        with Image.open(path) as img:
            gray = img.convert("L").resize((hash_size, hash_size), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.float32)
        mean = float(np.mean(arr))
        bits = (arr >= mean).flatten()
        val = 0
        for b in bits:
            val = (val << 1) | int(bool(b))
        return val, f"{val:016x}"
    except Exception:
        return None, ""


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _ensure_safe_output_dir(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    try:
        resolved.relative_to(BACKEND_DATA_DIR)
        raise ValueError(
            f"Refusing to write benchmark output inside runtime data directory: {BACKEND_DATA_DIR}"
        )
    except ValueError as exc:
        if "Refusing to write" in str(exc):
            raise
    return resolved


def _normalize_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> dict[str, float]:
    ratios = {
        "train": max(0.0, float(train_ratio)),
        "val": max(0.0, float(val_ratio)),
        "test": max(0.0, float(test_ratio)),
    }
    total = sum(ratios.values())
    if total <= 0:
        raise ValueError("At least one split ratio must be > 0.")
    if ratios["test"] <= 0:
        raise ValueError("test_ratio must be > 0 for benchmarking.")
    return {k: v / total for k, v in ratios.items()}


def _assign_clusters_to_splits(
    cluster_ids: list[int],
    ratios: dict[str, float],
    rng: random.Random,
) -> dict[int, str]:
    """Assign duplicate-safe clusters to active splits proportionally and deterministically."""
    shuffled = list(cluster_ids)
    rng.shuffle(shuffled)
    active = [(name, r) for name, r in ratios.items() if r > 0]
    n = len(shuffled)
    if n == 0:
        return {}

    # Guarantee at least 1 cluster in each active split when enough clusters exist
    counts: dict[str, int] = {}
    if n >= len(active):
        assigned_so_far = 0
        for i, (name, r) in enumerate(active):
            if i == len(active) - 1:
                c = n - assigned_so_far
            else:
                c = max(1, int(round(n * r)))
                remaining_splits = len(active) - i - 1
                c = min(c, n - assigned_so_far - remaining_splits)
            counts[name] = c
            assigned_so_far += c
    else:
        # Too few clusters to populate every split; prioritize test -> val -> train
        order = sorted(active, key=lambda x: {"test": 0, "val": 1, "train": 2}[x[0]])
        for i, (name, _) in enumerate(order):
            counts[name] = 1 if i < n else 0

    mapping: dict[int, str] = {}
    cursor = 0
    for name, _ in active:
        cnt = counts.get(name, 0)
        for cid in shuffled[cursor : cursor + cnt]:
            mapping[cid] = name
        cursor += cnt
    return mapping


def _materialize_file(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _verify_split_disjointness(
    records: list[dict[str, Any]],
    threshold: int,
) -> dict[str, Any]:
    """Verify zero exact and zero near-duplicate overlap across distinct splits."""
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_split[r["split"]].append(r)

    split_names = sorted(by_split.keys())
    pair_checks: dict[str, dict[str, Any]] = {}
    total_exact = 0
    total_near = 0

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            sha1 = {r["sha256"] for r in by_split[s1]}
            sha2 = {r["sha256"] for r in by_split[s2]}
            exact = len(sha1 & sha2)

            ah1 = [int(r["ahash"], 16) for r in by_split[s1] if r["ahash"]]
            ah2 = [int(r["ahash"], 16) for r in by_split[s2] if r["ahash"]]
            near = 0
            min_d: int | None = None
            for h1 in ah1:
                if not ah2:
                    break
                d = min(_hamming(h1, h2) for h2 in ah2)
                if min_d is None or d < min_d:
                    min_d = d
                if d <= threshold:
                    near += 1

            total_exact += exact
            total_near += near
            pair_checks[f"{s1}_vs_{s2}"] = {
                "exact_overlap": exact,
                "near_overlap": near,
                "min_hamming": min_d,
            }

    return {
        "cross_split_exact_overlap": total_exact,
        "cross_split_near_overlap": total_near,
        "pairs": pair_checks,
    }


def prepare_dataset(
    input_dir: Path,
    output_dir: Path,
    source_name: str = "unspecified",
    license_name: str = "unspecified",
    train_ratio: float = 0.0,
    val_ratio: float = 0.3,
    test_ratio: float = 0.7,
    seed: int = 42,
    near_dup_threshold: int = DEFAULT_NEAR_DUP_HAMMING,
    mode: str = "copy",
    max_per_group: int | None = None,
) -> dict[str, Any]:
    """Build leakage-safe splits, `manifest.csv`, and `dataset_integrity.json`."""
    if mode not in ("copy", "hardlink"):
        raise ValueError("mode must be 'copy' or 'hardlink'.")

    out_root = _ensure_safe_output_dir(output_dir)
    ratios = _normalize_ratios(train_ratio, val_ratio, test_ratio)
    threshold = max(0, int(near_dup_threshold))
    rng = random.Random(seed)

    real_raw = collect_labeled_images(input_dir, REAL_DIR_NAMES, group_by_subdir=False)
    fake_raw = collect_labeled_images(input_dir, FAKE_DIR_NAMES, group_by_subdir=True)

    if not real_raw or not fake_raw:
        raise ValueError(
            f"Expected non-empty 'real/' and 'fake/' subfolders in {input_dir}. "
            f"Found real={len(real_raw)}, fake={len(fake_raw)}."
        )

    # Optional balanced cap per (label, generator) group
    if max_per_group and max_per_group > 0:
        real_raw = real_raw[:max_per_group]
        grouped_fake: dict[str, list[tuple[Path, str]]] = defaultdict(list)
        for p, gen in fake_raw:
            grouped_fake[gen].append((p, gen))
        fake_raw = []
        for gen in sorted(grouped_fake.keys()):
            fake_raw.extend(grouped_fake[gen][:max_per_group])

    # Inspect hashes and drop exact cross-class duplicates (same bytes labeled BOTH real and fake)
    items: list[dict[str, Any]] = []
    skipped_unreadable = 0
    for path, gen in [(p, "real") for p, _ in real_raw]:
        try:
            sha = _file_sha256(path)
            ah_int, ah_hex = _compute_ahash_hex(path)
            items.append(
                {"src": path, "label": "real", "generator": "real", "sha256": sha, "ah_int": ah_int, "ahash": ah_hex}
            )
        except OSError:
            skipped_unreadable += 1

    for path, gen in fake_raw:
        try:
            sha = _file_sha256(path)
            ah_int, ah_hex = _compute_ahash_hex(path)
            items.append(
                {"src": path, "label": "fake", "generator": gen, "sha256": sha, "ah_int": ah_int, "ahash": ah_hex}
            )
        except OSError:
            skipped_unreadable += 1

    real_shas = {it["sha256"] for it in items if it["label"] == "real"}
    fake_shas = {it["sha256"] for it in items if it["label"] == "fake"}
    cross_class_shas = real_shas & fake_shas

    dropped_cross_class = 0
    clean_items: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    dropped_exact_dups = 0

    for it in items:
        if it["sha256"] in cross_class_shas:
            dropped_cross_class += 1
            continue
        if it["sha256"] in seen_sha:
            dropped_exact_dups += 1
            continue
        seen_sha.add(it["sha256"])
        clean_items.append(it)

    if not clean_items:
        raise ValueError("No usable unique images remained after deduplication.")

    # Cluster near-duplicates globally with Union-Find BEFORE splitting
    uf = _UnionFind(len(clean_items))
    for i in range(len(clean_items)):
        hi = clean_items[i]["ah_int"]
        if hi is None:
            continue
        for j in range(i + 1, len(clean_items)):
            hj = clean_items[j]["ah_int"]
            if hj is None:
                continue
            if _hamming(hi, hj) <= threshold:
                uf.union(i, j)

    clusters: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, it in enumerate(clean_items):
        cid = uf.find(idx)
        it["cluster_id"] = cid
        clusters[cid].append(it)

    # Drop an entire near-duplicate cluster when it mixes real and fake labels.
    # Keeping any member would let the same picture train or test under both classes.
    cross_class_near_clusters = 0
    dropped_cross_class_near_images = 0
    excluded_cluster_ids: set[int] = set()
    cluster_strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    for cid, members in clusters.items():
        labels_in_cluster = {m["label"] for m in members}
        if len(labels_in_cluster) > 1:
            cross_class_near_clusters += 1
            dropped_cross_class_near_images += len(members)
            excluded_cluster_ids.add(cid)
            continue
        primary = members[0]
        stratum = (primary["label"], primary["generator"])
        cluster_strata[stratum].append(cid)

    if not cluster_strata:
        raise ValueError(
            "No usable images remained after removing mixed-label near-duplicate clusters."
        )

    # Stratified cluster-to-split assignment
    cluster_split: dict[int, str] = {}
    for stratum in sorted(cluster_strata.keys()):
        assigned = _assign_clusters_to_splits(cluster_strata[stratum], ratios, rng)
        cluster_split.update(assigned)

    splits_dir = out_root / "splits"
    if splits_dir.exists():
        shutil.rmtree(splits_dir)

    manifest_records: list[dict[str, Any]] = []
    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"real": 0, "fake": 0})
    split_gen_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for idx, it in enumerate(clean_items):
        if it["cluster_id"] in excluded_cluster_ids:
            continue
        split = cluster_split[it["cluster_id"]]
        label = it["label"]
        gen = it["generator"]
        src: Path = it["src"]

        safe_stem = f"{idx:06d}_{src.stem}"
        if label == "real":
            rel_dst = Path("splits") / split / "real" / f"{safe_stem}{src.suffix.lower()}"
        else:
            rel_dst = Path("splits") / split / "fake" / gen / f"{safe_stem}{src.suffix.lower()}"

        _materialize_file(src, out_root / rel_dst, mode=mode)

        split_counts[split][label] += 1
        if label == "fake":
            split_gen_counts[split][gen] += 1

        manifest_records.append(
            {
                "relative_path": rel_dst.as_posix(),
                "source_path": str(src),
                "split": split,
                "label": label,
                "generator": gen,
                "source": source_name,
                "license": license_name,
                "sha256": it["sha256"],
                "ahash": it["ahash"],
                "cluster_id": it["cluster_id"],
            }
        )

    # Write manifest.csv
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_records)

    # Verify post-split disjointness mathematically
    disjointness = _verify_split_disjointness(manifest_records, threshold=threshold)

    integrity_report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(out_root),
        "source": source_name,
        "license": license_name,
        "seed": seed,
        "mode": mode,
        "near_dup_threshold": threshold,
        "ratios_requested": {k: round(v, 4) for k, v in ratios.items()},
        "raw_total_found": len(real_raw) + len(fake_raw),
        "skipped_unreadable": skipped_unreadable,
        "dropped_cross_class_exact_duplicates": dropped_cross_class,
        "dropped_within_class_exact_duplicates": dropped_exact_dups,
        "cross_class_near_duplicate_clusters": cross_class_near_clusters,
        "dropped_cross_class_near_duplicate_images": dropped_cross_class_near_images,
        "kept_unique_images": len(manifest_records),
        "total_clusters": len(clusters),
        "split_counts": {k: dict(v) for k, v in sorted(split_counts.items())},
        "split_generator_counts": {k: dict(sorted(v.items())) for k, v in sorted(split_gen_counts.items())},
        "disjointness_check": disjointness,
        "manifest_path": str(manifest_path),
    }

    integrity_path = out_root / "dataset_integrity.json"
    integrity_path.write_text(json.dumps(integrity_report, indent=2), encoding="utf-8")
    return integrity_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free DeepShield benchmark splits.")
    parser.add_argument("--input", type=Path, required=True, help="Raw folder with real/ and fake/ subfolders")
    parser.add_argument("--output", type=Path, required=True, help="Output folder (must not be inside backend/data/)")
    parser.add_argument("--source", type=str, default="unspecified", help="Dataset source name for provenance")
    parser.add_argument("--license", type=str, default="unspecified", help="Dataset license for provenance")
    parser.add_argument("--train-ratio", type=float, default=0.0, help="Train split ratio (default 0.0 for eval-only)")
    parser.add_argument("--val-ratio", type=float, default=0.3, help="Validation split ratio (calibration)")
    parser.add_argument("--test-ratio", type=float, default=0.7, help="Held-out test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed")
    parser.add_argument(
        "--near-dup-threshold",
        type=int,
        default=DEFAULT_NEAR_DUP_HAMMING,
        help=f"64-bit aHash Hamming distance threshold (default {DEFAULT_NEAR_DUP_HAMMING})",
    )
    parser.add_argument("--mode", choices=["copy", "hardlink"], default="copy")
    parser.add_argument("--max-per-group", type=int, default=None, help="Optional cap per (label, generator)")
    args = parser.parse_args()

    report = prepare_dataset(
        input_dir=args.input,
        output_dir=args.output,
        source_name=args.source,
        license_name=args.license,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        near_dup_threshold=args.near_dup_threshold,
        mode=args.mode,
        max_per_group=args.max_per_group,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
