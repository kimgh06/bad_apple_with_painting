"""Build hybrid thumbnail cache for fast rendering without losing 8x8 quality.

Reads all unique rel_path entries from data/catalog.json, resizes each original
proportionally so its smaller side is at least min_side (default 360) without
upscaling, saves JPEG quality 92 to data/thumbs/<rel_path>, and writes
data/thumbs/index.json mapping rel_path -> [orig_w, orig_h].
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "data" / "catalog.json"
THUMBS_DIR = ROOT / "data" / "thumbs"
INDEX_PATH = THUMBS_DIR / "index.json"


def _build_one(
    rel_path: str,
    existing_dims: list[int] | None,
    min_side: int,
    quality: int,
    overwrite: bool,
) -> tuple[str, list[int] | None, str]:
    orig_path = ROOT / rel_path
    thumb_path = THUMBS_DIR / rel_path

    if not overwrite and thumb_path.exists() and existing_dims is not None and len(existing_dims) == 2:
        return rel_path, [int(existing_dims[0]), int(existing_dims[1])], "skipped"

    if not orig_path.exists():
        return rel_path, None, "missing"

    bgr = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return rel_path, None, "error"

    orig_h, orig_w = bgr.shape[:2]
    dims = [int(orig_w), int(orig_h)]

    if not overwrite and thumb_path.exists():
        return rel_path, dims, "skipped"

    min_dim = min(orig_w, orig_h)
    if min_dim > min_side:
        scale = float(min_side) / float(min_dim)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        thumb = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        thumb = bgr

    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(thumb_path), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return rel_path, dims, "error"
    return rel_path, dims, "built"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build hybrid JPEG thumbnail cache")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker threads")
    parser.add_argument("--min-side", type=int, default=360, help="Target minimum side length (no upscaling)")
    parser.add_argument("--quality", type=int, default=92, help="JPEG quality (1-100)")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing thumbnails")
    return parser.parse_args()


def main() -> None:
    cv2.setNumThreads(1)
    args = parse_args()

    if not CATALOG_PATH.exists():
        raise FileNotFoundError(f"Catalog missing: {CATALOG_PATH}. Run `make catalog` first.")

    catalog: dict[str, Any] = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = catalog.get("items", [])
    rel_paths = sorted({str(it["rel_path"]) for it in items if it.get("rel_path")})

    existing_index: dict[str, list[int]] = {}
    if INDEX_PATH.exists():
        try:
            loaded = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_index = loaded
        except Exception:
            existing_index = {}

    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    new_index: dict[str, list[int]] = {}
    built = 0
    skipped = 0
    missing = 0
    errors = 0

    print(
        f"[thumbs] processing {len(rel_paths)} unique artworks "
        f"(workers={args.workers}, min_side={args.min_side}, quality={args.quality})",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(
                _build_one,
                rel_path,
                existing_index.get(rel_path),
                args.min_side,
                args.quality,
                args.overwrite,
            )
            for rel_path in rel_paths
        ]
        done = 0
        for fut in as_completed(futures):
            rel_path, dims, status = fut.result()
            if dims is not None:
                new_index[rel_path] = dims
            if status == "built":
                built += 1
            elif status == "skipped":
                skipped += 1
            elif status == "missing":
                missing += 1
            else:
                errors += 1
            done += 1
            if done % 1000 == 0 or done == len(rel_paths):
                elapsed = time.time() - t0
                rate = done / max(0.001, elapsed)
                print(
                    f"[thumbs] {done}/{len(rel_paths)} ({rate:.0f}/s) "
                    f"built={built} skipped={skipped} missing={missing} errors={errors}",
                    flush=True,
                )

    tmp_index = INDEX_PATH.with_suffix(".json.tmp")
    tmp_index.write_text(json.dumps(new_index, ensure_ascii=False), encoding="utf-8")
    tmp_index.replace(INDEX_PATH)

    elapsed = time.time() - t0
    print(
        f"[thumbs] done in {elapsed:.1f}s | indexed={len(new_index)} "
        f"built={built} skipped={skipped} missing={missing} errors={errors} -> {INDEX_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
