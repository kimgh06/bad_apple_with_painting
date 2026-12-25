"""Build a multi-crop 16x12 silhouette shape catalog from collected artworks.

Reads data/meta/manifest.jsonl and writes:
  - data/catalog.json         (metadata + crop boxes + parent artwork index)
  - data/catalog_shapes.npy   (float32 array [N, 192] of 16x12 luma patches)
  - data/catalog_shapes_n.npy (float32 array [N, 192] zero-mean unit-norm vectors)

Multi-crop extraction turns each painting into 5 (default) or 9 distinct 4:3
sub-compositions so internal dark/bright shapes match curved Bad Apple!! edges.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "data" / "meta" / "manifest.jsonl"
CATALOG_PATH = ROOT / "data" / "catalog.json"
SHAPES_PATH = ROOT / "data" / "catalog_shapes.npy"
SHAPES_NORM_PATH = ROOT / "data" / "catalog_shapes_n.npy"
EDGES_PATH = ROOT / "data" / "catalog_edges.npy"
GRAD_PATH = ROOT / "data" / "catalog_grad.npy"

SHAPE_W = 16
SHAPE_H = 12


def detect_inner_crop(gray: np.ndarray, max_trim_ratio: float = 0.08) -> tuple[int, int, int, int]:
    """Trim uniform outer mat/frame borders up to max_trim_ratio on each side."""
    h, w = gray.shape
    max_y = int(h * max_trim_ratio)
    max_x = int(w * max_trim_ratio)

    def is_uniform(line: np.ndarray) -> bool:
        return float(line.std()) < 8.5

    top = 0
    while top < max_y and is_uniform(gray[top, :]):
        top += 1

    bottom = h
    while (h - bottom) < max_y and is_uniform(gray[bottom - 1, :]):
        bottom -= 1

    left = 0
    while left < max_x and is_uniform(gray[:, left]):
        left += 1

    right = w
    while (w - right) < max_x and is_uniform(gray[:, right - 1]):
        right -= 1

    if (bottom - top) < h // 2 or (right - left) < w // 2:
        return 0, 0, w, h
    return left, top, right, bottom


def center_crop_4x3_box(x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
    cw = x1 - x0
    ch = y1 - y0
    target_ratio = 4.0 / 3.0
    cur_ratio = cw / float(max(1, ch))
    if cur_ratio > target_ratio:
        new_w = max(1, int(round(ch * target_ratio)))
        pad = (cw - new_w) // 2
        return x0 + pad, y0, x0 + pad + new_w, y1
    new_h = max(1, int(round(cw / target_ratio)))
    pad = (ch - new_h) // 2
    return x0, y0 + pad, x1, y0 + pad + new_h


def generate_crop_boxes(
    tx0: int,
    ty0: int,
    tx1: int,
    ty1: int,
    num_crops: int,
) -> list[tuple[int, int, int, int]]:
    full = center_crop_4x3_box(tx0, ty0, tx1, ty1)
    if num_crops <= 1:
        return [full]

    fx0, fy0, fx1, fy1 = full
    fw = fx1 - fx0
    fh = fy1 - fy0
    boxes = [full]

    sw = max(1, int(round(fw * 0.65)))
    sh = max(1, int(round(fh * 0.65)))
    dx = fw - sw
    dy = fh - sh

    # 4 corner quadrants
    boxes.extend(
        [
            (fx0, fy0, fx0 + sw, fy0 + sh),
            (fx0 + dx, fy0, fx1, fy0 + sh),
            (fx0, fy0 + dy, fx0 + sw, fy1),
            (fx0 + dx, fy0 + dy, fx1, fy1),
        ]
    )
    if num_crops > 5:
        mw = max(1, int(round(fw * 0.55)))
        mh = max(1, int(round(fh * 0.55)))
        cx = fx0 + (fw - mw) // 2
        cy = fy0 + (fh - mh) // 2
        boxes.extend(
            [
                (cx, fy0, cx + mw, fy0 + mh),
                (cx, fy1 - mh, cx + mw, fy1),
                (fx0, cy, fx0 + mw, cy + mh),
                (fx1 - mw, cy, fx1, cy + mh),
            ]
        )
    if num_crops > 9:
        tw = max(1, int(round(fw * 0.40)))
        th = max(1, int(round(fh * 0.40)))
        tx = fw - tw
        ty = fh - th
        boxes.extend(
            [
                (fx0, fy0, fx0 + tw, fy0 + th),
                (fx0 + tx, fy0, fx1, fy0 + th),
                (fx0, fy0 + ty, fx0 + tw, fy1),
                (fx0 + tx, fy0 + ty, fx1, fy1),
            ]
        )
    return boxes[:num_crops]


def bucket_of(mean_luma_255: float) -> str:
    if mean_luma_255 < 60.0:
        return "dark"
    if mean_luma_255 > 195.0:
        return "bright"
    return "mid"


def compute_edge_and_grad_vecs(crop_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit-normalized 16x12 Sobel edge magnitude and signed [gx, gy] gradient vectors."""
    small = cv2.resize(crop_gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge16 = cv2.resize(mag, (SHAPE_W, SHAPE_H), interpolation=cv2.INTER_AREA).flatten()
    e_norm = float(np.linalg.norm(edge16))
    if e_norm > 1e-4:
        edge_vec = (edge16 / e_norm).astype(np.float32)
    else:
        edge_vec = np.zeros(SHAPE_W * SHAPE_H, dtype=np.float32)

    gx16 = cv2.resize(gx, (SHAPE_W, SHAPE_H), interpolation=cv2.INTER_AREA).flatten()
    gy16 = cv2.resize(gy, (SHAPE_W, SHAPE_H), interpolation=cv2.INTER_AREA).flatten()
    grad = np.concatenate([gx16, gy16], axis=0)
    g_norm = float(np.linalg.norm(grad))
    if g_norm > 1e-4:
        grad_vec = (grad / g_norm).astype(np.float32)
    else:
        grad_vec = np.zeros(SHAPE_W * SHAPE_H * 2, dtype=np.float32)
    return edge_vec, grad_vec


def index_one(
    raw_entry: dict[str, Any],
    num_crops: int,
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[np.ndarray]] | None:
    rel_path = raw_entry.get("rel_path", "")
    img_path = ROOT / rel_path
    if not img_path.exists():
        return None
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    tx0, ty0, tx1, ty1 = detect_inner_crop(gray)
    boxes = generate_crop_boxes(tx0, ty0, tx1, ty1, num_crops)

    meta_out: list[dict[str, Any]] = []
    shapes_out: list[np.ndarray] = []
    edges_out: list[np.ndarray] = []
    grads_out: list[np.ndarray] = []
    parent_key = raw_entry["key"]

    for c_idx, (cx0, cy0, cx1, cy1) in enumerate(boxes):
        crop = gray[cy0:cy1, cx0:cx1]
        if crop.size == 0 or crop.shape[0] < 48 or crop.shape[1] < 48:
            continue
        vec = (cv2.resize(crop, (SHAPE_W, SHAPE_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0).flatten()
        edge_vec, grad_vec = compute_edge_and_grad_vecs(crop)
        mean_norm = float(vec.mean())
        std_norm = float(vec.std())
        sat_norm = float(sat[cy0:cy1, cx0:cx1].mean()) / 255.0
        mean_bgr = [round(float(v) / 255.0, 4) for v in bgr[cy0:cy1, cx0:cx1].mean(axis=(0, 1))]
        mean_255 = round(mean_norm * 255.0, 2)
        std_255 = round(std_norm * 255.0, 2)

        meta_out.append(
            {
                "key": f"{parent_key}#c{c_idx}",
                "parent_key": parent_key,
                "source": raw_entry["source"],
                "artist_slug": raw_entry["artist_slug"],
                "artist_raw": raw_entry.get("artist_raw", ""),
                "title": raw_entry.get("title", ""),
                "date_display": raw_entry.get("date_display", ""),
                "medium": raw_entry.get("medium", ""),
                "classification": raw_entry.get("classification", ""),
                "repository": raw_entry.get("repository", ""),
                "description": (raw_entry.get("description") or "")[:360],
                "source_url": raw_entry.get("source_url", ""),
                "rel_path": rel_path,
                "crop_box": [int(cx0), int(cy0), int(cx1), int(cy1)],
                "mean_luma": mean_255,
                "std_luma": std_255,
                "mean_norm": round(mean_norm, 4),
                "std_norm": round(std_norm, 4),
                "sat_norm": round(sat_norm, 4),
                "mean_bgr": mean_bgr,
                "bucket": bucket_of(mean_255),
            }
        )
        shapes_out.append(vec)
        edges_out.append(edge_vec)
        grads_out.append(grad_vec)

    if not meta_out:
        return None
    return meta_out, shapes_out, edges_out, grads_out


def load_manifest_rows(limit: int | None) -> list[dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")
    latest: dict[str, dict[str, Any]] = {}
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                latest[row["key"]] = row
            except Exception:
                continue
    rows = list(latest.values())
    if limit is not None and limit > 0:
        return rows[:limit]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-crop 16x12 silhouette catalog")
    parser.add_argument("--workers", type=int, default=8, help="Thread count for image indexing")
    parser.add_argument("--crops", type=int, default=5, help="4:3 crops extracted per painting")
    parser.add_argument("--limit", type=int, default=0, help="Optional max artworks to index (0 = all)")
    args = parser.parse_args()
    if not (1 <= args.crops <= 13):
        parser.error("--crops must be between 1 and 13")

    limit_val: int | None = None
    if args.limit > 0:
        limit_val = args.limit
    rows = load_manifest_rows(limit_val)
    print(f"[catalog] indexing {len(rows)} artworks x {args.crops} crops ({SHAPE_W}x{SHAPE_H} shape) ...", flush=True)

    items: list[dict[str, Any]] = []
    shapes_list: list[np.ndarray] = []
    edges_list: list[np.ndarray] = []
    grads_list: list[np.ndarray] = []
    skipped = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(index_one, row, args.crops) for row in rows]
        for idx, fut in enumerate(as_completed(futures), start=1):
            result = fut.result()
            if result is None:
                skipped += 1
            else:
                meta_out, shapes_out, edges_out, grads_out = result
                items.extend(meta_out)
                shapes_list.extend(shapes_out)
                edges_list.extend(edges_out)
                grads_list.extend(grads_out)
            if idx % 250 == 0 or idx == len(rows):
                print(
                    f"[catalog] processed {idx}/{len(rows)} artworks "
                    f"(patches={len(items)}, skipped={skipped})",
                    flush=True,
                )

    if not items:
        raise RuntimeError("No valid images indexed.")

    order = sorted(range(len(items)), key=lambda i: items[i]["key"])
    items = [items[i] for i in order]
    shapes = np.stack([shapes_list[i] for i in order], axis=0).astype(np.float32)
    edges = np.stack([edges_list[i] for i in order], axis=0).astype(np.float32)
    grads = np.stack([grads_list[i] for i in order], axis=0).astype(np.float32)

    centered = shapes - shapes.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    shapes_norm = np.where(norms > 1e-4, centered / np.maximum(norms, 1e-4), 0.0).astype(np.float32)

    by_bucket: dict[str, int] = defaultdict(int)
    by_source: dict[str, int] = defaultdict(int)
    artists: set[str] = set()
    artworks: set[str] = set()
    for it in items:
        by_bucket[it["bucket"]] += 1
        by_source[it["source"]] += 1
        artists.add(it["artist_slug"])
        artworks.add(it["parent_key"])

    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(SHAPES_PATH, shapes)
    np.save(SHAPES_NORM_PATH, shapes_norm)
    np.save(EDGES_PATH, edges)
    np.save(GRAD_PATH, grads)

    payload = {
        "total": len(items),
        "artworks": len(artworks),
        "crops_per_artwork": args.crops,
        "shape_dim": [SHAPE_W, SHAPE_H],
        "artists": len(artists),
        "buckets": dict(by_bucket),
        "sources": dict(by_source),
        "items": items,
    }
    CATALOG_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(
        f"[catalog] wrote {CATALOG_PATH} patches={len(items)} artworks={len(artworks)} "
        f"artists={len(artists)} buckets={dict(by_bucket)} shapes_mb={shapes.nbytes / (1024 * 1024):.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
