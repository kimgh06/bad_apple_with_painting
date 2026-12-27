"""Render Bad Apple!! using a shape-first quadtree of Renaissance artworks.

Matches each quadtree block's internal 16x12 silhouette shape against a multi-crop
catalog of Renaissance paintings/prints/drawings (zero blending needed by default!).
Deduplicates by parent artwork so the same painting is avoided within a frame,
across a decaying temporal cooldown, and balanced globally via usage penalties.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import pickle
import shutil
import subprocess
import sys
import time
from collections import Counter, OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "data" / "catalog.json"
SHAPES_PATH = ROOT / "data" / "catalog_shapes.npy"
EDGES_PATH = ROOT / "data" / "catalog_edges.npy"
GRAD_PATH = ROOT / "data" / "catalog_grad.npy"
ARTISTS_PATH = ROOT / "config" / "artists.json"
THUMBS_DIR = ROOT / "data" / "thumbs"
THUMB_INDEX_PATH = THUMBS_DIR / "index.json"
TILES_DIR = ROOT / "data" / "tiles"
ATLAS_MAX_PX = 23 * 17
EXCLUDE_KEYS_PATH = ROOT / "data" / "meta" / "exclude_keys.json"
THUMB_MAX_W = 360
THUMB_MAX_H = 270
DEFAULT_VIDEO = ROOT / "input" / "bad_apple_video.mp4"
DEFAULT_AUDIO = ROOT / "input" / "bad_apple_audio.m4a"
OUTPUT_DIR = ROOT / "output"

DEFAULT_GRID_SIZE = 16
CANVAS_W = 1440
CANVAS_H = 1080
SIDEBAR_W = 480
SHAPE_W = 16
SHAPE_H = 12

BORDER_PX_BY_SIZE = {1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 8: 2, 9: 3, 12: 2, 16: 3, 24: 3, 25: 3, 32: 3}


def border_px_for_size(size: int) -> int:
    if size in BORDER_PX_BY_SIZE:
        return BORDER_PX_BY_SIZE[size]
    if size <= 1:
        return 0
    if size <= 3:
        return 1
    if size <= 12:
        return 2
    return 3
BORDER_COLORS_BGR = {
    "gold": (74, 147, 184),
    "dark": (23, 25, 28),
    "sepia": (52, 74, 96),
    "gray": (118, 118, 118),
    "adaptive": (0, 0, 0),
    "none": (0, 0, 0),
}


_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, size=size)
                _FONT_CACHE[size] = font
                return font
            except Exception:
                continue
    font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


class ByteLRU(OrderedDict[Any, np.ndarray]):
    """LRU of arrays bounded by total bytes (entry counts say nothing about RAM use)."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__()
        self.max_bytes = max_bytes
        self.nbytes = 0

    def put(self, key: Any, arr: np.ndarray) -> None:
        old = self.pop(key, None)
        if old is not None:
            self.nbytes -= old.nbytes
        self[key] = arr
        self.nbytes += arr.nbytes
        while self.nbytes > self.max_bytes and len(self) > 1:
            self.nbytes -= self.popitem(last=False)[1].nbytes


class TileCache:
    """LRU cache of resized 4:3 BGR tiles keyed by (item_idx, tw, th).

    Uses data/thumbs/ for small tiles (tw <= 360 and th <= 270) with scaled
    crop coordinates from data/thumbs/index.json, and always reads full-res
    originals for larger tiles (e.g. 8x8 = 720x540) for 0% quality loss.
    """

    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items
        self._cache = ByteLRU(128 << 20)
        self._raw_cache = ByteLRU(192 << 20)
        self._thumb_cache = ByteLRU(128 << 20)
        self._thumb_exists: dict[str, bool] = {}
        self._thumb_index: dict[str, tuple[int, int]] = {}
        self._mean_bgr: dict[int, np.ndarray] = {}
        self._atlas: dict[tuple[int, int], np.ndarray] = {}
        self._load_thumb_index()

    def open_atlas(self) -> None:
        """Memory-map prebuilt tiny tiles (see build_tile_atlas); all workers share the pages."""
        for path in atlas_dir().glob("*.npy"):
            tiles = np.load(path, mmap_mode="r")
            self._atlas[(tiles.shape[2], tiles.shape[1])] = tiles

    def _load_thumb_index(self) -> None:
        if not THUMB_INDEX_PATH.exists():
            return
        try:
            raw = json.loads(THUMB_INDEX_PATH.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        for rel_path, dims in raw.items():
            if isinstance(dims, (list, tuple)) and len(dims) == 2:
                ow = int(dims[0])
                oh = int(dims[1])
                if ow > 0 and oh > 0:
                    self._thumb_index[str(rel_path)] = (ow, oh)

    def reset_tiles(self) -> None:
        """Forget tiles and their mean colors, which steer later picks: a chunk's output must
        not depend on which chunks this worker rendered before. Decoded images stay cached."""
        self._cache = ByteLRU(self._cache.max_bytes)
        self._mean_bgr.clear()

    def get_mean_bgr(self, idx: int) -> np.ndarray | None:
        return self._mean_bgr.get(idx)

    def _resolve_source(
        self, rel_path: str, tw: int, th: int
    ) -> tuple[str, Path, bool, tuple[int, int] | None]:
        if tw <= THUMB_MAX_W and th <= THUMB_MAX_H:
            orig_dims = self._thumb_index.get(rel_path)
            if orig_dims is not None:
                thumb_path = THUMBS_DIR / rel_path
                exists = self._thumb_exists.get(rel_path)
                if exists is None:
                    exists = thumb_path.exists()
                    self._thumb_exists[rel_path] = exists
                if exists:
                    return f"thumb:{rel_path}", thumb_path, True, orig_dims
        return rel_path, ROOT / rel_path, False, None

    @staticmethod
    def _crop_source(
        src: np.ndarray,
        crop_box: list[int] | tuple[int, int, int, int],
        orig_dims: tuple[int, int] | None,
    ) -> np.ndarray:
        cx0, cy0, cx1, cy1 = crop_box
        src_h, src_w = src.shape[:2]
        if orig_dims is not None:
            orig_w, orig_h = orig_dims
            if orig_w > 0 and orig_h > 0 and (orig_w != src_w or orig_h != src_h):
                sx = float(src_w) / float(orig_w)
                sy = float(src_h) / float(orig_h)
                cx0 = max(0, min(src_w, int(round(cx0 * sx))))
                cy0 = max(0, min(src_h, int(round(cy0 * sy))))
                cx1 = max(0, min(src_w, int(round(cx1 * sx))))
                cy1 = max(0, min(src_h, int(round(cy1 * sy))))
        crop = src[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            return src
        return crop

    def _load_source(self, src_key: str, path: Path, is_thumb: bool) -> np.ndarray | None:
        store = self._raw_cache
        if is_thumb:
            store = self._thumb_cache
        if src_key in store:
            store.move_to_end(src_key)
            return store[src_key]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None
        store.put(src_key, bgr)
        return bgr

    def get(self, idx: int, tw: int, th: int) -> np.ndarray:
        key = (idx, tw, th)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        item = self.items[idx]
        atlas = self._atlas.get((tw, th))
        if atlas is not None:
            tile = np.array(atlas[item["catalog_idx"]])
            if idx not in self._mean_bgr:
                self._mean_bgr[idx] = tile.mean(axis=(0, 1)).astype(np.float32) / 255.0
            return tile
        src_key, path, is_thumb, orig_dims = self._resolve_source(item["rel_path"], tw, th)
        src = self._load_source(src_key, path, is_thumb)
        if src is None:
            tile = np.full((th, tw, 3), int(item.get("mean_luma", 128)), dtype=np.uint8)
        else:
            crop = self._crop_source(src, item["crop_box"], orig_dims)
            interp = cv2.INTER_AREA
            if tw > crop.shape[1] or th > crop.shape[0]:
                interp = cv2.INTER_CUBIC
            tile = cv2.resize(crop, (tw, th), interpolation=interp)
        self._cache.put(key, tile)
        if idx not in self._mean_bgr:
            self._mean_bgr[idx] = tile.mean(axis=(0, 1)).astype(np.float32) / 255.0
        return tile

    def prefetch(self, keys: list[tuple[int, int, int]], pool: ThreadPoolExecutor | None) -> None:
        if pool is None:
            return
        missing: list[tuple[int, int, int]] = []
        seen: set[tuple[int, int, int]] = set()
        for key in keys:
            if key not in self._cache and key not in seen and key[1:] not in self._atlas:
                seen.add(key)
                missing.append(key)
        if len(missing) <= 1:
            return

        # Separate disk reads (missing src_key) from already-cached raw/thumb sources
        batch_sources: dict[str, np.ndarray] = {}
        to_read_paths: dict[str, tuple[Path, bool]] = {}
        key_meta: dict[tuple[int, int, int], tuple[str, tuple[int, int] | None]] = {}
        for key in missing:
            idx, tw, th = key
            rel_path = self.items[idx]["rel_path"]
            src_key, path, is_thumb, orig_dims = self._resolve_source(rel_path, tw, th)
            key_meta[key] = (src_key, orig_dims)
            store = self._raw_cache
            if is_thumb:
                store = self._thumb_cache
            if src_key in store:
                store.move_to_end(src_key)
                batch_sources[src_key] = store[src_key]
            elif src_key not in to_read_paths:
                to_read_paths[src_key] = (path, is_thumb)

        def _read_one(entry: tuple[str, tuple[Path, bool]]) -> tuple[str, bool, np.ndarray | None]:
            src_key, (path, is_thumb) = entry
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                return src_key, is_thumb, None
            return src_key, is_thumb, bgr

        if to_read_paths:
            for src_key, is_thumb, bgr in pool.map(_read_one, to_read_paths.items()):
                if bgr is not None:
                    batch_sources[src_key] = bgr
                    store = self._raw_cache
                    if is_thumb:
                        store = self._thumb_cache
                    store.put(src_key, bgr)

        def _resize_one(key: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray]:
            idx, tw, th = key
            item = self.items[idx]
            src_key, orig_dims = key_meta[key]
            src = batch_sources.get(src_key)
            if src is None:
                return key, np.full((th, tw, 3), int(item.get("mean_luma", 128)), dtype=np.uint8)
            crop = self._crop_source(src, item["crop_box"], orig_dims)
            interp = cv2.INTER_AREA
            if tw > crop.shape[1] or th > crop.shape[0]:
                interp = cv2.INTER_CUBIC
            return key, cv2.resize(crop, (tw, th), interpolation=interp)

        for key, tile in pool.map(_resize_one, missing):
            idx = key[0]
            self._cache.put(key, tile)
            if idx not in self._mean_bgr:
                self._mean_bgr[idx] = tile.mean(axis=(0, 1)).astype(np.float32) / 255.0


def compute_quadtree(
    gray_norm: np.ndarray,
    grid_size: int,
    prev_leaves: set[tuple[int, int, int, int]],
    split_thresh: float,
    merge_thresh: float,
    max_block_size: int = 8,
) -> list[tuple[int, int, int, int]]:
    leaves: list[tuple[int, int, int, int]] = []
    h, w = gray_norm.shape
    bw = w / float(grid_size)
    bh = h / float(grid_size)

    def visit(gx: int, gy: int, size: int) -> None:
        if size <= 1:
            leaves.append((gx, gy, 1, 1))
            return
        if max_block_size > 0 and size > max_block_size:
            half = size // 2
            visit(gx, gy, half)
            visit(gx + half, gy, half)
            visit(gx, gy + half, half)
            visit(gx + half, gy + half, half)
            return
        x0 = int(round(gx * bw))
        y0 = int(round(gy * bh))
        x1 = int(round((gx + size) * bw))
        y1 = int(round((gy + size) * bh))
        patch = gray_norm[y0:y1, x0:x1]
        std_val = float(patch.std())

        was_merged = (gx, gy, size, size) in prev_leaves
        thresh = merge_thresh
        if was_merged:
            thresh = split_thresh
        if std_val <= thresh:
            leaves.append((gx, gy, size, size))
            return
        half = size // 2
        visit(gx, gy, half)
        visit(gx + half, gy, half)
        visit(gx, gy + half, half)
        visit(gx + half, gy + half, half)

    # Aligned multi-stage fast path: exact recursive 2x2 quadtree from aligned power-of-2 roots
    if (
        max_block_size > 0
        and grid_size % max_block_size == 0
        and (max_block_size & (max_block_size - 1)) == 0
    ):
        roots = grid_size // max_block_size
        for ry in range(roots):
            for rx in range(roots):
                visit(rx * max_block_size, ry * max_block_size, max_block_size)
        return leaves

    # Power-of-2 fast path when max_block_size is disabled
    if max_block_size <= 0 and grid_size > 0 and (grid_size & (grid_size - 1)) == 0:
        visit(0, 0, grid_size)
        return leaves

    # Non-power-of-2: Greedy Multi-Stage Square Tiling (100% square tiles, exact 4:3)
    if max_block_size <= 0:
        cap = grid_size
    else:
        cap = min(grid_size, max_block_size)

    eff_cap = min(cap, max(2, grid_size // 2))
    min_div = max(2, (eff_cap + 1) // 2)
    top = cap
    if grid_size % cap != 0:
        divisors = [d for d in range(min_div, cap + 1) if grid_size % d == 0]
        if divisors:
            top = max(divisors)

    size_set = {1}
    for p in (2, 4, 8, 16, 32):
        if p <= top:
            size_set.add(p)
    for d in range(2, top + 1):
        if grid_size % d == 0:
            size_set.add(d)
    sizes = sorted(size_set, reverse=True)

    sum_img, sqsum_img = cv2.integral2(gray_norm.astype(np.float64))
    xs = [int(round(i * bw)) for i in range(grid_size + 1)]
    ys = [int(round(i * bh)) for i in range(grid_size + 1)]

    def patch_std(gx: int, gy: int, s: int) -> float:
        x0 = xs[gx]
        y0 = ys[gy]
        x1 = xs[gx + s]
        y1 = ys[gy + s]
        area = (x1 - x0) * (y1 - y0)
        if area <= 0:
            return 0.0
        s1 = sum_img[y1, x1] - sum_img[y0, x1] - sum_img[y1, x0] + sum_img[y0, x0]
        s2 = sqsum_img[y1, x1] - sqsum_img[y0, x1] - sqsum_img[y1, x0] + sqsum_img[y0, x0]
        mean = s1 / area
        var = (s2 / area) - (mean * mean)
        if var <= 0.0:
            return 0.0
        return math.sqrt(var)

    occupied = np.zeros((grid_size, grid_size), dtype=bool)
    prev_by_size: dict[int, list[tuple[int, int]]] = {}
    if prev_leaves:
        for gx, gy, lw, lh in sorted(prev_leaves):
            if lw == lh and lw > 1:
                prev_by_size.setdefault(lw, []).append((gx, gy))

    for s in sizes:
        if s <= 1:
            continue
        # Pass 1 (hysteresis / temporal stability): keep previous tiles of size s
        for gx, gy in prev_by_size.get(s, ()):
            if gx < 0 or gy < 0 or gx + s > grid_size or gy + s > grid_size:
                continue
            if occupied[gy : gy + s, gx : gx + s].any():
                continue
            if patch_std(gx, gy, s) <= split_thresh:
                leaves.append((gx, gy, s, s))
                occupied[gy : gy + s, gx : gx + s] = True

        # Pass 2 (fill remaining): scan cleanly
        limit = grid_size - s + 1
        for gy in range(limit):
            for gx in range(limit):
                if occupied[gy, gx]:
                    continue
                if occupied[gy : gy + s, gx : gx + s].any():
                    continue
                thresh = merge_thresh
                if (gx, gy, s, s) in prev_leaves:
                    thresh = split_thresh
                if patch_std(gx, gy, s) <= thresh:
                    leaves.append((gx, gy, s, s))
                    occupied[gy : gy + s, gx : gx + s] = True

    # Final pass (s == 1): fill all remaining cells
    for gy in range(grid_size):
        for gx in range(grid_size):
            if not occupied[gy, gx]:
                leaves.append((gx, gy, 1, 1))

    return leaves


# (progress, dark_anchor_bgr, light_anchor_bgr) in normalized [0, 1] BGR
# 18 Renaissance pigment palettes synced to key Bad Apple!! character transitions
_SCENE_PALETTE_STOPS: tuple[tuple[float, tuple[float, float, float], tuple[float, float, float]], ...] = (
    # 00:00.0 Intro / Apple — Charcoal & Bone White
    (0.000, (0.15, 0.14, 0.14), (0.80, 0.88, 0.92)),
    # 00:01.7 Reimu — Cinnabar Vermilion
    (0.008, (0.09, 0.06, 0.42), (0.76, 0.82, 0.95)),
    # 00:14.8 Marisa — Naples Yellow / Ochre Gold
    (0.068, (0.06, 0.19, 0.30), (0.52, 0.82, 0.96)),
    # 00:27.3 Patchouli — Amethyst Violet
    (0.125, (0.36, 0.09, 0.26), (0.88, 0.80, 0.90)),
    # 00:36.5 Remilia — Venetian Crimson
    (0.167, (0.10, 0.04, 0.38), (0.78, 0.78, 0.94)),
    # 00:42.1 Sakuya — Prussian Blue & Silver
    (0.192, (0.40, 0.14, 0.05), (0.92, 0.88, 0.82)),
    # 00:50.6 Flandre — Orpiment Gold & Rose
    (0.231, (0.08, 0.16, 0.38), (0.62, 0.80, 0.96)),
    # 00:56.2 Youmu — Celadon Emerald
    (0.257, (0.14, 0.30, 0.08), (0.78, 0.90, 0.84)),
    # 01:02.7 Yuyuko — Sakura Rose Pink
    (0.286, (0.26, 0.10, 0.36), (0.84, 0.80, 0.96)),
    # 01:23.5 Mokou — Flame Burnt Sienna
    (0.381, (0.05, 0.13, 0.40), (0.58, 0.78, 0.95)),
    # 01:50.5 Kaguya — Lacquer Plum & Ivory
    (0.505, (0.28, 0.07, 0.24), (0.86, 0.82, 0.90)),
    # 02:02.4 Reisen — Lavender Woad
    (0.559, (0.36, 0.14, 0.22), (0.90, 0.82, 0.88)),
    # 02:19.6 Yukari — Byzantine Violet & Gold
    (0.637, (0.32, 0.06, 0.30), (0.68, 0.82, 0.94)),
    # 02:27.3 Tenshi — Cobalt Sky & Peach
    (0.673, (0.40, 0.18, 0.06), (0.92, 0.86, 0.78)),
    # 02:47.9 Alice — Smalt Blue & Straw
    (0.766, (0.38, 0.12, 0.08), (0.72, 0.86, 0.92)),
    # 02:58.1 Yuuka — Viridian & Sunflower
    (0.813, (0.10, 0.28, 0.10), (0.56, 0.86, 0.94)),
    # 03:23.7 PC-98 Finale — Claret & Slate
    (0.930, (0.18, 0.08, 0.34), (0.84, 0.82, 0.86)),
    # 03:37.1 Ending — Obsidian & Bone
    (0.991, (0.12, 0.12, 0.12), (0.82, 0.88, 0.92)),
)


def scene_palette_anchors(progress: float) -> tuple[np.ndarray, np.ndarray]:
    """Return cut-snapped (dark_anchor_bgr, light_anchor_bgr) in [0, 1] float32 BGR."""
    p = float(max(0.0, min(1.0, progress)))
    for p_cut, d, l in reversed(_SCENE_PALETTE_STOPS):
        if p >= p_cut:
            return np.array(d, dtype=np.float32), np.array(l, dtype=np.float32)
    _, d_first, l_first = _SCENE_PALETTE_STOPS[0]
    return np.array(d_first, dtype=np.float32), np.array(l_first, dtype=np.float32)


def _bgr_to_ab(bgr: np.ndarray) -> np.ndarray:
    """Convert a single [0, 1] float32 BGR color to centered Lab (a, b) in [-1, 1]."""
    px = np.clip(np.asarray(bgr, dtype=np.float32) * 255.0, 0.0, 255.0).astype(np.uint8).reshape(1, 1, 3)
    lab = cv2.cvtColor(px, cv2.COLOR_BGR2LAB)
    return (lab[0, 0, 1:3].astype(np.float32) - 128.0) / 128.0


@dataclass
class LeafMatch:
    """Catalog-wide dot products for one leaf (rows are views into LeafMatcher buffers)."""

    mean: float
    std: float
    sq: float
    centered_norm: float
    centered_dot: np.ndarray  # shapes @ (leaf - mean)
    edge_corr: np.ndarray | None


class LeafMatcher:
    """Computes leaf-vs-catalog dot products in batches.

    One matrix-matrix product over 16 leaves streams the catalog from RAM once instead
    of 16 times; parallel workers otherwise saturate memory bandwidth.
    """

    BATCH = 16

    def __init__(self, shapes: np.ndarray, edges: np.ndarray | None) -> None:
        self.shapes = shapes
        self.edges = edges
        # Reused buffers: fresh multi-MB arrays would page-fault on every batch
        self._bufs = [np.empty((self.BATCH, shapes.shape[0]), dtype=np.float32) for _ in range(2)]
        self._spec_bufs = [np.empty((self.BATCH, shapes.shape[0]), dtype=np.float32) for _ in range(2)]
        self._patches: list[np.ndarray] = []
        self._pending: list[int] = []
        self._likely: set[int] = set()
        self._ready: dict[int, LeafMatch] = {}
        self._spec: dict[int, LeafMatch] = {}

    def start_frame(self, patches: list[np.ndarray], likely: list[int]) -> None:
        """`likely` lists leaf positions (ascending) expected to need a match this frame."""
        self._patches = patches
        self._pending = likely[::-1]
        self._likely = set(likely)
        self._ready = {}
        self._spec = {}

    def get(self, pos: int) -> LeafMatch:
        if pos not in self._likely:
            # A held tile lost its artwork to an earlier leaf. Its neighbours often do too, and
            # 16 products cost under twice one, so compute the next held leaves speculatively.
            if pos not in self._spec:
                batch = [i for i in range(pos, len(self._patches)) if i not in self._likely][: self.BATCH]
                self._spec = self._compute(batch, self._spec_bufs)
            return self._spec[pos]
        if pos not in self._ready:
            # The GPU path only asks for leaves it could not place, so earlier ones may be skipped
            while self._pending[-1] < pos:
                self._pending.pop()
            batch = [self._pending.pop() for _ in range(min(self.BATCH, len(self._pending)))]
            self._ready = self._compute(batch, self._bufs)
        return self._ready[pos]

    @staticmethod
    def _dot(buf: np.ndarray, vecs: list[np.ndarray], matrix: np.ndarray) -> np.ndarray:
        return np.matmul(np.stack(vecs), matrix.T, out=buf[: len(vecs)])

    def _compute(self, batch: list[int], bufs: list[np.ndarray]) -> dict[int, LeafMatch]:
        vecs = [
            cv2.resize(self._patches[i], (SHAPE_W, SHAPE_H), interpolation=cv2.INTER_AREA).flatten().astype(np.float32)
            for i in batch
        ]
        means = [float(v.mean()) for v in vecs]
        centered = [v - m for v, m in zip(vecs, means)]
        dots = self._dot(bufs[0], centered, self.shapes)
        matches: list[LeafMatch] = []
        grads: list[np.ndarray] = []
        grad_owner: list[LeafMatch] = []
        for row, (i, vec) in enumerate(zip(batch, vecs)):
            m = LeafMatch(
                means[row], float(vec.std()), float(np.dot(vec, vec)), float(np.linalg.norm(centered[row])), dots[row], None
            )
            matches.append(m)
            if m.std <= 0.12 or self.edges is None:
                continue
            p64 = cv2.resize(self._patches[i], (64, 48), interpolation=cv2.INTER_AREA)
            gx = cv2.Sobel(p64, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(p64, cv2.CV_32F, 0, 1, ksize=3)
            if self.edges.shape[1] == SHAPE_W * SHAPE_H * 2:
                gx16 = cv2.resize(gx, (SHAPE_W, SHAPE_H), interpolation=cv2.INTER_AREA).flatten()
                gy16 = cv2.resize(gy, (SHAPE_W, SHAPE_H), interpolation=cv2.INTER_AREA).flatten()
                t_edge = np.concatenate([gx16, gy16], axis=0)
            else:
                mag = np.sqrt(gx * gx + gy * gy)
                t_edge = cv2.resize(mag, (SHAPE_W, SHAPE_H), interpolation=cv2.INTER_AREA).flatten()
            e_norm = float(np.linalg.norm(t_edge))
            if e_norm > 1e-4:
                grads.append(t_edge / e_norm)
                grad_owner.append(m)
        if grads and self.edges is not None:
            for m, row_arr in zip(grad_owner, self._dot(bufs[1], grads, self.edges)):
                m.edge_corr = row_arr
        return dict(zip(batch, matches))


def smallest_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k smallest scores (unordered).

    The k-th smallest of any subsample bounds the global k-th smallest from above, so
    only entries at or below that bound need partitioning.
    """
    sample = scores[::64]
    if sample.shape[0] > k:
        cand = np.flatnonzero(scores <= np.partition(sample, k - 1)[k - 1])
        return cand[np.argpartition(scores[cand], k - 1)[:k]]
    return np.argpartition(scores, k - 1)[:k]


def choose_tile_shape_first(
    match: LeafMatch,
    shape_sums: np.ndarray,
    shape_inv_norms: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    sats: np.ndarray,
    parent_ids: np.ndarray,
    patch_sq: np.ndarray,
    art_penalty: np.ndarray,
    art_used_mask: np.ndarray,
    prev_idx: int | None,
    prev_mean_bgr: np.ndarray | None,
    tile_mean_bgr: np.ndarray,
    tile_ab: np.ndarray,
    tile_has_bgr: np.ndarray,
    rng: np.random.Generator,
    shape_weight: float,
    corr_weight: float,
    edge_weight: float,
    sat_weight: float,
    sticky_bonus: float,
    color_cont_weight: float,
    region_anchor_bgr: np.ndarray | None,
    region_harmony: float,
    top_k: int,
    flat_top_k: int,
    min_tile_luma_norm: float = 0.0,
    min_tile_sat: float = 0.0,
) -> int:
    """Fast vectorized matching over a luma-sorted slice (shapes/means pre-sorted)."""
    target_mean = match.mean
    target_std = match.std

    n_total = means.shape[0]
    # Narrow search to luma neighborhood (min 6,500 candidates) for 3-6x speedup
    lo = int(np.searchsorted(means, target_mean - 0.28, side="left"))
    hi = int(np.searchsorted(means, target_mean + 0.28, side="right"))
    min_win = min(n_total, 6500)
    if (hi - lo) < min_win:
        center = int(np.searchsorted(means, target_mean, side="left"))
        half = min_win // 2
        lo = max(0, center - half)
        hi = min(n_total, lo + min_win)
        lo = max(0, hi - min_win)

    s_means = means[lo:hi]
    s_stds = stds[lo:hi]
    s_sats = sats[lo:hi]
    s_pids = parent_ids[lo:hi]
    s_sq = patch_sq[lo:hi]
    s_bgr = tile_mean_bgr[lo:hi]
    s_ab = tile_ab[lo:hi]
    s_has_bgr = tile_has_bgr[lo:hi]

    inv_dim = 1.0 / float(SHAPE_W * SHAPE_H)
    s_dot = match.centered_dot[lo:hi]
    mse = (s_sq + match.sq - 2.0 * (s_dot + target_mean * shape_sums[lo:hi])) * inv_dim
    mean_w = 0.55
    if target_mean < 0.22 or target_mean > 0.78:
        mean_w = 1.45
    scores = shape_weight * mse + mean_w * np.abs(s_means - target_mean)

    is_solid_dark = target_mean < 0.25 and target_std <= 0.12
    if sat_weight != 0.0:
        scores += sat_weight * s_sats

    if target_std > 0.12 and corr_weight > 0.0:
        scores -= (corr_weight / match.centered_norm) * (s_dot * shape_inv_norms[lo:hi])
        scores += 0.22 * np.maximum(0.0, 0.22 - s_stds)
        if match.edge_corr is not None and edge_weight > 0.0:
            scores -= edge_weight * match.edge_corr[lo:hi]
    else:
        std_pen = 0.55
        if is_solid_dark:
            std_pen = 1.80
        elif target_mean < 0.25:
            std_pen = 0.90
        scores += std_pen * s_stds

    if color_cont_weight > 0.0 and prev_mean_bgr is not None:
        color_dist = sum(np.abs(s_bgr[:, c] - prev_mean_bgr[c]) for c in range(3)) / 3.0
        scores += color_cont_weight * np.where(s_has_bgr, color_dist, 0.15)

    if region_harmony > 0.0 and region_anchor_bgr is not None:
        anchor_ab = _bgr_to_ab(region_anchor_bgr)
        ab_dist = np.hypot(s_ab[:, 0] - anchor_ab[0], s_ab[:, 1] - anchor_ab[1])
        scores += (region_harmony * 2.5) * np.where(s_has_bgr, ab_dist, 0.25)

    scores += art_penalty[s_pids]

    # Hard-exclude any parent artwork already used in this frame, plus pitch-black / monochrome patches
    used_mask = art_used_mask[s_pids]
    blocked_mask = used_mask
    if min_tile_luma_norm > 0.0:
        blocked_mask = blocked_mask | (s_means < min_tile_luma_norm)
    if min_tile_sat > 0.0:
        blocked_mask = blocked_mask | (s_sats < min_tile_sat)
    if prev_idx is not None:
        prev_pid = int(parent_ids[prev_idx])
        prev_bright_ok = min_tile_luma_norm <= 0.0 or float(means[prev_idx]) >= min_tile_luma_norm
        prev_sat_ok = min_tile_sat <= 0.0 or float(sats[prev_idx]) >= min_tile_sat
        if not art_used_mask[prev_pid] and prev_bright_ok and prev_sat_ok and lo <= prev_idx < hi and sticky_bonus > 0.0:
            scores[prev_idx - lo] -= sticky_bonus

    avail_count = int(np.count_nonzero(~blocked_mask))
    if avail_count == 0:
        global_unused_mask = ~art_used_mask[parent_ids]
        global_mask = global_unused_mask
        if min_tile_luma_norm > 0.0:
            global_mask = global_mask & (means >= min_tile_luma_norm)
        if min_tile_sat > 0.0:
            global_mask = global_mask & (sats >= min_tile_sat)
        global_candidates = np.flatnonzero(global_mask)
        if global_candidates.size == 0 and (min_tile_luma_norm > 0.0 or min_tile_sat > 0.0):
            luma_only_mask = global_unused_mask
            if min_tile_luma_norm > 0.0:
                luma_only_mask = luma_only_mask & (means >= min_tile_luma_norm)
            global_candidates = np.flatnonzero(luma_only_mask)
        if global_candidates.size == 0:
            global_candidates = np.flatnonzero(global_unused_mask)
        if global_candidates.size > 0:
            luma_diff = np.abs(means[global_candidates] - target_mean) + art_penalty[parent_ids[global_candidates]]
            if sat_weight != 0.0:
                luma_diff += sat_weight * sats[global_candidates]
            return int(global_candidates[int(np.argmin(luma_diff))])
        # Entire catalog exhausted in one frame; fall back to soft penalty
        scores = scores.copy()
        if min_tile_luma_norm > 0.0:
            scores[s_means < min_tile_luma_norm] += 1e3
        if min_tile_sat > 0.0:
            scores[s_sats < min_tile_sat] += 1e3
        scores[used_mask] += 1e6
        return lo + int(np.argmin(scores))

    scores[blocked_mask] = np.inf

    effective_k = top_k
    if target_std <= 0.12 and flat_top_k > effective_k:
        effective_k = flat_top_k
    if effective_k <= 1:
        return lo + int(np.argmin(scores))
    k = min(effective_k, avail_count)
    if k == scores.shape[0]:
        return lo + int(rng.integers(0, k))
    top_idx = smallest_k(scores, k)
    return lo + int(top_idx[int(rng.integers(0, k))])


def match_tile_color(
    tile: np.ndarray,
    patch: np.ndarray,
    color_mode: str,
    tone_strength: float,
) -> np.ndarray:
    """Harmonize tile color/tone with the target Bad Apple!! block luminance."""
    if color_mode == "none":
        return tile

    work = tile.astype(np.float32)

    if color_mode in ("bw", "sepia"):
        gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if color_mode == "sepia":
            # Warm antique engraving tint
            work = np.stack([gray * 0.84, gray * 0.94, np.clip(gray * 1.05, 0, 255)], axis=-1)
        else:
            work = np.stack([gray, gray, gray], axis=-1)

    if tone_strength > 0.0:
        # Smoothly blend each tile's LAB lightness (and subtle chroma damping in extremes)
        # toward the exact target Bad Apple!! block shape/luminance.
        th, tw = tile.shape[:2]
        target_l = (cv2.resize(patch, (tw, th), interpolation=cv2.INTER_LINEAR) * 255.0).astype(np.float32)
        tile_l = cv2.cvtColor(work.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)

        t_mean = float(target_l.mean())
        t_std = float(target_l.std())
        s_mean = float(tile_l.mean())
        s_std = max(12.0, float(tile_l.std()))

        # Gain/bias contrast match so dark areas turn truly deep and bright areas crisp
        gain = np.clip(0.55 + 0.45 * (t_std / s_std), 0.35, 1.35)
        matched_l = (tile_l - s_mean) * gain + t_mean
        # Also pull pixels softly toward target_l silhouette map
        blended_l = (1.0 - tone_strength) * tile_l + tone_strength * (0.55 * matched_l + 0.45 * target_l)
        blended_l = np.clip(blended_l, 0.0, 255.0)

        scale = blended_l / np.maximum(tile_l, 12.0)
        scale = np.clip(scale, 0.08, 2.2)
        work = work * scale[..., None]

        # Slightly mute loud chroma on near-black / near-white blocks for cleaner harmony
        extreme = abs((t_mean / 255.0) - 0.5) * 2.0
        if extreme > 0.45:
            desat = min(0.75, (extreme - 0.45) * 1.15 * tone_strength)
            l_bgr = np.repeat(blended_l[..., None], 3, axis=2)
            work = (1.0 - desat) * work + desat * l_bgr

    return np.clip(work, 0, 255).astype(np.uint8)


def apply_vibrance(tile: np.ndarray, vibrance: float) -> np.ndarray:
    """Boost HSV saturation while keeping V (luminance/value) untouched."""
    if abs(vibrance - 1.0) <= 1e-3:
        return tile
    hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32) * vibrance
    hsv[:, :, 1] = np.clip(s, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def align_tile_luma_lab(tile: np.ndarray, target_mean_norm: float, strength: float) -> np.ndarray:
    """Gently shift Lab L channel by a scalar exposure delta toward target_mean_norm."""
    if strength <= 0.0:
        return tile
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    target_l = float(np.clip(target_mean_norm * 255.0, 0.0, 255.0))
    delta = (target_l - float(l_ch.mean())) * strength
    lab[:, :, 0] = np.clip(l_ch + delta, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def stretch_tile_contrast_lab(tile: np.ndarray, factor: float) -> np.ndarray:
    """Stretch Lab L channel around its own mean while leaving (a, b) untouched."""
    if abs(factor - 1.0) <= 1e-3:
        return tile
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    l_mean = float(l_ch.mean())
    lab[:, :, 0] = np.clip((l_ch - l_mean) * factor + l_mean, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _bgr_to_lab_ab_u8(bgr: np.ndarray) -> tuple[float, float]:
    """Convert a single [0, 1] float32 BGR color to OpenCV uint8 Lab (a, b) floats."""
    px = np.clip(np.asarray(bgr, dtype=np.float32) * 255.0, 0.0, 255.0).astype(np.uint8).reshape(1, 1, 3)
    lab = cv2.cvtColor(px, cv2.COLOR_BGR2LAB)
    return float(lab[0, 0, 1]), float(lab[0, 0, 2])


def apply_palette_tint(
    tile: np.ndarray,
    target_mean_norm: float,
    dark_anchor_bgr: np.ndarray,
    light_anchor_bgr: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Gently tint Lab (a, b) toward interpolated palette anchor while keeping L 100% untouched."""
    if strength <= 0.0:
        return tile
    s = float(max(0.0, min(1.0, strength)))
    t = float(max(0.0, min(1.0, target_mean_norm)))
    dark_a, dark_b = _bgr_to_lab_ab_u8(dark_anchor_bgr)
    light_a, light_b = _bgr_to_lab_ab_u8(light_anchor_bgr)
    tgt_a = dark_a * (1.0 - t) + light_a * t
    tgt_b = dark_b * (1.0 - t) + light_b * t

    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB)
    inv_s = 1.0 - s
    lab[:, :, 1] = np.clip(lab[:, :, 1].astype(np.float32) * inv_s + tgt_a * s, 0.0, 255.0).astype(np.uint8)
    lab[:, :, 2] = np.clip(lab[:, :, 2].astype(np.float32) * inv_s + tgt_b * s, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    lines: list[str] = []
    current = ""
    for ch in text:
        test = current + ch
        bbox = draw.textbbox((0, 0), test, font=font)
        if (bbox[2] - bbox[0]) <= max_width or not current:
            current = test
        else:
            lines.append(current.strip())
            current = ch
    if current.strip():
        lines.append(current.strip())
    return lines


def _format_work_entry(rank: int, item: dict[str, Any]) -> str:
    title = str(item.get("title", "Untitled")).replace("\n", " ").strip()
    if len(title) > 36:
        title = title[:35] + "…"
    date_raw = str(item.get("date_display", "")).strip()
    year = ""
    for tok in date_raw.replace("-", " ").replace("/", " ").replace(".", " ").split():
        digits = "".join(ch for ch in tok if ch.isdigit())
        if len(digits) == 4:
            year = digits
            break
    if not year and date_raw:
        year = date_raw[:10]
    if year:
        return f"{rank}. {title}({year})"
    return f"{rank}. {title}"


_TEXT_PAD = 4  # keeps glyph parts that overhang the text origin
_text_masks = ByteLRU(32 << 20)


def _text_mask(text: str, size: int) -> np.ndarray | None:
    """Cached glyph mask, or None when the text advance is not a whole pixel."""
    key = (text, size)
    mask = _text_masks.get(key)
    if mask is None:
        font = load_font(size)
        advance = font.getlength(text)
        if advance != int(advance):
            return None
        img = Image.new("L", (int(advance) + 2 * _TEXT_PAD, 2 * size + 2 * _TEXT_PAD), 0)
        ImageDraw.Draw(img).text((_TEXT_PAD, _TEXT_PAD), text, font=font, fill=255)
        mask = np.array(img)
        _text_masks.put(key, mask)
    else:
        _text_masks.move_to_end(key)
    return mask


def draw_entries_line(draw: ImageDraw.ImageDraw, x: int, y: int, line: str, size: int, fill: tuple[int, int, int]) -> None:
    """draw.text for a sidebar line, assembled from cached "12. " / "Title(Year)" masks."""
    pieces: list[str] = []
    for i, entry in enumerate(line.split("  ")):
        if i:
            pieces.append("  ")
        rank, dot, title = entry.partition(". ")
        if dot and rank.isdigit():
            pieces += [rank + dot, title]
        else:
            pieces.append(entry)
    masks = [_text_mask(p, size) for p in pieces if p]
    if not masks or any(m is None for m in masks):
        draw.text((x, y), line, font=load_font(size), fill=fill)
        return
    buf = np.zeros((masks[0].shape[0], sum(m.shape[1] - 2 * _TEXT_PAD for m in masks) + 2 * _TEXT_PAD), dtype=np.uint8)
    pos = 0
    for m in masks:
        region = buf[:, pos : pos + m.shape[1]]
        np.maximum(region, m, out=region)
        pos += m.shape[1] - 2 * _TEXT_PAD
    draw.bitmap((x - _TEXT_PAD, y - _TEXT_PAD), Image.fromarray(buf), fill=fill)


def render_sidebar(
    frame_items: list[dict[str, Any]],
    tile_count: int,
    grid_size: int,
    unique_used: int,
    total_artworks: int,
    frame_sec: float,
    total_sec: float,
    show_total_text: bool = True,
    show_cells_text: bool = True,
    cum_cells: int | None = None,
) -> np.ndarray:
    panel = Image.new("RGB", (SIDEBAR_W, CANVAS_H), (15, 13, 12))
    draw = ImageDraw.Draw(panel)
    draw.line([(0, 0), (0, CANVAS_H)], fill=(120, 94, 52), width=2)

    gold = (206, 170, 106)
    cream = (232, 224, 210)
    muted = (158, 148, 132)

    pad_x = 10
    top_h = 30
    bot_h = 26
    f_hdr = load_font(13)

    mm_cur = int(frame_sec // 60)
    ss_cur = int(frame_sec % 60)
    mm_tot = int(total_sec // 60)
    ss_tot = int(total_sec % 60)
    draw.text(
        (pad_x, 7),
        f"FRAME WORKS: {len(frame_items)}  |  TILES: {tile_count}/{grid_size * grid_size}",
        font=f_hdr,
        fill=gold,
    )
    draw.text(
        (SIDEBAR_W - 102, 7),
        f"{mm_cur:02d}:{ss_cur:02d}/{mm_tot:02d}:{ss_tot:02d}",
        font=f_hdr,
        fill=muted,
    )
    draw.line([(pad_x, top_h), (SIDEBAR_W - pad_x, top_h)], fill=(70, 58, 42), width=1)

    # Dense full-frame catalog: "1. Title(Year)  2. Title(Year) ..."
    entries = [_format_work_entry(rank, it) for rank, it in enumerate(frame_items, start=1)]
    full_text = "  ".join(entries)
    box_w = SIDEBAR_W - pad_x * 2
    box_h = CANVAS_H - top_h - bot_h - 8

    # Pick the largest font size that fits ALL artworks in this frame tightly across the panel
    chosen_size = 9
    chosen_lines: list[str] = []
    for fsize in (28, 24, 21, 18, 16, 15, 14, 13, 12, 11, 10, 9, 8):
        chars_per_line = max(12, int(box_w / (fsize * 0.46)))
        line_h = max(fsize + 2, int(fsize * 1.18))
        max_lines = max(1, box_h // line_h)
        lines: list[str] = []
        pos = 0
        total_len = len(full_text)
        while pos < total_len:
            end = pos + chars_per_line
            if end >= total_len:
                lines.append(full_text[pos:].lstrip())
                break
            split_at = full_text.rfind("  ", pos, end)
            if split_at <= pos:
                split_at = full_text.rfind(" ", pos, end)
            if split_at <= pos:
                split_at = end
            lines.append(full_text[pos:split_at].lstrip())
            pos = split_at
            if len(lines) > max_lines:
                break
        chosen_size = fsize
        chosen_lines = lines
        if len(lines) <= max_lines:
            break

    line_h = max(chosen_size + 2, int(chosen_size * 1.18))
    max_lines = max(1, box_h // line_h)
    y = top_h + 6
    for i, line in enumerate(chosen_lines[:max_lines]):
        fill = cream
        if i == 0:
            fill = gold
        draw_entries_line(draw, pad_x, y, line, chosen_size, fill)
        y += line_h

    # Thin bottom status strip: cumulative cell count on left, cumulative artwork count on right
    by = CANVAS_H - bot_h
    draw.line([(pad_x, by), (SIDEBAR_W - pad_x, by)], fill=(70, 58, 42), width=1)
    f_cum = load_font(12)
    if show_cells_text:
        if cum_cells is not None:
            cells_text = f"CELLS {cum_cells}"
        else:
            cells_text = f"CELLS {tile_count}/{grid_size * grid_size}"
        draw.text((pad_x, by + 6), cells_text, font=f_cum, fill=muted)
    if show_total_text:
        cum_text = f"TOTAL {unique_used}/{total_artworks}"
        cum_bbox = draw.textbbox((0, 0), cum_text, font=f_cum)
        cum_w = cum_bbox[2] - cum_bbox[0]
        cum_x = SIDEBAR_W - pad_x - cum_w
        draw.text((cum_x, by + 6), cum_text, font=f_cum, fill=muted)

    rgb = np.asarray(panel, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def compute_ssim_simple(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float32)
    b_f = b.astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = cv2.GaussianBlur(a_f, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b_f, (11, 11), 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = cv2.GaussianBlur(a_f * a_f, (11, 11), 1.5) - mu_a2
    sig_b2 = cv2.GaussianBlur(b_f * b_f, (11, 11), 1.5) - mu_b2
    sig_ab = cv2.GaussianBlur(a_f * b_f, (11, 11), 1.5) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float((num / (den + 1e-6)).mean())


def _has_videotoolbox(ffmpeg_bin: str) -> bool:
    if sys.platform != "darwin":
        return False
    try:
        res = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return "h264_videotoolbox" in res.stdout
    except Exception:
        return False


def open_ffmpeg_writer(
    out_path: Path,
    width: int,
    height: int,
    fps: float,
    audio_path: Path | None,
    start_sec: float,
    duration_sec: float | None,
    threads: int = 0,
    codec: str = "auto",
    bitrate: str = "25M",
    crf: int = 18,
    preset: str = "medium",
    stderr: Any = None,
) -> tuple[subprocess.Popen[bytes] | None, str]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None, "mp4v"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
    ]
    if audio_path is not None and audio_path.exists():
        cmd.extend(["-ss", f"{start_sec:.3f}"])
        if duration_sec is not None:
            cmd.extend(["-t", f"{duration_sec:.3f}"])
        cmd.extend(["-i", str(audio_path), "-c:a", "aac", "-b:a", "192k", "-shortest"])

    use_vt = False
    if codec == "videotoolbox":
        use_vt = True
    elif codec == "auto":
        use_vt = _has_videotoolbox(ffmpeg_bin)

    if use_vt:
        chosen_codec = "h264_videotoolbox"
        cmd.extend(["-c:v", "h264_videotoolbox", "-b:v", bitrate, "-pix_fmt", "yuv420p"])
    else:
        chosen_codec = "libx264"
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", preset])
        if threads > 0:
            cmd.extend(["-threads", str(threads)])

    cmd.append(str(out_path))
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr), chosen_codec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render Renaissance Bad Apple!! shape-first quadtree video")
    parser.add_argument("--video", type=str, default=str(DEFAULT_VIDEO))
    parser.add_argument("--audio", type=str, default=str(DEFAULT_AUDIO))
    parser.add_argument(
        "--min-split",
        type=int,
        default=2,
        help="Minimum divisions per side (e.g. 2 -> at least 2x2=4 tiles)",
    )
    parser.add_argument(
        "--max-split",
        type=int,
        default=DEFAULT_GRID_SIZE,
        help="Maximum divisions per side (e.g. 16 -> up to 16x16=256 tiles)",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=None,
        help="Deprecated alias for --max-split (kept for backward compatibility)",
    )
    parser.add_argument(
        "--max-block-size",
        type=int,
        default=None,
        help="Deprecated override for max quadtree block size (default derived from --min-split)",
    )
    parser.add_argument("--layout", choices=["16x9", "4x3"], default="16x9")
    parser.add_argument("--border-style", choices=list(BORDER_COLORS_BGR.keys()), default="adaptive")
    parser.add_argument(
        "--color-mode",
        choices=["none", "tone", "bw", "sepia"],
        default="none",
        help="Optional post color mode (default none = untouched original painting colors)",
    )
    parser.add_argument(
        "--tone-strength",
        type=float,
        default=0.0,
        help="Strength of optional tone shift when color-mode is not none (0.0-1.0)",
    )
    parser.add_argument(
        "--sat-weight",
        type=float,
        default=-0.45,
        help="Selection saturation weight (positive penalizes saturation; negative rewards vibrant paintings)",
    )
    parser.add_argument(
        "--palette-weight",
        type=float,
        default=0.90,
        help="Blend weight for time-based Renaissance scene palette anchors (0.0 disables)",
    )
    parser.add_argument(
        "--palette-tint",
        type=float,
        default=0.35,
        help="Lab (a,b) character palette tint strength keeping L untouched (0.0 = off, 1.0 = full duotone)",
    )
    parser.add_argument(
        "--exclude-json",
        type=str,
        default=None,
        help="Path to JSON artwork parent_key blocklist (default: data/meta/exclude_keys.json if present; '' disables)",
    )
    parser.add_argument(
        "--vibrance",
        type=float,
        default=1.50,
        help="Post-tile luminance-preserving HSV saturation multiplier (1.0 = off)",
    )
    parser.add_argument(
        "--luma-align",
        type=float,
        default=0.10,
        help="Gentle scalar Lab L-channel exposure alignment toward target block luminance (0.0 = off)",
    )
    parser.add_argument(
        "--boundary-contrast",
        type=float,
        default=1.20,
        help="Subtle Lab L-channel contrast stretch factor on boundary tiles around tile mean (1.0 = off)",
    )
    parser.add_argument("--blend-alpha", type=float, default=0.0, help="Optional original luma blend (0.0 = pure paintings)")
    parser.add_argument("--split-thresh", type=float, default=0.11)
    parser.add_argument("--merge-thresh", type=float, default=0.06)
    parser.add_argument("--min-hold", type=int, default=30, help="Min frames to hold a tile (~1.0s at 30fps)")
    parser.add_argument("--change-thresh", type=float, default=0.25, help="Luma flip required to break min-hold")
    parser.add_argument("--sticky-bonus", type=float, default=0.14, help="Bonus to keep existing tile after min-hold")
    parser.add_argument("--color-cont-weight", type=float, default=0.25, help="Temporal RGB continuity weight")
    parser.add_argument(
        "--region-harmony",
        type=float,
        default=1.60,
        help="Per-frame outside (bright) silhouette color-family lock strength (0.0=off)",
    )
    parser.add_argument(
        "--dark-harmony",
        type=float,
        default=2.40,
        help="Stricter per-frame inside (dark/black) silhouette color-family lock strength",
    )
    parser.add_argument("--fade-frames", type=int, default=4, help="Crossfade frames when swapping a tile")
    parser.add_argument(
        "--matcher", choices=["auto", "gpu", "cpu"], default="auto", help="Tile scoring backend (auto: Metal via MLX if installed)"
    )
    parser.add_argument("--shape-weight", type=float, default=2.2, help="Weight on 16x12 pixel MSE")
    parser.add_argument("--corr-weight", type=float, default=0.32, help="Bonus weight on silhouette correlation")
    parser.add_argument("--edge-weight", type=float, default=0.25, help="Bonus weight on Sobel line alignment")
    parser.add_argument("--cooldown", type=int, default=120, help="Frames before reusing same parent artwork")
    parser.add_argument("--cooldown-penalty", type=float, default=0.55, help="Peak penalty during cooldown")
    parser.add_argument("--usage-penalty", type=float, default=0.14, help="Global diversity penalty * log1p(use_count)")
    parser.add_argument("--top-k", type=int, default=1, help="Pick randomly among top-K matches on boundary blocks")
    parser.add_argument("--flat-top-k", type=int, default=10, help="Pick randomly among top-K matches on flat solid blocks")
    parser.add_argument(
        "--min-tile-luma",
        type=float,
        default=38.0,
        help="Minimum allowed patch mean luminance (0-255); excludes pitch-black crops/voids (0 disables)",
    )
    parser.add_argument(
        "--min-tile-sat",
        type=float,
        default=0.14,
        help="Minimum allowed patch HSV saturation (0.0-1.0); excludes monochrome/gray/black sketches (0.0 disables)",
    )
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--compare", choices=["none", "side-by-side", "edge"], default="none")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-audio", action="store_true", help="Skip muxing audio (used by parallel chunk workers)")
    parser.add_argument(
        "--export-used-json",
        type=str,
        default="",
        help="Write JSON list of newly seen parent_id ints per rendered frame",
    )
    parser.add_argument(
        "--export-cells-json",
        type=str,
        default="",
        help="Write JSON list of tile/cell counts per rendered frame",
    )
    parser.add_argument(
        "--no-total-text",
        action="store_true",
        help="Leave the bottom-right TOTAL counter area blank for parallel post-stamping",
    )
    parser.add_argument(
        "--no-cells-text",
        action="store_true",
        help="Leave the bottom-left CELLS counter area blank for parallel post-stamping",
    )
    parser.add_argument("--ff-threads", type=int, default=0, help="FFmpeg encoder threads (0 = auto)")
    parser.add_argument(
        "--io-threads",
        type=int,
        default=6,
        help="Number of TileCache prefetch worker threads",
    )
    parser.add_argument(
        "--codec",
        choices=["auto", "libx264", "videotoolbox"],
        default="auto",
        help="FFmpeg video codec (auto prefers h264_videotoolbox on macOS)",
    )
    parser.add_argument(
        "--bitrate",
        type=str,
        default="25M",
        help="Target video bitrate for h264_videotoolbox (e.g. 25M, 45M)",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="Constant Rate Factor for libx264 (lower is higher quality; e.g. 12 near-lossless, 18 crisp)",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="medium",
        help="Encoding preset for libx264 (e.g. ultrafast, medium, slow)",
    )
    parser.add_argument("--out", type=str, default=str(OUTPUT_DIR / "bad_apple_renaissance.mp4"))
    args = parser.parse_args(argv)
    if args.grid_size is not None:
        grid_size = args.grid_size
    else:
        grid_size = args.max_split
    if grid_size < 1:
        parser.error("--max-split / --grid-size must be >= 1")

    if args.max_block_size is not None:
        max_block_size = args.max_block_size
        if max_block_size > 0:
            args.min_split = max(1, grid_size // max_block_size)
        else:
            args.min_split = 1
    else:
        if args.min_split < 1 or args.min_split > grid_size:
            parser.error(f"--min-split must be between 1 and {grid_size}")
        max_block_size = max(1, grid_size // args.min_split)

    args.grid_size = grid_size
    args.max_split = grid_size
    args.max_block_size = max_block_size
    return args


@dataclass
class RenderContext:
    """Persistent catalog, precomputed shape matrices, TileCache, and I/O thread pool."""

    items: list[dict[str, Any]]
    shapes: np.ndarray
    shape_sums: np.ndarray
    shape_inv_norms: np.ndarray
    edges: np.ndarray | None
    means: np.ndarray
    stds: np.ndarray
    sats: np.ndarray
    patch_sq: np.ndarray
    parent_ids: np.ndarray
    num_artworks: int
    artists_by_slug: dict[str, dict[str, Any]]
    tile_mean_bgr: np.ndarray
    tile_ab: np.ndarray
    tile_has_bgr: np.ndarray
    cache: TileCache
    io_pool: ThreadPoolExecutor
    excluded_artworks: int = 0
    excluded_patches: int = 0
    gpu: Any = None

    def close(self) -> None:
        self.io_pool.shutdown(wait=True)


def _load_exclude_keys(exclude_json: str | Path | None) -> set[str]:
    if exclude_json == "":
        return set()
    if exclude_json is None:
        path = EXCLUDE_KEYS_PATH
    else:
        path = Path(exclude_json)
    if not path.exists():
        return set()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        keys = raw.get("exclude_keys", [])
    elif isinstance(raw, list):
        keys = raw
    else:
        return set()
    return {str(k) for k in keys if k is not None and str(k)}


def load_render_context(io_threads: int = 6, exclude_json: str | Path | None = None) -> RenderContext:
    """Load catalog arrays, TileCache, and prefetch pool once per process."""
    cv2.setNumThreads(1)
    if not CATALOG_PATH.exists() or not SHAPES_PATH.exists():
        raise FileNotFoundError("Shape catalog missing. Run `make catalog` first.")

    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = catalog["items"]
    for i, it in enumerate(items):
        it["catalog_idx"] = i
    shapes = np.load(SHAPES_PATH)
    edges: np.ndarray | None = None
    if GRAD_PATH.exists():
        loaded_grads = np.load(GRAD_PATH)
        if loaded_grads.shape[0] == len(items):
            edges = loaded_grads
    if edges is None and EDGES_PATH.exists():
        loaded_edges = np.load(EDGES_PATH)
        if loaded_edges.shape[0] == len(items):
            edges = loaded_edges
    if not items or shapes.shape[0] != len(items):
        raise RuntimeError("Catalog/shape matrix mismatch. Re-run `make catalog`.")

    excluded_artworks = 0
    excluded_patches = 0
    exclude_set = _load_exclude_keys(exclude_json)
    if exclude_set:
        keep_indices: list[int] = []
        excluded_pids: set[str] = set()
        for i, it in enumerate(items):
            pk = str(it.get("parent_key", it["key"]))
            if pk in exclude_set:
                excluded_pids.add(pk)
                excluded_patches += 1
            else:
                keep_indices.append(i)
        excluded_artworks = len(excluded_pids)
        if excluded_patches > 0:
            if not keep_indices:
                raise RuntimeError("Exclude list filtered out all catalog patches.")
            keep_arr = np.array(keep_indices, dtype=np.int64)
            items = [items[i] for i in keep_indices]
            shapes = np.ascontiguousarray(shapes[keep_arr])
            if edges is not None:
                edges = np.ascontiguousarray(edges[keep_arr])

    # Sort all catalog arrays by mean luminance once so matching can slice fast windows
    raw_means = np.array([it["mean_norm"] for it in items], dtype=np.float32)
    luma_order = np.argsort(raw_means, kind="mergesort")
    items = [items[int(i)] for i in luma_order]
    shapes = np.ascontiguousarray(shapes[luma_order])
    if edges is not None:
        edges = np.ascontiguousarray(edges[luma_order])
    means = np.ascontiguousarray(raw_means[luma_order])
    stds = np.array([it["std_norm"] for it in items], dtype=np.float32)
    sats = np.array([it.get("sat_norm", 0.0) for it in items], dtype=np.float32)
    patch_sq = (shapes * shapes).sum(axis=1).astype(np.float32)
    shape_sums = shapes.sum(axis=1).astype(np.float32)
    shape_norms = np.linalg.norm(shapes - shapes.mean(axis=1, keepdims=True), axis=1)
    shape_inv_norms = np.where(shape_norms > 1e-4, 1.0 / np.maximum(shape_norms, 1e-4), 0.0).astype(np.float32)

    parent_key_to_id: dict[str, int] = {}
    parent_ids = np.empty(len(items), dtype=np.int32)
    for i, it in enumerate(items):
        pk = it.get("parent_key", it["key"])
        if pk not in parent_key_to_id:
            parent_key_to_id[pk] = len(parent_key_to_id)
        parent_ids[i] = parent_key_to_id[pk]
    num_artworks = len(parent_key_to_id)

    artists_by_slug: dict[str, dict[str, Any]] = {}
    if ARTISTS_PATH.exists():
        adata = json.loads(ARTISTS_PATH.read_text(encoding="utf-8"))
        for entry in adata.get("artists", []):
            artists_by_slug[entry["slug"]] = entry

    # Fortran order: matching scans these per column
    tile_mean_bgr = np.zeros((len(items), 3), dtype=np.float32, order="F")
    tile_has_bgr = np.zeros(len(items), dtype=bool)
    for i, it in enumerate(items):
        mbgr = it.get("mean_bgr")
        if mbgr and len(mbgr) == 3:
            tile_mean_bgr[i] = mbgr
            tile_has_bgr[i] = True

    bgr_u8 = np.clip(tile_mean_bgr * 255.0, 0.0, 255.0).astype(np.uint8).reshape(1, len(items), 3)
    lab_all = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB)
    tile_ab = np.asfortranarray((lab_all[0, :, 1:3].astype(np.float32) - 128.0) / 128.0)

    cache = TileCache(items)
    io_pool = ThreadPoolExecutor(max_workers=max(1, int(io_threads)))
    return RenderContext(
        items=items,
        shapes=shapes,
        shape_sums=shape_sums,
        shape_inv_norms=shape_inv_norms,
        edges=edges,
        means=means,
        stds=stds,
        sats=sats,
        patch_sq=patch_sq,
        parent_ids=parent_ids,
        num_artworks=num_artworks,
        artists_by_slug=artists_by_slug,
        tile_mean_bgr=tile_mean_bgr,
        tile_ab=tile_ab,
        tile_has_bgr=tile_has_bgr,
        cache=cache,
        io_pool=io_pool,
        excluded_artworks=excluded_artworks,
        excluded_patches=excluded_patches,
    )


def atlas_dir() -> Path:
    """Atlas folder for the current catalog and thumbnails; rebuilding either gives a new name."""
    stamps = [p.stat() for p in (CATALOG_PATH, THUMB_INDEX_PATH) if p.exists()]
    return TILES_DIR / "-".join(f"{st.st_mtime_ns:x}_{st.st_size:x}" for st in stamps)


def _fill_atlas(tmp_dir: Path, sizes: list[tuple[int, int]], lo: int, hi: int) -> None:
    cv2.setNumThreads(1)
    items = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["items"]
    cache = TileCache(items)
    outs = [(w, h, np.load(tmp_dir / f"{w}x{h}.npy", mmap_mode="r+")) for w, h in sizes]
    for i in range(lo, hi):  # crops of one artwork are adjacent, so each image is decoded once
        for w, h, out in outs:
            out[i] = cache.get(i, w, h)


def build_tile_atlas(grid_size: int, workers: int) -> None:
    """Pre-render every patch at the tiniest tile sizes, which otherwise cost a JPEG decode each."""
    out_dir = atlas_dir()
    sizes: set[tuple[int, int]] = set()
    for span in (1, 2):
        ws, hs = (
            {int(round((g + span) * d / grid_size)) - int(round(g * d / grid_size)) for g in range(0, grid_size - span + 1, span)}
            for d in (CANVAS_W, CANVAS_H)
        )
        sizes |= {(w, h) for w in ws for h in hs if 0 < w * h <= ATLAS_MAX_PX}
    todo = sorted(wh for wh in sizes if not (out_dir / f"{wh[0]}x{wh[1]}.npy").exists())
    if not todo:
        return
    t0 = time.time()
    n = len(json.loads(CATALOG_PATH.read_text(encoding="utf-8"))["items"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_building"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir()
    for w, h in todo:
        np.lib.format.open_memmap(tmp_dir / f"{w}x{h}.npy", mode="w+", dtype=np.uint8, shape=(n, h, w, 3)).flush()
    # Multiples of 8 keep the crops of one artwork in one process
    cuts = [n * k // workers // 8 * 8 for k in range(workers)] + [n]
    mp_ctx = multiprocessing.get_context("spawn")
    procs = [mp_ctx.Process(target=_fill_atlas, args=(tmp_dir, todo, lo, hi)) for lo, hi in zip(cuts, cuts[1:])]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    if any(proc.exitcode != 0 for proc in procs):
        raise RuntimeError("Tile atlas build failed")
    for w, h in todo:
        (tmp_dir / f"{w}x{h}.npy").replace(out_dir / f"{w}x{h}.npy")
    tmp_dir.rmdir()
    for old in TILES_DIR.iterdir():
        if old != out_dir and old.is_dir():
            shutil.rmtree(old)
    print(f"[tiles] built {len(todo)} tile sizes for {n} patches in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


SHARED_ARRAYS = ("shapes", "edges")
RENDER_ITEM_FIELDS = ("rel_path", "crop_box", "mean_luma", "mean_norm", "title", "date_display", "catalog_idx")


def save_shared_context(out_dir: Path) -> None:
    """Write a filtered/sorted context that workers can memory-map (one physical copy)."""
    ctx = load_render_context(io_threads=1)
    fields = {k: v for k, v in vars(ctx).items() if k not in ("cache", "io_pool")}
    for name in SHARED_ARRAYS:
        arr = fields.pop(name)
        if arr is not None:
            np.save(out_dir / f"{name}.npy", arr)
    # Crops of one artwork repeat the same strings; intern so pickle stores each once
    interned: dict[Any, Any] = {}
    fields["items"] = [
        {k: interned.setdefault(it[k], it[k]) if isinstance(it[k], str) else it[k] for k in RENDER_ITEM_FIELDS if k in it}
        for it in ctx.items
    ]
    with (out_dir / "context.pkl").open("wb") as fh:
        pickle.dump(fields, fh, protocol=pickle.HIGHEST_PROTOCOL)
    ctx.close()


def load_shared_context(src_dir: Path, io_threads: int) -> RenderContext:
    cv2.setNumThreads(1)
    with (src_dir / "context.pkl").open("rb") as fh:
        fields = pickle.load(fh)
    for name in SHARED_ARRAYS:
        path = src_dir / f"{name}.npy"
        fields[name] = np.load(path, mmap_mode="r") if path.exists() else None
    cache = TileCache(fields["items"])
    cache.open_atlas()
    return RenderContext(
        **fields,
        cache=cache,
        io_pool=ThreadPoolExecutor(max_workers=max(1, int(io_threads))),
    )


class LeafWeights(NamedTuple):
    is_boundary: bool
    region_anchor: np.ndarray | None
    harmony: float
    sat: float
    corr: float
    edge: float
    prev_idx: int | None
    prev_bgr: np.ndarray | None


def make_gpu_matcher(ctx: RenderContext, args: argparse.Namespace, min_luma: float, min_sat: float) -> Any:
    """GpuMatcher, or None to use the CPU path (no MLX, or a catalog the GPU path does not cover)."""
    if args.matcher == "cpu":
        return None
    try:
        from gpu_matcher import GpuMatcher
    except ImportError:
        if args.matcher == "gpu":
            raise
        return None
    if ctx.edges is None or ctx.edges.shape[1] != SHAPE_W * SHAPE_H * 2 or not ctx.tile_has_bgr.all():
        if args.matcher == "gpu":
            raise RuntimeError("GPU matcher needs catalog_grad.npy and mean_bgr for every patch. Re-run `make catalog`.")
        return None
    key = (min_luma, min_sat)
    if ctx.gpu is None or ctx.gpu[0] != key:
        ctx.gpu = (key, GpuMatcher(ctx, args, min_luma, min_sat))
    ctx.gpu[1].args = args
    return ctx.gpu[1]


def render_segment(
    ctx: RenderContext,
    args: argparse.Namespace,
    progress_cb: Callable[[int, int, float], None] | None = None,
    *,
    quiet: bool = False,
    write_metrics: bool = True,
) -> dict[str, Any]:
    """Render a video segment using an already-loaded RenderContext."""
    items = ctx.items
    matcher = LeafMatcher(ctx.shapes, ctx.edges)
    means = ctx.means
    stds = ctx.stds
    sats = ctx.sats
    patch_sq = ctx.patch_sq
    parent_ids = ctx.parent_ids
    num_artworks = ctx.num_artworks
    tile_mean_bgr = ctx.tile_mean_bgr
    tile_ab = ctx.tile_ab
    tile_has_bgr = ctx.tile_has_bgr
    cache = ctx.cache
    io_pool = ctx.io_pool

    rng = np.random.default_rng(42)
    cache.reset_tiles()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_src_sec = total_src_frames / fps

    start_frame = max(0, int(round(args.start_sec * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    max_frames = total_src_frames - start_frame
    if args.duration > 0:
        max_frames = min(max_frames, int(round(args.duration * fps)))

    out_w = CANVAS_W
    out_h = CANVAS_H
    if args.layout == "16x9":
        out_w = CANVAS_W + SIDEBAR_W
    if args.compare == "side-by-side":
        out_w = CANVAS_W * 2
        out_h = CANVAS_H

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path: Path | None = None
    if not args.no_audio:
        audio_path = Path(args.audio)
    duration_opt: float | None = None
    if args.duration > 0:
        duration_opt = args.duration

    ff_stderr: Any = None
    if quiet:
        ff_stderr = subprocess.DEVNULL

    ff_proc = None
    cv_writer = None
    chosen_codec = "none"
    if not args.live:
        ff_proc, chosen_codec = open_ffmpeg_writer(
            out_path,
            out_w,
            out_h,
            fps,
            audio_path,
            args.start_sec,
            duration_opt,
            threads=args.ff_threads,
            codec=args.codec,
            bitrate=args.bitrate,
            crf=args.crf,
            preset=args.preset,
            stderr=ff_stderr,
        )
        if ff_proc is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            cv_writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))

    prev_leaves: set[tuple[int, int, int, int]] = set()
    # (chosen_idx, since_frame, patch_mean, prev_idx_for_fade, fade_start_frame)
    block_state: dict[tuple[int, int, int, int], tuple[int, int, float, int | None, int]] = {}
    art_last_used = np.full(num_artworks, -999999, dtype=np.int32)
    art_use_count = np.zeros(num_artworks, dtype=np.int32)
    art_used_mask = np.zeros(num_artworks, dtype=bool)
    chunk_seen_pids: set[int] = set()
    used_per_frame: list[list[int]] = []
    cells_per_frame: list[int] = []
    cum_cells = 0
    sidebar_cache_img: np.ndarray | None = None

    featured_idx: int | None = None
    featured_since = -999
    border_color = BORDER_COLORS_BGR[args.border_style]
    min_tile_luma_norm = max(0.0, float(args.min_tile_luma)) / 255.0
    min_tile_sat = max(0.0, float(args.min_tile_sat))
    gpu = make_gpu_matcher(ctx, args, min_tile_luma_norm, min_tile_sat)

    size_totals: Counter[int] = Counter()
    mae_sum = 0.0
    ssim_sum = 0.0
    sep_sum = 0.0
    sep_count = 0
    flicker_sum = 0.0
    metric_frames = 0
    rendered = 0
    last_reported = 0
    paused = False
    t0 = time.time()
    last_display: np.ndarray | None = None

    if not quiet:
        print(
            f"[render] loaded {len(items)} patches from {num_artworks} artworks "
            f"(excluded {ctx.excluded_patches} patches from {ctx.excluded_artworks} artworks) | "
            f"thumbs={len(cache._thumb_index)} codec={chosen_codec} | "
            f"min_split={args.min_split} max_split={args.max_split} "
            f"grid={args.grid_size}x{args.grid_size} max_block={args.max_block_size} "
            f"min_hold={args.min_hold}f fade={args.fade_frames}f "
            f"sticky={args.sticky_bonus} color_cont={args.color_cont_weight} sat={args.sat_weight} "
            f"palette_w={args.palette_weight} palette_tint={args.palette_tint} "
            f"vibrance={args.vibrance} luma_align={args.luma_align} "
            f"boundary_contrast={args.boundary_contrast} "
            f"min_luma={args.min_tile_luma} min_sat={args.min_tile_sat} border={args.border_style}",
            flush=True,
        )

    while rendered < max_frames:
        if args.live and paused and last_display is not None:
            cv2.imshow("Renaissance Bad Apple!! (q:quit, space:pause)", last_display)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = False
            continue

        ok, frame = cap.read()
        if not ok:
            break

        src_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_norm = cv2.resize(src_gray, (256, 192), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        leaves = compute_quadtree(
            gray_norm,
            args.grid_size,
            prev_leaves,
            args.split_thresh,
            args.merge_thresh,
            max_block_size=args.max_block_size,
        )
        prev_leaves = set(leaves)

        # Compute per-artwork temporal cooldown + global usage diversity penalty once per frame
        ages = rendered - art_last_used
        cd_ratio = np.clip(1.0 - (ages.astype(np.float32) / float(max(1, args.cooldown))), 0.0, 1.0)
        art_penalty = args.cooldown_penalty * cd_ratio + args.usage_penalty * np.log1p(art_use_count.astype(np.float32))
        art_penalty_boundary = art_penalty * 0.35

        frame_sec = (start_frame + rendered) / fps
        progress = frame_sec / max(1.0, total_src_sec)
        scene_dark_bgr, scene_light_bgr = scene_palette_anchors(progress)

        canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        art_used_mask.fill(False)
        new_block_state: dict[tuple[int, int, int, int], tuple[int, int, float, int | None, int]] = {}
        size_counts: Counter[int] = Counter()
        replaced = 0

        bw = gray_norm.shape[1] / float(args.grid_size)
        bh = gray_norm.shape[0] / float(args.grid_size)
        canvas_bw = CANVAS_W / float(args.grid_size)
        canvas_bh = CANVAS_H / float(args.grid_size)

        # Precompute patch stats and match larger blocks first, then descending
        # contour/contrast strength (-patch_std) within each size with (gy, gx) tie-break.
        leaf_entries: list[tuple[int, int, int, int, int, int, int, int, np.ndarray, float, float]] = []
        for gx, gy, gw, gh in leaves:
            x0 = int(round(gx * bw))
            y0 = int(round(gy * bh))
            x1 = int(round((gx + gw) * bw))
            y1 = int(round((gy + gh) * bh))
            patch = gray_norm[y0:y1, x0:x1]
            patch_mean = float(patch.mean())
            patch_std = float(patch.std())
            leaf_entries.append((gx, gy, gw, gh, x0, y0, x1, y1, patch, patch_mean, patch_std))
        leaf_entries.sort(key=lambda e: (-(e[2] * e[3]), -e[10], e[1], e[0]))

        best_candidate: tuple[int, int] | None = None
        inside_anchor_bgr: np.ndarray | None = None
        outside_anchor_bgr: np.ndarray | None = None

        # Pass 1: select tiles for all leaves and gather prefetch keys
        draw_jobs: list[tuple[int, int, int, int, int, int, int, int, int, int, int, int | None, int, np.ndarray, float, float, float]] = []
        prefetch_keys: list[tuple[int, int, int]] = []
        def leaf_weights(pos: int) -> LeafWeights:
            """Scoring weights for a leaf given the anchors picked so far in this frame."""
            entry = leaf_entries[pos]
            size_key = max(entry[2], entry[3])
            patch_mean = entry[9]
            is_boundary = entry[10] > 0.12
            prev = block_state.get(entry[:4])
            prev_idx = prev[0] if prev is not None else None
            prev_bgr = cache.get_mean_bgr(prev_idx) if prev_idx is not None else None
            dyn_anchor: np.ndarray | None = None
            scene_anchor: np.ndarray | None = None
            harmony_w = args.region_harmony
            if patch_mean < 0.45:
                dyn_anchor = inside_anchor_bgr
                scene_anchor = scene_dark_bgr
                harmony_w = args.dark_harmony
            elif patch_mean >= 0.55:
                dyn_anchor = outside_anchor_bgr
                scene_anchor = scene_light_bgr

            region_anchor: np.ndarray | None = dyn_anchor
            if args.palette_weight > 0.0 and scene_anchor is not None:
                pw = args.palette_weight
                if not is_boundary and size_key >= 4:
                    pw = min(1.0, pw * 1.25)
                if dyn_anchor is not None:
                    region_anchor = (1.0 - pw) * dyn_anchor + pw * scene_anchor
                else:
                    region_anchor = scene_anchor
                    harmony_w = harmony_w * pw

            # Role separation: boundary blocks prioritize silhouette/gradient matching;
            # large/interior blocks allow richer Renaissance color guided by the scene palette.
            eff_sat_weight = args.sat_weight
            eff_corr_weight = args.corr_weight
            eff_edge_weight = args.edge_weight
            if is_boundary:
                harmony_w *= 0.35
                eff_sat_weight = 0.0
                eff_edge_weight = args.edge_weight * 1.8
                eff_corr_weight = args.corr_weight * 1.5
            elif size_key >= 4:
                eff_sat_weight = args.sat_weight * 0.50
            return LeafWeights(
                is_boundary, region_anchor, harmony_w, eff_sat_weight, eff_corr_weight, eff_edge_weight, prev_idx, prev_bgr
            )

        likely: list[int] = []
        for pos, entry in enumerate(leaf_entries):
            prev = block_state.get(entry[:4])
            # Loosest hold rule below; a wrong guess only costs a smaller batch
            if prev is None or rendered - prev[1] >= args.min_hold or abs(entry[9] - prev[2]) >= args.change_thresh:
                likely.append(pos)
            elif entry[10] > 0.12 and (rendered - prev[1] >= 10 or abs(entry[9] - prev[2]) >= 0.12):
                likely.append(pos)
        patches = [e[8] for e in leaf_entries]
        matcher.start_frame(patches, likely)
        if gpu is not None:
            prev_states = [block_state.get(e[:4]) for e in leaf_entries]
            prev_pids = [int(parent_ids[p[0]]) if p is not None else 0 for p in prev_states]
            gpu.start_frame(patches, [e[9] for e in leaf_entries], likely, prev_pids, leaf_weights, art_penalty, art_used_mask)
        for leaf_pos, (gx, gy, gw, gh, x0, y0, x1, y1, patch, patch_mean, patch_std) in enumerate(leaf_entries):
            size_key = max(gw, gh)
            size_counts[size_key] += 1
            size_totals[size_key] += 1
            is_boundary = patch_std > 0.12

            eff_luma_align = args.luma_align
            eff_boundary_contrast = 1.0
            if is_boundary:
                eff_boundary_contrast = args.boundary_contrast
                if args.luma_align > 0.0:
                    eff_luma_align = max(args.luma_align, 0.35)

            # Interior solid blocks stay calm (1s hold + strict color harmony).
            # Silhouette boundary blocks react faster and prioritize exact shape/edges.
            eff_min_hold = args.min_hold
            eff_change_th = args.change_thresh
            if is_boundary:
                eff_min_hold = min(args.min_hold, 10)
                eff_change_th = min(args.change_thresh, 0.12)

            prev = block_state.get((gx, gy, gw, gh))
            keep_prev = False
            prev_idx_val: int | None = None
            prev_bgr_val: np.ndarray | None = None
            fade_prev_idx: int | None = None
            fade_start_frame = -999999
            if prev is not None:
                prev_idx_val, since_frame, prev_mean, fade_prev_idx, fade_start_frame = prev
                prev_bgr_val = cache.get_mean_bgr(prev_idx_val)
                age = rendered - since_frame
                prev_already_used = bool(art_used_mask[int(parent_ids[prev_idx_val])])
                prev_bright_ok = min_tile_luma_norm <= 0.0 or float(means[prev_idx_val]) >= min_tile_luma_norm
                prev_sat_ok = min_tile_sat <= 0.0 or float(sats[prev_idx_val]) >= min_tile_sat
                if (
                    not prev_already_used
                    and prev_bright_ok
                    and prev_sat_ok
                    and age < eff_min_hold
                    and abs(patch_mean - prev_mean) < eff_change_th
                ):
                    chosen_idx = prev_idx_val
                    since_out = since_frame
                    keep_prev = True

            if not keep_prev:
                lw = leaf_weights(leaf_pos)
                picked: int | None = None
                if gpu is not None:
                    anchors = (inside_anchor_bgr is not None, outside_anchor_bgr is not None)
                    picked = gpu.choose(leaf_pos, prev_idx_val, anchors, rng)
                if picked is not None:
                    chosen_idx = picked
                else:
                    chosen_idx = choose_tile_shape_first(
                        matcher.get(leaf_pos),
                        ctx.shape_sums,
                        ctx.shape_inv_norms,
                        means,
                        stds,
                        sats,
                        parent_ids,
                        patch_sq,
                        art_penalty_boundary if is_boundary else art_penalty,
                        art_used_mask,
                        prev_idx_val,
                        prev_bgr_val,
                        tile_mean_bgr,
                        tile_ab,
                        tile_has_bgr,
                        rng,
                        args.shape_weight,
                        lw.corr,
                        lw.edge,
                        lw.sat,
                        args.sticky_bonus,
                        args.color_cont_weight,
                        lw.region_anchor,
                        lw.harmony,
                        args.top_k,
                        args.flat_top_k,
                        min_tile_luma_norm=min_tile_luma_norm,
                        min_tile_sat=min_tile_sat,
                    )
                if prev_idx_val is not None and prev_idx_val == chosen_idx:
                    since_out = since_frame
                else:
                    since_out = rendered
                    if prev_idx_val is not None:
                        replaced += 1
                        fade_prev_idx = prev_idx_val
                        fade_start_frame = rendered
                pid = int(parent_ids[chosen_idx])
                art_use_count[pid] += 1
            else:
                pid = int(parent_ids[chosen_idx])

            art_used_mask[pid] = True
            art_last_used[pid] = rendered
            new_block_state[(gx, gy, gw, gh)] = (chosen_idx, since_out, patch_mean, fade_prev_idx, fade_start_frame)

            if tile_has_bgr[chosen_idx]:
                item_luma = float(items[chosen_idx].get("mean_norm", 0.5))
                if patch_mean < 0.35 and item_luma < 0.28 and inside_anchor_bgr is None:
                    inside_anchor_bgr = tile_mean_bgr[chosen_idx]
                elif patch_mean >= 0.65 and item_luma > 0.72 and outside_anchor_bgr is None:
                    outside_anchor_bgr = tile_mean_bgr[chosen_idx]

            px0 = int(round(gx * canvas_bw))
            py0 = int(round(gy * canvas_bh))
            px1 = int(round((gx + gw) * canvas_bw))
            py1 = int(round((gy + gh) * canvas_bh))
            tw = px1 - px0
            th = py1 - py0
            prefetch_keys.append((chosen_idx, tw, th))
            if args.fade_frames > 0 and fade_prev_idx is not None:
                fade_age = rendered - fade_start_frame
                if 0 <= fade_age < args.fade_frames:
                    prefetch_keys.append((fade_prev_idx, tw, th))
            draw_jobs.append((gx, gy, gw, gh, px0, py0, px1, py1, tw, th, chosen_idx, fade_prev_idx, fade_start_frame, patch, patch_mean, eff_luma_align, eff_boundary_contrast))

        # Prefetch all missing tile images + resizes concurrently (GIL-free OpenCV C++)
        cache.prefetch(prefetch_keys, io_pool)

        # Pass 2: composite tiles onto canvas from warm cache
        for gx, gy, gw, gh, px0, py0, px1, py1, tw, th, chosen_idx, fade_prev_idx, fade_start_frame, patch, patch_mean, eff_luma_align, eff_boundary_contrast in draw_jobs:
            tile = cache.get(chosen_idx, tw, th)
            cached_bgr = cache.get_mean_bgr(chosen_idx)
            if cached_bgr is not None and not tile_has_bgr[chosen_idx]:
                tile_mean_bgr[chosen_idx] = cached_bgr
                tile_ab[chosen_idx] = _bgr_to_ab(cached_bgr)
                tile_has_bgr[chosen_idx] = True

            # Smooth crossfade on tile swaps so color transitions are gentle on the eyes
            if args.fade_frames > 0 and fade_prev_idx is not None:
                fade_age = rendered - fade_start_frame
                if 0 <= fade_age < args.fade_frames:
                    old_tile = cache.get(fade_prev_idx, tw, th)
                    blend = float(fade_age + 1) / float(args.fade_frames + 1)
                    tile = cv2.addWeighted(old_tile, 1.0 - blend, tile, blend, 0.0)

            tile = match_tile_color(tile, patch, args.color_mode, args.tone_strength)
            tile = apply_vibrance(tile, args.vibrance)
            tile = align_tile_luma_lab(tile, patch_mean, eff_luma_align)
            tile = stretch_tile_contrast_lab(tile, eff_boundary_contrast)
            tile = apply_palette_tint(tile, patch_mean, scene_dark_bgr, scene_light_bgr, args.palette_tint)
            canvas[py0:py1, px0:px1] = tile

            if args.border_style != "none":
                tile_size = max(gw, gh)
                if args.border_style == "adaptive":
                    if tile_size <= 1:
                        thickness = 0
                    elif tile_size <= 4:
                        thickness = 1
                    else:
                        thickness = 2
                    if thickness > 0:
                        m = tile.mean(axis=(0, 1))
                        if float(m.mean()) >= 128.0:
                            b_col = (int(m[0] * 0.86), int(m[1] * 0.86), int(m[2] * 0.86))
                        else:
                            b_col = (
                                min(255, int(m[0] * 1.22 + 12)),
                                min(255, int(m[1] * 1.22 + 12)),
                                min(255, int(m[2] * 1.22 + 12)),
                            )
                        cv2.rectangle(canvas, (px0, py0), (px1 - 1, py1 - 1), b_col, thickness)
                else:
                    thickness = border_px_for_size(tile_size)
                    if thickness > 0:
                        cv2.rectangle(canvas, (px0, py0), (px1 - 1, py1 - 1), border_color, thickness)

            area = gw * gh
            if best_candidate is None or area > best_candidate[0]:
                best_candidate = (area, chosen_idx)

        block_state = new_block_state
        if leaves:
            flicker_sum += replaced / float(len(leaves))

        if args.blend_alpha > 0.0:
            src_big = cv2.resize(src_gray, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LINEAR)
            src_bgr = cv2.cvtColor(src_big, cv2.COLOR_GRAY2BGR)
            canvas = cv2.addWeighted(canvas, 1.0 - args.blend_alpha, src_bgr, args.blend_alpha, 0.0)

        if args.compare == "edge":
            src_big = cv2.resize(src_gray, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LINEAR)
            canny_edges = cv2.Canny(src_big, 80, 160)
            canvas[canny_edges > 0] = (0, 255, 255)

        if best_candidate is not None:
            if featured_idx is None or (rendered - featured_since) >= int(fps * 1.8):
                featured_idx = best_candidate[1]
                featured_since = rendered

        if rendered % 3 == 0:
            eval_src = cv2.resize(src_gray, (320, 240), interpolation=cv2.INTER_AREA)
            eval_dst = cv2.resize(
                cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA
            )
            mae_sum += float(np.abs(eval_src.astype(np.float32) - eval_dst.astype(np.float32)).mean())
            ssim_sum += compute_ssim_simple(eval_src, eval_dst)
            white_mask = eval_src > 200
            black_mask = eval_src < 55
            if white_mask.any() and black_mask.any():
                sep_sum += float(eval_dst[white_mask].mean() - eval_dst[black_mask].mean())
                sep_count += 1
            metric_frames += 1

        if args.export_used_json:
            newly_used: list[int] = []
            for job in draw_jobs:
                j_pid = int(parent_ids[job[10]])
                if j_pid not in chunk_seen_pids:
                    chunk_seen_pids.add(j_pid)
                    newly_used.append(j_pid)
            used_per_frame.append(newly_used)

        frame_cells = len(draw_jobs)
        cum_cells += frame_cells
        if args.export_cells_json:
            cells_per_frame.append(frame_cells)

        frame_sec = (start_frame + rendered) / fps
        if args.compare == "side-by-side":
            src_big = cv2.resize(src_gray, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LINEAR)
            src_bgr = cv2.cvtColor(src_big, cv2.COLOR_GRAY2BGR)
            out_frame = np.hstack([src_bgr, canvas])
        elif args.layout == "16x9":
            seen_pids: set[int] = set()
            frame_items: list[dict[str, Any]] = []
            for job in draw_jobs:
                j_idx = job[10]
                j_pid = int(parent_ids[j_idx])
                if j_pid not in seen_pids:
                    seen_pids.add(j_pid)
                    frame_items.append(items[j_idx])
            if len(draw_jobs) <= num_artworks and len(frame_items) != len(draw_jobs):
                raise AssertionError(
                    f"Duplicate parent artwork in frame {rendered}: "
                    f"{len(frame_items)} unique vs {len(draw_jobs)} draw_jobs"
                )
            unique_used = int(np.count_nonzero(art_use_count))
            sidebar_cache_img = render_sidebar(
                frame_items,
                len(leaves),
                args.grid_size,
                unique_used,
                num_artworks,
                frame_sec,
                total_src_sec,
                show_total_text=not args.no_total_text,
                show_cells_text=not args.no_cells_text,
                cum_cells=cum_cells,
            )
            out_frame = np.hstack([canvas, sidebar_cache_img])
        else:
            out_frame = canvas

        if args.live:
            display = out_frame
            if display.shape[1] > 1440:
                scale = 1440.0 / display.shape[1]
                display = cv2.resize(
                    display, (int(display.shape[1] * scale), int(display.shape[0] * scale)), interpolation=cv2.INTER_AREA
                )
            last_display = display
            cv2.imshow("Renaissance Bad Apple!! (q:quit, space:pause)", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = True
        elif ff_proc is not None and ff_proc.stdin is not None:
            ff_proc.stdin.write(out_frame.tobytes())
        elif cv_writer is not None:
            cv_writer.write(out_frame)

        rendered += 1
        if progress_cb is not None and (rendered == 1 or rendered % 5 == 0 or rendered == max_frames):
            elapsed = time.time() - t0
            rfps = rendered / max(0.001, elapsed)
            progress_cb(rendered, max_frames, rfps)
            last_reported = rendered
        if not quiet and (rendered % 150 == 0 or rendered == max_frames):
            elapsed = time.time() - t0
            rfps = rendered / max(0.001, elapsed)
            uniq = int(np.count_nonzero(art_use_count))
            print(f"[render] frame {rendered}/{max_frames} ({rfps:.1f} fps) unique_art={uniq}", flush=True)

    if progress_cb is not None and rendered > 0 and last_reported != rendered:
        elapsed = time.time() - t0
        rfps = rendered / max(0.001, elapsed)
        progress_cb(rendered, max(rendered, max_frames), rfps)

    cap.release()
    if ff_proc is not None:
        if ff_proc.stdin is not None:
            ff_proc.stdin.close()
        rc = ff_proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg writer exited with code {rc} for {out_path}")
    if cv_writer is not None:
        cv_writer.release()
    if args.live:
        cv2.destroyAllWindows()

    if args.export_used_json:
        used_json_path = Path(args.export_used_json)
        used_json_path.parent.mkdir(parents=True, exist_ok=True)
        used_json_path.write_text(json.dumps(used_per_frame), encoding="utf-8")

    if args.export_cells_json:
        cells_json_path = Path(args.export_cells_json)
        cells_json_path.parent.mkdir(parents=True, exist_ok=True)
        cells_json_path.write_text(json.dumps(cells_per_frame), encoding="utf-8")

    unique_used_final = int(np.count_nonzero(art_use_count))
    metrics = {
        "frames": rendered,
        "min_split": args.min_split,
        "max_split": args.max_split,
        "grid_size": args.grid_size,
        "max_block_size": args.max_block_size,
        "layout": args.layout,
        "color_mode": args.color_mode,
        "tone_strength": args.tone_strength,
        "sat_weight": args.sat_weight,
        "palette_weight": args.palette_weight,
        "palette_tint": args.palette_tint,
        "excluded_artworks": ctx.excluded_artworks,
        "excluded_patches": ctx.excluded_patches,
        "vibrance": args.vibrance,
        "luma_align": args.luma_align,
        "boundary_contrast": args.boundary_contrast,
        "min_tile_luma": args.min_tile_luma,
        "min_tile_sat": args.min_tile_sat,
        "compare": args.compare,
        "blend_alpha": args.blend_alpha,
        "border_style": args.border_style,
        "codec": chosen_codec,
        "thumbs_indexed": len(cache._thumb_index),
        "patches": len(items),
        "artworks_total": num_artworks,
        "unique_artworks_used": unique_used_final,
        "luma_mae": round(mae_sum / max(1, metric_frames), 2),
        "ssim": round(ssim_sum / max(1, metric_frames), 4),
        "contrast_separation": round(sep_sum / max(1, sep_count), 2),
        "flicker_rate": round(flicker_sum / max(1, rendered), 4),
        "tile_size_totals": {str(k): v for k, v in sorted(size_totals.items())},
        "output": str(out_path),
    }
    if write_metrics:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        metrics_path = OUTPUT_DIR / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        if not quiet:
            print(f"[metrics] {json.dumps(metrics, ensure_ascii=False)}", flush=True)
    return metrics


def main() -> None:
    cv2.setNumThreads(1)
    args = parse_args()
    ctx = load_render_context(io_threads=args.io_threads, exclude_json=args.exclude_json)
    try:
        render_segment(ctx, args)
    finally:
        ctx.close()


if __name__ == "__main__":
    main()
