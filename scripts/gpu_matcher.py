"""Metal (MLX) tile scoring: same formula as render_video.choose_tile_shape_first.

The GPU scores 64 leaves against every eligible patch at once. The CPU then picks tiles in
leaf order, because each pick blocks its artwork for the leaves that follow.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cv2
import mlx.core as mx
import numpy as np

from render_video import SHAPE_H, SHAPE_W, LeafWeights, _bgr_to_ab

BATCH = 64


def _score(c: dict[str, mx.array], vecs: mx.array, grads: mx.array, p: mx.array, pen: mx.array) -> mx.array:
    def col(i: int) -> mx.array:
        return p[:, i : i + 1]

    mean, sq, w_mse, w_mean, w_sat, w_std, w_low, w_corr, w_edge, w_cont, w_harm, w_pen = (col(i) for i in range(12))
    dot = vecs @ c["shapes_t"]
    s = w_mse * (c["patch_sq"] + sq - 2.0 * (dot + mean * c["shape_sums"]))
    s = s + w_mean * mx.abs(c["means"] - mean) + w_sat * c["sats"] + w_std * c["stds"] + w_low * c["low_std"]
    s = s - w_corr * (dot * c["shape_inv_norms"])
    s = s + w_cont * (mx.abs(c["b"] - col(12)) + mx.abs(c["g"] - col(13)) + mx.abs(c["r"] - col(14)))
    s = s + w_harm * mx.sqrt(mx.square(c["la"] - col(15)) + mx.square(c["lb"] - col(16)))
    s = s + w_pen * pen[c["parent_ids"]]
    n_edge = grads.shape[0]
    if n_edge:
        edge = w_edge[:n_edge] * (grads @ c["edges_t"])
        if n_edge == s.shape[0]:
            return s - edge
        return mx.concatenate([s[:n_edge] - edge, s[n_edge:]], axis=0)
    return s


class GpuMatcher:
    def __init__(self, ctx: Any, args: Any, min_luma_norm: float, min_sat: float) -> None:
        mx.set_cache_limit(128 << 20)
        ok = np.ones(len(ctx.means), dtype=bool)
        if min_luma_norm > 0.0:
            ok &= ctx.means >= min_luma_norm
        if min_sat > 0.0:
            ok &= ctx.sats >= min_sat
        self.eligible = np.flatnonzero(ok)
        # float64: searching a float32 array with a Python float converts the whole array per call
        self.means = ctx.means.astype(np.float64)
        self.pids = ctx.parent_ids[self.eligible]
        self.args = args
        e = self.eligible
        cat = {k: mx.array(getattr(ctx, k)[e]) for k in ("means", "stds", "sats", "patch_sq", "shape_sums", "shape_inv_norms", "parent_ids")}
        cat["low_std"] = mx.maximum(0.0, 0.22 - cat["stds"])
        for i, k in enumerate("bgr"):
            cat[k] = mx.array(ctx.tile_mean_bgr[e, i])
        cat["la"] = mx.array(ctx.tile_ab[e, 0])
        cat["lb"] = mx.array(ctx.tile_ab[e, 1])
        cat["shapes_t"] = mx.contiguous(mx.array(ctx.shapes[e]).T)
        cat["edges_t"] = mx.contiguous(mx.array(ctx.edges[e]).T)
        mx.eval(*cat.values())
        self._score = mx.compile(lambda v, g, p, pen: _score(cat, v, g, p, pen))

    def start_frame(
        self,
        patches: list[np.ndarray],
        patch_means: list[float],
        likely: list[int],
        prev_pids: list[int],
        weights: Callable[[int], LeafWeights],
        art_penalty: np.ndarray,
        used: np.ndarray,
    ) -> None:
        self.patches = patches
        self.patch_means = patch_means
        self.likely = set(likely)
        self.prev_pids = prev_pids
        self.weights = weights
        self.art_penalty = art_penalty
        self.used = used
        # pos -> (score row, leaf mean, leaf std, anchor state the row was scored with)
        self.rows: dict[int, tuple[np.ndarray, float, float, tuple[bool, bool]]] = {}

    def _stale(self, pos: int, anchors: tuple[bool, bool]) -> bool:
        had_in, had_out = self.rows[pos][3]
        m = self.patch_means[pos]
        return (m < 0.45 and had_in != anchors[0]) or (m >= 0.55 and had_out != anchors[1])

    def _plan(self, pos: int) -> list[int]:
        """`pos`, then leaves certain to need scoring, then the nearest held leaves as filler."""
        batch = [pos]
        filler: list[int] = []
        for i in range(pos + 1, len(self.patches)):
            if len(batch) == BATCH:
                return batch
            if i in self.rows:
                continue
            if i in self.likely or self.used[self.prev_pids[i]]:
                batch.append(i)
            elif len(filler) < BATCH:
                filler.append(i)
        return batch + filler[: BATCH - len(batch)]

    def _run(self, batch: list[int], anchors: tuple[bool, bool]) -> None:
        a = self.args
        entries: list[tuple[bool, int, np.ndarray, np.ndarray | None, list[float], float, float]] = []
        for pos in batch:
            w = self.weights(pos)
            patch = self.patches[pos]
            vec = cv2.resize(patch, (SHAPE_W, SHAPE_H), interpolation=cv2.INTER_AREA).flatten().astype(np.float32)
            mean = float(vec.mean())
            std = float(vec.std())
            centered = vec - mean
            w_mean = 1.45 if mean < 0.22 or mean > 0.78 else 0.55
            w_std = w_low = w_corr = w_edge = 0.0
            grad: np.ndarray | None = None
            if std > 0.12 and w.corr > 0.0:
                w_corr = w.corr / float(np.linalg.norm(centered))
                w_low = 0.22
                if w.edge > 0.0:
                    p64 = cv2.resize(patch, (64, 48), interpolation=cv2.INTER_AREA)
                    parts = [
                        cv2.resize(cv2.Sobel(p64, cv2.CV_32F, dx, 1 - dx, ksize=3), (SHAPE_W, SHAPE_H), interpolation=cv2.INTER_AREA).flatten()
                        for dx in (1, 0)
                    ]
                    grad = np.concatenate(parts)
                    norm = float(np.linalg.norm(grad))
                    if norm > 1e-4:
                        grad = grad / norm
                        w_edge = w.edge
                    else:
                        grad = None
            elif mean < 0.25:
                w_std = 1.80 if std <= 0.12 else 0.90
            else:
                w_std = 0.55
            w_cont = 0.0
            prev_bgr = (0.0, 0.0, 0.0)
            if a.color_cont_weight > 0.0 and w.prev_bgr is not None:
                w_cont = a.color_cont_weight / 3.0
                prev_bgr = tuple(float(x) for x in w.prev_bgr)
            w_harm = 0.0
            ab = (0.0, 0.0)
            if w.harmony > 0.0 and w.region_anchor is not None:
                w_harm = w.harmony * 2.5
                ab = tuple(float(x) for x in _bgr_to_ab(w.region_anchor))
            params = [
                mean, float(np.dot(vec, vec)), a.shape_weight / float(SHAPE_W * SHAPE_H), w_mean, w.sat, w_std, w_low,
                w_corr, w_edge, w_cont, w_harm, 0.35 if w.is_boundary else 1.0, *prev_bgr, *ab,
            ]  # fmt: skip
            entries.append((grad is None, pos, centered, grad, params, mean, std))

        # Leaves with gradients go first so the edge product can skip the flat ones
        entries.sort(key=lambda e: e[0])
        n_edge = sum(1 for e in entries if e[3] is not None)
        n_edge = -(-n_edge // 32) * 32  # few distinct shapes, so few Metal recompiles
        vecs = np.zeros((BATCH, SHAPE_W * SHAPE_H), dtype=np.float32)
        grads = np.zeros((n_edge, SHAPE_W * SHAPE_H * 2), dtype=np.float32)
        params = np.zeros((BATCH, 17), dtype=np.float32)
        for row, e in enumerate(entries):
            vecs[row] = e[2]
            if e[3] is not None:
                grads[row] = e[3]
            params[row] = e[4]
        pen = np.where(self.used, np.inf, self.art_penalty).astype(np.float32)
        out = self._score(mx.array(vecs), mx.array(grads), mx.array(params), mx.array(pen))
        mx.eval(out)
        scores = np.array(out, copy=False)
        for row, e in enumerate(entries):
            self.rows[e[1]] = (scores[row], e[5], e[6], anchors)

    def choose(self, pos: int, prev_idx: int | None, anchors: tuple[bool, bool], rng: np.random.Generator) -> int | None:
        """Catalog index for leaf `pos`, or None when no unused eligible patch is in its luma window."""
        if pos not in self.rows or self._stale(pos, anchors):
            self.rows = {i: r for i, r in self.rows.items() if i > pos and not self._stale(i, anchors)}
            self._run(self._plan(pos), anchors)
        row, mean, std, _ = self.rows.pop(pos)

        lo, hi = luma_window(self.means, mean)
        lo, hi = (int(x) for x in np.searchsorted(self.eligible, (lo, hi)))
        if hi <= lo:
            return None
        s = row[lo:hi]
        if prev_idx is not None and self.args.sticky_bonus > 0.0:
            j = int(np.searchsorted(self.eligible, prev_idx))
            if lo <= j < hi and self.eligible[j] == prev_idx:
                s = s.copy()
                s[j - lo] -= self.args.sticky_bonus

        k = self.args.top_k
        if std <= 0.12:
            k = max(k, self.args.flat_top_k)
        k = max(1, k)
        pids = self.pids[lo:hi]
        # Any subsample's m-th smallest bounds the global one, so all better patches are in `cand`.
        # Rows can predate recent picks; if those used up `cand`, rescan the whole window.
        sample = s[::64]
        cand = np.empty(0, dtype=np.int64)
        if sample.shape[0] > 8:
            bound = np.partition(sample, 7)[7]
            if np.isfinite(bound):
                cand = np.flatnonzero(s <= bound)
                cand = cand[~self.used[pids[cand]]]
        if cand.shape[0] < k:
            cand = np.flatnonzero(np.isfinite(s) & ~self.used[pids])
            if cand.shape[0] == 0:
                return None
        k = min(k, cand.shape[0])
        cs = s[cand]
        if k == 1:
            pick = int(np.argmin(cs))
        else:
            pick = int(np.argpartition(cs, k - 1)[:k][int(rng.integers(0, k))])
        return int(self.eligible[lo + int(cand[pick])])


def luma_window(means: np.ndarray, target_mean: float) -> tuple[int, int]:
    """Candidate slice around the target luma (at least 6,500 patches)."""
    n_total = means.shape[0]
    lo = int(np.searchsorted(means, target_mean - 0.28, side="left"))
    hi = int(np.searchsorted(means, target_mean + 0.28, side="right"))
    min_win = min(n_total, 6500)
    if (hi - lo) < min_win:
        center = int(np.searchsorted(means, target_mean, side="left"))
        lo = max(0, center - min_win // 2)
        hi = min(n_total, lo + min_win)
        lo = max(0, hi - min_win)
    return lo, hi
