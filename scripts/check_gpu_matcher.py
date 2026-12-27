"""Check that the GPU and CPU matchers agree: uv run scripts/check_gpu_matcher.py [render flags]

Renders 0.5s on the GPU path and re-scores every 15th leaf on the CPU path. Rounding may
flip a near-tie, so 99% identical candidate sets counts as a pass.
"""

import sys
import tempfile

import render_video as rv
from gpu_matcher import GpuMatcher


class FixedPick:
    """Stands in for the RNG: always takes the i-th of the top-k candidates."""

    def __init__(self, i: int) -> None:
        self.i = i

    def integers(self, _low: int, k: int) -> int:
        return min(self.i, k - 1)


def main() -> None:
    ctx = rv.load_render_context(io_threads=2)
    cpu = rv.LeafMatcher(ctx.shapes, ctx.edges)
    # Sparse requests, as when the GPU path runs out of candidates mid-frame
    cpu.start_frame([ctx.shapes[i].reshape(rv.SHAPE_H, rv.SHAPE_W) for i in range(60)], list(range(60)))
    assert all(cpu.get(i) is not None for i in (3, 40, 59))
    gpu_choose = GpuMatcher.choose
    calls = checked = same = 0

    def choose(self, pos, prev, anchors, rng):
        nonlocal calls, checked, same
        calls += 1
        picked = gpu_choose(self, pos, prev, anchors, rng)
        if calls % 15 or picked is None:
            return picked
        a = self.args
        w = self.weights(pos)
        cpu.start_frame([self.patches[pos]], [0])
        match = cpu.get(0)
        penalty = self.art_penalty * (0.35 if w.is_boundary else 1.0)
        k = max(1, a.top_k, a.flat_top_k if match.std <= 0.12 else 1)
        cpu_set = {
            rv.choose_tile_shape_first(
                match, ctx.shape_sums, ctx.shape_inv_norms, ctx.means, ctx.stds, ctx.sats, ctx.parent_ids, ctx.patch_sq,
                penalty, self.used, prev, w.prev_bgr, ctx.tile_mean_bgr, ctx.tile_ab, ctx.tile_has_bgr, FixedPick(i),
                a.shape_weight, w.corr, w.edge, w.sat, a.sticky_bonus, a.color_cont_weight, w.region_anchor, w.harmony,
                a.top_k, a.flat_top_k, min_tile_luma_norm=a.min_tile_luma / 255.0, min_tile_sat=a.min_tile_sat,
            )
            for i in range(k)
        }  # fmt: skip
        gpu_set = set()
        for i in range(k):
            self.rows.pop(pos, None)
            self._run([pos], anchors)
            gpu_set.add(gpu_choose(self, pos, prev, anchors, FixedPick(i)))
        checked += 1
        same += gpu_set == cpu_set
        return picked

    GpuMatcher.choose = choose
    with tempfile.TemporaryDirectory() as tmp:
        args = rv.parse_args(
            ["--start-sec", "60", *sys.argv[1:], "--duration", "0.5", "--no-audio", "--matcher", "gpu", "--out", f"{tmp}/check.mp4"]
        )
        rv.render_segment(ctx, args, quiet=True, write_metrics=False)
    print(f"identical candidate sets: {same}/{checked}")
    assert checked and same >= 0.99 * checked


if __name__ == "__main__":
    main()
