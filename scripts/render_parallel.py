"""Parallel chunk renderer for Renaissance Bad Apple!!.

Splits the input video into N sequential chunks, schedules them Longest-Job-First
(LJF) across a persistent worker pool (loading the catalog and TileCache once per
worker), and stitches them losslessly with ffmpeg concat while stamping exact
cumulative TOTAL counts and muxing the original audio track once at the end.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from render_video import (
    CANVAS_H,
    CANVAS_W,
    CATALOG_PATH,
    SIDEBAR_W,
    build_tile_atlas,
    load_font,
    load_shared_context,
    open_ffmpeg_writer,
    parse_args as parse_render_args,
    render_segment,
    save_shared_context,
)

DEFAULT_VIDEO = ROOT / "input" / "bad_apple_video.mp4"
DEFAULT_AUDIO = ROOT / "input" / "bad_apple_audio.m4a"
CHUNKS_DIR = ROOT / "output" / "_chunks"
SIDEBAR_BG_RGB = (15, 13, 12)
SIDEBAR_MUTED_RGB = (158, 148, 132)
SIDEBAR_PAD_X = 10
SIDEBAR_BOT_H = 26

ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_DIM = "\033[2m"
ANSI_GREEN = "\033[32m"
ANSI_YELLOW = "\033[33m"
ANSI_CYAN = "\033[36m"
ANSI_BOLD_CYAN = "\033[1;36m"
SUMMARY_BAR_W = 24
WORKER_BAR_W = 6
WORKER_CELL_W = 29


def count_total_artworks(catalog_path: Path) -> int:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    parent_keys: set[str] = set()
    for it in catalog.get("items", []):
        parent_keys.add(str(it.get("parent_key", it["key"])))
    return len(parent_keys)


def compute_cumulative_counts(used_json_paths: list[Path]) -> tuple[list[int], list[int]]:
    """Return (cum_counts_per_frame, boundary_indices) in exact chunk order."""
    global_seen: set[int] = set()
    cum_counts: list[int] = []
    boundaries: list[int] = []
    for path in used_json_paths:
        boundaries.append(len(cum_counts))
        chunk_frames = json.loads(path.read_text(encoding="utf-8"))
        for new_pids in chunk_frames:
            for pid in new_pids:
                global_seen.add(int(pid))
            cum_counts.append(len(global_seen))
    return cum_counts, boundaries


def compute_cumulative_cell_counts(cells_json_paths: list[Path]) -> tuple[list[int], list[int]]:
    """Return (cum_cell_counts_per_frame, boundary_indices) in exact chunk order."""
    running = 0
    cum_cell_counts: list[int] = []
    boundaries: list[int] = []
    for path in cells_json_paths:
        boundaries.append(len(cum_cell_counts))
        chunk_cells = json.loads(path.read_text(encoding="utf-8"))
        for cell_count in chunk_cells:
            running += int(cell_count)
            cum_cell_counts.append(running)
    return cum_cell_counts, boundaries


def _stamp_one_chunk(
    chunk_path: Path,
    stamped_path: Path,
    start_frame_idx: int,
    cum_counts: list[int],
    last_cum: int,
    cum_cell_counts: list[int],
    last_cum_cell: int,
    patch_w: int,
    patch_h: int,
    paste_x: int,
    paste_y: int,
    c_patch_w: int,
    c_paste_x: int,
    get_stamp: Any,
    get_cells_stamp: Any,
    stamp_threads: int,
    codec: str,
) -> tuple[Path, str]:
    cap = cv2.VideoCapture(str(chunk_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open chunk video for stamping: {chunk_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ff_proc, chosen_codec = open_ffmpeg_writer(
        stamped_path,
        frame_w,
        frame_h,
        fps,
        None,
        0.0,
        None,
        threads=stamp_threads,
        codec=codec,
        bitrate="25M",
        crf=18,
        preset="medium",
    )
    if ff_proc is None or ff_proc.stdin is None:
        cap.release()
        raise RuntimeError(f"Failed to launch ffmpeg writer for stamping {chunk_path.name}")

    local_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            global_idx = start_frame_idx + local_idx
            cum = last_cum
            if global_idx < len(cum_counts):
                cum = cum_counts[global_idx]
            cum_cell = last_cum_cell
            if global_idx < len(cum_cell_counts):
                cum_cell = cum_cell_counts[global_idx]
            frame[paste_y : paste_y + patch_h, c_paste_x : c_paste_x + c_patch_w] = get_cells_stamp(cum_cell)
            frame[paste_y : paste_y + patch_h, paste_x : paste_x + patch_w] = get_stamp(cum)
            ff_proc.stdin.write(frame.tobytes())
            local_idx += 1
    finally:
        cap.release()
        ff_proc.stdin.close()
        rc = ff_proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg stamp exited with code {rc} for {chunk_path.name}")
    return stamped_path, chosen_codec


def stamp_chunks_parallel(
    chunks: list[tuple[int, float, float, Path, Path, Path, int]],
    boundaries: list[int],
    cum_counts: list[int],
    total_artworks: int,
    cum_cell_counts: list[int],
    total_video_cells: int,
    workers: int,
    codec: str,
    stamp_threads: int = 2,
) -> tuple[list[Path], str]:
    """Stamp exact CELLS + TOTAL badges onto every chunk in parallel."""
    first_chunk_path = chunks[0][3]
    cap_info = cv2.VideoCapture(str(first_chunk_path))
    if not cap_info.isOpened():
        raise RuntimeError(f"Failed to open first chunk: {first_chunk_path}")
    frame_w = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap_info.release()

    f_cum = load_font(12)
    dummy = Image.new("RGB", (SIDEBAR_W, SIDEBAR_BOT_H), SIDEBAR_BG_RGB)
    dummy_draw = ImageDraw.Draw(dummy)
    reserve_digits = "0" * max(1, len(str(total_artworks)))
    reserve_text = f"TOTAL {reserve_digits}/{total_artworks}"
    reserve_bbox = dummy_draw.textbbox((0, 0), reserve_text, font=f_cum)
    reserve_w = reserve_bbox[2] - reserve_bbox[0]
    patch_w = min(SIDEBAR_W - SIDEBAR_PAD_X, reserve_w + SIDEBAR_PAD_X + 4)
    patch_h = SIDEBAR_BOT_H - 1
    paste_x = frame_w - patch_w
    paste_y = CANVAS_H - SIDEBAR_BOT_H + 1

    c_reserve_digits = "0" * max(1, len(str(total_video_cells)))
    c_reserve_text = f"CELLS {c_reserve_digits}/{total_video_cells}"
    c_reserve_bbox = dummy_draw.textbbox((0, 0), c_reserve_text, font=f_cum)
    c_reserve_w = c_reserve_bbox[2] - c_reserve_bbox[0]
    max_left_w = max(1, (SIDEBAR_W - patch_w) - 2)
    c_patch_w = min(max_left_w, c_reserve_w + SIDEBAR_PAD_X + 4)
    c_paste_x = frame_w - SIDEBAR_W

    stamp_lock = threading.Lock()
    stamp_cache: dict[int, np.ndarray] = {}
    cells_stamp_cache: dict[int, np.ndarray] = {}

    def get_stamp(cum: int) -> np.ndarray:
        with stamp_lock:
            cached = stamp_cache.get(cum)
            if cached is not None:
                return cached
            patch_img = Image.new("RGB", (patch_w, patch_h), SIDEBAR_BG_RGB)
            draw = ImageDraw.Draw(patch_img)
            cum_text = f"TOTAL {cum}/{total_artworks}"
            cum_bbox = draw.textbbox((0, 0), cum_text, font=f_cum)
            cum_w = cum_bbox[2] - cum_bbox[0]
            cum_x = patch_w - SIDEBAR_PAD_X - cum_w
            draw.text((cum_x, 5), cum_text, font=f_cum, fill=SIDEBAR_MUTED_RGB)
            bgr = cv2.cvtColor(np.asarray(patch_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            stamp_cache[cum] = bgr
            return bgr

    def get_cells_stamp(cum_cell: int) -> np.ndarray:
        with stamp_lock:
            cached = cells_stamp_cache.get(cum_cell)
            if cached is not None:
                return cached
            patch_img = Image.new("RGB", (c_patch_w, patch_h), SIDEBAR_BG_RGB)
            draw = ImageDraw.Draw(patch_img)
            cells_text = f"CELLS {cum_cell}/{total_video_cells}"
            draw.text((SIDEBAR_PAD_X, 5), cells_text, font=f_cum, fill=SIDEBAR_MUTED_RGB)
            bgr = cv2.cvtColor(np.asarray(patch_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            cells_stamp_cache[cum_cell] = bgr
            return bgr

    last_cum = 0
    if cum_counts:
        last_cum = cum_counts[-1]
    last_cum_cell = 0
    if cum_cell_counts:
        last_cum_cell = cum_cell_counts[-1]

    jobs: list[tuple[Path, Path, int]] = []
    for i, (_, _, _, chunk_path, _, _, _) in enumerate(chunks):
        stamped_path = chunk_path.with_name(f"{chunk_path.stem}.stamped.mp4")
        start_frame_idx = 0
        if i < len(boundaries):
            start_frame_idx = boundaries[i]
        jobs.append((chunk_path, stamped_path, start_frame_idx))

    stamped_paths: list[Path] = []
    chosen_codec = codec
    max_w = max(1, min(workers, len(jobs)))
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        futures = [
            pool.submit(
                _stamp_one_chunk,
                chunk_path,
                stamped_path,
                start_frame_idx,
                cum_counts,
                last_cum,
                cum_cell_counts,
                last_cum_cell,
                patch_w,
                patch_h,
                paste_x,
                paste_y,
                c_patch_w,
                c_paste_x,
                get_stamp,
                get_cells_stamp,
                stamp_threads,
                codec,
            )
            for chunk_path, stamped_path, start_frame_idx in jobs
        ]
        for fut in futures:
            out_chunk, c_name = fut.result()
            stamped_paths.append(out_chunk)
            chosen_codec = c_name
    return stamped_paths, chosen_codec


def stamp_total_and_mux(
    merged_raw: Path,
    out_path: Path,
    audio_path: Path | None,
    start_sec: float,
    duration_opt: float | None,
    cum_counts: list[int],
    total_artworks: int,
    cum_cell_counts: list[int],
    total_video_cells: int,
    ff_threads: int,
    codec: str,
) -> str:
    cap = cv2.VideoCapture(str(merged_raw))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open merged video: {merged_raw}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ff_proc, chosen_codec = open_ffmpeg_writer(
        out_path,
        frame_w,
        frame_h,
        fps,
        audio_path,
        start_sec,
        duration_opt,
        threads=ff_threads,
        codec=codec,
        bitrate="25M",
        crf=18,
        preset="medium",
    )
    if ff_proc is None or ff_proc.stdin is None:
        cap.release()
        raise RuntimeError("Failed to launch ffmpeg writer for TOTAL/CELLS stamping.")

    f_cum = load_font(12)
    dummy = Image.new("RGB", (SIDEBAR_W, SIDEBAR_BOT_H), SIDEBAR_BG_RGB)
    dummy_draw = ImageDraw.Draw(dummy)
    reserve_digits = "0" * max(1, len(str(total_artworks)))
    reserve_text = f"TOTAL {reserve_digits}/{total_artworks}"
    reserve_bbox = dummy_draw.textbbox((0, 0), reserve_text, font=f_cum)
    reserve_w = reserve_bbox[2] - reserve_bbox[0]
    patch_w = min(SIDEBAR_W - SIDEBAR_PAD_X, reserve_w + SIDEBAR_PAD_X + 4)
    patch_h = SIDEBAR_BOT_H - 1
    paste_x = frame_w - patch_w
    paste_y = CANVAS_H - SIDEBAR_BOT_H + 1

    c_reserve_digits = "0" * max(1, len(str(total_video_cells)))
    c_reserve_text = f"CELLS {c_reserve_digits}/{total_video_cells}"
    c_reserve_bbox = dummy_draw.textbbox((0, 0), c_reserve_text, font=f_cum)
    c_reserve_w = c_reserve_bbox[2] - c_reserve_bbox[0]
    max_left_w = max(1, (SIDEBAR_W - patch_w) - 2)
    c_patch_w = min(max_left_w, c_reserve_w + SIDEBAR_PAD_X + 4)
    c_paste_x = frame_w - SIDEBAR_W

    stamp_cache: dict[int, np.ndarray] = {}
    cells_stamp_cache: dict[int, np.ndarray] = {}

    def get_stamp(cum: int) -> np.ndarray:
        cached = stamp_cache.get(cum)
        if cached is not None:
            return cached
        patch_img = Image.new("RGB", (patch_w, patch_h), SIDEBAR_BG_RGB)
        draw = ImageDraw.Draw(patch_img)
        cum_text = f"TOTAL {cum}/{total_artworks}"
        cum_bbox = draw.textbbox((0, 0), cum_text, font=f_cum)
        cum_w = cum_bbox[2] - cum_bbox[0]
        cum_x = patch_w - SIDEBAR_PAD_X - cum_w
        draw.text((cum_x, 5), cum_text, font=f_cum, fill=SIDEBAR_MUTED_RGB)
        bgr = cv2.cvtColor(np.asarray(patch_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        stamp_cache[cum] = bgr
        return bgr

    def get_cells_stamp(cum_cell: int) -> np.ndarray:
        cached = cells_stamp_cache.get(cum_cell)
        if cached is not None:
            return cached
        patch_img = Image.new("RGB", (c_patch_w, patch_h), SIDEBAR_BG_RGB)
        draw = ImageDraw.Draw(patch_img)
        cells_text = f"CELLS {cum_cell}/{total_video_cells}"
        draw.text((SIDEBAR_PAD_X, 5), cells_text, font=f_cum, fill=SIDEBAR_MUTED_RGB)
        bgr = cv2.cvtColor(np.asarray(patch_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        cells_stamp_cache[cum_cell] = bgr
        return bgr

    last_cum = 0
    if cum_counts:
        last_cum = cum_counts[-1]
    last_cum_cell = 0
    if cum_cell_counts:
        last_cum_cell = cum_cell_counts[-1]
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cum = last_cum
            if frame_idx < len(cum_counts):
                cum = cum_counts[frame_idx]
            cum_cell = last_cum_cell
            if frame_idx < len(cum_cell_counts):
                cum_cell = cum_cell_counts[frame_idx]
            frame[paste_y : paste_y + patch_h, c_paste_x : c_paste_x + c_patch_w] = get_cells_stamp(cum_cell)
            frame[paste_y : paste_y + patch_h, paste_x : paste_x + patch_w] = get_stamp(cum)
            ff_proc.stdin.write(frame.tobytes())
            frame_idx += 1
    finally:
        cap.release()
        ff_proc.stdin.close()
        rc = ff_proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg TOTAL/CELLS stamp mux exited with code {rc}")
    return chosen_codec


def get_video_info(video_path: Path) -> tuple[float, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return float(frames) / float(fps), float(fps)


def estimate_chunk_complexities(
    video_path: Path,
    chunks: list[tuple[int, float, float, Path, Path, Path, int]],
    src_fps: float,
) -> list[float]:
    """Fast complexity estimate per chunk via Sobel gradient edge density on 3 sampled 64x48 frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [0.0 for _ in chunks]
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    scores: list[float] = []
    try:
        for _, c_start, c_dur, _, _, _, _ in chunks:
            sample_edges: list[float] = []
            for frac in (0.2, 0.5, 0.8):
                sample_t = c_start + c_dur * frac
                frame_idx = max(0, min(total_frames - 1, int(round(sample_t * src_fps))))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if not ok:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
                sample_edges.append(float(np.abs(gx).mean() + np.abs(gy).mean()))
            if sample_edges:
                scores.append(sum(sample_edges) / float(len(sample_edges)))
            else:
                scores.append(0.0)
    finally:
        cap.release()
    return scores


def _resolve_io_threads(workers: int, passthrough: list[str]) -> tuple[int, bool]:
    """Determine TileCache prefetch threads and whether we should append --io-threads."""
    for i, tok in enumerate(passthrough):
        if tok == "--io-threads" and i + 1 < len(passthrough):
            try:
                return max(1, int(passthrough[i + 1])), False
            except ValueError:
                break
        if tok.startswith("--io-threads="):
            try:
                return max(1, int(tok.split("=", 1)[1])), False
            except ValueError:
                break
    if workers > 1:
        return 2, True
    return 6, True


def _worker_main(
    slot: int,
    ctx_dir: Path,
    io_threads: int,
    base_cli_args: list[str],
    add_io_threads: bool,
    task_queue: Any,
    result_queue: Any,
) -> None:
    """Persistent worker process: loads RenderContext once, then renders chunks until None sentinel."""
    try:
        t_load = time.time()
        ctx = load_shared_context(ctx_dir, io_threads)
        load_sec = time.time() - t_load
    except Exception:
        result_queue.put(("init_error", slot, traceback.format_exc()))
        return

    result_queue.put(("ready", slot, len(ctx.items), ctx.num_artworks, load_sec))
    try:
        while True:
            task = task_queue.get()
            if task is None:
                break
            idx, c_start, c_dur, chunk_path_str, used_json_path_str, cells_json_path_str = task
            result_queue.put(("start", slot, idx))
            try:
                chunk_argv = [
                    *base_cli_args,
                    "--start-sec",
                    f"{c_start:.3f}",
                    "--duration",
                    f"{c_dur:.3f}",
                    "--out",
                    chunk_path_str,
                    "--export-used-json",
                    used_json_path_str,
                    "--export-cells-json",
                    cells_json_path_str,
                ]
                if add_io_threads:
                    chunk_argv.extend(["--io-threads", str(io_threads)])
                chunk_args = parse_render_args(chunk_argv)

                def _on_progress(
                    rendered: int,
                    max_frames: int,
                    rfps: float,
                    _idx: int = idx,
                ) -> None:
                    result_queue.put(("progress", slot, _idx, rendered, max_frames, rfps))

                metrics = render_segment(
                    ctx,
                    chunk_args,
                    progress_cb=_on_progress,
                    quiet=True,
                    write_metrics=False,
                )
                result_queue.put(("done", slot, idx, int(metrics.get("frames", 0))))
            except Exception:
                result_queue.put(("error", slot, idx, traceback.format_exc()))
    finally:
        ctx.close()


def format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds > 86400:
        return "--:--"
    mins, secs = divmod(int(seconds), 60)
    return f"{mins:02d}:{secs:02d}"


def _make_bar(pct: float, width: int, use_color: bool) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    empty = width - filled
    if use_color:
        filled_part = ""
        if filled > 0:
            filled_part = f"{ANSI_GREEN}{'█' * filled}{ANSI_RESET}"
        empty_part = ""
        if empty > 0:
            empty_part = f"{ANSI_DIM}{'░' * empty}{ANSI_RESET}"
        return f"[{filled_part}{empty_part}]"
    return f"[{'█' * filled}{'░' * empty}]"


def _format_worker_fps(fps: float) -> str:
    if fps >= 9.95:
        return f"{min(999, int(round(fps))):3d}fps"
    return f"{max(0.0, fps):3.1f}fps"


def render_dashboard(
    overall_pct: float,
    completed_chunks: int,
    total_chunks: int,
    worker_states: list[dict[str, object]],
    elapsed_sec: float,
    eta_sec: float,
    *,
    is_tty: bool = True,
    term_width: int | None = None,
) -> str:
    """Format the live parallel render dashboard.

    When is_tty is True, returns a multi-line ANSI-colored dashboard with a
    summary bar on line 1 and an auto-wrapped aligned worker grid below.
    When is_tty is False, returns a single compact plain-text summary line.
    """
    if term_width is None:
        term_width = shutil.get_terminal_size((120, 24)).columns

    active_fps_total = 0.0
    active_count = 0
    for st in worker_states:
        if st.get("chunk_idx") is not None:
            active_count += 1
            active_fps_total += float(st.get("fps", 0.0))

    summary_bar = _make_bar(overall_pct, SUMMARY_BAR_W, use_color=is_tty)
    elapsed_str = format_eta(elapsed_sec)
    eta_str = format_eta(eta_sec)
    chunks_str = f"({completed_chunks}/{total_chunks})"
    fps_total_str = f"{active_fps_total:5.1f} fps"

    if not is_tty:
        return (
            f"[parallel] {summary_bar} {overall_pct:5.1f}% {chunks_str} | "
            f"{active_count}/{len(worker_states)} active | {fps_total_str.strip()} | "
            f"{elapsed_str} | ETA {eta_str}"
        )

    header = f"{ANSI_BOLD_CYAN}[parallel]{ANSI_RESET}"
    pct_str = f"{ANSI_BOLD}{overall_pct:5.1f}%{ANSI_RESET}"
    eta_colored = f"{ANSI_YELLOW}ETA {eta_str}{ANSI_RESET}"
    if term_width >= 88:
        sep_bar = f" {ANSI_DIM}|{ANSI_RESET} "
        top_line = (
            f"{header} {summary_bar} {pct_str} {chunks_str}"
            f"{sep_bar}{fps_total_str}{sep_bar}{elapsed_str}{sep_bar}{eta_colored}"
        )
    else:
        top_line = (
            f"{header} {summary_bar} {pct_str} {chunks_str} "
            f"{fps_total_str.strip()} {elapsed_str} {eta_colored}"
        )

    if not worker_states:
        return top_line

    cells: list[str] = []
    for st in worker_states:
        slot = int(st.get("slot", 0))
        chunk_idx = st.get("chunk_idx")
        if chunk_idx is None:
            if not st.get("ready", True):
                loading_text = f"w{slot:02d}  --  [      ] loading    "
                cells.append(f"{ANSI_DIM}{ANSI_CYAN}{loading_text}{ANSI_RESET}")
            else:
                idle_text = f"w{slot:02d}  --  [      ] idle       "
                cells.append(f"{ANSI_DIM}{idle_text}{ANSI_RESET}")
        else:
            pct = max(0.0, min(100.0, float(st.get("pct", 0.0))))
            fps = float(st.get("fps", 0.0))
            w_bar = _make_bar(pct, WORKER_BAR_W, use_color=True)
            fps_str = _format_worker_fps(fps)
            cells.append(
                f"{ANSI_CYAN}w{slot:02d}{ANSI_RESET} c{int(chunk_idx):03d} "
                f"{w_bar} {pct:3.0f}% {fps_str}"
            )

    # Auto-compute column count so rows never wrap mid-cell
    cols = max(1, (term_width + 1) // (WORKER_CELL_W + 1))
    cols = min(cols, len(cells))
    cell_sep = " "
    if cols > 1 and (cols * WORKER_CELL_W + (cols - 1) * 2) <= term_width:
        cell_sep = "  "

    lines = [top_line]
    for row_start in range(0, len(cells), cols):
        row_cells = cells[row_start : row_start + cols]
        lines.append(cell_sep.join(row_cells))

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel chunk render wrapper for render_video.py")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel chunk processes")
    parser.add_argument("--chunk-sec", type=float, default=10.0, help="Target chunk duration in seconds (0 = workers equal chunks)")
    parser.add_argument("--ff-threads", type=int, default=2, help="FFmpeg encoder threads per worker")
    parser.add_argument(
        "--codec",
        choices=["auto", "libx264", "videotoolbox"],
        default="auto",
        help="FFmpeg video codec (auto prefers h264_videotoolbox on macOS)",
    )
    parser.add_argument("--video", type=str, default=str(DEFAULT_VIDEO))
    parser.add_argument("--audio", type=str, default=str(DEFAULT_AUDIO))
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=0.0, help="0 = full video duration")
    parser.add_argument("--out", type=str, default=str(ROOT / "output" / "bad_apple_renaissance.mp4"))
    parser.add_argument("--progress-interval", type=float, default=2.0, help="Seconds between progress updates")
    parser.add_argument("--keep-chunks", action="store_true")
    args, passthrough = parser.parse_known_args()

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is required for parallel concat.")

    video_path = Path(args.video)
    audio_path = Path(args.audio)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    full_dur, src_fps = get_video_info(video_path)
    total_dur = max(0.0, full_dur - args.start_sec)
    if args.duration > 0:
        total_dur = min(total_dur, args.duration)

    workers = max(1, min(args.workers, int(max(1, total_dur))))
    if args.chunk_sec > 0:
        num_chunks = max(workers, int(math.ceil(total_dur / args.chunk_sec)))
    else:
        num_chunks = workers
    chunk_dur = total_dur / float(num_chunks)

    chunks_dir = out_path.parent / f"._chunks_{out_path.stem}"
    if chunks_dir.exists():
        shutil.rmtree(chunks_dir)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Pin BLAS/OpenMP threads to 1 BEFORE spawning persistent workers
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    io_threads, add_io_threads = _resolve_io_threads(workers, passthrough)

    chunks: list[tuple[int, float, float, Path, Path, Path, int]] = []
    expected_by_idx: dict[int, int] = {}
    total_expected_frames = 0
    first_frame = int(round(args.start_sec * src_fps))
    total_frames = int(round(total_dur * src_fps))
    for idx in range(num_chunks):
        # Cut on whole frames: rounding start and length separately repeats a frame at some cuts
        f_start = first_frame + idx * total_frames // num_chunks
        f_end = first_frame + (idx + 1) * total_frames // num_chunks
        c_start = f_start / src_fps
        c_dur = (f_end - f_start) / src_fps
        expected_frames = max(1, int(round(c_dur * src_fps)))
        total_expected_frames += expected_frames
        expected_by_idx[idx] = expected_frames
        chunk_path = chunks_dir / f"part_{idx:03d}.mp4"
        used_path = chunks_dir / f"part_{idx:03d}.used.json"
        cells_path = chunks_dir / f"part_{idx:03d}.cells.json"
        chunks.append((idx, c_start, c_dur, chunk_path, used_path, cells_path, expected_frames))

    print(
        f"[parallel] rendering {total_dur:.2f}s | {num_chunks} chunks (~{chunk_dur:.2f}s each) | "
        f"{workers} persistent workers | io-threads={io_threads} ff-threads={args.ff_threads} "
        f"codec={args.codec} -> {out_path}",
        flush=True,
    )

    t_est = time.time()
    complexities = estimate_chunk_complexities(video_path, chunks, src_fps)
    est_sec = time.time() - t_est
    scheduled_pairs = sorted(zip(chunks, complexities), key=lambda pair: (-pair[1], pair[0][0]))
    ljf_summary = ", ".join(f"c{c[0]:03d}({comp:.3f})" for c, comp in scheduled_pairs)
    print(f"[parallel] LJF schedule ({est_sec:.2f}s): [{ljf_summary}]", flush=True)

    t0 = time.time()

    layout = "16x9"
    for i, tok in enumerate(passthrough):
        if tok == "--layout" and i + 1 < len(passthrough):
            layout = passthrough[i + 1]
        elif tok.startswith("--layout="):
            layout = tok.split("=", 1)[1]

    if layout == "4x3":
        chunk_bitrate = "25M"
        chunk_crf = 18
        chunk_preset = "medium"
    else:
        chunk_bitrate = "45M"
        chunk_crf = 12
        chunk_preset = "ultrafast"

    base_cli_args = [
        "--video",
        str(video_path),
        "--no-audio",
        "--no-total-text",
        "--no-cells-text",
        "--ff-threads",
        str(args.ff_threads),
        "--codec",
        args.codec,
        "--bitrate",
        chunk_bitrate,
        "--crf",
        str(chunk_crf),
        "--preset",
        chunk_preset,
        *passthrough,
    ]

    mp_ctx = multiprocessing.get_context("spawn")
    build_tile_atlas(parse_render_args(base_cli_args).grid_size, workers)

    # Built in a throwaway process so the parent does not keep the ~1 GB JSON heap
    ctx_dir = chunks_dir / "_context"
    ctx_dir.mkdir()
    builder = mp_ctx.Process(target=save_shared_context, args=(ctx_dir,))
    builder.start()
    builder.join()
    if builder.exitcode != 0:
        raise RuntimeError(f"Shared context build failed (exit {builder.exitcode})")

    task_queue = mp_ctx.Queue()
    result_queue = mp_ctx.Queue()

    for chunk, _ in scheduled_pairs:
        idx, c_start, c_dur, chunk_path, used_path, cells_path, _ = chunk
        task_queue.put((idx, c_start, c_dur, str(chunk_path), str(used_path), str(cells_path)))
    for _ in range(workers):
        task_queue.put(None)

    procs: list[multiprocessing.Process] = []
    for slot in range(workers):
        proc = mp_ctx.Process(
            target=_worker_main,
            args=(slot, ctx_dir, io_threads, base_cli_args, add_io_threads, task_queue, result_queue),
        )
        proc.start()
        procs.append(proc)

    worker_states: list[dict[str, object]] = []
    for slot in range(workers):
        worker_states.append(
            {
                "slot": slot,
                "chunk_idx": None,
                "frames_done": 0,
                "expected_frames": 1,
                "pct": 0.0,
                "fps": 0.0,
                "ready": False,
            }
        )

    catalog_loads = 0
    completed_frames = 0
    completed_chunks = 0
    failed_chunks: list[tuple[int, str]] = []
    init_errors: list[tuple[int, str]] = []
    interval = max(0.5, args.progress_interval)
    is_tty = sys.stdout.isatty()
    prev_lines = 0
    last_draw = 0.0
    has_progress_since_draw = False

    def _print_event(msg: str) -> None:
        nonlocal prev_lines
        if is_tty and prev_lines > 0:
            sys.stdout.write(f"\033[{prev_lines}A\033[J")
            prev_lines = 0
        print(msg, flush=True)

    def _draw_dashboard() -> None:
        nonlocal prev_lines, last_draw
        in_flight_frames = 0
        for st in worker_states:
            if st.get("chunk_idx") is not None:
                in_flight_frames += int(st.get("frames_done", 0))
        total_done = completed_frames + in_flight_frames
        overall_pct = (total_done / float(max(1, total_expected_frames))) * 100.0
        elapsed = time.time() - t0
        if total_done > 0:
            eta_sec = elapsed * (max(0, total_expected_frames - total_done) / float(total_done))
        else:
            eta_sec = 0.0
        dashboard = render_dashboard(
            overall_pct=overall_pct,
            completed_chunks=completed_chunks,
            total_chunks=num_chunks,
            worker_states=worker_states,
            elapsed_sec=elapsed,
            eta_sec=eta_sec,
            is_tty=is_tty,
        )
        if is_tty and prev_lines > 0:
            sys.stdout.write(f"\033[{prev_lines}A\033[J")
        print(dashboard, flush=True)
        if is_tty:
            prev_lines = dashboard.count("\n") + 1
        last_draw = time.time()

    try:
        while (completed_chunks + len(failed_chunks)) < num_chunks:
            try:
                msg = result_queue.get(timeout=0.1)
            except queue.Empty:
                msg = None

            events: list[tuple[Any, ...]] = []
            if msg is not None:
                events.append(msg)
                while True:
                    try:
                        events.append(result_queue.get_nowait())
                    except queue.Empty:
                        break

            should_redraw = False
            for ev in events:
                kind = ev[0]
                if kind == "ready":
                    _, slot, n_items, n_artworks, load_sec = ev
                    catalog_loads += 1
                    worker_states[slot]["ready"] = True
                    should_redraw = True
                    _print_event(
                        f"[parallel] worker w{slot:02d} ready: loaded {n_items} patches "
                        f"({n_artworks} artworks) in {load_sec:.2f}s (catalog_loads={catalog_loads})"
                    )
                elif kind == "init_error":
                    _, slot, tb_str = ev
                    init_errors.append((slot, tb_str))
                    _print_event(f"[parallel] ERROR: worker w{slot:02d} failed to initialize:\n{tb_str}")
                elif kind == "start":
                    _, slot, idx = ev
                    exp = expected_by_idx.get(idx, 1)
                    worker_states[slot] = {
                        "slot": slot,
                        "chunk_idx": idx,
                        "frames_done": 0,
                        "expected_frames": exp,
                        "pct": 0.0,
                        "fps": 0.0,
                        "ready": True,
                    }
                    should_redraw = True
                elif kind == "progress":
                    _, slot, idx, rendered, max_frames, rfps = ev
                    exp = max(1, int(max_frames))
                    done_clamped = min(int(rendered), exp)
                    worker_states[slot] = {
                        "slot": slot,
                        "chunk_idx": idx,
                        "frames_done": done_clamped,
                        "expected_frames": exp,
                        "pct": (done_clamped / float(exp)) * 100.0,
                        "fps": float(rfps),
                        "ready": True,
                    }
                    has_progress_since_draw = True
                elif kind == "done":
                    _, slot, idx, _ = ev
                    completed_chunks += 1
                    completed_frames += expected_by_idx.get(idx, 0)
                    worker_states[slot] = {
                        "slot": slot,
                        "chunk_idx": None,
                        "frames_done": 0,
                        "expected_frames": 1,
                        "pct": 0.0,
                        "fps": 0.0,
                        "ready": True,
                    }
                    should_redraw = True
                elif kind == "error":
                    _, slot, idx, tb_str = ev
                    failed_chunks.append((idx, tb_str))
                    worker_states[slot] = {
                        "slot": slot,
                        "chunk_idx": None,
                        "frames_done": 0,
                        "expected_frames": 1,
                        "pct": 0.0,
                        "fps": 0.0,
                        "ready": True,
                    }
                    _print_event(f"[parallel] ERROR: worker w{slot:02d} failed on chunk {idx:03d}:\n{tb_str}")

            now = time.time()
            if should_redraw or (has_progress_since_draw and (now - last_draw) >= 0.5) or (now - last_draw) >= interval:
                _draw_dashboard()
                has_progress_since_draw = False

            if init_errors and not any(p.is_alive() for p in procs):
                break
            if not any(p.is_alive() for p in procs) and result_queue.empty():
                if (completed_chunks + len(failed_chunks)) < num_chunks:
                    _print_event("[parallel] ERROR: all worker processes exited before completing all chunks")
                    break
    finally:
        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
        shutil.rmtree(ctx_dir, ignore_errors=True)

    print(
        f"[parallel] persistent pool finished: catalog_loads={catalog_loads} for {num_chunks} chunks",
        flush=True,
    )

    if init_errors:
        raise RuntimeError(f"{len(init_errors)} worker(s) failed to initialize")
    if failed_chunks:
        failed_ids = [idx for idx, _ in failed_chunks]
        raise RuntimeError(f"{len(failed_chunks)} chunk(s) failed: {failed_ids}")
    if completed_chunks < num_chunks:
        raise RuntimeError(f"Only {completed_chunks}/{num_chunks} chunks completed")

    used_paths = [used_path for _, _, _, _, used_path, _, _ in chunks]
    cum_counts, boundaries = compute_cumulative_counts(used_paths)
    if cum_counts:
        boundary_vals = [f"f{b}={cum_counts[b]}" for b in boundaries if b < len(cum_counts)]
        print(
            f"[parallel] cumulative artworks: frames={len(cum_counts)} "
            f"first={cum_counts[0]} boundaries=[{', '.join(boundary_vals)}] last={cum_counts[-1]}",
            flush=True,
        )

    cells_paths = [cells_path for _, _, _, _, _, cells_path, _ in chunks]
    cum_cell_counts, cell_boundaries = compute_cumulative_cell_counts(cells_paths)
    if cum_cell_counts:
        c_boundary_vals = [f"f{b}={cum_cell_counts[b]}" for b in cell_boundaries if b < len(cum_cell_counts)]
        print(
            f"[parallel] cumulative cells: frames={len(cum_cell_counts)} "
            f"first={cum_cell_counts[0]} boundaries=[{', '.join(c_boundary_vals)}] last={cum_cell_counts[-1]}",
            flush=True,
        )

    render_elapsed = time.time() - t0
    cap_check = cv2.VideoCapture(str(chunks[0][3]))
    chunk_w = int(cap_check.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap_check.release()

    audio_opt: Path | None = None
    if audio_path.exists():
        audio_opt = audio_path
    duration_opt: float | None = None
    if args.duration > 0:
        duration_opt = args.duration

    t_post = time.time()
    if chunk_w > CANVAS_W:
        video_total = 0
        if cum_counts:
            video_total = cum_counts[-1]
        total_video_cells = 0
        if cum_cell_counts:
            total_video_cells = cum_cell_counts[-1]
        print(
            f"[parallel] parallel-stamping exact CELLS (0..{total_video_cells}) + TOTAL (0..{video_total}) "
            f"across {workers} threads ...",
            flush=True,
        )
        t_stamp = time.time()
        stamped_paths, chosen_codec = stamp_chunks_parallel(
            chunks,
            boundaries,
            cum_counts,
            video_total,
            cum_cell_counts,
            total_video_cells,
            workers=workers,
            codec=args.codec,
            stamp_threads=2,
        )
        stamp_elapsed = time.time() - t_stamp
        concat_list = chunks_dir / "concat_stamped.txt"
        lines = [f"file '{p.resolve().as_posix()}'" for p in stamped_paths]
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        t_concat = time.time()
        concat_cmd = [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list)]
        if audio_opt is not None:
            concat_cmd.extend(["-ss", f"{args.start_sec:.3f}"])
            if duration_opt is not None:
                concat_cmd.extend(["-t", f"{duration_opt:.3f}"])
            concat_cmd.extend(["-i", str(audio_opt), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest"])
        else:
            concat_cmd.extend(["-c:v", "copy"])
        concat_cmd.append(str(out_path))
        print("[parallel] concatenating stamped chunks + muxing audio ...", flush=True)
        subprocess.run(concat_cmd, check=True)
        concat_elapsed = time.time() - t_concat
        print(
            f"[parallel] stamped with codec={chosen_codec} "
            f"(stamp={stamp_elapsed:.2f}s, concat+mux={concat_elapsed:.2f}s)",
            flush=True,
        )
    else:
        concat_list = chunks_dir / "concat.txt"
        lines = [f"file '{chunk_path.resolve().as_posix()}'" for _, _, _, chunk_path, _, _, _ in chunks]
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        concat_cmd = [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list)]
        if audio_opt is not None:
            concat_cmd.extend(["-ss", f"{args.start_sec:.3f}"])
            if duration_opt is not None:
                concat_cmd.extend(["-t", f"{duration_opt:.3f}"])
            concat_cmd.extend(["-i", str(audio_opt), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest"])
        else:
            concat_cmd.extend(["-c:v", "copy"])
        concat_cmd.append(str(out_path))
        print("[parallel] concatenating chunks + muxing audio (no sidebar to stamp) ...", flush=True)
        subprocess.run(concat_cmd, check=True)
    post_elapsed = time.time() - t_post

    elapsed = time.time() - t0
    eff_fps = (total_dur * 30.0) / max(0.001, elapsed)
    print(
        f"[parallel] DONE in {elapsed:.1f}s (render={render_elapsed:.1f}s, "
        f"stamp+concat={post_elapsed:.1f}s, effective {eff_fps:.1f} fps) -> {out_path}",
        flush=True,
    )

    if not args.keep_chunks:
        shutil.rmtree(chunks_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
