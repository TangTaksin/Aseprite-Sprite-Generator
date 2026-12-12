"""Sprite Fusion Pixel Snapper Module.

Deep module encapsulating 1D gradient projection profiles, peak detection,
multi-axis cut stabilization, and cell resampling for pixel art alignment.
Operates on pure CPU / NumPy arrays without PyTorch dependencies.
"""

import logging
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

# จำกัดขนาดตารางนับความถี่แบบ Vectorized (~32MB สำหรับ int64) เพื่อกัน Memory Spike กรณีภาพยังไม่ผ่าน Quantization
_MAX_VECTORIZED_BINS: int = 4_000_000


def _step_ratio(a: float, b: float) -> float:
    """คำนวณอัตราส่วนสมมาตร (>= 1.0) ระหว่างค่าสองแกน"""
    return a / b if a > b else b / a


def _find_best_peak(profile: np.ndarray, start: int, end: int) -> Tuple[int, float]:
    """ค้นหา index และค่าสูงสุดในช่วง [start, end) ของ profile"""
    segment = np.asarray(profile[start:end])
    if segment.size == 0:
        return start, -1.0
    best_rel = int(np.argmax(segment))
    return start + best_rel, float(segment[best_rel])


def compute_profiles(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """คำนวณ Projection Profiles แกน X และ Y จากขอบความสว่างของภาพ"""
    h, w, _ = img.shape
    if w < 3 or h < 3:
        raise ValueError("Image too small for snapping (minimum 3x3)")

    gray = (
        0.299 * img[:, :, 0].astype(np.float32)
        + 0.587 * img[:, :, 1].astype(np.float32)
        + 0.114 * img[:, :, 2].astype(np.float32)
    )

    col_proj = np.zeros(w, dtype=np.float32)
    row_proj = np.zeros(h, dtype=np.float32)

    col_proj[1:-1] = np.sum(np.abs(gray[:, 2:] - gray[:, :-2]), axis=0)
    row_proj[1:-1] = np.sum(np.abs(gray[2:, :] - gray[:-2, :]), axis=1)

    return col_proj, row_proj


def estimate_step_size(
    profile: np.ndarray,
    threshold_multiplier: float = 0.2,
    distance_filter: int = 4
) -> Optional[float]:
    """ประมาณขนาดเซลล์พิกเซล (Step Size) จากยอดคลื่น (Peaks) ของ Profile"""
    if len(profile) < 3:
        return None
    max_val = float(np.max(profile))
    if max_val == 0.0:
        return None
    threshold = max_val * threshold_multiplier

    mid = profile[1:-1]
    peak_mask = (mid > threshold) & (mid > profile[:-2]) & (mid > profile[2:])
    peaks = np.flatnonzero(peak_mask) + 1
    if len(peaks) < 2:
        return None

    min_gap = distance_filter - 1
    clean_peaks = [int(peaks[0])]
    for p in peaks[1:]:
        p_int = int(p)
        if p_int - clean_peaks[-1] > min_gap:
            clean_peaks.append(p_int)
    if len(clean_peaks) < 2:
        return None

    diffs = np.diff(clean_peaks)
    diffs.sort()
    return float(diffs[len(diffs) // 2])


def resolve_step_sizes(
    step_x_opt: Optional[float],
    step_y_opt: Optional[float],
    width: int,
    height: int,
    pixel_size_override: float = 0.0,
    max_step_ratio: float = 1.8,
    fallback_target_segments: int = 64
) -> Tuple[float, float]:
    """คำนวณและปรับสมดุล Step Size ระหว่างแกน X และ Y"""
    if pixel_size_override != 0.0:
        return pixel_size_override, pixel_size_override

    if step_x_opt is not None and step_y_opt is not None:
        sx, sy = step_x_opt, step_y_opt
        if _step_ratio(sx, sy) > max_step_ratio:
            smaller = min(sx, sy)
            return smaller, smaller
        avg = (sx + sy) / 2.0
        return avg, avg

    if step_x_opt is not None:
        return step_x_opt, step_x_opt
    if step_y_opt is not None:
        return step_y_opt, step_y_opt

    fallback = (min(width, height) / float(fallback_target_segments)) if fallback_target_segments else 1.0
    fallback = max(fallback, 1.0)
    return fallback, fallback


def walk(
    profile: np.ndarray,
    step_size: float,
    limit: int,
    search_window_ratio: float = 0.35,
    min_search_window: float = 2.0,
    strength_threshold: float = 0.5
) -> List[int]:
    """เดินตัดกริด (Cuts) ตาม Step Size โดยปรับหาจุดยอดใกล้เคียง"""
    if len(profile) == 0:
        raise ValueError("Cannot walk on empty profile")

    cuts = [0]
    current_pos = 0.0
    search_window = max(step_size * search_window_ratio, min_search_window)
    strength_limit = float(np.mean(profile)) * strength_threshold

    while current_pos < limit:
        target = current_pos + step_size
        if target >= limit:
            cuts.append(limit)
            break

        start_search = max(int(target - search_window), int(current_pos + 1))
        end_search = min(int(target + search_window), limit)

        if end_search <= start_search:
            current_pos = target
            continue

        max_idx, max_val = _find_best_peak(profile, start_search, end_search)
        if max_val > strength_limit:
            cuts.append(max_idx)
            current_pos = float(max_idx)
        else:
            cuts.append(int(target))
            current_pos = target
    return cuts


def sanitize_cuts(cuts: List[int], limit: int) -> List[int]:
    """ตรวจสอบและจัดเรียงพิกัดเส้นตัดกริดให้อยู่ในขอบเขตภาพ"""
    if limit == 0:
        return [0]

    clamped_cuts = {max(0, min(v, limit)) for v in cuts}
    clamped_cuts.add(0)
    clamped_cuts.add(limit)
    return sorted(clamped_cuts)


def snap_uniform_cuts(
    profile: np.ndarray,
    limit: int,
    target_step: float,
    min_required: int,
    search_window_ratio: float = 0.35,
    min_search_window: float = 2.0,
    strength_threshold: float = 0.5
) -> List[int]:
    """สร้างเส้นตัดแบบสม่ำเสมอ (Uniform) เมื่อตรวจไม่พบกริดที่ชัดเจน"""
    if limit == 0:
        return [0]
    if limit == 1:
        return [0, 1]

    desired_cells = int(round(limit / target_step)) if target_step > 0 and math.isfinite(target_step) else 0
    desired_cells = min(max(desired_cells, min_required - 1, 1), limit)

    cell_width = limit / float(desired_cells)
    search_window = max(cell_width * search_window_ratio, min_search_window)
    strength_limit = (float(np.mean(profile)) if len(profile) else 0.0) * strength_threshold

    cuts: List[int] = [0]
    for idx in range(1, desired_cells):
        target = cell_width * idx
        prev = cuts[-1]
        if prev + 1 >= limit:
            break

        start = max(int(math.floor(target - search_window)), prev + 1, 0)
        end = min(int(math.ceil(target + search_window)), limit - 1)
        if end < start:
            start = prev + 1
            end = start

        best_idx, best_val = _find_best_peak(profile, start, min(end + 1, len(profile)))
        if best_val < strength_limit:
            fallback_idx = max(int(round(target)), prev + 1)
            if fallback_idx >= limit:
                fallback_idx = max(limit - 1, prev + 1)
            best_idx = fallback_idx

        cuts.append(best_idx)

    if cuts[-1] != limit:
        cuts.append(limit)

    return sanitize_cuts(cuts, limit)


def stabilize_cuts(
    profile: np.ndarray,
    cuts: List[int],
    limit: int,
    sibling_cuts: Sequence[int],
    sibling_limit: int,
    min_cuts_per_axis: int = 4,
    max_step_ratio: float = 1.8,
    fallback_target_segments: int = 64,
    search_window_ratio: float = 0.35,
    min_search_window: float = 2.0,
    strength_threshold: float = 0.5
) -> List[int]:
    """ปรับความเสถียรของเส้นตัดกริดแกนเดี่ยวเปรียบเทียบกับแกนคู่ขนาน"""
    if limit == 0:
        return [0]

    cuts = sanitize_cuts(cuts, limit)
    min_required = min(max(min_cuts_per_axis, 2), limit + 1)

    axis_cells = max(len(cuts) - 1, 0)
    sibling_cells = max(len(sibling_cuts) - 1, 0)
    sibling_has_grid = sibling_limit > 0 and sibling_cells >= (min_required - 1) and sibling_cells > 0

    steps_skewed = False
    if sibling_has_grid and axis_cells > 0:
        steps_skewed = _step_ratio(limit / float(axis_cells), sibling_limit / float(sibling_cells)) > max_step_ratio

    if len(cuts) >= min_required and not steps_skewed:
        return cuts

    if sibling_has_grid:
        target_step = sibling_limit / float(sibling_cells)
    elif fallback_target_segments > 1:
        target_step = limit / float(fallback_target_segments)
    elif axis_cells > 0:
        target_step = limit / float(axis_cells)
    else:
        target_step = float(limit)

    if not math.isfinite(target_step) or target_step <= 0.0:
        target_step = 1.0

    return snap_uniform_cuts(
        profile, limit, target_step, min_required,
        search_window_ratio=search_window_ratio,
        min_search_window=min_search_window,
        strength_threshold=strength_threshold,
    )


def stabilize_both_axes(
    profile_x: np.ndarray,
    profile_y: np.ndarray,
    raw_col_cuts: List[int],
    raw_row_cuts: List[int],
    width: int,
    height: int,
    min_cuts_per_axis: int = 4,
    max_step_ratio: float = 1.8,
    fallback_target_segments: int = 64,
    search_window_ratio: float = 0.35,
    min_search_window: float = 2.0,
    strength_threshold: float = 0.5
) -> Tuple[List[int], List[int]]:
    """ปรับความเสถียรของเส้นตัดพร้อมกันทั้งสองแกนเพื่อป้องกันภาพบิดเบี้ยว"""
    search_kwargs = {
        "search_window_ratio": search_window_ratio,
        "min_search_window": min_search_window,
        "strength_threshold": strength_threshold,
    }
    stabilize_kwargs = {
        "min_cuts_per_axis": min_cuts_per_axis,
        "max_step_ratio": max_step_ratio,
        "fallback_target_segments": fallback_target_segments,
        **search_kwargs,
    }

    col_cuts_pass1 = stabilize_cuts(
        profile_x, list(raw_col_cuts), width, raw_row_cuts, height, **stabilize_kwargs
    )
    row_cuts_pass1 = stabilize_cuts(
        profile_y, list(raw_row_cuts), height, raw_col_cuts, width, **stabilize_kwargs
    )

    col_step = width / float(max(len(col_cuts_pass1) - 1, 1))
    row_step = height / float(max(len(row_cuts_pass1) - 1, 1))

    if _step_ratio(col_step, row_step) > max_step_ratio:
        target_step = min(col_step, row_step)
        final_cols = (
            snap_uniform_cuts(profile_x, width, target_step, min_cuts_per_axis, **search_kwargs)
            if col_step > target_step * 1.2
            else col_cuts_pass1
        )
        final_rows = (
            snap_uniform_cuts(profile_y, height, target_step, min_cuts_per_axis, **search_kwargs)
            if row_step > target_step * 1.2
            else row_cuts_pass1
        )
        return final_cols, final_rows

    return col_cuts_pass1, row_cuts_pass1


def _majority_vote_cells(
    grid_2d: np.ndarray, cols: Sequence[int], rows: Sequence[int]
) -> np.ndarray:
    """หาค่า Majority Vote ของแต่ละเซลล์กริดแบบ Vectorized (พร้อม fallback สำหรับกรณีพิเศษ)"""
    out_w = max(len(cols) - 1, 1)
    out_h = max(len(rows) - 1, 1)
    if len(cols) < 2 or len(rows) < 2:
        return np.zeros((out_h, out_w), dtype=grid_2d.dtype)

    h, w = grid_2d.shape[:2]
    rows_arr = np.asarray(rows, dtype=np.int64)
    cols_arr = np.asarray(cols, dtype=np.int64)
    row_widths = np.diff(rows_arr)
    col_widths = np.diff(cols_arr)

    # เส้นทางความเร็วสูง (Vectorized): ใช้เมื่อ cuts เรียงเพิ่มขึ้นและอยู่ในขอบเขตภาพ
    if (
        rows_arr[0] >= 0
        and rows_arr[-1] <= h
        and cols_arr[0] >= 0
        and cols_arr[-1] <= w
        and np.all(row_widths > 0)
        and np.all(col_widths > 0)
    ):
        sub = grid_2d[int(rows_arr[0]):int(rows_arr[-1]), int(cols_arr[0]):int(cols_arr[-1])]
        palette, idx_flat = np.unique(sub, return_inverse=True)
        num_values = len(palette)
        if num_values == 1:
            return np.full((out_h, out_w), palette[0], dtype=grid_2d.dtype)

        if out_h * out_w * num_values <= _MAX_VECTORIZED_BINS:
            row_ids = np.repeat(np.arange(out_h, dtype=np.int64), row_widths)
            col_ids = np.repeat(np.arange(out_w, dtype=np.int64), col_widths)
            cell_ids = (row_ids[:, None] * out_w + col_ids[None, :]).ravel()
            flat_bins = cell_ids * num_values + idx_flat.ravel()
            counts = np.bincount(flat_bins, minlength=out_h * out_w * num_values).reshape(
                out_h, out_w, num_values
            )
            best_indices = np.argmax(counts, axis=2)
            return palette[best_indices].astype(grid_2d.dtype, copy=False)

    # Fallback loop สำหรับ cuts ที่ไม่ปกติ หรือจำนวนสีสูงมากเกิน _MAX_VECTORIZED_BINS
    final_grid = np.zeros((out_h, out_w), dtype=grid_2d.dtype)
    is_uint8 = grid_2d.dtype == np.uint8
    for y_i, (ys, ye) in enumerate(zip(rows[:-1], rows[1:])):
        for x_i, (xs, xe) in enumerate(zip(cols[:-1], cols[1:])):
            if xe <= xs or ye <= ys:
                continue
            cell = grid_2d[ys:ye, xs:xe]
            if cell.size == 0:
                continue
            if is_uint8:
                final_grid[y_i, x_i] = np.argmax(np.bincount(cell.ravel()))
            else:
                values, counts = np.unique(cell, return_counts=True)
                final_grid[y_i, x_i] = values[np.argmax(counts)]
    return final_grid


def resample(img: np.ndarray, cols: Sequence[int], rows: Sequence[int]) -> np.ndarray:
    """Resample เซลล์ภาพ RGB ด้วยคะแนน Majority Vote แบบ Vectorized (uint32 packed)"""
    if len(cols) < 2 or len(rows) < 2:
        raise ValueError("Insufficient grid cuts for resampling")

    packed_img = (
        (img[:, :, 0].astype(np.uint32) << 16)
        | (img[:, :, 1].astype(np.uint32) << 8)
        | img[:, :, 2].astype(np.uint32)
    )
    best_packed = _majority_vote_cells(packed_img, cols, rows)

    return np.stack(
        [
            (best_packed >> 16) & 0xFF,
            (best_packed >> 8) & 0xFF,
            best_packed & 0xFF,
        ],
        axis=-1,
    ).astype(np.uint8)


def resample_alpha(alpha_np: np.ndarray, cols: Sequence[int], rows: Sequence[int]) -> np.ndarray:
    """Resample ช่องสัญญาณ Alpha ด้วยคะแนน Majority Vote แบบ Vectorized"""
    return _majority_vote_cells(alpha_np, cols, rows)


class PixelSnapper:
    """โมดูลปรับแนวเส้นกริดพิกเซล (Sprite Fusion Pixel Snapper)

    ทำหน้าที่วิเคราะห์ขอบภาพโครงร่าง หาขนาดกริดแท้จริง และ Resample พิกเซลให้อยู่ในระนาบที่คมชัด
    """

    @classmethod
    def snap(
        cls,
        image: Image.Image,
        target_size: Tuple[int, int],
        colors: int = 16,
        pixel_size_override: float = 0.0,
        alpha: Optional[Image.Image] = None,
    ) -> Tuple[Image.Image, Optional[Image.Image]]:
        """ประมวลผล Pixel Snapping บนภาพ RGB และ Alpha แชนแนล

        Returns:
            Tuple ของ (snapped_rgb_image, snapped_alpha_image)
        """
        log.info("Executing PixelSnapper: target_size=%s, colors=%d", target_size, colors)

        # 1. Quantize ภาพขนาดเต็มก่อน เพื่อให้เส้นขอบคมชัดสำหรับการตรวจจับกริด
        quantized = image.quantize(
            colors=colors, method=Image.MEDIANCUT, dither=Image.NONE
        ).convert("RGB")

        img_np = np.array(quantized)
        h, w, _ = img_np.shape

        # คำนวณขนาดพิกเซลอัตโนมัติหากไม่ได้ระบุ override
        px_override = pixel_size_override
        if px_override == 0.0:
            px_w = w / target_size[0]
            px_h = h / target_size[1]
            px_override = (px_w + px_h) / 2.0
            log.info("PixelSnapper auto-calculated step size: %.2f", px_override)

        profile_x, profile_y = compute_profiles(img_np)
        step_x_opt = estimate_step_size(profile_x)
        step_y_opt = estimate_step_size(profile_y)
        step_x, step_y = resolve_step_sizes(
            step_x_opt,
            step_y_opt,
            w,
            h,
            pixel_size_override=px_override,
            fallback_target_segments=target_size[0],
        )

        raw_col_cuts = walk(profile_x, step_x, w)
        raw_row_cuts = walk(profile_y, step_y, h)

        col_cuts, row_cuts = stabilize_both_axes(
            profile_x,
            profile_y,
            raw_col_cuts,
            raw_row_cuts,
            w,
            h,
            fallback_target_segments=target_size[0],
        )

        # 2. Resample RGB
        snapped_rgb_np = resample(img_np, col_cuts, row_cuts)
        snapped_image = Image.fromarray(snapped_rgb_np)

        # 3. Resample Alpha (ถ้ามี)
        snapped_alpha: Optional[Image.Image] = None
        if alpha is not None:
            alpha_np = np.array(alpha)
            snapped_alpha_np = resample_alpha(alpha_np, col_cuts, row_cuts)
            snapped_alpha = Image.fromarray(snapped_alpha_np)

        return snapped_image, snapped_alpha
