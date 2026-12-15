from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .models import BoundingBox


@dataclass(slots=True)
class SegmentedGlyph:
    bbox: BoundingBox
    crop: NDArray[np.uint8]
    preceded_by_space: bool


@dataclass(slots=True)
class SegmentedLine:
    line_index: int
    bbox: BoundingBox
    baseline_y: float
    x_height: float
    glyphs: list[SegmentedGlyph]


def segment_lines(binary: NDArray[np.uint8]) -> list[tuple[int, int]]:
    """
    Partitions binary foreground mask into horizontal line bands [y_start, y_end)
    via horizontal projection profile scanning with micro-gap bridging for accents/dots.
    """
    h, w = binary.shape
    if h == 0 or w == 0:
        return []

    row_ink = np.sum(binary, axis=1)
    active = row_ink > 0
    raw_bands: list[tuple[int, int]] = []

    in_band = False
    start_y = 0
    for y in range(h):
        if active[y] and not in_band:
            in_band = True
            start_y = y
        elif not active[y] and in_band:
            in_band = False
            raw_bands.append((start_y, y))
    if in_band:
        raw_bands.append((start_y, h))

    if not raw_bands:
        return []

    # Merge tiny vertical gaps (<= 2px) when an upper dot band (`i`, `j`) sits just above a line
    merged: list[tuple[int, int]] = [raw_bands[0]]
    for y0, y1 in raw_bands[1:]:
        prev_y0, prev_y1 = merged[-1]
        prev_h = prev_y1 - prev_y0
        curr_h = y1 - y0
        gap = y0 - prev_y1
        if gap <= 2 and (prev_h <= 4 or curr_h <= 4):
            merged[-1] = (prev_y0, y1)
        else:
            merged.append((y0, y1))

    return [b for b in merged if (b[1] - b[0]) >= 2]


def _extract_connected_components(line_mask: NDArray[np.uint8], y_offset: int) -> list[BoundingBox]:
    """8-connected iterative BFS component extractor inside a horizontal line band."""
    lh, lw = line_mask.shape
    visited = np.zeros((lh, lw), dtype=np.uint8)
    boxes: list[BoundingBox] = []

    ys, xs = np.nonzero(line_mask)
    for sy, sx in zip(ys.tolist(), xs.tolist(), strict=False):
        if visited[sy, sx]:
            continue

        visited[sy, sx] = 1
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        min_x = max_x = sx
        min_y = max_y = sy

        while q:
            cy, cx = q.popleft()
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy

            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= lh:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = cx + dx
                    if 0 <= nx < lw and not visited[ny, nx] and line_mask[ny, nx]:
                        visited[ny, nx] = 1
                        q.append((ny, nx))

        boxes.append(
            BoundingBox(
                x=min_x,
                y=y_offset + min_y,
                width=max_x - min_x + 1,
                height=max_y - min_y + 1,
            )
        )

    return boxes


def _merge_vertical_fragments(boxes: list[BoundingBox]) -> list[BoundingBox]:
    """
    Recombines vertically stacked glyph fragments belonging to a single character
    (such as dots on `i`, `j`, `!`, `?`, `:`, `;`, or bars of `=`).
    """
    if not boxes:
        return []

    ordered = sorted(boxes, key=lambda b: (b.x, b.y))
    merged: list[BoundingBox] = []

    for box in ordered:
        if not merged:
            merged.append(box)
            continue

        prev = merged[-1]
        overlap_x = min(prev.x2, box.x2) - max(prev.x, box.x)
        min_w = max(1, min(prev.width, box.width))
        centers_close = abs(prev.center_x - box.center_x) <= max(2.5, min_w * 0.75)

        if overlap_x >= min_w * 0.45 or (overlap_x >= 0 and centers_close):
            nx = min(prev.x, box.x)
            ny = min(prev.y, box.y)
            nx2 = max(prev.x2, box.x2)
            ny2 = max(prev.y2, box.y2)
            merged[-1] = BoundingBox(x=nx, y=ny, width=nx2 - nx, height=ny2 - ny)
        else:
            merged.append(box)

    return merged


def _split_wide_touching_glyphs(
    boxes: list[BoundingBox],
    binary: NDArray[np.uint8],
) -> list[BoundingBox]:
    """
    Detects abnormally wide connected bounding boxes (kerning/anti-aliasing ligatures
    where two adjacent characters touch by 1-2 pixels) and splits them at minimal
    vertical ink-valley columns.
    """
    if len(boxes) < 2:
        return boxes

    widths = np.array([b.width for b in boxes], dtype=np.float32)
    heights = np.array([b.height for b in boxes], dtype=np.float32)
    median_h = float(np.median(heights))
    ref_w = float(np.percentile(widths, 55))
    split_threshold = max(ref_w * 1.78, median_h * 1.06)

    result: list[BoundingBox] = []

    for box in boxes:
        if box.width <= split_threshold or box.width < 8:
            result.append(box)
            continue

        crop = binary[box.y : box.y2, box.x : box.x2]
        col_ink = np.sum(crop, axis=0)

        # Estimate how many characters are fused (typically 2, occasionally 3)
        est_parts = max(2, min(4, int(round(box.width / max(4.0, ref_w)))))
        cuts: list[int] = []

        for p in range(1, est_parts):
            ideal = int(round((p * box.width) / est_parts))
            radius = max(2, int(box.width * 0.16))
            lo = max(2, ideal - radius)
            hi = min(box.width - 2, ideal + radius + 1)
            if lo >= hi:
                continue
            valley_rel = int(np.argmin(col_ink[lo:hi])) + lo
            if col_ink[valley_rel] <= max(2, int(box.height * 0.12)):
                cuts.append(valley_rel)

        if not cuts:
            result.append(box)
            continue

        boundaries = [0, *sorted(set(cuts)), box.width]
        for c0, c1 in zip(boundaries[:-1], boundaries[1:], strict=False):
            if c1 - c0 < 2:
                continue
            sub = crop[:, c0:c1]
            nz_y, nz_x = np.nonzero(sub)
            if nz_y.size == 0:
                continue
            sx0 = int(np.min(nz_x))
            sx1 = int(np.max(nz_x)) + 1
            sy0 = int(np.min(nz_y))
            sy1 = int(np.max(nz_y)) + 1
            result.append(
                BoundingBox(
                    x=box.x + c0 + sx0,
                    y=box.y + sy0,
                    width=sx1 - sx0,
                    height=sy1 - sy0,
                )
            )

    return result


def _detect_word_spaces(boxes: list[BoundingBox]) -> list[bool]:
    """
    Classifies horizontal gaps between consecutive glyph boxes into intra-word kerning
    vs. inter-word whitespace using adaptive bimodal gap thresholding.
    """
    n = len(boxes)
    if n == 0:
        return []
    if n == 1:
        return [False]

    # Measure advance pitch AND clear gap to handle both monospaced and proportional fonts!
    clear_gaps = np.array(
        [boxes[i].x - boxes[i - 1].x2 for i in range(1, n)],
        dtype=np.float32,
    )
    center_pitches = np.array(
        [boxes[i].center_x - boxes[i - 1].center_x for i in range(1, n)],
        dtype=np.float32,
    )
    widths = np.array([b.width for b in boxes], dtype=np.float32)
    heights = np.array([b.height for b in boxes], dtype=np.float32)

    median_w = float(np.median(widths))
    median_h = float(np.median(heights))
    kerning_gap = float(np.percentile(clear_gaps, 35))
    base_pitch = float(np.percentile(center_pitches, 40))

    gap_threshold = max(
        kerning_gap * 2.15 + 1.5,
        median_w * 0.50,
        median_h * 0.28,
    )
    pitch_threshold = base_pitch * 1.58

    spaces = [False]
    for i in range(n - 1):
        is_space = (clear_gaps[i] >= gap_threshold) or (
            center_pitches[i] >= pitch_threshold and clear_gaps[i] > kerning_gap + 2.0
        )
        spaces.append(bool(is_space))

    return spaces


def segment_document(binary: NDArray[np.uint8]) -> list[SegmentedLine]:
    """
    Full hierarchical page -> line -> word -> character segmentation pipeline.
    """
    bands = segment_lines(binary)
    segmented_lines: list[SegmentedLine] = []

    for idx, (y0, y1) in enumerate(bands):
        band_mask = binary[y0:y1, :]
        raw_boxes = _extract_connected_components(band_mask, y_offset=y0)
        if not raw_boxes:
            continue

        merged_boxes = _merge_vertical_fragments(raw_boxes)
        final_boxes = sorted(
            _split_wide_touching_glyphs(merged_boxes, binary),
            key=lambda b: b.x,
        )
        if not final_boxes:
            continue

        word_spaces = _detect_word_spaces(final_boxes)

        # Estimate typographic baseline (75th percentile of bottom edges) and x-height
        bottoms = np.array([b.y2 for b in final_boxes], dtype=np.float32)
        heights = np.array([b.height for b in final_boxes], dtype=np.float32)
        baseline_y = float(np.percentile(bottoms, 70))
        x_height = max(4.0, float(np.median(heights)))

        line_x0 = min(b.x for b in final_boxes)
        line_y0 = min(b.y for b in final_boxes)
        line_x2 = max(b.x2 for b in final_boxes)
        line_y2 = max(b.y2 for b in final_boxes)
        line_bbox = BoundingBox(
            x=line_x0,
            y=line_y0,
            width=line_x2 - line_x0,
            height=line_y2 - line_y0,
        )

        glyphs: list[SegmentedGlyph] = []
        for box, has_space in zip(final_boxes, word_spaces, strict=False):
            crop = binary[box.y : box.y2, box.x : box.x2]
            glyphs.append(
                SegmentedGlyph(
                    bbox=box,
                    crop=crop,
                    preceded_by_space=has_space,
                )
            )

        segmented_lines.append(
            SegmentedLine(
                line_index=idx,
                bbox=line_bbox,
                baseline_y=baseline_y,
                x_height=x_height,
                glyphs=glyphs,
            )
        )

    return segmented_lines
