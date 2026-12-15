from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image


def to_grayscale(image: Image.Image) -> NDArray[np.float32]:
    """
    Converts an arbitrary PIL Image (RGB, RGBA, L, P, 1) into a [0.0, 255.0] luminance matrix.
    Alpha-transparent pixels are composited over white editorial paper (255).
    """
    if image.mode == "RGBA" or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.float32)
        alpha = arr[:, :, 3:4] / 255.0
        rgb = arr[:, :, :3] * alpha + 255.0 * (1.0 - alpha)
    else:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)

    # ITU-R BT.601 perceptual luma transform
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    res: NDArray[np.float32] = np.asarray(gray, dtype=np.float32)
    return res


def compute_otsu_threshold(gray: NDArray[np.float32]) -> float:
    """
    Computes Otsu's optimal global threshold maximizing inter-class variance over 256 bins.
    """
    clipped = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    hist = np.bincount(clipped.ravel(), minlength=256).astype(np.float64)
    total = float(clipped.size)
    if total == 0:
        return 128.0

    bins = np.arange(256, dtype=np.float64)
    sum_total = float(np.dot(bins, hist))

    weight_bg = 0.0
    sum_bg = 0.0
    max_var = -1.0
    threshold = 128.0

    for t in range(256):
        weight_bg += hist[t]
        if weight_bg <= 0.0:
            continue
        weight_fg = total - weight_bg
        if weight_fg <= 0.0:
            break

        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between_var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2

        if between_var > max_var:
            max_var = between_var
            threshold = float(t)

    return threshold


def adaptive_integral_binarize(
    gray: NDArray[np.float32],
    window_radius: int = 15,
    contrast_margin: float = 12.0,
) -> tuple[NDArray[np.uint8], bool]:
    """
    Bradley-Roth O(W * H) integral-image adaptive thresholding with automatic
    dark-background polarity inversion detection.
    Returns (foreground_mask, inverted_polarity) where 1 = ink foreground, 0 = background.
    """
    h, w = gray.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.uint8), False

    # Uniform/blank image check: prevent amplifying sensor thermal noise into fake ink
    dynamic_range = float(np.max(gray) - np.min(gray))
    if dynamic_range < 18.0:
        return np.zeros((h, w), dtype=np.uint8), False

    # Detect polarity via border + median background luminance
    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_estimate = float(np.median(border_pixels))
    inverted = bg_estimate < 127.5
    norm_gray = 255.0 - gray if inverted else gray

    # 2D summed-area table (padded by 1 row/col at top-left for branchless window queries)
    integral = (
        np.pad(norm_gray.astype(np.float64), ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    )

    r = max(4, min(window_radius, min(h, w) // 2))
    ys = np.arange(h)
    xs = np.arange(w)

    y0 = np.maximum(0, ys - r)[:, None]
    y1 = np.minimum(h, ys + r + 1)[:, None]
    x0 = np.maximum(0, xs - r)[None, :]
    x1 = np.minimum(w, xs + r + 1)[None, :]

    area = (y1 - y0) * (x1 - x0)
    window_sum = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    local_mean = window_sum / np.maximum(1, area)

    otsu_t = compute_otsu_threshold(norm_gray)
    # Canonical multiplicative Bradley-Roth threshold (18% below local window mean) + Otsu ceiling
    rel_drop = max(0.14, min(0.35, contrast_margin / 65.0))
    fg = (norm_gray < (local_mean * (1.0 - rel_drop))) & (norm_gray < min(230.0, otsu_t + 25.0))
    return fg.astype(np.uint8), inverted


def denoise_salt_pepper(binary: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """
    Removes isolated 1-pixel salt/pepper speckle impulses (pixels with 0 active 8-neighbors)
    while preserving single-pixel punctuation dots (which in standard fonts span >= 2x2 px)
    and thin serif strokes.
    """
    h, w = binary.shape
    if h < 3 or w < 3:
        return binary.copy()

    padded = np.pad(binary, 1, mode="constant", constant_values=0)
    neighbor_count = (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    )
    cleaned = np.where((binary == 1) & (neighbor_count == 0), 0, binary)
    return cleaned.astype(np.uint8)


def estimate_skew_angle(
    binary: NDArray[np.uint8],
    max_angle_deg: float = 15.0,
    coarse_step_deg: float = 1.0,
    fine_step_deg: float = 0.2,
) -> float:
    """
    Two-stage coarse-to-fine projection-profile variance maximization to estimate document
    skew angle in degrees within [-max_angle_deg, +max_angle_deg].
    """
    ink_total = int(np.sum(binary))
    if ink_total < 25:
        return 0.0

    # Downsample large images for rapid O(1)-bounded angle search
    h, w = binary.shape
    scale = min(1.0, 480.0 / max(h, w))
    if scale < 1.0:
        pil_bin = Image.fromarray((binary * 255).astype(np.uint8), mode="L")
        nw, nh = max(16, int(w * scale)), max(16, int(h * scale))
        work = (np.asarray(pil_bin.resize((nw, nh), Image.Resampling.NEAREST)) > 127).astype(
            np.uint8
        )
    else:
        work = binary

    def score_angle(angle: float) -> float:
        pil_img = Image.fromarray((work * 255).astype(np.uint8), mode="L")
        rotated = pil_img.rotate(
            angle, resample=Image.Resampling.NEAREST, expand=False, fillcolor=0
        )
        arr = (np.asarray(rotated) > 127).astype(np.float32)
        row_sums = np.sum(arr, axis=1)
        # Sharp horizontal baselines maximize sum of squared differences between adjacent scanlines
        diffs = np.diff(row_sums)
        return float(np.dot(diffs, diffs))

    best_angle = 0.0
    best_score = score_angle(0.0)

    coarse_angles = np.arange(-max_angle_deg, max_angle_deg + 1e-6, coarse_step_deg)
    for ang in coarse_angles:
        sc = score_angle(float(ang))
        if sc > best_score * 1.015:
            best_score = sc
            best_angle = float(ang)

    fine_angles = np.arange(
        max(-max_angle_deg, best_angle - coarse_step_deg),
        min(max_angle_deg, best_angle + coarse_step_deg) + 1e-6,
        fine_step_deg,
    )
    for ang in fine_angles:
        sc = score_angle(float(ang))
        if sc > best_score:
            best_score = sc
            best_angle = float(ang)

    return 0.0 if abs(best_angle) < 0.35 else round(best_angle, 2)


def deskew_binary(binary: NDArray[np.uint8], angle_deg: float) -> NDArray[np.uint8]:
    """Rotates binary foreground mask by `angle_deg` using bilinear resampling."""
    if abs(angle_deg) < 0.35:
        return binary
    pil_img = Image.fromarray((binary * 255).astype(np.uint8), mode="L")
    rotated = pil_img.rotate(
        angle_deg,
        resample=Image.Resampling.BILINEAR,
        expand=True,
        fillcolor=0,
    )
    return (np.asarray(rotated) >= 115).astype(np.uint8)
