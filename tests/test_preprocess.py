from __future__ import annotations

import numpy as np
from PIL import Image

from game_ocr.fonts import render_text_document
from game_ocr.preprocess import (
    adaptive_integral_binarize,
    denoise_salt_pepper,
    deskew_binary,
    estimate_skew_angle,
    to_grayscale,
)


def test_blank_and_uniform_images_produce_empty_foreground() -> None:
    white_blank = Image.new("RGB", (240, 120), color=(250, 249, 246))
    gray = to_grayscale(white_blank)
    mask, inverted = adaptive_integral_binarize(gray)
    assert int(np.sum(mask)) == 0
    assert inverted is False


def test_dark_background_polarity_inversion_detection() -> None:
    dark_img = render_text_document("DARK MODE", font_size=34, fg_color=250, bg_color=17)
    gray = to_grayscale(dark_img)
    mask, inverted = adaptive_integral_binarize(gray)
    assert inverted is True
    assert int(np.sum(mask)) > 100


def test_salt_and_pepper_impulse_denoising() -> None:
    mask = np.zeros((32, 32), dtype=np.uint8)
    # Solid 4x4 character stroke block
    mask[10:14, 10:14] = 1
    # Isolated 1-pixel noise speckles
    mask[2, 2] = 1
    mask[28, 25] = 1

    cleaned = denoise_salt_pepper(mask)
    assert cleaned[2, 2] == 0
    assert cleaned[28, 25] == 0
    assert int(np.sum(cleaned[10:14, 10:14])) == 16


def test_skew_angle_estimation_and_deskew_recovery() -> None:
    doc = render_text_document(
        "Projection profile alignment\nSecond baseline reference",
        font_size=34,
        padding=48,
    )
    # Rotate synthetic document by +6.0 degrees
    tilted = doc.rotate(-6.0, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=250)
    binary, _ = adaptive_integral_binarize(to_grayscale(tilted))

    estimated = estimate_skew_angle(binary)
    # Deskew rotation needed to level a -6 deg rotated image is ~ +6 deg
    assert 4.0 <= estimated <= 8.0

    leveled = deskew_binary(binary, estimated)
    residual = estimate_skew_angle(leveled)
    assert abs(residual) <= 1.2
