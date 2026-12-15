from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from game_ocr.cli import main
from game_ocr.engine import OcrEngine
from game_ocr.fonts import render_text_document


def _char_accuracy(expected: str, actual: str) -> float:
    """Normalized Levenshtein character accuracy in [0.0, 1.0]."""
    if expected == actual:
        return 1.0
    if not expected:
        return 0.0
    m, n = len(expected), len(actual)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if expected[i - 1] == actual[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    dist = dp[n]
    return max(0.0, 1.0 - dist / max(m, n))


def test_single_line_alphanumeric_and_word_spacing() -> None:
    engine = OcrEngine()
    target = "SYSTEM ARCHITECT 2026"
    img = render_text_document(target, font_size=36)

    res = engine.recognize_image(img)
    assert len(res.lines) == 1
    assert _char_accuracy(target, res.text) >= 0.95
    assert " " in res.text
    assert res.confidence > 0.65


def test_multiline_mixed_case_and_fragmented_glyphs() -> None:
    engine = OcrEngine()
    target = "Hello World!\nOptical Vision 42\nFast matrix pipeline"
    img = render_text_document(target, font_size=36, line_spacing=18)

    res = engine.recognize_image(img)
    assert len(res.lines) == 3
    assert _char_accuracy(target, res.text) >= 0.92


def test_inverted_dark_theme_and_uneven_illumination_resilience() -> None:
    engine = OcrEngine()
    target = "ADAPTIVE INTEGRAL"
    # Render light text on dark charcoal AND superimpose a spatial illumination gradient
    base_img = render_text_document(target, font_size=38, fg_color=242, bg_color=20)
    arr = np.asarray(base_img, dtype=np.float32)
    gradient = np.linspace(0.0, 38.0, arr.shape[1], dtype=np.float32)[None, :]
    shaded = Image.fromarray(np.clip(arr + gradient, 0, 255).astype(np.uint8), mode="L")

    res = engine.recognize_image(shaded)
    assert res.inverted_polarity is True
    assert _char_accuracy(target, res.text) >= 0.92


def test_skewed_and_noisy_scanned_document_recovery() -> None:
    engine = OcrEngine()
    target = "ROBUST DESKEW ENGINE\nCLEAN LINE EXTRACTION"
    clean = render_text_document(target, font_size=38, padding=52)
    rotated = clean.rotate(-5.0, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=250)

    # Inject deterministic isolated pepper noise speckles
    arr = np.asarray(rotated, dtype=np.uint8).copy()
    rng = np.random.default_rng(2026)
    for _ in range(35):
        ry = int(rng.integers(2, arr.shape[0] - 2))
        rx = int(rng.integers(2, arr.shape[1] - 2))
        if np.all(arr[ry - 1 : ry + 2, rx - 1 : rx + 2] > 230):
            arr[ry, rx] = 15

    noisy_skewed = Image.fromarray(arr, mode="L")
    res = engine.recognize_image(noisy_skewed)

    assert abs(res.skew_angle_deg - 5.0) <= 1.8
    assert _char_accuracy(target, res.text) >= 0.90


def test_cli_render_and_json_recognition_roundtrip(tmp_path: Path) -> None:
    sample_png = tmp_path / "sample.png"
    json_out = tmp_path / "result.json"

    rc_render = main(["render-sample", "JMJLABS OCR 100", "-o", str(sample_png)])
    assert rc_render == 0
    assert sample_png.is_file()

    rc_rec = main(["recognize", str(sample_png), "--format", "json", "-o", str(json_out)])
    assert rc_rec == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert "text" in payload
    assert "lines" in payload
    assert _char_accuracy("JMJLABS OCR 100", payload["text"]) >= 0.93
