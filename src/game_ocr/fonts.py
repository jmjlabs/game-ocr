from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CHARSET: str = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,:;!?-"()[]/+=' + "'"

COMMON_SYSTEM_FONT_PATHS: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/consola.ttf",
)


def discover_training_fonts(
    sizes: tuple[int, ...] = (22, 32, 44),
) -> list[ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    """
    Discovers installed TrueType system fonts across Linux, macOS, and Windows,
    always appending Pillow's built-in scalable font so training works offline anywhere.
    """
    fonts: list[ImageFont.FreeTypeFont | ImageFont.ImageFont] = []
    seen_paths: set[str] = set()

    for candidate in COMMON_SYSTEM_FONT_PATHS:
        if os.path.isfile(candidate):
            seen_paths.add(str(Path(candidate).resolve()))
            for sz in sizes:
                try:
                    fonts.append(ImageFont.truetype(candidate, size=sz))
                except OSError:
                    pass

    # Always include Pillow's built-in scalable default font across target sizes
    for sz in sizes:
        try:
            fonts.append(ImageFont.load_default(size=sz))
        except TypeError:
            fonts.append(ImageFont.load_default())
            break

    return fonts


def render_text_document(
    text: str,
    font_size: int = 34,
    font_path: str | None = None,
    padding: int = 24,
    line_spacing: int = 14,
    fg_color: int = 17,
    bg_color: int = 250,
) -> Image.Image:
    """
    Renders a clean synthetic document image for OCR benchmarking, CLI sample generation,
    and integration verification.
    """
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    if font_path and os.path.isfile(font_path):
        font = ImageFont.truetype(font_path, size=font_size)
    else:
        loaded = None
        for candidate in COMMON_SYSTEM_FONT_PATHS:
            if os.path.isfile(candidate):
                try:
                    loaded = ImageFont.truetype(candidate, size=font_size)
                    break
                except OSError:
                    continue
        if loaded is not None:
            font = loaded
        else:
            try:
                font = ImageFont.load_default(size=font_size)
            except TypeError:
                font = ImageFont.load_default()

    lines = text.splitlines() or [""]
    dummy = Image.new("L", (16, 16), color=bg_color)
    draw_dummy = ImageDraw.Draw(dummy)

    line_Widths: list[int] = []
    line_heights: list[int] = []
    for line in lines:
        sample = line if line.strip() else "M"
        bbox = draw_dummy.textbbox((0, 0), sample, font=font)
        line_Widths.append(max(1, int(round(bbox[2] - bbox[0]))))
        line_heights.append(max(font_size, int(round(bbox[3] - bbox[1] + 4))))

    width = max(line_Widths) + padding * 2
    height = sum(line_heights) + max(0, len(lines) - 1) * line_spacing + padding * 2

    canvas = Image.new("L", (max(64, width), max(48, height)), color=bg_color)
    draw = ImageDraw.Draw(canvas)

    cursor_y = padding
    for line, lh in zip(lines, line_heights, strict=False):
        if line:
            draw.text((padding, cursor_y), line, fill=fg_color, font=font)
        cursor_y += lh + line_spacing

    return canvas
