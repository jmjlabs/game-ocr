"""@jmjlabs/game-ocr: Standalone Optical Character Recognition vision pipeline."""

from .engine import OcrConfig, OcrEngine
from .models import BoundingBox, GlyphPrediction, LineResult, OcrResult

__all__ = [
    "BoundingBox",
    "GlyphPrediction",
    "LineResult",
    "OcrConfig",
    "OcrEngine",
    "OcrResult",
]
