from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Inclusive-exclusive pixel bounding box [x, x + width) x [y, y + height)."""

    x: int
    y: int
    width: int
    height: int

    @property
    def x2(self) -> int:
        return self.x + self.width

    @property
    def y2(self) -> int:
        return self.y + self.height

    @property
    def center_x(self) -> float:
        return self.x + self.width * 0.5

    @property
    def center_y(self) -> float:
        return self.y + self.height * 0.5


@dataclass(frozen=True, slots=True)
class GlyphPrediction:
    """Recognized character prediction with spatial coordinates and confidence."""

    char: str
    confidence: float
    bbox: BoundingBox
    preceded_by_space: bool = False


@dataclass(frozen=True, slots=True)
class LineResult:
    """Single segmented text line within a document image."""

    line_index: int
    text: str
    confidence: float
    bbox: BoundingBox
    glyphs: tuple[GlyphPrediction, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class OcrResult:
    """Complete OCR output including reconstructed text, skew angle, and per-line telemetry."""

    text: str
    confidence: float
    skew_angle_deg: float
    inverted_polarity: bool
    image_width: int
    image_height: int
    lines: tuple[LineResult, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
