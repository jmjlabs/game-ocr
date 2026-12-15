from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .classifier import VectorizedGlyphClassifier, extract_glyph_features
from .models import GlyphPrediction, LineResult, OcrResult
from .preprocess import (
    adaptive_integral_binarize,
    denoise_salt_pepper,
    deskew_binary,
    estimate_skew_angle,
    to_grayscale,
)
from .segment import SegmentedLine, segment_document

_SHARED_CLASSIFIER: VectorizedGlyphClassifier | None = None


def _get_default_classifier() -> VectorizedGlyphClassifier:
    global _SHARED_CLASSIFIER
    if _SHARED_CLASSIFIER is None:
        _SHARED_CLASSIFIER = VectorizedGlyphClassifier()
    return _SHARED_CLASSIFIER


@dataclass(frozen=True, slots=True)
class OcrConfig:
    """Runtime configuration for preprocessing, deskewing, and thresholding."""

    auto_deskew: bool = True
    denoise: bool = True
    adaptive_window_radius: int = 16
    contrast_margin: float = 12.0


class OcrEngine:
    """
    End-to-end Optical Character Recognition engine transforming raw document images
    into structured text lines, word spaces, bounding boxes, and confidence metrics.
    """

    def __init__(
        self,
        config: OcrConfig | None = None,
        classifier: VectorizedGlyphClassifier | None = None,
    ) -> None:
        self.config = config or OcrConfig()
        self.classifier = classifier or _get_default_classifier()

    def recognize_path(self, image_path: str | Path) -> OcrResult:
        with Image.open(image_path) as img:
            return self.recognize_image(img)

    def recognize_image(self, image: Image.Image) -> OcrResult:
        width, height = image.size
        gray = to_grayscale(image)

        binary, inverted = adaptive_integral_binarize(
            gray,
            window_radius=self.config.adaptive_window_radius,
            contrast_margin=self.config.contrast_margin,
        )

        if self.config.denoise:
            binary = denoise_salt_pepper(binary)

        skew_angle = 0.0
        if self.config.auto_deskew:
            skew_angle = estimate_skew_angle(binary)
            if abs(skew_angle) >= 0.35:
                binary = deskew_binary(binary, skew_angle)

        seg_lines = segment_document(binary)
        if not seg_lines:
            return OcrResult(
                text="",
                confidence=1.0,
                skew_angle_deg=skew_angle,
                inverted_polarity=inverted,
                image_width=width,
                image_height=height,
                lines=(),
            )

        line_results: list[LineResult] = []
        all_confidences: list[float] = []

        for seg_line in seg_lines:
            line_res = self._classify_line(seg_line)
            line_results.append(line_res)
            for g in line_res.glyphs:
                all_confidences.append(g.confidence)

        full_text = "\n".join(lr.text for lr in line_results)
        mean_conf = float(np.mean(all_confidences)) if all_confidences else 1.0

        return OcrResult(
            text=full_text,
            confidence=round(mean_conf, 4),
            skew_angle_deg=skew_angle,
            inverted_polarity=inverted,
            image_width=width,
            image_height=height,
            lines=tuple(line_results),
        )

    def _classify_line(self, seg_line: SegmentedLine) -> LineResult:
        # Refine line x-height excluding tiny punctuation dots/commas when normal letters exist
        heights = np.array([g.bbox.height for g in seg_line.glyphs], dtype=np.float32)
        tall_mask = heights >= (np.max(heights) * 0.45)
        significant_heights = heights[tall_mask] if np.any(tall_mask) else heights

        # Mixed uppercase/lowercase lines approximate x-height via the 35th percentile;
        # uniform all-caps lines (~1.35 * x-height) are refined via two-pass detection.
        min_sig = float(np.min(significant_heights))
        max_sig = float(np.max(significant_heights))
        uniform_height = max_sig <= min_sig * 1.22
        if not uniform_height:
            est_x_height = max(4.0, float(np.percentile(significant_heights, 35)))
        else:
            est_x_height = max(4.0, float(np.median(significant_heights)))

        bottoms = np.array(
            [
                g.bbox.y2
                for g, keep in zip(seg_line.glyphs, tall_mask.tolist(), strict=False)
                if keep
            ],
            dtype=np.float32,
        )
        baseline_y = float(np.percentile(bottoms, 65)) if bottoms.size > 0 else seg_line.baseline_y

        raw_preds = self._predict_raw_glyphs(seg_line, est_x_height, baseline_y)

        if uniform_height:
            homothetic_and_bar = set("cCoOsSvVwWxXzZpPlI")
            has_upper = any(ch.isupper() and ch not in homothetic_and_bar for ch, _ in raw_preds)
            has_lower = any(ch.islower() and ch not in homothetic_and_bar for ch, _ in raw_preds)
            if has_upper and not has_lower:
                est_x_height = max(4.0, float(np.median(significant_heights)) / 1.35)
                raw_preds = self._predict_raw_glyphs(seg_line, est_x_height, baseline_y)

        glyph_preds: list[GlyphPrediction] = []
        chars: list[str] = []

        for seg_glyph, (pred_ch, conf) in zip(seg_line.glyphs, raw_preds, strict=False):
            if seg_glyph.preceded_by_space:
                chars.append(" ")
            chars.append(pred_ch)
            glyph_preds.append(
                GlyphPrediction(
                    char=pred_ch,
                    confidence=conf,
                    bbox=seg_glyph.bbox,
                    preceded_by_space=seg_glyph.preceded_by_space,
                )
            )

        line_text = "".join(chars)
        line_text = self._apply_lexical_case_harmonization(line_text, seg_line, est_x_height)

        line_conf = (
            round(float(np.mean([gp.confidence for gp in glyph_preds])), 4) if glyph_preds else 1.0
        )

        return LineResult(
            line_index=seg_line.line_index,
            text=line_text,
            confidence=line_conf,
            bbox=seg_line.bbox,
            glyphs=tuple(glyph_preds),
        )

    def _predict_raw_glyphs(
        self,
        seg_line: SegmentedLine,
        est_x_height: float,
        baseline_y: float,
    ) -> list[tuple[str, float]]:
        feat_list = []
        for g in seg_line.glyphs:
            rel_h = g.bbox.height / est_x_height
            rel_top = (baseline_y - g.bbox.y) / est_x_height
            rel_bot = (g.bbox.y2 - baseline_y) / est_x_height
            feat_list.append(extract_glyph_features(g.crop, rel_h, rel_top, rel_bot))

        batch_matrix = np.vstack(feat_list).astype(np.float32)
        return self.classifier.predict_batch(batch_matrix)

    @staticmethod
    def _apply_lexical_case_harmonization(
        text: str,
        seg_line: SegmentedLine,
        est_x_height: float,
    ) -> str:
        """
        Resolves visually homothetic case-ambiguous glyph pairs (`C/c`, `O/o`, `S/s`, `V/v`,
        `W/w`, `X/x`, `Z/z`, `P/p`, `I/l`) on uniform-height lines using word case context.
        """
        homothetic = set("cCoOsSvVwWxXzZpP")
        ambiguous_all = homothetic | {"I", "l"}
        chars = list(text)

        # Map character positions in `text` back to glyph indices (skipping inserted spaces)
        glyph_heights: list[int | None] = []
        g_ptr = 0
        for ch in chars:
            if ch == " ":
                glyph_heights.append(None)
            else:
                glyph_heights.append(
                    seg_line.glyphs[g_ptr].bbox.height if g_ptr < len(seg_line.glyphs) else None
                )
                g_ptr += 1

        unambiguous_uppers = [
            i for i, ch in enumerate(chars) if ch.isupper() and ch not in ambiguous_all
        ]
        unambiguous_lowers = [
            i for i, ch in enumerate(chars) if ch.islower() and ch not in ambiguous_all
        ]

        # If line contains clear uppercase references (e.g. 'H', 'E', 'T', 'R', 'A', 'B')
        # and NO lowercase, promote matching-height homothetic letters and 'l' -> 'I'.
        if unambiguous_uppers and not unambiguous_lowers:
            cap_h = float(
                np.median(
                    [glyph_heights[i] for i in unambiguous_uppers if glyph_heights[i] is not None]
                )
            )
            for i, ch in enumerate(chars):
                gh = glyph_heights[i]
                if gh is None or gh < cap_h * 0.88:
                    continue
                if ch in homothetic:
                    chars[i] = ch.upper()
                elif ch == "l":
                    chars[i] = "I"
            return OcrEngine._harmonize_numeric_zero_tokens("".join(chars))

        # Inside lowercase/Title-case words:
        # 1) Homothetic letters ('C/c', 'O/o', 'S/s', etc.) after lowercase at x-height -> lowercase
        # 2) Sans-serif homoglyph ('I' vs 'l'): 'I' after a lowercase letter or before two
        #    lowercase letters (e.g. 'Hello', 'World', 'Optical', 'pipeline') -> 'l'
        n_chars = len(chars)
        for i in range(n_chars):
            ch = chars[i]
            prev_lower = i > 0 and chars[i - 1].islower()
            next_lower = (i + 1 < n_chars) and chars[i + 1].islower()
            next2_lower = (i + 2 < n_chars) and chars[i + 2].islower()
            gh = glyph_heights[i]

            if ch in homothetic and prev_lower and gh is not None and gh <= est_x_height * 1.14:
                chars[i] = ch.lower()
            elif ch == "I" and (
                prev_lower or (next_lower and next2_lower and i > 0 and chars[i - 1] != " ")
            ):
                chars[i] = "l"

        return OcrEngine._harmonize_numeric_zero_tokens("".join(chars))

    @staticmethod
    def _harmonize_numeric_zero_tokens(text: str) -> str:
        """Converts 'O'/'o' to '0' in tokens made solely of digits and 'O'/'o'."""
        tokens = text.split(" ")
        for idx, tok in enumerate(tokens):
            if (
                tok
                and any(c.isdigit() for c in tok)
                and all(c.isdigit() or c in ("O", "o") for c in tok)
            ):
                tokens[idx] = tok.replace("O", "0").replace("o", "0")
        return " ".join(tokens)
