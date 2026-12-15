from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from .fonts import CHARSET, discover_training_fonts

CANVAS_DIM = 20


def _count_background_holes(crop: NDArray[np.uint8]) -> int:
    """
    Counts enclosed interior background cavities (Euler topology feature):
    e.g., `8`, `B` -> 2 holes; `0`, `O`, `A`, `D`, `P`, `Q`, `R`, `4`, `6`, `9`, `e`, `o` -> 1 hole.
    """
    padded = np.pad(crop, 2, mode="constant", constant_values=0)
    ph, pw = padded.shape
    visited = np.zeros((ph, pw), dtype=np.uint8)

    def flood_bg(sy: int, sx: int) -> None:
        visited[sy, sx] = 1
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        while q:
            cy, cx = q.popleft()
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < ph and 0 <= nx < pw and not visited[ny, nx] and padded[ny, nx] == 0:
                    visited[ny, nx] = 1
                    q.append((ny, nx))

    # Flood exterior background starting from (0, 0)
    flood_bg(0, 0)

    holes = 0
    for y in range(1, ph - 1):
        for x in range(1, pw - 1):
            if padded[y, x] == 0 and not visited[y, x]:
                holes += 1
                flood_bg(y, x)

    return min(holes, 3)


def _count_connected_parts(crop: NDArray[np.uint8]) -> int:
    """Counts disconnected ink islands (1 for solid glyphs, 2 for i, j, :, ;, !, ?, =)."""
    h, w = crop.shape
    visited = np.zeros((h, w), dtype=np.uint8)
    parts = 0

    for y in range(h):
        for x in range(w):
            if crop[y, x] and not visited[y, x]:
                parts += 1
                visited[y, x] = 1
                q: deque[tuple[int, int]] = deque([(y, x)])
                while q:
                    cy, cx = q.popleft()
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w and crop[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = 1
                                q.append((ny, nx))

    return min(parts, 3)


def extract_glyph_features(
    crop: NDArray[np.uint8],
    rel_height: float,
    rel_top_above_baseline: float,
    rel_bottom_below_baseline: float,
) -> NDArray[np.float32]:
    """
    Extracts a unit-L2-normalized hybrid visual + structural + typographic descriptor:
    1. Aspect-preserving 20x20 centered raster (400 dims)
    2. 5x5 spatial zoning directional Sobel-like gradient energies (dx, dy, diag1, diag2 -> 100)
    3. Typographic & topological invariants (rel_height, baseline offsets, aspect ratio,
       Euler hole count, disconnected component count -> weighted 18 dims)
       which cleanly disambiguate case pairs (`C/c`, `O/o`, `S/s`, `P/p`) and `,` vs `'`.
    """
    h, w = crop.shape
    if h == 0 or w == 0:
        return np.zeros(518, dtype=np.float32)

    # 1. Aspect-ratio-preserving fit into 18x18 inner region of a 20x20 canvas
    inner = CANVAS_DIM - 2
    scale = inner / max(h, w)
    nw = max(1, min(inner, int(round(w * scale))))
    nh = max(1, min(inner, int(round(h * scale))))

    pil_crop = Image.fromarray((crop * 255).astype(np.uint8), mode="L")
    resized = (
        np.asarray(
            pil_crop.resize((nw, nh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )

    canvas = np.zeros((CANVAS_DIM, CANVAS_DIM), dtype=np.float32)
    off_y = (CANVAS_DIM - nh) // 2
    off_x = (CANVAS_DIM - nw) // 2
    canvas[off_y : off_y + nh, off_x : off_x + nw] = resized

    # 2. Directional gradient magnitudes pooled into 5x5 spatial zones (4x4 pixels per zone)
    gx = np.abs(np.diff(canvas, axis=1, append=0.0))
    gy = np.abs(np.diff(canvas, axis=0, append=0.0))
    gd1 = np.abs(canvas - np.roll(np.roll(canvas, 1, axis=0), 1, axis=1))
    gd2 = np.abs(canvas - np.roll(np.roll(canvas, 1, axis=0), -1, axis=1))

    zoned_grads: list[NDArray[np.float32]] = []
    for g_map in (gx, gy, gd1, gd2):
        pooled = g_map.reshape(5, 4, 5, 4).mean(axis=(1, 3)).ravel()
        zoned_grads.append(pooled.astype(np.float32))
    grad_vec = np.concatenate(zoned_grads) * 2.2

    # 3. Structural & typographic line-relative invariants
    log_aspect = float(np.clip(np.log((w + 0.5) / (h + 0.5)), -2.2, 2.2))
    holes = float(_count_background_holes(crop))
    parts = float(_count_connected_parts(crop))
    ink_density = float(np.mean(crop))

    # One-hot / scaled structural encodings weighted to match raster energy
    struct = np.array(
        [
            np.clip(rel_height, 0.1, 2.0) * 1.45,
            np.clip(rel_top_above_baseline, -0.5, 2.0) * 1.45,
            np.clip(rel_bottom_below_baseline, -0.5, 1.2) * 1.65,
            log_aspect * 1.35,
            ink_density * 1.1,
            1.6 if holes == 0 else 0.0,
            1.8 if holes == 1 else 0.0,
            2.1 if holes >= 2 else 0.0,
            1.4 if parts == 1 else 0.0,
            2.0 if parts >= 2 else 0.0,
            # Upper vs lower half vertical mass balance
            float(np.mean(canvas[:10, :]) - np.mean(canvas[10:, :])) * 1.5,
            # Left vs right half horizontal mass balance
            float(np.mean(canvas[:, :10]) - np.mean(canvas[:, 10:])) * 1.5,
            # Center core mass
            float(np.mean(canvas[6:14, 6:14])) * 1.2,
            # Vertical symmetry score
            float(1.0 - np.mean(np.abs(canvas - canvas[::-1, :]))) * 0.9,
            # Horizontal symmetry score
            float(1.0 - np.mean(np.abs(canvas - canvas[:, ::-1]))) * 0.9,
            # Punctuation tiny-height indicator
            1.8 if rel_height < 0.45 else 0.0,
            # Tall ascender / capital indicator
            1.35 if rel_height > 1.16 else 0.0,
            # Descender indicator (`g`, `j`, `p`, `q`, `y`, `,`, `;`)
            1.75 if rel_bottom_below_baseline > 0.14 else 0.0,
        ],
        dtype=np.float32,
    )

    vec = np.concatenate([canvas.ravel(), grad_vec, struct]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


class VectorizedGlyphClassifier:
    """
    Self-contained multi-font prototype classifier combining L2-normalized Cosine k-NN
    voting across multi-scale TrueType & default font exemplars.
    """

    def __init__(
        self,
        charset: str = CHARSET,
        extra_fonts: list[ImageFont.FreeTypeFont | ImageFont.ImageFont] | None = None,
    ) -> None:
        self.charset = charset
        self._prototypes, self._labels = self._build_prototype_atlas(extra_fonts)

    def _build_prototype_atlas(
        self,
        extra_fonts: list[ImageFont.FreeTypeFont | ImageFont.ImageFont] | None,
    ) -> tuple[NDArray[np.float32], list[str]]:
        fonts = discover_training_fonts(sizes=(22, 32, 44))
        if extra_fonts:
            fonts.extend(extra_fonts)

        feature_rows: list[NDArray[np.float32]] = []
        labels: list[str] = []

        for font in fonts:
            # Measure font's canonical lowercase x-height and baseline using reference "x" and "H"
            ref_img = Image.new("L", (128, 128), color=0)
            ref_draw = ImageDraw.Draw(ref_img)
            ref_draw.text((20, 20), "x", fill=255, font=font)
            ref_arr = (np.asarray(ref_img) >= 100).astype(np.uint8)
            ys_x, _ = np.nonzero(ref_arr)
            if ys_x.size == 0:
                continue

            x_top = float(np.min(ys_x))
            baseline_y = float(np.max(ys_x) + 1)
            x_height = max(4.0, baseline_y - x_top)

            for ch in self.charset:
                # Render character at anchor (20, 20) to preserve typographic baseline metrics
                for threshold in (95, 135):
                    glyph_img = Image.new("L", (128, 128), color=0)
                    g_draw = ImageDraw.Draw(glyph_img)
                    g_draw.text((20, 20), ch, fill=255, font=font)
                    g_arr = (np.asarray(glyph_img) >= threshold).astype(np.uint8)

                    ys, xs = np.nonzero(g_arr)
                    if ys.size == 0:
                        continue

                    y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
                    x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
                    crop = g_arr[y0:y1, x0:x1]

                    gh = float(y1 - y0)
                    rel_h = gh / x_height
                    rel_top = (baseline_y - float(y0)) / x_height
                    rel_bot = (float(y1) - baseline_y) / x_height

                    feat = extract_glyph_features(crop, rel_h, rel_top, rel_bot)
                    feature_rows.append(feat)
                    labels.append(ch)

        if not feature_rows:
            raise RuntimeError("Failed to synthesize OCR glyph prototype atlas")

        return np.vstack(feature_rows).astype(np.float32), labels

    def predict_batch(
        self,
        features: NDArray[np.float32],
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """
        Vectorized matrix-multiply cosine similarity search over all N glyph features at once.
        """
        if features.shape[0] == 0:
            return []

        # [N_glyphs, D] @ [D, N_prototypes] -> [N_glyphs, N_prototypes] cosine similarities
        sims = features @ self._prototypes.T
        k = min(top_k, sims.shape[1])

        predictions: list[tuple[str, float]] = []
        for row in sims:
            top_indices = np.argpartition(row, -k)[-k:]
            top_indices = top_indices[np.argsort(row[top_indices])[::-1]]

            best_idx = int(top_indices[0])
            best_sim = float(row[best_idx])

            # Exponential softmax-weighted vote among top-k nearest neighbors
            scores_by_char: dict[str, float] = {}
            weights = np.exp((row[top_indices] - best_sim) * 18.0)
            for idx, w in zip(top_indices.tolist(), weights.tolist(), strict=False):
                ch = self._labels[idx]
                scores_by_char[ch] = scores_by_char.get(ch, 0.0) + w

            winner = max(scores_by_char.items(), key=lambda kv: kv[1])[0]
            confidence = float(np.clip((best_sim - 0.35) / 0.65, 0.05, 1.0))
            predictions.append((winner, round(confidence, 4)))

        return predictions
