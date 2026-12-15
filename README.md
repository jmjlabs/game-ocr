# game-ocr

Standalone Optical Character Recognition (OCR) computer-vision pipeline and CLI written in strict Python (`numpy` + `Pillow`), implementing $O(W \cdot H)$ integral-image adaptive thresholding, projection-profile deskewing, hierarchical line/word/character segmentation, and vectorized spatial-zoned glyph classification with zero external C++ OCR engine dependencies.

---

## System Intention & Functional Specification

The engineering goal of `game-ocr` is to construct a self-contained optical text recognition pipeline from first principles—converting raw raster images of printed or rendered text into machine-readable strings, bounding boxes, and confidence telemetry without wrapping external engines like Tesseract:

1. **Photometric Normalization & Polarity-Invariant Adaptive Binarization:** Converts arbitrary `RGB`/`RGBA`/grayscale rasters into ITU-R BT.601 luminance space, automatically detects dark-mode polarity inversion, suppresses isolated impulse noise, and applies Bradley-Roth integral-image local thresholding paired with an Otsu global ceiling to handle uneven illumination gradients.
2. **Coarse-to-Fine Projection-Profile Skew Correction:** Estimates document rotation angles in $[-15^\circ, +15^\circ]$ by maximizing inter-scanline projection variance across a two-stage ($1.0^\circ 	o 0.2^\circ$) search and applies bilinear deskewing prior to layout analysis.
3. **Hierarchical Page $	o$ Line $	o$ Word $	o$ Glyph Segmentation:** Partitions pages into horizontal line bands, extracts 8-connected ink components via iterative BFS, recombines vertically stacked multi-part characters (`i`, `j`, `!`, `?`, `:`, `;`, `=`), splits touching kerning ligatures along vertical ink valleys, and reconstructs inter-word spaces via bimodal gap/pitch thresholding.
4. **Hybrid Visual-Topological Feature Extraction & Vectorized Classification:** Normalizes each glyph into an aspect-preserving $20 	imes 20$ raster augmented with $5 	imes 5$ spatial-zoned directional gradient energies, Euler cavity counts, component counts, and baseline/x-height typographic ratios—classified in batch via L2-normalized Cosine $k$-NN voting with contextual case harmonization.
5. **Dual Library & CLI Interface (`text` / `json`):** Exposes both a typed Python API (`OcrEngine`) and a `game-ocr` CLI supporting batch file recognition, structured JSON bounding-box export, and synthetic benchmark image generation.

---

## Architecture & Data Flow

```text
+-----------------------------------------------------------------------------+
|                        Input Raster (PNG / JPEG / RGBA)                     |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  1. Preprocessing & Deskew (preprocess.py)                                  |
|  - RGBA alpha compositing -> BT.601 Luminance                               |
|  - Border-median dark/light polarity auto-inversion                         |
|  - Summed-Area Table (Integral Image) Bradley-Roth + Otsu Binarization      |
|  - 8-neighbor isolated impulse denoiser & coarse-to-fine projection deskew  |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  2. Layout & Glyph Segmentation (segment.py)                                |
|  - Horizontal ink projection -> Line bands (+ upper dot micro-gap bridging) |
|  - Iterative 8-connected BFS -> Vertical fragment merger (`i`,`!`,`:`,`=`)  |
|  - Vertical ink-valley ligature splitter & bimodal word-space detector      |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  3. Feature Extraction & Batch Classification (classifier.py / engine.py)   |
|  - 20x20 aspect-preserving raster + 5x5 zoned directional gradients         |
|  - Euler hole topology + typographic baseline / x-height geometry           |
|  - Vectorized matrix-multiply Cosine k-NN + homothetic case harmonization   |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|             OcrResult (Plain Text / Structured JSON + BBoxes)               |
+-----------------------------------------------------------------------------+
```

---

## Module Responsibilities

| Module | Path | Responsibility |
| :--- | :--- | :--- |
| **Data Models** | `src/game_ocr/models.py` | Frozen slots dataclasses (`BoundingBox`, `GlyphPrediction`, `LineResult`, `OcrResult`) and JSON dictionary serialization. |
| **Preprocessing & Deskew** | `src/game_ocr/preprocess.py` | Luminance conversion, Otsu global threshold, $O(W \cdot H)$ integral-image adaptive binarization, impulse denoising, and projection-variance deskewing. |
| **Layout Segmentation** | `src/game_ocr/segment.py` | Horizontal line band extraction, iterative BFS connected components, multi-part glyph fragment merging, valley splitting, and word-space clustering. |
| **Font & Sample Atlas** | `src/game_ocr/fonts.py` | Cross-platform system TrueType + built-in fallback font discovery and synthetic test document renderer. |
| **Feature & Classifier** | `src/game_ocr/classifier.py` | 518-dimensional visual/gradient/Euler-topology/baseline descriptor and vectorized matrix-multiply Cosine $k$-NN classifier. |
| **OCR Pipeline Engine** | `src/game_ocr/engine.py` | End-to-end orchestration, line x-height/baseline estimation, batch inference, and homothetic case harmonization (`C/c`, `O/o`, `S/s`, `P/p`). |
| **CLI Entrypoint** | `src/game_ocr/cli.py` | `game-ocr recognize` (plain text & JSON telemetry) and `game-ocr render-sample` command-line interface. |

---

## Design Decisions & Trade-offs

1. **Summed-Area Table (Integral Image) Adaptive Binarization + Otsu Guard vs. Global Thresholding**
   - *Decision:* Compute local window means in $O(1)$ per pixel via a 2D prefix-sum table while intersecting with a relaxed global Otsu ceiling and minimum dynamic-range gate (`18.0` luma units).
   - *Trade-off:* Allocates one `float64` `(H+1) x (W+1)` integral buffer, enabling clean foreground extraction across shadowed/gradient-lit scans without hallucinating foreground noise across blank margins or pure-white pages.
2. **Baseline-Relative Typographic Geometry + Euler Hole Topology vs. Raw Pixel Crops Alone**
   - *Decision:* Concatenate line-relative vertical metrics (`height / x_height`, `top_above_baseline`, `bottom_below_baseline`) and enclosed background hole counts onto the $20 	imes 20$ normalized glyph crop.
   - *Trade-off:* Pure bounding-box normalization erases scale and vertical position—making uppercase `C, O, S, V, W, X, Z` indistinguishable from lowercase `c, o, s, v, w, x, z`, and confusing apostrophes (`'`) with commas (`,`); injecting line-relative baseline coordinates and Euler topology resolves both ambiguities cleanly.
3. **Runtime Multi-Font Prototype Synthesis vs. Opaque Binary Neural Weights**
   - *Decision:* Synthesize L2-normalized reference descriptors across discovered TrueType sans/mono/serif fonts and Pillow's built-in scalable font on engine initialization (`< 120 ms` once, cached as singleton).
   - *Trade-off:* Eliminates multi-megabyte binary weight blobs from git history while keeping every step of training, feature engineering, and inference transparent and auditable.

---

## Time & Space Complexity

| Pipeline Stage | Time Complexity | Space Complexity | Notes |
| :--- | :---: | :---: | :--- |
| Integral Adaptive Threshold | $O(W \cdot H)$ | $O(W \cdot H)$ | Constant-time 4-corner summed-area table window lookup per pixel. |
| Projection Skew Estimation | $O(A \cdot W_s \cdot H_s)$ | $O(W_s \cdot H_s)$ | $A pprox 40$ coarse+fine angles on downsampled $\le 480	ext{ px}$ proxy raster. |
| BFS Connected Components | $O(W \cdot H)$ | $O(W \cdot H)$ | Iterative `deque` traversal visits each foreground pixel once. |
| Batch Cosine $k$-NN Classify | $O(G \cdot P \cdot D)$ | $O(P \cdot D + G \cdot D)$ | Single BLAS `GEMM` (`features @ prototypes.T`), $D = 518$, $G$ glyphs. |

---

## Edge Cases Handled

- **Blank / Solid-Color Input Images:** Dynamic-range gating (`max - min < 18`) immediately short-circuits to an empty `OcrResult(text="", lines=())` instead of amplifying uniform quantization jitter into spurious text.
- **Dark-Mode / Inverted Polarity Screenshots:** Border-median background sampling automatically flips light-on-charcoal images prior to binarization and records `inverted_polarity=True` in output metadata.
- **Disconnected Multi-Part Characters (`i`, `j`, `!`, `?`, `:`, `;`, `=`):** Horizontal overlap and centroid proximity rules merge vertically stacked fragments before classification so `i` is never split into a stray dot plus `l`.
- **Kerning Ligatures (Touching Neighbor Letters):** Abnormally wide connected components (`width > 1.72 * ref_width`) are partitioned at minimum vertical ink-projection valleys.
- **RGBA Transparent PNG Backgrounds:** Transparent backgrounds (commonly black `(0, 0, 0, 0)` in raw buffers) are alpha-composited onto `#FFFFFF` paper before luminance conversion so dark text on transparent PNGs never collapses into solid black.

---

## Usage & Verification Commands

```bash
# Sync environment with uv
uv sync --all-extras

# Lint & strict static typecheck
make lint

# Run unit & integration test suite
make test

# Render a sample document image and run OCR recognition
uv run game-ocr render-sample "SYSTEMS ARCHITECTURE 2026" -o /tmp/sample.png
uv run game-ocr recognize /tmp/sample.png --format json
```

---

## Key Engineering Learnings

- **Bounding-Box Normalization Destroys Critical Case & Punctuation Cues:** Resizing every segmented glyph crop independently to $20 	imes 20$ discards whether a curved stroke sat at the top of the line (`'`) or hung below the baseline (`,`); preserving `baseline_y` and `x_height` at the line-segmentation layer is essential for accurate mixed-case OCR.
- **Combining Clear-Gap and Center-Pitch Thresholds Handles Both Proportional & Monospaced Fonts:** In proportional fonts, narrow letters like `il` have tiny center pitches, whereas in monospaced fonts wide and narrow characters share identical pitch; checking clear gap *and* pitch spread detects word boundaries reliably across both font families.
- **Two-Stage Downsampled Projection Variance:** Computing adjacent-row squared differences ($\sum (S_{y+1} - S_y)^2$) on a $480	ext{ px}$ proxy image peaks sharply when text baselines align horizontally, recovering sub-degree skew angles in milliseconds without full Hough-transform accumulator memory.

---

## License

MIT License © 2026 Jinto Josan / jmjlabs
