from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import OcrConfig, OcrEngine
from .fonts import render_text_document


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="game-ocr",
        description="Standalone Optical Character Recognition (OCR) vision pipeline.",
    )
    sub = parser.add_subparsers(dest="command")

    rec = sub.add_parser("recognize", help="Extract text from one or more image files")
    rec.add_argument("images", nargs="+", type=Path, help="Input image file path(s)")
    rec.add_argument(
        "-f",
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output serialization format (default: text)",
    )
    rec.add_argument(
        "--no-deskew",
        action="store_true",
        help="Disable automatic projection-profile skew correction",
    )
    rec.add_argument(
        "--no-denoise",
        action="store_true",
        help="Disable salt-and-pepper impulse filter",
    )
    rec.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output file path (defaults to stdout)",
    )

    ren = sub.add_parser("render-sample", help="Render a synthetic text image for verification")
    ren.add_argument("text", type=str, help="Text string to render (use \n for newlines)")
    ren.add_argument("-o", "--output", type=Path, required=True, help="Destination PNG path")
    ren.add_argument("--font-size", type=int, default=36, help="Font size in pixels")
    ren.add_argument(
        "--invert", action="store_true", help="Render light ink on dark charcoal background"
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args_list = list(argv) if argv is not None else sys.argv[1:]
    # Allow shorthand `game-ocr path/to/image.png` directly without explicit `recognize` subcommand
    if args_list and args_list[0] not in ("recognize", "render-sample", "-h", "--help"):
        args_list = ["recognize", *args_list]

    parser = build_parser()
    args = parser.parse_args(args_list)

    if args.command == "render-sample":
        raw_text = args.text.replace("\\n", "\n")
        fg, bg = (250, 17) if args.invert else (17, 250)
        img = render_text_document(raw_text, font_size=args.font_size, fg_color=fg, bg_color=bg)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        img.save(args.output)
        return 0

    if args.command == "recognize":
        config = OcrConfig(
            auto_deskew=not args.no_deskew,
            denoise=not args.no_denoise,
        )
        engine = OcrEngine(config=config)

        results = []
        for img_path in args.images:
            if not img_path.is_file():
                print(f"Error: file not found: {img_path}", file=sys.stderr)
                return 2
            results.append((str(img_path), engine.recognize_path(img_path)))

        if args.format == "json":
            payload = (
                results[0][1].to_dict()
                if len(results) == 1
                else {path: res.to_dict() for path, res in results}
            )
            rendered = json.dumps(payload, indent=2)
        else:
            rendered = "\n\n".join(res.text for _, res in results)

        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
