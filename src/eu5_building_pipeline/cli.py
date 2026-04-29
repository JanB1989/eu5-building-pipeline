from __future__ import annotations

import argparse
from pathlib import Path

from .generator import render_template
from .template import load_template


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eu5-building",
        description="Validate and preview reusable Europa Universalis 5 building templates.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="Validate a building YAML template.")
    validate.add_argument("--template", required=True, type=Path, help="Path to the building YAML template.")

    preview = subparsers.add_parser("preview", help="Preview logical outputs from a building YAML template.")
    preview.add_argument("--template", required=True, type=Path, help="Path to the building YAML template.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.command == "validate":
        template = load_template(args.template)
        print(f"valid template: {template.key} (tag: {template.tag})")
        return

    if args.command == "preview":
        bundle = render_template(args.template)
        print(f"building bundle: {bundle.key} (tag: {bundle.tag})")
        for text in bundle.texts:
            print(f"\n--- {text.kind} ---")
            print(text.content.rstrip())
        if bundle.icon is not None:
            print(f"\n--- icon ---")
            if bundle.icon.source_png is not None:
                print(f"source_png: {bundle.icon.source_png}")
            if bundle.icon.source_dds is not None:
                print(f"source_dds: {bundle.icon.source_dds}")
            print(f"output_dds: {bundle.icon.output_dds}")
