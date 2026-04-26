from __future__ import annotations

import argparse
from pathlib import Path

from .generator import create_building


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eu5-building",
        description="Generate Europa Universalis 5 building mod files from a YAML template.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create", help="Create building files in a target EU5 mod.")
    create.add_argument("--template", required=True, type=Path, help="Path to the building YAML template.")
    create.add_argument("--mod", required=True, type=Path, help="Path to the EU5 mod root.")
    create.add_argument("--dry-run", action="store_true", help="Report writes without changing files.")
    create.add_argument("--overwrite", action="store_true", help="Replace existing generated files.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.command == "create":
        result = create_building(
            template_path=args.template,
            mod_root=args.mod,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
        print(result.summary())
