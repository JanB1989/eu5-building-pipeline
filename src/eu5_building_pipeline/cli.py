from __future__ import annotations

import argparse
from pathlib import Path

from .evaluation import evaluate_template_file, evaluation_to_json, format_evaluation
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

    evaluate = subparsers.add_parser("evaluate", help="Evaluate production economics for a building YAML template.")
    evaluate.add_argument("--template", required=True, type=Path, help="Path to the building YAML template.")
    evaluate.add_argument("--load-order", type=Path, help="Path to the parser load-order TOML.")
    evaluate.add_argument("--profile", default="constructor", help="Parser profile to load.")
    evaluate.add_argument("--format", choices=("text", "json"), default="text", help="Output format.")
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
        return

    if args.command == "evaluate":
        from eu5gameparser.domain.advancements import load_advancement_data
        from eu5gameparser.domain.goods import load_goods_data
        from eu5gameparser.domain.availability import AGE_INDEX

        kwargs = {"profile": args.profile}
        if args.load_order is not None:
            kwargs["load_order_path"] = args.load_order
        goods_data = load_goods_data(**kwargs)
        advancement_data = load_advancement_data(**kwargs)
        price_by_good = {
            row["name"]: row["default_market_price"]
            for row in goods_data.goods.to_dicts()
            if row["default_market_price"] is not None
        }
        goods_rows = goods_data.goods.to_dicts()
        advancement_rows = advancement_data.advancements.to_dicts()
        global_unlock_age_by_method = _global_unlock_age_by_field(
            advancement_rows,
            AGE_INDEX,
            "unlock_production_method",
        )
        global_unlock_age_by_building = _global_unlock_age_by_field(
            advancement_data.advancements.to_dicts(),
            AGE_INDEX,
            "unlock_building",
        )
        evaluation = evaluate_template_file(
            args.template,
            price_by_good=price_by_good,
            raw_material_goods={str(row["name"]) for row in goods_rows if row.get("category") == "raw_material"},
            global_unlock_age_by_method=global_unlock_age_by_method,
            global_unlock_age_by_building=global_unlock_age_by_building,
        )
        print(evaluation_to_json(evaluation) if args.format == "json" else format_evaluation(evaluation))


def _global_unlock_age_by_field(rows: list[dict], age_order: dict[str, int], field: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for row in rows:
        if row.get("has_potential"):
            continue
        age = row.get("age")
        if age is None:
            continue
        for unlocked in row.get(field) or []:
            current = result.get(unlocked)
            if current is None or age_order.get(age, 10_000) < age_order.get(current, 10_000):
                result[unlocked] = age
    return result
