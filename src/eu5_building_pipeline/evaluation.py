from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import yaml
import polars as pl

from eu5gameparser.clausewitz.parser import parse_text
from eu5gameparser.clausewitz.syntax import CEntry, CList, Scalar, Value

from .template import BuildingTemplate, load_template


PRODUCTION_METHOD_METADATA = {
    "allow",
    "category",
    "debug_max_profit",
    "no_upkeep",
    "output",
    "potential",
    "produced",
}

METRICS = {
    "input_gold",
    "output_gold",
    "profit_gold",
    "profit_percent",
}


@dataclass(frozen=True)
class MetricBand:
    minimum: float | None = None
    maximum: float | None = None


@dataclass(frozen=True)
class EvaluationConfig:
    default_production_efficiency: float | None
    production_efficiency_by_method: dict[str, float]
    bands: dict[str, MetricBand]


@dataclass(frozen=True)
class GoodsAmount:
    goods: str
    amount: float


@dataclass(frozen=True)
class EvaluatedProductionMethod:
    name: str
    building: str
    produced: str | None
    output: float | None
    inputs: tuple[GoodsAmount, ...]
    production_efficiency: float
    input_gold: float | None
    output_gold: float | None
    profit_gold: float | None
    profit_percent: float | None
    missing_price_goods: tuple[str, ...]
    warnings: tuple[str, ...]
    violations: tuple[str, ...]


@dataclass(frozen=True)
class BlueprintEvaluation:
    tag: str
    building: str
    methods: tuple[EvaluatedProductionMethod, ...]
    warnings: tuple[str, ...]
    violations: tuple[str, ...]


def evaluate_template_file(
    template_path: Path,
    *,
    price_by_good: dict[str, float],
) -> BlueprintEvaluation:
    template = load_template(template_path)
    raw = _load_raw_yaml(template_path)
    config = evaluation_config_from_raw(raw.get("evaluation", {}))
    methods = [
        evaluate_method(
            method,
            building=template.key,
            config=config,
            price_by_good=price_by_good,
        )
        for method in production_methods_from_template(template, template_path)
    ]
    warnings: list[str] = []
    violations: list[str] = []
    for method in methods:
        warnings.extend(f"{method.name}: {warning}" for warning in method.warnings)
        violations.extend(f"{method.name}: {violation}" for violation in method.violations)
    return BlueprintEvaluation(
        tag=template.tag,
        building=template.key,
        methods=tuple(methods),
        warnings=tuple(warnings),
        violations=tuple(violations),
    )


def evaluation_config_from_raw(raw: Any) -> EvaluationConfig:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("evaluation must be a mapping.")
    defaults = _mapping(raw.get("defaults", {}), "evaluation.defaults")
    default_efficiency = (
        None
        if "production_efficiency" not in defaults
        else _float(defaults["production_efficiency"], "evaluation.defaults.production_efficiency")
    )

    methods = _mapping(raw.get("production_methods", {}), "evaluation.production_methods")
    efficiency_by_method: dict[str, float] = {}
    for method_name, method_raw in methods.items():
        method_config = _mapping(method_raw, f"evaluation.production_methods.{method_name}")
        if "production_efficiency" in method_config:
            efficiency_by_method[str(method_name)] = _float(
                method_config["production_efficiency"],
                f"evaluation.production_methods.{method_name}.production_efficiency",
            )

    bands_raw = _mapping(raw.get("bands", {}), "evaluation.bands")
    bands: dict[str, MetricBand] = {}
    for metric, band_raw in bands_raw.items():
        metric_name = str(metric)
        if metric_name not in METRICS:
            raise ValueError(f"unsupported evaluation metric: {metric_name}")
        band = _mapping(band_raw, f"evaluation.bands.{metric_name}")
        minimum = None if "min" not in band else _float(band["min"], f"evaluation.bands.{metric_name}.min")
        maximum = None if "max" not in band else _float(band["max"], f"evaluation.bands.{metric_name}.max")
        bands[metric_name] = MetricBand(minimum=minimum, maximum=maximum)

    return EvaluationConfig(
        default_production_efficiency=default_efficiency,
        production_efficiency_by_method=efficiency_by_method,
        bands=bands,
    )


def production_methods_from_template(
    template: BuildingTemplate,
    template_path: Path | None = None,
) -> tuple[EvaluatedProductionMethod, ...]:
    methods: list[EvaluatedProductionMethod] = []
    methods.extend(_inline_methods(template, template_path))
    for method in template.production_methods:
        block = _single_block(method.body, method.key, template_path)
        methods.append(_method_from_entry(CEntry(method.key, "=", block, _location(template_path)), template.key))
    return tuple(methods)


def evaluate_method(
    method: EvaluatedProductionMethod,
    *,
    building: str,
    config: EvaluationConfig,
    price_by_good: dict[str, float],
) -> EvaluatedProductionMethod:
    efficiency = _production_efficiency(method, config)
    missing: set[str] = set()

    input_gold = 0.0
    for item in method.inputs:
        price = price_by_good.get(item.goods)
        if price is None:
            missing.add(item.goods)
        else:
            input_gold += item.amount * price
    if any(item.goods in missing for item in method.inputs):
        input_gold_value: float | None = None
    else:
        input_gold_value = input_gold

    output_gold_value: float | None = 0.0
    if method.produced is not None and method.output is not None:
        price = price_by_good.get(method.produced)
        if price is None:
            missing.add(method.produced)
            output_gold_value = None
        else:
            output_gold_value = method.output * efficiency * price

    profit_gold = None
    if input_gold_value is not None and output_gold_value is not None:
        profit_gold = output_gold_value - input_gold_value

    profit_percent = None
    if profit_gold is not None and input_gold_value is not None and input_gold_value > 0:
        profit_percent = profit_gold / input_gold_value

    warnings: list[str] = []
    if missing:
        warnings.append(f"missing base prices for {', '.join(sorted(missing))}.")

    values = {
        "input_gold": input_gold_value,
        "output_gold": output_gold_value,
        "profit_gold": profit_gold,
        "profit_percent": profit_percent,
    }
    violations = tuple(_band_violations(values, config.bands))

    return EvaluatedProductionMethod(
        name=method.name,
        building=building,
        produced=method.produced,
        output=method.output,
        inputs=method.inputs,
        production_efficiency=efficiency,
        input_gold=input_gold_value,
        output_gold=output_gold_value,
        profit_gold=profit_gold,
        profit_percent=profit_percent,
        missing_price_goods=tuple(sorted(missing)),
        warnings=tuple(warnings),
        violations=violations,
    )


def format_evaluation(evaluation: BlueprintEvaluation) -> str:
    lines = [f"{evaluation.building} [{evaluation.tag}]"]
    if not evaluation.methods:
        lines.append("  no production methods")
        return "\n".join(lines)

    rows = [
        {
            "method": method.name,
            "input": _fmt(method.input_gold),
            "output": _fmt(method.output_gold),
            "profit": _fmt(method.profit_gold),
            "margin": "n/a" if method.profit_percent is None else f"{method.profit_percent * 100:.0f}%",
            "prod_eff": _fmt(method.production_efficiency),
        }
        for method in evaluation.methods
    ]
    table = _format_table(pl.DataFrame(rows))
    lines.extend(f"  {line}" for line in table.splitlines())
    for method in evaluation.methods:
        for warning in method.warnings:
            lines.append(f"  warning {method.name}: {warning}")
        for violation in method.violations:
            lines.append(f"  warning {method.name}: {violation}")
    return "\n".join(lines)


def evaluation_to_dict(evaluation: BlueprintEvaluation) -> dict[str, Any]:
    return {
        "tag": evaluation.tag,
        "building": evaluation.building,
        "warnings": list(evaluation.warnings),
        "violations": list(evaluation.violations),
        "methods": [
            {
                "name": method.name,
                "building": method.building,
                "produced": method.produced,
                "output": method.output,
                "inputs": [{"goods": item.goods, "amount": item.amount} for item in method.inputs],
                "production_efficiency": method.production_efficiency,
                "input_gold": method.input_gold,
                "output_gold": method.output_gold,
                "profit_gold": method.profit_gold,
                "profit_percent": method.profit_percent,
                "missing_price_goods": list(method.missing_price_goods),
                "warnings": list(method.warnings),
                "violations": list(method.violations),
            }
            for method in evaluation.methods
        ],
    }


def evaluation_to_json(evaluation: BlueprintEvaluation) -> str:
    return json.dumps(evaluation_to_dict(evaluation), indent=2, sort_keys=True)


def _inline_methods(template: BuildingTemplate, template_path: Path | None) -> list[EvaluatedProductionMethod]:
    document = parse_text(f"{template.key} = {{\n{template.building_body}\n}}\n", template_path)
    if not document.entries:
        return []
    building_block = _as_block(document.entries[0].value)
    methods: list[EvaluatedProductionMethod] = []
    for unique_block in building_block.values("unique_production_methods"):
        if not isinstance(unique_block, CList):
            continue
        for entry in unique_block.entries:
            if isinstance(entry.value, CList):
                methods.append(_method_from_entry(entry, template.key))
    return methods


def _method_from_entry(entry: CEntry, building: str) -> EvaluatedProductionMethod:
    block = _as_block(entry.value)
    inputs: list[GoodsAmount] = []
    for child in block.entries:
        if child.key in PRODUCTION_METHOD_METADATA or child.op != "=":
            continue
        scalar = _scalar(child.value)
        if isinstance(scalar, int | float):
            inputs.append(GoodsAmount(goods=child.key, amount=float(scalar)))
    return EvaluatedProductionMethod(
        name=entry.key,
        building=building,
        produced=_scalar_string(_last(block, "produced")),
        output=_scalar_float(_last(block, "output")),
        inputs=tuple(inputs),
        production_efficiency=1.0,
        input_gold=None,
        output_gold=None,
        profit_gold=None,
        profit_percent=None,
        missing_price_goods=(),
        warnings=(),
        violations=(),
    )


def _single_block(body: str, key: str, path: Path | None) -> CList:
    text = body.strip()
    if text.startswith("{"):
        text = f"{key} = {text}\n"
    else:
        text = f"{key} = {{\n{text}\n}}\n"
    document = parse_text(text, path)
    if not document.entries:
        raise ValueError(f"{key}: production method body did not parse to an entry.")
    return _as_block(document.entries[0].value)


def _band_violations(values: dict[str, float | None], bands: dict[str, MetricBand]) -> list[str]:
    violations: list[str] = []
    for metric, band in bands.items():
        value = values.get(metric)
        if value is None:
            continue
        if band.minimum is not None and value < band.minimum:
            violations.append(f"{metric}={_fmt(value)} below min {_fmt(band.minimum)}")
        if band.maximum is not None and value > band.maximum:
            violations.append(f"{metric}={_fmt(value)} above max {_fmt(band.maximum)}")
    return violations


def _load_raw_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError("Template root must be a mapping.")
    return raw


def _format_table(frame: pl.DataFrame) -> str:
    columns = list(frame.columns)
    records = frame.to_dicts()
    widths = {
        column: max(len(column), *(len(str(record[column])) for record in records))
        for column in columns
    }
    header = "  ".join(column.ljust(widths[column]) for column in columns)
    separator = "  ".join("-" * widths[column] for column in columns)
    rows = [
        "  ".join(str(record[column]).ljust(widths[column]) for column in columns)
        for record in records
    ]
    return "\n".join([header, separator, *rows])


def _production_efficiency(method: EvaluatedProductionMethod, config: EvaluationConfig) -> float:
    if method.name in config.production_efficiency_by_method:
        return config.production_efficiency_by_method[method.name]
    if config.default_production_efficiency is not None:
        return config.default_production_efficiency
    if method.output is None:
        return 1.0
    return 1.0 + (0.05 * len(method.inputs))


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping.")
    return value


def _float(value: Any, name: str) -> float:
    if not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number.")
    return float(value)


def _as_block(value: Value) -> CList:
    if not isinstance(value, CList):
        raise TypeError(f"Expected block, got {type(value).__name__}")
    return value


def _last(block: CList, key: str, default: Value | None = None) -> Value | None:
    values = block.values(key)
    return values[-1] if values else default


def _scalar(value: Value | None) -> Scalar | None:
    if isinstance(value, CList):
        return None
    return value


def _scalar_string(value: Value | None) -> str | None:
    scalar = _scalar(value)
    return None if scalar is None else str(scalar)


def _scalar_float(value: Value | None) -> float | None:
    scalar = _scalar(value)
    if isinstance(scalar, int | float):
        return float(scalar)
    return None


def _location(path: Path | None):
    from eu5gameparser.clausewitz.syntax import SourceLocation

    return SourceLocation(path, 1, 1)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4g}"
