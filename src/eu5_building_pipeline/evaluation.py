from __future__ import annotations

from dataclasses import dataclass, field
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
    "base_output_per_1k",
    "input_gold_per_1k",
    "output_gold_per_1k",
    "amortization_months",
    "roi_cycles",
}

AGE_INDEX = {
    "age_1_traditions": 0,
    "age_2_renaissance": 1,
    "age_3_discovery": 2,
    "age_4_reformation": 3,
    "age_5_absolutism": 4,
    "age_6_revolutions": 5,
    "age_7_industrialization": 6,
}

RULE_PROFIT_PERCENT = "profit_percent"
RULE_BASE_OUTPUT_PER_1K = "base_output_per_1k"
RULE_INPUT_THROUGHPUT = "input_throughput"
RULE_OUTPUT_THROUGHPUT = "output_throughput"
RULE_AMORTIZATION_MONTHS = "amortization_months"
RULE_ROI_CYCLES = "roi_cycles"
RULE_ALIASES = {RULE_ROI_CYCLES: RULE_AMORTIZATION_MONTHS}


@dataclass(frozen=True)
class MetricBand:
    minimum: float | None = None
    maximum: float | None = None


@dataclass(frozen=True)
class EvaluationConfig:
    default_production_efficiency: float | None
    production_efficiency_by_method: dict[str, float]
    bands: dict[str, MetricBand]
    building_employment_size: float | None = None
    building_price_gold: float | None = None
    building_pop_type: str | None = None
    allow_rules: dict[str, str] = field(default_factory=dict)
    allow_rules_by_method: dict[str, dict[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class GlobalEvaluationConfig:
    raw_input_efficiency_per_good: float = 0.05
    profit_percent_min: float = -0.30
    profit_percent_max: float = 0.30
    base_output_per_1k_min: float = 0.07
    base_output_per_1k_max: float = 0.15
    throughput_gold_per_1k: dict[str, float] = field(
        default_factory=lambda: {"peasants": 1.0, "laborers": 1.5, "labourers": 1.5, "burghers": 2.5}
    )
    age_throughput_growth: float = 0.15
    throughput_tolerance: float = 0.30
    amortization_months_min: float | None = None
    amortization_months_max: float | None = None
    employment_size_constants: dict[str, float] = field(default_factory=dict)

    @property
    def roi_cycles_max(self) -> float | None:
        return self.amortization_months_max


@dataclass(frozen=True)
class GoodsAmount:
    goods: str
    amount: float


@dataclass(frozen=True)
class RuleDiagnostic:
    rule: str
    code: str
    message: str
    allowed: bool = False
    reason: str | None = None


@dataclass(frozen=True)
class EvaluatedProductionMethod:
    name: str
    building: str
    global_unlock_age: str | None
    produced: str | None
    output: float | None
    inputs: tuple[GoodsAmount, ...]
    production_efficiency: float
    building_pop_type: str | None
    employment_size: float | None
    building_cost_gold: float | None
    raw_material_input_count: int
    input_gold: float | None
    output_gold: float | None
    profit_gold: float | None
    profit_percent: float | None
    input_gold_per_1k: float | None
    output_gold_per_1k: float | None
    base_output_per_1k: float | None
    amortization_months: float | None
    missing_price_goods: tuple[str, ...]
    warnings: tuple[str, ...]
    rule_diagnostics: tuple[RuleDiagnostic, ...]
    allowed_violations: tuple[str, ...]
    violations: tuple[str, ...]

    @property
    def roi_cycles(self) -> float | None:
        return self.amortization_months


@dataclass(frozen=True)
class BlueprintEvaluation:
    tag: str
    building: str
    methods: tuple[EvaluatedProductionMethod, ...]
    warnings: tuple[str, ...]
    allowed_violations: tuple[str, ...]
    violations: tuple[str, ...]
    global_config: GlobalEvaluationConfig = field(default_factory=GlobalEvaluationConfig)


def evaluate_template_file(
    template_path: Path,
    *,
    price_by_good: dict[str, float],
    raw_material_goods: set[str] | None = None,
    global_unlock_age_by_method: dict[str, str] | None = None,
    global_unlock_age_by_building: dict[str, str] | None = None,
    global_config: dict[str, Any] | GlobalEvaluationConfig | None = None,
) -> BlueprintEvaluation:
    template = load_template(template_path)
    raw = _load_raw_yaml(template_path)
    global_eval = global_evaluation_config_from_raw(global_config)
    config = evaluation_config_from_raw(raw.get("evaluation", {}))
    context = _building_context(template, config, global_eval, template_path)
    building_unlock_age = (
        global_unlock_age_by_building.get(template.key)
        if global_unlock_age_by_building
        else None
    )
    methods = [
        evaluate_method(
            method,
            building=template.key,
            config=config,
            global_config=global_eval,
            price_by_good=price_by_good,
            raw_material_goods=raw_material_goods or set(),
            global_unlock_age=(
                global_unlock_age_by_method.get(method.name)
                if global_unlock_age_by_method and method.name in global_unlock_age_by_method
                else building_unlock_age
            ),
            building_pop_type=context.pop_type,
            employment_size=context.employment_size,
            building_cost_gold=context.price_gold,
            building_warnings=context.warnings,
        )
        for method in production_methods_from_template(template, template_path)
    ]
    warnings: list[str] = []
    allowed_violations: list[str] = []
    violations: list[str] = []
    for method in methods:
        warnings.extend(f"{method.name}: {warning}" for warning in method.warnings)
        allowed_violations.extend(f"{method.name}: {violation}" for violation in method.allowed_violations)
        violations.extend(f"{method.name}: {violation}" for violation in method.violations)
    return BlueprintEvaluation(
        tag=template.tag,
        building=template.key,
        methods=tuple(methods),
        warnings=tuple(warnings),
        allowed_violations=tuple(allowed_violations),
        violations=tuple(violations),
        global_config=global_eval,
    )


@dataclass(frozen=True)
class BuildingEvaluationContext:
    pop_type: str | None
    employment_size: float | None
    price_gold: float | None
    warnings: tuple[str, ...] = ()


def global_evaluation_config_from_raw(raw: Any) -> GlobalEvaluationConfig:
    if raw is None:
        return GlobalEvaluationConfig()
    if isinstance(raw, GlobalEvaluationConfig):
        return raw
    if not isinstance(raw, dict):
        raise ValueError("blueprint_evaluation must be a mapping.")
    throughput = dict(GlobalEvaluationConfig().throughput_gold_per_1k)
    throughput.update(
        {
            str(key): _float(value, f"blueprint_evaluation.throughput_gold_per_1k.{key}")
            for key, value in _mapping(raw.get("throughput_gold_per_1k", {}), "blueprint_evaluation.throughput_gold_per_1k").items()
        }
    )
    constants = {
        str(key): _float(value, f"blueprint_evaluation.employment_size_constants.{key}")
        for key, value in _mapping(raw.get("employment_size_constants", {}), "blueprint_evaluation.employment_size_constants").items()
    }
    defaults = GlobalEvaluationConfig()
    return GlobalEvaluationConfig(
        raw_input_efficiency_per_good=_optional_float(
            raw, "raw_input_efficiency_per_good", defaults.raw_input_efficiency_per_good, "blueprint_evaluation"
        ),
        profit_percent_min=_optional_float(raw, "profit_percent_min", defaults.profit_percent_min, "blueprint_evaluation"),
        profit_percent_max=_optional_float(raw, "profit_percent_max", defaults.profit_percent_max, "blueprint_evaluation"),
        base_output_per_1k_min=_optional_float(
            raw, "base_output_per_1k_min", defaults.base_output_per_1k_min, "blueprint_evaluation"
        ),
        base_output_per_1k_max=_optional_float(
            raw, "base_output_per_1k_max", defaults.base_output_per_1k_max, "blueprint_evaluation"
        ),
        throughput_gold_per_1k=throughput,
        age_throughput_growth=_optional_float(
            raw, "age_throughput_growth", defaults.age_throughput_growth, "blueprint_evaluation"
        ),
        throughput_tolerance=_optional_float(
            raw, "throughput_tolerance", defaults.throughput_tolerance, "blueprint_evaluation"
        ),
        amortization_months_min=_optional_float(
            raw, "amortization_months_min", defaults.amortization_months_min, "blueprint_evaluation"
        ),
        amortization_months_max=_optional_alias_float(
            raw,
            canonical_key="amortization_months_max",
            legacy_key="roi_cycles_max",
            default=defaults.amortization_months_max,
            section="blueprint_evaluation",
        ),
        employment_size_constants=constants,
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
    allow_rules_by_method: dict[str, dict[str, str]] = {}
    for method_name, method_raw in methods.items():
        method_config = _mapping(method_raw, f"evaluation.production_methods.{method_name}")
        if "production_efficiency" in method_config:
            efficiency_by_method[str(method_name)] = _float(
                method_config["production_efficiency"],
                f"evaluation.production_methods.{method_name}.production_efficiency",
            )
        allow_rules_by_method[str(method_name)] = _allow_rules(
            method_config.get("allow_rules", {}),
            f"evaluation.production_methods.{method_name}.allow_rules",
        )

    bands_raw = _mapping(raw.get("bands", {}), "evaluation.bands")
    bands: dict[str, MetricBand] = {}
    for metric, band_raw in bands_raw.items():
        metric_name = _normalize_rule(str(metric))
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
        building_employment_size=_building_float(raw, "employment_size"),
        building_price_gold=_building_float(raw, "price_gold"),
        building_pop_type=_building_string(raw, "pop_type"),
        allow_rules=_allow_rules(raw.get("allow_rules", {}), "evaluation.allow_rules"),
        allow_rules_by_method=allow_rules_by_method,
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
    global_config: GlobalEvaluationConfig | None = None,
    price_by_good: dict[str, float],
    raw_material_goods: set[str] | None = None,
    global_unlock_age: str | None = None,
    building_pop_type: str | None = None,
    employment_size: float | None = None,
    building_cost_gold: float | None = None,
    building_warnings: tuple[str, ...] = (),
) -> EvaluatedProductionMethod:
    global_config = global_config or GlobalEvaluationConfig()
    raw_material_goods = raw_material_goods or set()
    raw_material_input_count = sum(1 for item in method.inputs if item.goods in raw_material_goods)
    efficiency = _production_efficiency(method, config, global_config, raw_material_input_count)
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

    input_gold_per_1k = None
    output_gold_per_1k = None
    base_output_per_1k = None
    if employment_size is not None and employment_size > 0:
        if input_gold_value is not None:
            input_gold_per_1k = input_gold_value / employment_size
        if output_gold_value is not None:
            output_gold_per_1k = output_gold_value / employment_size
        if method.output is not None and not method.inputs:
            base_output_per_1k = method.output / employment_size

    amortization_months = None
    if building_cost_gold is not None and profit_gold is not None and profit_gold > 0:
        amortization_months = building_cost_gold / profit_gold

    warnings: list[str] = list(building_warnings)
    if missing:
        warnings.append(f"missing base prices for {', '.join(sorted(missing))}.")

    values = {
        "input_gold": input_gold_value,
        "output_gold": output_gold_value,
        "profit_gold": profit_gold,
        "profit_percent": profit_percent,
        "base_output_per_1k": base_output_per_1k,
        "input_gold_per_1k": input_gold_per_1k,
        "output_gold_per_1k": output_gold_per_1k,
        "amortization_months": amortization_months,
        "roi_cycles": amortization_months,
    }
    rule_violations = _band_violations(values, config.bands)
    rule_violations.extend(
        _rule_violations(
            method=method,
            config=config,
            global_config=global_config,
            values=values,
            global_unlock_age=global_unlock_age,
            building_pop_type=building_pop_type,
        )
    )
    rule_diagnostics: list[RuleDiagnostic] = []
    allowed_violations: list[str] = []
    violations: list[str] = []
    for diagnostic in rule_violations:
        reason = _rule_allow_reason(config, method.name, diagnostic.rule)
        if reason is None:
            rule_diagnostics.append(diagnostic)
            violations.append(diagnostic.message)
        else:
            allowed = RuleDiagnostic(
                rule=diagnostic.rule,
                code=diagnostic.code,
                message=diagnostic.message,
                allowed=True,
                reason=reason,
            )
            rule_diagnostics.append(allowed)
            allowed_violations.append(f"{diagnostic.message} (allowed {diagnostic.rule}: {reason})")

    return EvaluatedProductionMethod(
        name=method.name,
        building=building,
        global_unlock_age=global_unlock_age,
        produced=method.produced,
        output=method.output,
        inputs=method.inputs,
        production_efficiency=efficiency,
        building_pop_type=building_pop_type,
        employment_size=employment_size,
        building_cost_gold=building_cost_gold,
        raw_material_input_count=raw_material_input_count,
        input_gold=input_gold_value,
        output_gold=output_gold_value,
        profit_gold=profit_gold,
        profit_percent=profit_percent,
        input_gold_per_1k=input_gold_per_1k,
        output_gold_per_1k=output_gold_per_1k,
        base_output_per_1k=base_output_per_1k,
        amortization_months=amortization_months,
        missing_price_goods=tuple(sorted(missing)),
        warnings=tuple(warnings),
        rule_diagnostics=tuple(rule_diagnostics),
        allowed_violations=tuple(allowed_violations),
        violations=tuple(violations),
    )


def format_evaluation(evaluation: BlueprintEvaluation) -> str:
    lines = [f"{evaluation.building} [{evaluation.tag}]"]
    if not evaluation.methods:
        lines.append("  no production methods")
        return "\n".join(lines)

    lines.extend(f"  {line}" for line in _format_explanation(evaluation))

    rows = [
        {
            "method": method.name,
            "age": method.global_unlock_age or "-",
            "input": _fmt_table(method.input_gold),
            "output": _fmt_table(method.output_gold),
            "profit": _fmt_table(method.profit_gold),
            "margin": "-" if method.profit_percent is None else f"{method.profit_percent * 100:.0f}%",
            "eff": _fmt_table(method.production_efficiency),
            "raw": str(method.raw_material_input_count),
            "in/1k": _fmt_table(method.input_gold_per_1k),
            "out/1k": _fmt_table(method.output_gold_per_1k),
            "base/1k": _fmt_table(method.base_output_per_1k),
            "amort_mo": _fmt_table(method.amortization_months, decimals=1),
            "rules": _hard_rule_codes(method),
            "exceptions": _allowed_rule_codes(method),
        }
        for method in evaluation.methods
    ]
    table = _format_table(pl.DataFrame(rows))
    lines.extend(f"  {line}" for line in table.splitlines())
    return "\n".join(lines)


def format_good_evaluation(good: str, evaluations: tuple[BlueprintEvaluation, ...]) -> str:
    methods = _good_evaluation_methods(good, evaluations)
    lines = [f"{good} production methods"]
    if not methods:
        lines.append("  no production methods")
        return "\n".join(lines)

    lines.extend(f"  {line}" for line in _format_explanation_for_methods(evaluations[0].global_config, [method for _, method in methods]))
    rows = [
        {
            "building": evaluation.building,
            "tag": evaluation.tag,
            "method": method.name,
            "age": method.global_unlock_age or "-",
            "input": _fmt_table(method.input_gold),
            "output": _fmt_table(method.output_gold),
            "profit": _fmt_table(method.profit_gold),
            "margin": "-" if method.profit_percent is None else f"{method.profit_percent * 100:.0f}%",
            "eff": _fmt_table(method.production_efficiency),
            "raw": str(method.raw_material_input_count),
            "in/1k": _fmt_table(method.input_gold_per_1k),
            "out/1k": _fmt_table(method.output_gold_per_1k),
            "base/1k": _fmt_table(method.base_output_per_1k),
            "amort_mo": _fmt_table(method.amortization_months, decimals=1),
            "rules": _hard_rule_codes(method),
            "exceptions": _allowed_rule_codes(method),
        }
        for evaluation, method in methods
    ]
    table = _format_table(pl.DataFrame(rows))
    lines.extend(f"  {line}" for line in table.splitlines())
    return "\n".join(lines)


def _format_explanation(evaluation: BlueprintEvaluation) -> list[str]:
    return _format_explanation_for_methods(evaluation.global_config, evaluation.methods)


def _format_explanation_for_methods(
    config: GlobalEvaluationConfig,
    methods: tuple[EvaluatedProductionMethod, ...] | list[EvaluatedProductionMethod],
) -> list[str]:
    lines = [
        "Columns:",
        "  input, output, profit: monthly gold values at parser base prices.",
        "  margin: profit divided by input cost.",
        "  efficiency: output multiplier used by the evaluator.",
        "  raw_inputs: count of input goods classified as raw materials.",
        "  input/1k, output/1k, base/1k: values normalized per 1k employed workers.",
        "  amort_months: months for building cost to be repaid by monthly profit.",
        "  rules: unallowed rule failures that need fixing; ok means no hard failures.",
        "  exceptions: rule breaches allowed by blueprint-local exceptions; - means none used.",
        "Rules:",
    ]
    if any(method.profit_percent is not None for method in methods):
        lines.append(
            f"  profit margin: margin low/high when outside {_fmt_percent(config.profit_percent_min)} to {_fmt_percent(config.profit_percent_max)}."
        )
    if any(method.base_output_per_1k is not None for method in methods):
        lines.append(
            f"  base output: base output low/high when no-input output is outside {_fmt_table(config.base_output_per_1k_min)} to {_fmt_table(config.base_output_per_1k_max)} per 1k workers."
        )
    if any(method.inputs and method.building_pop_type in config.throughput_gold_per_1k for method in methods):
        lines.append(
            f"  throughput: input/output low/high when monthly gold per 1k workers misses the pop-and-age target by more than {_fmt_percent(config.throughput_tolerance)}."
        )
    if any(method.amortization_months is not None for method in methods):
        amortization_rule = _amortization_rule_help(config)
        if amortization_rule is not None:
            lines.append(f"  amortization: {amortization_rule}.")
    if any(method.missing_price_goods for method in methods):
        lines.append("  missing prices: shown when an input or output good has no parser base price.")
    if any("unresolved employment_size symbol" in warning for method in methods for warning in method.warnings):
        lines.append("  employment size: shown when symbolic employment cannot be resolved.")

    return lines


def evaluation_to_dict(evaluation: BlueprintEvaluation) -> dict[str, Any]:
    return {
        "tag": evaluation.tag,
        "building": evaluation.building,
        "warnings": list(evaluation.warnings),
        "allowed_violations": list(evaluation.allowed_violations),
        "violations": list(evaluation.violations),
        "methods": [_method_to_dict(method) for method in evaluation.methods],
    }


def evaluation_to_json(evaluation: BlueprintEvaluation) -> str:
    return json.dumps(evaluation_to_dict(evaluation), indent=2, sort_keys=True)


def good_evaluation_to_dict(good: str, evaluations: tuple[BlueprintEvaluation, ...]) -> dict[str, Any]:
    methods = _good_evaluation_methods(good, evaluations)
    return {
        "good": good,
        "warnings": _prefixed_good_method_items(methods, "warnings"),
        "allowed_violations": _prefixed_good_method_items(methods, "allowed_violations"),
        "violations": _prefixed_good_method_items(methods, "violations"),
        "methods": [
            {
                "tag": evaluation.tag,
                **_method_to_dict(method),
            }
            for evaluation, method in methods
        ],
    }


def good_evaluation_to_json(good: str, evaluations: tuple[BlueprintEvaluation, ...]) -> str:
    return json.dumps(good_evaluation_to_dict(good, evaluations), indent=2, sort_keys=True)


def _method_to_dict(method: EvaluatedProductionMethod) -> dict[str, Any]:
    return {
        "name": method.name,
        "building": method.building,
        "global_unlock_age": method.global_unlock_age,
        "produced": method.produced,
        "output": method.output,
        "inputs": [{"goods": item.goods, "amount": item.amount} for item in method.inputs],
        "production_efficiency": method.production_efficiency,
        "building_pop_type": method.building_pop_type,
        "employment_size": method.employment_size,
        "building_cost_gold": method.building_cost_gold,
        "raw_material_input_count": method.raw_material_input_count,
        "input_gold": method.input_gold,
        "output_gold": method.output_gold,
        "profit_gold": method.profit_gold,
        "profit_percent": method.profit_percent,
        "input_gold_per_1k": method.input_gold_per_1k,
        "output_gold_per_1k": method.output_gold_per_1k,
        "base_output_per_1k": method.base_output_per_1k,
        "amortization_months": method.amortization_months,
        "roi_cycles": method.amortization_months,
        "missing_price_goods": list(method.missing_price_goods),
        "warnings": list(method.warnings),
        "rule_diagnostics": [
            {
                "rule": diagnostic.rule,
                "code": diagnostic.code,
                "message": diagnostic.message,
                "allowed": diagnostic.allowed,
                "reason": diagnostic.reason,
            }
            for diagnostic in method.rule_diagnostics
        ],
        "allowed_violations": list(method.allowed_violations),
        "violations": list(method.violations),
    }


def _good_evaluation_methods(
    good: str,
    evaluations: tuple[BlueprintEvaluation, ...],
) -> list[tuple[BlueprintEvaluation, EvaluatedProductionMethod]]:
    return [
        (evaluation, method)
        for evaluation in evaluations
        for method in evaluation.methods
        if method.produced == good
    ]


def _prefixed_good_method_items(
    methods: list[tuple[BlueprintEvaluation, EvaluatedProductionMethod]],
    field: str,
) -> list[str]:
    items: list[str] = []
    for evaluation, method in methods:
        prefix = f"{evaluation.building} [{evaluation.tag}]: {method.name}"
        items.extend(f"{prefix}: {item}" for item in getattr(method, field))
    return items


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
        global_unlock_age=None,
        produced=_scalar_string(_last(block, "produced")),
        output=_scalar_float(_last(block, "output")),
        inputs=tuple(inputs),
        production_efficiency=1.0,
        building_pop_type=None,
        employment_size=None,
        building_cost_gold=None,
        raw_material_input_count=0,
        input_gold=None,
        output_gold=None,
        profit_gold=None,
        profit_percent=None,
        input_gold_per_1k=None,
        output_gold_per_1k=None,
        base_output_per_1k=None,
        amortization_months=None,
        missing_price_goods=(),
        warnings=(),
        rule_diagnostics=(),
        allowed_violations=(),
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


def _band_violations(values: dict[str, float | None], bands: dict[str, MetricBand]) -> list[RuleDiagnostic]:
    violations: list[RuleDiagnostic] = []
    for metric, band in bands.items():
        value = values.get(metric)
        if value is None:
            continue
        rule = _normalize_rule(metric)
        if band.minimum is not None and value < band.minimum:
            violations.append(
                RuleDiagnostic(
                    rule=rule,
                    code=_rule_code(rule, "low"),
                    message=f"{rule}={_fmt(value)} below min {_fmt(band.minimum)}",
                )
            )
        if band.maximum is not None and value > band.maximum:
            violations.append(
                RuleDiagnostic(
                    rule=rule,
                    code=_rule_code(rule, "high"),
                    message=f"{rule}={_fmt(value)} above max {_fmt(band.maximum)}",
                )
            )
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


def _production_efficiency(
    method: EvaluatedProductionMethod,
    config: EvaluationConfig,
    global_config: GlobalEvaluationConfig,
    raw_material_input_count: int,
) -> float:
    if method.name in config.production_efficiency_by_method:
        return config.production_efficiency_by_method[method.name]
    if config.default_production_efficiency is not None:
        return config.default_production_efficiency
    if method.output is None:
        return 1.0
    return 1.0 + (global_config.raw_input_efficiency_per_good * raw_material_input_count)


def _building_context(
    template: BuildingTemplate,
    config: EvaluationConfig,
    global_config: GlobalEvaluationConfig,
    template_path: Path,
) -> BuildingEvaluationContext:
    document = parse_text(f"{template.key} = {{\n{template.building_body}\n}}\n", template_path)
    block = _as_block(document.entries[0].value) if document.entries else CList(())
    pop_type = config.building_pop_type or _scalar_string(_last(block, "pop_type"))
    employment_size = config.building_employment_size
    warnings: list[str] = []
    if employment_size is None:
        employment_size = _scalar_float(_last(block, "employment_size"))
    if employment_size is None:
        employment_symbol = _scalar_string(_last(block, "employment_size"))
        if employment_symbol is not None:
            employment_size = global_config.employment_size_constants.get(employment_symbol)
            if employment_size is None:
                warnings.append(f"unresolved employment_size symbol: {employment_symbol}.")

    price_gold = config.building_price_gold
    if price_gold is None:
        price_gold = _price_gold_from_template(template, _scalar_string(_last(block, "price")), template_path)
    return BuildingEvaluationContext(
        pop_type=pop_type,
        employment_size=employment_size,
        price_gold=price_gold,
        warnings=tuple(warnings),
    )


def _price_gold_from_template(template: BuildingTemplate, price_key: str | None, template_path: Path) -> float | None:
    prices = {price.key: price.body for price in template.prices}
    body = prices.get(price_key) if price_key is not None else template.price_body
    if not body:
        return None
    text = body.strip()
    if text.startswith("{"):
        text = f"price = {text}\n"
    else:
        text = f"price = {{\n{text}\n}}\n"
    document = parse_text(text, template_path)
    if not document.entries:
        return None
    return _scalar_float(_last(_as_block(document.entries[0].value), "gold"))


def _rule_violations(
    *,
    method: EvaluatedProductionMethod,
    config: EvaluationConfig,
    global_config: GlobalEvaluationConfig,
    values: dict[str, float | None],
    global_unlock_age: str | None,
    building_pop_type: str | None,
) -> list[RuleDiagnostic]:
    violations: list[RuleDiagnostic] = []
    profit_percent = values["profit_percent"]
    if profit_percent is not None:
        if profit_percent < global_config.profit_percent_min:
            violations.append(
                RuleDiagnostic(
                    rule=RULE_PROFIT_PERCENT,
                    code="margin-",
                    message=f"profit_percent={_fmt(profit_percent)} below min {_fmt(global_config.profit_percent_min)}",
                )
            )
        if profit_percent > global_config.profit_percent_max:
            violations.append(
                RuleDiagnostic(
                    rule=RULE_PROFIT_PERCENT,
                    code="margin+",
                    message=f"profit_percent={_fmt(profit_percent)} above max {_fmt(global_config.profit_percent_max)}",
                )
            )

    base_output = values["base_output_per_1k"]
    if base_output is not None:
        if base_output < global_config.base_output_per_1k_min:
            violations.append(
                RuleDiagnostic(
                    rule=RULE_BASE_OUTPUT_PER_1K,
                    code="base-low",
                    message=f"base_output_per_1k={_fmt(base_output)} below min {_fmt(global_config.base_output_per_1k_min)}",
                )
            )
        if base_output > global_config.base_output_per_1k_max:
            violations.append(
                RuleDiagnostic(
                    rule=RULE_BASE_OUTPUT_PER_1K,
                    code="base-high",
                    message=f"base_output_per_1k={_fmt(base_output)} above max {_fmt(global_config.base_output_per_1k_max)}",
                )
            )

    if method.inputs and building_pop_type in global_config.throughput_gold_per_1k:
        target = _throughput_target(global_config, building_pop_type, global_unlock_age)
        tolerance = global_config.throughput_tolerance
        for rule, metric in (
            (RULE_INPUT_THROUGHPUT, "input_gold_per_1k"),
            (RULE_OUTPUT_THROUGHPUT, "output_gold_per_1k"),
        ):
            value = values[metric]
            if value is None:
                continue
            minimum = target * (1 - tolerance)
            maximum = target * (1 + tolerance)
            if value < minimum:
                violations.append(
                    RuleDiagnostic(
                        rule=rule,
                        code="in-low" if rule == RULE_INPUT_THROUGHPUT else "out-low",
                        message=f"{metric}={_fmt(value)} below target min {_fmt(minimum)}",
                    )
                )
            if value > maximum:
                violations.append(
                    RuleDiagnostic(
                        rule=rule,
                        code="in-high" if rule == RULE_INPUT_THROUGHPUT else "out-high",
                        message=f"{metric}={_fmt(value)} above target max {_fmt(maximum)}",
                    )
                )

    amortization_months = values["amortization_months"]
    if (
        amortization_months is not None
        and global_config.amortization_months_min is not None
        and amortization_months < global_config.amortization_months_min
    ):
        violations.append(
            RuleDiagnostic(
                rule=RULE_AMORTIZATION_MONTHS,
                code="amort-low",
                message=f"amortization_months={_fmt(amortization_months)} below min {_fmt(global_config.amortization_months_min)}",
            )
        )
    if (
        amortization_months is not None
        and global_config.amortization_months_max is not None
        and amortization_months > global_config.amortization_months_max
    ):
        violations.append(
            RuleDiagnostic(
                rule=RULE_AMORTIZATION_MONTHS,
                code="amort-high",
                message=f"amortization_months={_fmt(amortization_months)} above max {_fmt(global_config.amortization_months_max)}",
            )
        )
    return violations


def _throughput_target(
    global_config: GlobalEvaluationConfig,
    pop_type: str,
    age: str | None,
) -> float:
    base = global_config.throughput_gold_per_1k[pop_type]
    age_step = AGE_INDEX.get(age or "age_1_traditions", 0)
    return base * (1 + (global_config.age_throughput_growth * age_step))


def _rule_allow_reason(config: EvaluationConfig, method_name: str, rule: str) -> str | None:
    rule = _normalize_rule(rule)
    method_reason = config.allow_rules_by_method.get(method_name, {}).get(rule)
    if method_reason is not None:
        return method_reason
    return config.allow_rules.get(rule)


def _hard_rule_codes(method: EvaluatedProductionMethod) -> str:
    codes: list[str] = []
    if method.missing_price_goods:
        codes.append("price?")
    if any("unresolved employment_size symbol" in warning for warning in method.warnings):
        codes.append("employment?")
    for diagnostic in method.rule_diagnostics:
        if not diagnostic.allowed and diagnostic.code not in codes:
            codes.append(diagnostic.code)
    return ",".join(codes) if codes else "ok"


def _allowed_rule_codes(method: EvaluatedProductionMethod) -> str:
    codes: list[str] = []
    for diagnostic in method.rule_diagnostics:
        if diagnostic.allowed and diagnostic.code not in codes:
            codes.append(diagnostic.code)
    return ",".join(codes) if codes else "-"


def _rule_code(rule: str, direction: str) -> str:
    if rule == RULE_PROFIT_PERCENT:
        return "margin-" if direction == "low" else "margin+"
    if rule == RULE_BASE_OUTPUT_PER_1K:
        return "base-low" if direction == "low" else "base-high"
    if rule == RULE_INPUT_THROUGHPUT or rule == "input_gold_per_1k":
        return "in-low" if direction == "low" else "in-high"
    if rule == RULE_OUTPUT_THROUGHPUT or rule == "output_gold_per_1k":
        return "out-low" if direction == "low" else "out-high"
    rule = _normalize_rule(rule)
    if rule == RULE_AMORTIZATION_MONTHS:
        return "amort-low" if direction == "low" else "amort-high"
    fallback = {
        "input_gold": "input",
        "output_gold": "output",
        "profit_gold": "profit",
        "base_output_per_1k": "base",
        "amortization_months": "amort",
    }.get(rule, rule)
    return f"{fallback}-low" if direction == "low" else f"{fallback}-high"


def _allow_rules(value: Any, name: str) -> dict[str, str]:
    raw = _mapping(value, name)
    result: dict[str, str] = {}
    for rule, reason in raw.items():
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{name}.{rule} must be a non-empty reason string.")
        result[_normalize_rule(str(rule))] = reason
    return result


def _normalize_rule(rule: str) -> str:
    return RULE_ALIASES.get(rule, rule)


def _amortization_rule_help(config: GlobalEvaluationConfig) -> str | None:
    minimum = config.amortization_months_min
    maximum = config.amortization_months_max
    if minimum is not None and maximum is not None:
        return f"amortization low/high when payback is outside {_fmt_table(minimum)} to {_fmt_table(maximum)} months"
    if minimum is not None:
        return f"amortization low when payback is below {_fmt_table(minimum)} months"
    if maximum is not None:
        return f"amortization high when payback is above {_fmt_table(maximum)} months"
    return None


def _building_float(raw: dict[str, Any], key: str) -> float | None:
    building = _mapping(raw.get("building", {}), "evaluation.building")
    return None if key not in building else _float(building[key], f"evaluation.building.{key}")


def _building_string(raw: dict[str, Any], key: str) -> str | None:
    building = _mapping(raw.get("building", {}), "evaluation.building")
    value = building.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"evaluation.building.{key} must be a non-empty string.")
    return value


def _optional_float(raw: dict[str, Any], key: str, default: float, section: str) -> float:
    return default if key not in raw else _float(raw[key], f"{section}.{key}")


def _optional_alias_float(
    raw: dict[str, Any],
    *,
    canonical_key: str,
    legacy_key: str,
    default: float | None,
    section: str,
) -> float | None:
    if canonical_key in raw:
        return _float(raw[canonical_key], f"{section}.{canonical_key}")
    if legacy_key in raw:
        return _float(raw[legacy_key], f"{section}.{legacy_key}")
    return default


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


def _fmt_percent(value: float) -> str:
    return f"{value * 100:.0f}%"


def _fmt_table(value: float | None, *, decimals: int = 2) -> str:
    if value is None:
        return "-"
    text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"
