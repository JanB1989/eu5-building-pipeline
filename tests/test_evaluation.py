from __future__ import annotations

from pathlib import Path

import pytest

from eu5_building_pipeline.evaluation import (
    FoodCostContext,
    evaluate_template_file,
    evaluation_to_dict,
    format_evaluation,
    format_good_evaluation,
    format_modifier_ratio_evaluation,
    good_evaluation_to_dict,
)


def _write_blueprint(path: Path, body: str) -> None:
    path.write_text(body.strip(), encoding="utf-8")


def test_evaluates_inline_method_with_production_efficiency(tmp_path: Path) -> None:
    blueprint = tmp_path / "charcoal_maker.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: charcoal
building:
  key: charcoal_maker
  mode: REPLACE
  body: |
    unique_production_methods = {
      pp_char_coal_maintenance = {
        produced = coal
        output = 2
        lumber = 1
        category = guild_input
      }
    }
evaluation:
  defaults:
    production_efficiency: 1.25
  allow_rules:
    profit_percent: legacy fixture uses intentionally high margin
  bands:
    input_gold: {min: 1.0, max: 1.0}
    output_gold: {min: 5.0, max: 5.0}
    profit_gold: {min: 4.0, max: 4.0}
    profit_percent: {min: 4.0, max: 4.0}
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"coal": 2.0, "lumber": 1.0},
        global_unlock_age_by_method={"pp_char_coal_maintenance": "age_2_renaissance"},
    )

    method = evaluation.methods[0]
    assert method.global_unlock_age == "age_2_renaissance"
    assert method.input_gold == 1.0
    assert method.output_gold == 5.0
    assert method.profit_gold == 4.0
    assert method.profit_percent == 4.0
    assert method.allowed_violations == (
        "profit_percent=4 above max 0.3 (allowed profit_percent: legacy fixture uses intentionally high margin)",
    )
    assert method.violations == ()


def test_method_specific_efficiency_overrides_default(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    unique_production_methods = {
      pp_test_method = {
        produced = tools
        output = 2
        iron = 1
      }
    }
evaluation:
  defaults:
    production_efficiency: 1.0
  production_methods:
    pp_test_method:
      production_efficiency: 2.0
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0, "iron": 2.0},
    )

    assert evaluation.methods[0].production_efficiency == 2.0
    assert evaluation.methods[0].input_gold == 2.0
    assert evaluation.methods[0].output_gold == 12.0


def test_default_efficiency_adds_five_percent_per_input_for_output_methods(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    unique_production_methods = {
      pp_test_method = {
        produced = tools
        output = 2
        iron = 1
        coal = 1
      }
      pp_no_output_method = {
        iron = 1
      }
    }
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0, "iron": 2.0, "coal": 1.0},
        raw_material_goods={"iron", "coal"},
    )

    output_method = evaluation.methods[0]
    no_output_method = evaluation.methods[1]
    assert output_method.production_efficiency == 1.1
    assert output_method.output_gold == 6.6000000000000005
    assert no_output_method.production_efficiency == 1.0
    assert no_output_method.output_gold == 0.0


def test_reports_band_violations_as_warnings(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    unique_production_methods = {
      pp_test_method = {
        produced = tools
        output = 1
        iron = 1
      }
    }
evaluation:
  allow_rules:
    profit_percent: fixture isolates legacy band behavior
  bands:
    profit_gold: {min: 5.0}
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0, "iron": 2.0},
        raw_material_goods={"iron"},
    )

    assert evaluation.violations == ("pp_test_method: profit_gold=1.15 below min 5",)
    output = format_evaluation(evaluation)
    assert "warning pp_test_method" not in output
    assert "profit-low" in output
    assert "margin+" in output
    assert "!profit-low" not in output
    assert "!margin+" not in output


def test_missing_prices_warn_but_zero_input_cost_does_not(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    unique_production_methods = {
      pp_test_method = {
        produced = unknown_good
        output = 1
      }
    }
""",
    )

    evaluation = evaluate_template_file(blueprint, price_by_good={})

    method = evaluation.methods[0]
    assert method.output_gold is None
    assert method.profit_gold is None
    assert method.profit_percent is None
    assert method.missing_price_goods == ("unknown_good",)
    assert any("missing base prices" in warning for warning in method.warnings)
    assert not any("input_gold is zero" in warning for warning in method.warnings)


def test_format_evaluation_outputs_compact_table(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    unique_production_methods = {
      pp_test_method = {
        produced = tools
        output = 1
        iron = 1
      }
    }
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0, "iron": 2.0},
        raw_material_goods={"iron"},
    )

    output = format_evaluation(evaluation)

    assert "Columns:" in output
    assert "input, output, profit: monthly gold values at parser base prices" in output
    assert "profit/bldg: monthly profit for the whole building" in output
    assert "goods: direct goods input cost before worker food." in output
    assert "  rules: unallowed rule failures that need fixing; ok means no hard failures." in output
    assert "  exceptions: rule breaches allowed by blueprint-local exceptions; - means none used." in output
    assert "Rules:" in output
    assert "  profit margin: margin low/high when outside -30% to 30%." in output
    assert "method          age  input  goods  output  profit  profit/bldg  margin  eff" in output
    assert "amort_mo" in output
    assert "exceptions" in output
    assert " roi " not in output
    assert "pp_test_method  -    2      2      3.15    1.15    1.15" in output
    assert "margin+" in output
    assert "!margin+" not in output
    assert "margin+  -" in output
    assert output.splitlines()[-1].strip().startswith("pp_test_method")


def test_format_good_evaluation_outputs_one_shared_table(tmp_path: Path) -> None:
    first = tmp_path / "first_building.yml"
    second = tmp_path / "second_building.yml"
    _write_blueprint(
        first,
        """
version: 2
tag: first
building:
  key: first_building
  body: |
    unique_production_methods = {
      pp_first_coal = {
        produced = coal
        output = 1
        lumber = 1
      }
    }
""",
    )
    _write_blueprint(
        second,
        """
version: 2
tag: second
building:
  key: second_building
  body: |
    unique_production_methods = {
      pp_second_coal = {
        produced = coal
        output = 2
        iron = 1
      }
    }
""",
    )
    evaluations = (
        evaluate_template_file(first, price_by_good={"coal": 2.0, "lumber": 1.0}),
        evaluate_template_file(second, price_by_good={"coal": 2.0, "iron": 2.0}, raw_material_goods={"iron"}),
    )

    output = format_good_evaluation("coal", evaluations)

    assert output.count("Columns:") == 1
    assert output.count("Rules:") == 1
    assert "coal production methods" in output
    assert "building         tag     method" in output
    assert "profit/bldg" in output
    assert "first_building   first   pp_first_coal" in output
    assert "second_building  second  pp_second_coal" in output


def test_building_profit_sums_selected_slot_with_best_other_slots(tmp_path: Path) -> None:
    blueprint = tmp_path / "slot_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: slot
building:
  key: slot_building
  production_method_slots:
    - name: fuel
      methods: [pp_low_coal, pp_high_coal]
    - name: support
      methods: [pp_support_tools]
  body: |
    unique_production_methods = {
      pp_low_coal = {
        produced = coal
        output = 1
        lumber = 1
      }
      pp_high_coal = {
        produced = coal
        output = 2
        lumber = 1
      }
      pp_support_tools = {
        produced = tools
        output = 1
        iron = 2
      }
    }
evaluation:
  allow_rules:
    profit_percent: fixture isolates building-profit totals
    building_profit: fixture exercises building-profit band alias
  bands:
    building_profit: {max: 6}
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"coal": 3.0, "lumber": 1.0, "tools": 4.0, "iron": 1.0},
    )

    methods = {method.name: method for method in evaluation.methods}
    assert methods["pp_low_coal"].profit_gold == pytest.approx(2.0)
    assert methods["pp_high_coal"].profit_gold == pytest.approx(5.0)
    assert methods["pp_support_tools"].profit_gold == pytest.approx(2.0)
    assert methods["pp_low_coal"].building_profit_gold == pytest.approx(4.0)
    assert methods["pp_high_coal"].building_profit_gold == pytest.approx(7.0)
    assert methods["pp_support_tools"].building_profit_gold == pytest.approx(7.0)
    assert any(
        "building_profit_gold=7 above max 6" in violation
        for violation in evaluation.allowed_violations
    )

    data = evaluation_to_dict(evaluation)
    low_data = next(method for method in data["methods"] if method["name"] == "pp_low_coal")
    assert low_data["building_profit_gold"] == pytest.approx(4.0)
    output = format_evaluation(evaluation)
    assert "profit/bldg" in output
    assert "building profit: profit/bldg low/high" in output
    assert "bprofit-high" in output
    assert "profit/bldg" in format_good_evaluation("coal", (evaluation,))


def test_good_evaluation_json_flattens_methods_with_context(tmp_path: Path) -> None:
    blueprint = tmp_path / "coal_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: coal
building:
  key: coal_building
  body: |
    unique_production_methods = {
      pp_coal = {
        produced = coal
        output = 1
      }
      pp_tools = {
        produced = tools
        output = 1
      }
    }
""",
    )
    evaluation = evaluate_template_file(blueprint, price_by_good={"coal": 2.0})

    data = good_evaluation_to_dict("coal", (evaluation,))

    assert data["good"] == "coal"
    assert data["warnings"] == []
    assert [method["name"] for method in data["methods"]] == ["pp_coal"]
    assert data["methods"][0]["building"] == "coal_building"
    assert data["methods"][0]["tag"] == "coal"


def test_evaluation_json_includes_global_unlock_age(tmp_path: Path) -> None:
    from eu5_building_pipeline.evaluation import evaluation_to_dict

    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    unique_production_methods = {
      pp_test_method = {
        produced = tools
        output = 1
      }
    }
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0},
        global_unlock_age_by_method={"pp_test_method": "age_3_discovery"},
    )

    assert evaluation_to_dict(evaluation)["methods"][0]["global_unlock_age"] == "age_3_discovery"


def test_top_level_production_methods_are_evaluated(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    is_foreign = no
production_methods:
  - key: pp_global_method
    body: |
      produced = victuals
      output = 1
      grain = 0.5
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"victuals": 2.0, "grain": 1.0},
        raw_material_goods={"grain"},
    )

    assert [method.name for method in evaluation.methods] == ["pp_global_method"]
    assert evaluation.methods[0].production_efficiency == 1.05
    assert evaluation.methods[0].profit_gold == 1.6


def test_default_efficiency_counts_only_raw_material_inputs(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    unique_production_methods = {
      pp_test_method = {
        produced = tools
        output = 2
        iron = 1
        lumber = 1
      }
    }
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0, "iron": 2.0, "lumber": 1.0},
        raw_material_goods={"iron"},
    )

    assert evaluation.methods[0].raw_material_input_count == 1
    assert evaluation.methods[0].production_efficiency == 1.05


def test_no_input_methods_are_checked_against_employment_scaled_output(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    employment_size = 2
    unique_production_methods = {
      pp_test_method = {
        produced = grain
        output = 1
      }
    }
""",
    )

    evaluation = evaluate_template_file(blueprint, price_by_good={"grain": 1.0})

    method = evaluation.methods[0]
    assert method.employment_size == 2
    assert method.base_output_per_1k == 0.5
    assert method.allowed_violations == ()
    assert method.violations == ("base_output_per_1k=0.5 above max 0.15",)


def test_base_method_input_goods_keep_a_method_a_base_method(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    employment_size = 2
    pop_type = laborers
    unique_production_methods = {
      pp_test_method = {
        labour = 0.04
        produced = grain
        output = 0.2
      }
    }
""",
    )

    as_worked = evaluate_template_file(blueprint, price_by_good={"grain": 1.0, "labour": 1.0}).methods[0]
    as_base = evaluate_template_file(
        blueprint,
        price_by_good={"grain": 1.0, "labour": 1.0},
        global_config={"base_method_input_goods": ["labour"]},
    ).methods[0]

    assert as_worked.base_output_per_1k is None
    assert any(v.startswith("profit_percent=4 above max") for v in as_worked.violations)
    assert as_base.base_output_per_1k == 0.1
    assert as_base.profit_percent == 4  # still reported, not judged
    assert as_base.violations == ()


def test_category_modifier_evaluation_reports_infrastructure_modifier_ratios(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    category = infrastructure_category
    pop_type = laborers
    employment_size = 2
    price = pp_test_price
    modifier = {
      local_market_access = 0.015
      free_building_levels = 3
    }
production_methods:
  - key: pp_test_maintenance
    body: |
      victuals = 2
      category = building_maintenance
prices:
  - key: pp_test_price
    body: |
      { gold = 300 }
evaluation:
  allow_rules:
    profit_percent: support fixture has upkeep but no direct goods output
    input_throughput: support fixture uses a simple round upkeep amount
    output_throughput: support fixture has upkeep but no direct goods output
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"victuals": 1.0},
        global_config={
            "modifier_categories": {
                "infrastructure_category": {
                    "modifiers": ["market_access", "local_market_access", "free_building_levels"],
                }
            }
        },
    )

    method = evaluation.methods[0]
    assert method.building_category == "infrastructure_category"
    assert [(item.name, item.amount) for item in method.building_modifiers] == [
        ("local_market_access", 0.015),
        ("free_building_levels", 3.0),
    ]
    assert [item.per_building_gold for item in method.building_modifiers] == pytest.approx([0.00005, 0.01])
    assert [item.per_maintenance_gold for item in method.building_modifiers] == pytest.approx([0.0075, 1.5])
    assert [item.per_1k for item in method.building_modifiers] == pytest.approx([0.0075, 1.5])
    assert evaluation.violations == ()
    output = format_evaluation(evaluation)
    assert "Modifier ratios:" in output
    assert "modifier              value  /build   /upkeep  /1k" in output
    assert "local_market_access" in output
    assert "free_building_levels" in output
    assert "modifier ratios: for configured building categories" in output
    ratio_output = format_modifier_ratio_evaluation((evaluation,))
    assert ratio_output.startswith("building")
    assert "modifier ratios" not in ratio_output
    assert "building       value  build  maint  pop" in ratio_output
    assert "test_building  0.015  300    2      2" in ratio_output
    assert "modifier" in ratio_output
    assert "building       tag   method" not in ratio_output


def test_worker_food_costs_are_allocated_by_slot_throughput(tmp_path: Path) -> None:
    blueprint = tmp_path / "food_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: food
building:
  key: food_building
  body: |
    pop_type = laborers
    employment_size = 2
    price = pp_food_price
    unique_production_methods = {
      pp_food_method_a = {
        grain = 1
        produced = tools
        output = 1
      }
    }
    unique_production_methods = {
      pp_food_method_b = {
        produced = cloth
        output = 2
      }
    }
  production_method_slots:
    - name: slot_a
      methods: [pp_food_method_a]
    - name: slot_b
      methods: [pp_food_method_b]
prices:
  - key: pp_food_price
    body: |
      { gold = 100 }
evaluation:
  allow_rules:
    profit_percent: fixture isolates food-cost reporting
    base_output_per_1k: fixture isolates food-cost reporting
    input_throughput: fixture isolates food-cost reporting
    output_throughput: fixture isolates food-cost reporting
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"grain": 2.0, "tools": 3.0, "cloth": 5.0},
        food_cost_context=FoodCostContext.from_pop_food_cost_rows(
            [
                {
                    "pop_type": "laborers",
                    "scenario": "cheap_50",
                    "food_consumption_cost_gold": 0.1,
                },
                {
                    "pop_type": "laborers",
                    "scenario": "base_100",
                    "food_consumption_cost_gold": 0.2,
                },
                {
                    "pop_type": "laborers",
                    "scenario": "expensive_150",
                    "food_consumption_cost_gold": 0.3,
                },
            ]
        ),
    )

    methods = {method.name: method for method in evaluation.methods}
    first = methods["pp_food_method_a"]
    second = methods["pp_food_method_b"]

    assert first.goods_input_gold == pytest.approx(2.0)
    assert first.worker_food_gold == pytest.approx(0.4 / 3.0)
    assert first.input_gold == pytest.approx(2.0 + (0.4 / 3.0))
    assert first.profit_gold == pytest.approx(3.0 - (2.0 + (0.4 / 3.0)))
    assert second.goods_input_gold == pytest.approx(0.0)
    assert second.worker_food_gold == pytest.approx(0.8 / 3.0)
    assert second.input_gold == pytest.approx(0.8 / 3.0)
    assert first.building_profit_gold == pytest.approx(10.6)
    assert second.building_profit_gold == pytest.approx(10.6)

    scenario_costs = {
        scenario.scenario: scenario.worker_food_gold
        for scenario in first.food_cost_scenarios
    }
    assert scenario_costs == {
        "cheap_50": pytest.approx(0.2 / 3.0),
        "base_100": pytest.approx(0.4 / 3.0),
        "expensive_150": pytest.approx(0.6 / 3.0),
    }
    assert {scenario.slot_weight_basis for scenario in first.food_cost_scenarios} == {"throughput"}

    output = format_evaluation(evaluation)
    assert "goods" in output
    assert "food50" in output
    assert "food100" in output
    assert "food150" in output
    data = evaluation_to_dict(evaluation)
    first_data = next(method for method in data["methods"] if method["name"] == first.name)
    assert first_data["goods_input_gold"] == pytest.approx(2.0)
    assert first_data["worker_food_gold"] == pytest.approx(0.4 / 3.0)
    assert first_data["food_cost_scenarios"][1]["scenario"] == "base_100"
    assert first_data["food_cost_scenarios"][1]["input_gold"] == pytest.approx(2.0 + (0.4 / 3.0))


def test_worker_food_cost_allocation_uses_equal_slot_fallback(tmp_path: Path) -> None:
    blueprint = tmp_path / "idle_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: idle
building:
  key: idle_building
  body: |
    pop_type = laborers
    employment_size = 1
    unique_production_methods = {
      pp_idle_a = {
        category = building_maintenance
      }
    }
    unique_production_methods = {
      pp_idle_b = {
        category = building_maintenance
      }
    }
  production_method_slots:
    - name: slot_a
      methods: [pp_idle_a]
    - name: slot_b
      methods: [pp_idle_b]
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={},
        food_cost_context=FoodCostContext.from_pop_food_cost_rows(
            [
                {
                    "pop_type": "laborers",
                    "scenario": "base_100",
                    "food_consumption_cost_gold": 0.2,
                },
            ]
        ),
    )

    assert [method.worker_food_gold for method in evaluation.methods] == pytest.approx([0.1, 0.1])
    assert all(
        scenario.slot_weight_basis == "equal_slot_fallback"
        for method in evaluation.methods
        for scenario in method.food_cost_scenarios
    )
    assert all(
        "no positive production-method slot throughput; using equal slot shares."
        in method.warnings
        for method in evaluation.methods
    )


def test_food_revenue_output_uses_fixed_price_and_food_price_scenario_productivity(
    tmp_path: Path,
) -> None:
    blueprint = tmp_path / "victuals_market.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: victuals_market
building:
  key: victuals_market
  body: |
    pop_type = laborers
    employment_size = 0.15
production_methods:
  - key: victuals_market_maintenance
    body: |
      victuals = 2.0
      produced = food_revenue
      output = 40
evaluation:
  allow_rules:
    profit_percent: fixture isolates fixed-price food revenue pricing
    input_throughput: fixture isolates fixed-price food revenue pricing
    output_throughput: fixture isolates fixed-price food revenue pricing
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"victuals": 2.5, "food_revenue": 1.2},
        food_cost_context=FoodCostContext.from_parser_rows(
            pop_food_cost_rows=[
                {
                    "pop_type": "laborers",
                    "scenario": "cheap_50",
                    "food_consumption_cost_gold": 0.1,
                },
                {
                    "pop_type": "laborers",
                    "scenario": "base_100",
                    "food_consumption_cost_gold": 0.2,
                },
                {
                    "pop_type": "laborers",
                    "scenario": "expensive_150",
                    "food_consumption_cost_gold": 0.3,
                },
            ],
            good_output_modifier_rows=[
                {
                    "good": "food_revenue",
                    "scenario": "cheap_50",
                    "output_modifier": -2.0,
                    "output_multiplier": 0.5,
                },
                {
                    "good": "food_revenue",
                    "scenario": "base_100",
                    "output_modifier": 0.0,
                    "output_multiplier": 1.0,
                },
                {
                    "good": "food_revenue",
                    "scenario": "expensive_150",
                    "output_modifier": 2.0,
                    "output_multiplier": 1.5,
                },
            ],
            fixed_good_price_rows=[
                {
                    "good": "food_revenue",
                    "age": "age_1_traditions",
                    "default_market_price": 1.2,
                    "price_stability": 0.1,
                    "fixed_price": 0.12,
                }
            ],
        ),
    )

    method = evaluation.methods[0]
    assert method.goods_input_gold == pytest.approx(5.0)
    assert method.worker_food_gold == pytest.approx(0.03)
    assert method.input_gold == pytest.approx(5.03)
    assert method.output_gold == pytest.approx(4.8)
    assert method.profit_gold == pytest.approx(-0.23)

    scenarios = {
        scenario.scenario: scenario
        for scenario in method.food_cost_scenarios
    }
    assert scenarios["cheap_50"].output_amount == pytest.approx(20.0)
    assert scenarios["cheap_50"].output_price == pytest.approx(0.12)
    assert scenarios["cheap_50"].output_gold == pytest.approx(2.4)
    assert scenarios["cheap_50"].profit_gold == pytest.approx(2.4 - 5.015)
    assert scenarios["base_100"].output_amount == pytest.approx(40.0)
    assert scenarios["base_100"].output_gold == pytest.approx(4.8)
    assert scenarios["base_100"].profit_gold == pytest.approx(-0.23)
    assert scenarios["expensive_150"].output_amount == pytest.approx(60.0)
    assert scenarios["expensive_150"].output_gold == pytest.approx(7.2)
    assert scenarios["expensive_150"].profit_gold == pytest.approx(7.2 - 5.045)

    output = format_evaluation(evaluation)
    assert "out50" in output
    assert "out100" in output
    assert "out150" in output
    data = evaluation_to_dict(evaluation)
    scenario_data = data["methods"][0]["food_cost_scenarios"][0]
    assert scenario_data["output_multiplier"] == pytest.approx(0.5)
    assert scenario_data["output_price"] == pytest.approx(0.12)


def test_input_methods_report_age_scaled_throughput_and_amortization_months(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    pop_type = laborers
    employment_size = test_employment
    price = pp_test_price
    unique_production_methods = {
      pp_test_method = {
        produced = tools
        output = 2.5
        iron = 2
      }
    }
prices:
  - key: pp_test_price
    body: |
      { gold = 60 }
evaluation:
  allow_rules:
    profit_percent: fixture isolates throughput and amortization
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0, "iron": 3.0},
        raw_material_goods={"iron"},
        global_unlock_age_by_method={"pp_test_method": "age_3_discovery"},
        global_config={
            "employment_size_constants": {"test_employment": 2},
            "amortization_months_max": 5,
        },
    )

    method = evaluation.methods[0]
    assert method.employment_size == 2
    assert method.building_cost_gold == 60
    assert method.input_gold_per_1k == 3
    assert method.output_gold_per_1k == 3.9375
    assert method.amortization_months == 32
    assert method.roi_cycles == 32
    assert "amortization_months=32 above max 5" in method.violations
    output = format_evaluation(evaluation)
    assert "amort_mo" in output
    assert "amort-high" in output
    assert "!amort-high" not in output
    assert "roi-high" not in output


def test_legacy_roi_cycles_config_alias_maps_to_amortization_months(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    price = pp_test_price
    unique_production_methods = {
      pp_test_method = {
        produced = tools
        output = 2
      }
    }
prices:
  - key: pp_test_price
    body: |
      { gold = 60 }
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0},
        global_config={"roi_cycles_max": 5},
    )

    method = evaluation.methods[0]
    assert method.amortization_months == 10
    assert "amortization_months=10 above max 5" in method.violations


def test_amortization_months_min_reports_fast_payback(tmp_path: Path) -> None:
    from eu5_building_pipeline.evaluation import evaluation_to_dict

    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    price = pp_test_price
    unique_production_methods = {
      pp_test_method = {
        produced = tools
        output = 2
      }
    }
prices:
  - key: pp_test_price
    body: |
      { gold = 60 }
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0},
        global_config={"amortization_months_min": 20, "amortization_months_max": 80},
    )

    method = evaluation.methods[0]
    assert method.amortization_months == 10
    assert method.violations == ("amortization_months=10 below min 20",)
    output = format_evaluation(evaluation)
    assert "amortization: amortization low/high when payback is outside 20 to 80 months." in output
    assert "amort-low" in output
    assert "!amort-low" not in output
    data = evaluation_to_dict(evaluation)
    assert data["methods"][0]["amortization_months"] == 10
    assert data["methods"][0]["rule_diagnostics"][0]["code"] == "amort-low"


def test_unresolved_symbolic_employment_warns_without_crashing(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    employment_size = missing_employment
    unique_production_methods = {
      pp_test_method = {
        produced = grain
        output = 1
      }
    }
""",
    )

    evaluation = evaluate_template_file(blueprint, price_by_good={"grain": 1.0})

    method = evaluation.methods[0]
    assert method.employment_size is None
    assert method.base_output_per_1k is None
    assert method.input_gold_per_1k is None
    assert method.output_gold_per_1k is None
    assert method.warnings == ("unresolved employment_size symbol: missing_employment.",)
    assert "pp_test_method: unresolved employment_size symbol: missing_employment." in evaluation.warnings
    assert "employment?" in format_evaluation(evaluation)


def test_method_allow_rules_suppress_specific_violations(tmp_path: Path) -> None:
    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    unique_production_methods = {
      pp_test_method = {
        produced = tools
        output = 1
        iron = 1
      }
    }
evaluation:
  production_methods:
    pp_test_method:
      allow_rules:
        profit_percent: intentional test exception
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0, "iron": 2.0},
        raw_material_goods={"iron"},
    )

    assert evaluation.methods[0].violations == ()
    assert evaluation.methods[0].allowed_violations == (
        "profit_percent=0.575 above max 0.3 (allowed profit_percent: intentional test exception)",
    )


def test_allowed_violations_are_reported_in_text_and_json(tmp_path: Path) -> None:
    from eu5_building_pipeline.evaluation import evaluation_to_dict

    blueprint = tmp_path / "test_building.yml"
    _write_blueprint(
        blueprint,
        """
version: 2
tag: test
building:
  key: test_building
  body: |
    unique_production_methods = {
      pp_test_method = {
        produced = tools
        output = 1
        iron = 1
      }
    }
evaluation:
  allow_rules:
    profit_percent: visible tuning exception
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0, "iron": 2.0},
        raw_material_goods={"iron"},
    )

    assert evaluation.violations == ()
    assert evaluation.allowed_violations == (
        "pp_test_method: profit_percent=0.575 above max 0.3 (allowed profit_percent: visible tuning exception)",
    )
    output = format_evaluation(evaluation)
    assert "allowed pp_test_method" not in output
    assert "margin+" in output
    assert "!margin+" not in output
    assert "rules" in output
    assert "exceptions" in output
    assert "ok     margin+" in output
    assert output.splitlines()[-1].strip().startswith("pp_test_method")
    data = evaluation_to_dict(evaluation)
    assert data["allowed_violations"] == list(evaluation.allowed_violations)
    assert data["methods"][0]["allowed_violations"] == list(evaluation.methods[0].allowed_violations)
    assert data["methods"][0]["rule_diagnostics"][0]["code"] == "margin+"
    assert data["methods"][0]["rule_diagnostics"][0]["allowed"] is True
    assert "amortization_months" in data["methods"][0]
    assert "roi_cycles" in data["methods"][0]
