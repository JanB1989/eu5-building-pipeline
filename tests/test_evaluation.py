from __future__ import annotations

from pathlib import Path

from eu5_building_pipeline.evaluation import evaluate_template_file, format_evaluation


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
    )

    method = evaluation.methods[0]
    assert method.input_gold == 1.0
    assert method.output_gold == 5.0
    assert method.profit_gold == 4.0
    assert method.profit_percent == 4.0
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
  bands:
    profit_gold: {min: 5.0}
""",
    )

    evaluation = evaluate_template_file(
        blueprint,
        price_by_good={"tools": 3.0, "iron": 2.0},
    )

    assert evaluation.violations == ("pp_test_method: profit_gold=1.15 below min 5",)
    assert "warning pp_test_method: profit_gold=1.15 below min 5" in format_evaluation(evaluation)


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
    )

    output = format_evaluation(evaluation)

    assert "method          input  output  profit  margin  prod_eff" in output
    assert "pp_test_method  2      3.15    1.15    58%     1.05" in output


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
    )

    assert [method.name for method in evaluation.methods] == ["pp_global_method"]
    assert evaluation.methods[0].production_efficiency == 1.05
    assert evaluation.methods[0].profit_gold == 1.6
