from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from eu5_building_pipeline.cli import main
from eu5_building_pipeline.generator import render_advancements, render_template, write_dds_icon, write_icon_asset
from eu5_building_pipeline.icon_design import CHROMA_KEY, build_icon_prompt
from eu5_building_pipeline.template import TemplateError, load_template


def write_template(
    path: Path,
    icon_path: Path,
    *,
    tag: str = "test",
    output_tag: str | None = None,
    include_advancements: bool = True,
) -> None:
    output_tag_line = f"output_tag: {output_tag}\n" if output_tag is not None else ""
    advancements = (
        """
advancements:
  - key: pp_test_building_advance
    body: |
      age = age_2_renaissance
      unlock_production_method = pp_test_building_method
      requires = renaissance_advance
      ai_weight = { add = 50 }
"""
        if include_advancements
        else ""
    )
    path.write_text(
        f"""
tag: {tag}
{output_tag_line}

building:
  key: test_building
  body: |
    is_foreign = no
    icon = test_building
price:
  key: pp_test_building_price
  body: "{{gold = 25}}"
{advancements}
localization:
  entries:
    test_building: Test Building
    test_building_desc: A quoted test building.
icon:
  source_png: {icon_path.as_posix()}
  output_dds: test_building.dds
  size: 512
  prompt: Test icon prompt.
""".strip(),
        encoding="utf-8",
    )


def create_transparent_png(path: Path, size: tuple[int, int] = (512, 512)) -> None:
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((96, 96, 416, 416), fill=(120, 90, 60, 255))
    image.save(path)


def test_load_template_and_render_logical_bundle(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "test_building.yml"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path)

    template = load_template(template_path)
    bundle = render_template(template_path)

    assert template.tag == "test"
    assert template.output_tag == "test"
    assert template.key == "test_building"
    assert template.icon.size == 512
    assert len(template.advancements) == 1
    assert bundle.tag == "test"
    assert bundle.output_tag == "test"
    assert bundle.key == "test_building"
    assert {text.kind for text in bundle.texts} == {"building", "price", "advancement", "localization"}
    assert any("test_building = {" in text.content for text in bundle.texts)
    assert any("pp_test_building_price = {gold = 25}" in text.content for text in bundle.texts)
    assert any('test_building_desc: "A quoted test building."' in text.content for text in bundle.texts)
    assert "pp_test_building_advance = {" in render_advancements(template)


def test_output_tag_overrides_render_output_tag_without_changing_building_tag(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "test_building.yml"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path, output_tag="test_after_dependency")

    template = load_template(template_path)
    bundle = render_template(template_path)

    assert template.tag == "test"
    assert template.output_tag == "test_after_dependency"
    assert bundle.tag == "test"
    assert bundle.output_tag == "test_after_dependency"
    assert bundle.key == "test_building"


def test_template_without_advancements_omits_advancement_fragment(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "test_building.yml"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path, include_advancements=False)

    bundle = render_template(template_path)

    assert {text.kind for text in bundle.texts} == {"building", "price", "localization"}


def test_v2_template_renders_modes_prices_global_methods_and_dds_icon(tmp_path: Path) -> None:
    source_dds = tmp_path / "cookery.dds"
    source_dds.write_bytes(b"dds")
    template_path = tmp_path / "cookery.yml"
    template_path.write_text(
        f"""
version: 2
tag: cookery

building:
  key: cookery
  mode: REPLACE
  production_method_slots:
    - name: Prepared Victuals
      methods: [pp_cookery_khichdi]
  body: |
    is_foreign = no
    unique_production_methods = {{
      pp_cookery_khichdi = {{
        rice = 1.0
        produced = victuals
        output = 1.0
        category = building_maintenance
      }}
    }}
prices:
  - key: pp_cookery_price
    body: "{{gold = 75}}"
production_methods:
  - key: pp_global_method
    body: |
      victuals = 1.0
      category = building_maintenance
advancements:
  - key: pp_cookery_advance
    body: |
      age = age_6_revolutions
      unlock_production_method = pp_cookery_khichdi
localization:
  entries:
    cookery: Cookery
icon:
  source_dds: {source_dds.as_posix()}
  output_dds: cookery.dds
  size: 512
""".strip(),
        encoding="utf-8",
    )

    template = load_template(template_path)
    bundle = render_template(template_path)
    target_dds = tmp_path / "out.dds"

    assert template.version == 2
    assert template.mode == "REPLACE"
    assert template.production_method_slots[0].methods == ("pp_cookery_khichdi",)
    assert {text.kind for text in bundle.texts} == {
        "building",
        "price",
        "production_method",
        "advancement",
        "localization",
    }
    assert any("REPLACE:cookery = {" in text.content for text in bundle.texts)
    assert any("pp_global_method = {" in text.content for text in bundle.texts)
    assert bundle.icon is not None
    assert write_icon_asset(bundle.icon, target_dds) is True
    assert target_dds.read_bytes() == b"dds"


def test_tag_is_required(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "test_building.yml"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path)
    template_path.write_text(template_path.read_text(encoding="utf-8").replace("tag: test\n\n", ""), encoding="utf-8")

    with pytest.raises(TemplateError, match="template.tag"):
        load_template(template_path)


def test_tag_must_be_safe_filename_token(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "bad_building.yml"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path, tag="Bad-Tag")

    with pytest.raises(TemplateError, match="lowercase"):
        load_template(template_path)


def test_output_tag_must_be_safe_filename_token(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "test_building.yml"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path, output_tag="Bad-Tag")

    with pytest.raises(TemplateError, match="template.output_tag"):
        load_template(template_path)


def test_template_filename_must_start_with_tag(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "wrong_building.yml"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path, tag="test")

    with pytest.raises(TemplateError, match="filename"):
        load_template(template_path)


def test_write_dds_icon_preserves_existing_output_without_overwrite(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    dds_path = tmp_path / "icon.dds"
    create_transparent_png(icon_path)

    assert write_dds_icon(icon_path, dds_path) is True
    first = dds_path.read_bytes()
    assert write_dds_icon(icon_path, dds_path) is False
    assert dds_path.read_bytes() == first
    assert write_dds_icon(icon_path, dds_path, overwrite=True) is True

    with Image.open(dds_path) as dds:
        assert dds.size == (512, 512)
        assert dds.mode == "RGBA"


def test_cli_validate_and_preview_are_targetless(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "test_building.yml"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path)

    main(["validate", "--template", str(template_path)])
    assert "valid template: test_building (tag: test)" in capsys.readouterr().out

    main(["preview", "--template", str(template_path)])
    output = capsys.readouterr().out
    assert "building bundle: test_building (tag: test)" in output
    assert "--- building ---" in output
    assert "--- icon ---" in output
    assert "mod" not in output.lower()


def test_icon_prompt_guidance_emphasizes_small_ui_readability() -> None:
    prompt = build_icon_prompt("A mining village icon.")

    assert "85-95%" in prompt
    assert "low" in prompt
    assert "frontal" in prompt
    assert CHROMA_KEY in prompt
