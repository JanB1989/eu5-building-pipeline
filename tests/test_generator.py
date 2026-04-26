from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from eu5_building_pipeline.generator import BOM, create_building, render_building_type, render_localization, render_price
from eu5_building_pipeline.icon_design import CHROMA_KEY, build_icon_prompt
from eu5_building_pipeline.template import TemplateError, load_template


def write_template(path: Path, icon_path: Path, localization_file: str = "test_building_l_english.yml") -> None:
    path.write_text(
        f"""
building:
  key: test_building
  body: |
    is_foreign = no
    icon = test_building
price:
  key: pp_test_building_price
  body: "{{gold = 25}}"
localization:
  file: {localization_file}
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


def test_load_template_and_renderers(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "building.yml"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path)

    template = load_template(template_path)

    assert template.key == "test_building"
    assert template.icon.size == 512
    assert render_building_type(template).startswith("test_building = {")
    assert "pp_test_building_price = {gold = 25}" in render_price(template)
    assert 'test_building_desc: "A quoted test building."' in render_localization(template)


def test_localization_file_suffix_is_required(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "building.yml"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path, localization_file="test_building.yml")

    with pytest.raises(TemplateError, match="_l_english"):
        load_template(template_path)


def test_create_building_writes_bom_text_and_dds(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "building.yml"
    mod_root = tmp_path / "mod"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path)

    result = create_building(template_path, mod_root)

    building_path = mod_root / "in_game" / "common" / "building_types" / "test_building.txt"
    price_path = mod_root / "in_game" / "common" / "prices" / "pp_test_building_price.txt"
    loc_path = mod_root / "main_menu" / "localization" / "english" / "test_building_l_english.yml"
    dds_path = mod_root / "in_game" / "gfx" / "interface" / "icons" / "buildings" / "test_building.dds"

    assert building_path in result.written
    assert price_path in result.written
    assert loc_path in result.written
    assert dds_path in result.written
    assert building_path.read_bytes().startswith(BOM)
    assert price_path.read_bytes().startswith(BOM)
    assert loc_path.read_bytes().startswith(BOM)

    with Image.open(dds_path) as dds:
        assert dds.size == (512, 512)
        assert dds.mode == "RGBA"


def test_dry_run_does_not_write_and_warns_for_missing_icon(tmp_path: Path) -> None:
    icon_path = tmp_path / "missing.png"
    template_path = tmp_path / "building.yml"
    mod_root = tmp_path / "mod"
    write_template(template_path, icon_path)

    result = create_building(template_path, mod_root, dry_run=True)

    assert result.dry_run is True
    assert len(result.planned) == 4
    assert result.written == []
    assert not mod_root.exists()
    assert any("Icon source PNG not found" in warning for warning in result.warnings)


def test_existing_files_are_not_overwritten_without_flag(tmp_path: Path) -> None:
    icon_path = tmp_path / "icon.png"
    template_path = tmp_path / "building.yml"
    mod_root = tmp_path / "mod"
    create_transparent_png(icon_path)
    write_template(template_path, icon_path)

    create_building(template_path, mod_root)
    second = create_building(template_path, mod_root)

    assert len(second.skipped) == 4
    assert second.written == []


def test_icon_prompt_guidance_emphasizes_small_ui_readability() -> None:
    prompt = build_icon_prompt("A mining village icon.")

    assert "85-95%" in prompt
    assert "low" in prompt
    assert "frontal" in prompt
    assert CHROMA_KEY in prompt
