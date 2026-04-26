from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class TemplateError(ValueError):
    """Raised when a building template is missing required data."""


@dataclass(frozen=True)
class IconSpec:
    source_png: Path
    output_dds: str
    size: int
    prompt: str


@dataclass(frozen=True)
class BuildingTemplate:
    key: str
    building_body: str
    price_key: str
    price_body: str
    localization_file: str
    localization: dict[str, str]
    icon: IconSpec


def load_template(path: Path) -> BuildingTemplate:
    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise TemplateError("Template root must be a mapping.")

    _require(raw, "building")
    _require(raw, "price")
    _require(raw, "localization")
    _require(raw, "icon")

    building = _mapping(raw["building"], "building")
    price = _mapping(raw["price"], "price")
    localization = _mapping(raw["localization"], "localization")
    icon = _mapping(raw["icon"], "icon")

    key = _string(building, "key", "building")
    building_body = _string(building, "body", "building")
    price_key = _string(price, "key", "price")
    price_body = _string(price, "body", "price")
    localization_file = _string(localization, "file", "localization")
    entries = _mapping(localization.get("entries"), "localization.entries")
    icon_spec = IconSpec(
        source_png=_relative_to_template(path, _string(icon, "source_png", "icon")),
        output_dds=_string(icon, "output_dds", "icon"),
        size=_int(icon, "size", "icon"),
        prompt=_string(icon, "prompt", "icon"),
    )

    if not localization_file.endswith("_l_english.yml"):
        raise TemplateError("Localization file must end with '_l_english.yml'.")
    if icon_spec.size != 512:
        raise TemplateError("Icon source PNG size must be 512 for V1.")
    if not icon_spec.output_dds.endswith(".dds"):
        raise TemplateError("Icon output must be a .dds file.")

    return BuildingTemplate(
        key=key,
        building_body=building_body.rstrip(),
        price_key=price_key,
        price_body=price_body.strip(),
        localization_file=localization_file,
        localization={str(k): str(v) for k, v in entries.items()},
        icon=icon_spec,
    )


def _relative_to_template(template_path: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return template_path.parent / path


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TemplateError(f"{name} must be a mapping.")
    return value


def _require(mapping: dict[str, Any], key: str) -> None:
    if key not in mapping:
        raise TemplateError(f"Missing required template section: {key}.")


def _string(mapping: dict[str, Any], key: str, section: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise TemplateError(f"{section}.{key} must be a non-empty string.")
    return value


def _int(mapping: dict[str, Any], key: str, section: str) -> int:
    value = mapping.get(key)
    if not isinstance(value, int):
        raise TemplateError(f"{section}.{key} must be an integer.")
    return value
