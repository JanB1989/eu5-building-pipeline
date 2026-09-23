from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import yaml

# libyaml loads the same data as the pure-Python loader, several times faster.
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class TemplateError(ValueError):
    """Raised when a building template is missing required data."""


@dataclass(frozen=True)
class IconSpec:
    source_png: Path | None
    source_dds: Path | None
    output_dds: str
    size: int
    prompt: str


@dataclass(frozen=True)
class PriceSpec:
    key: str
    body: str


@dataclass(frozen=True)
class AdvancementSpec:
    key: str
    body: str


@dataclass(frozen=True)
class ProductionMethodSpec:
    key: str
    body: str


@dataclass(frozen=True)
class ProductionMethodSlotSpec:
    name: str
    methods: tuple[str, ...]


@dataclass(frozen=True)
class BuildingTemplate:
    version: int
    tag: str
    output_tag: str
    key: str
    mode: str
    building_body: str
    price_key: str
    price_body: str
    prices: tuple[PriceSpec, ...]
    production_methods: tuple[ProductionMethodSpec, ...]
    production_method_slots: tuple[ProductionMethodSlotSpec, ...]
    localization: dict[str, str]
    advancements: tuple[AdvancementSpec, ...]
    icon: IconSpec | None


SAFE_TAG = re.compile(r"^[a-z0-9_]+$")


def load_template(path: Path) -> BuildingTemplate:
    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.load(stream, Loader=_YAML_LOADER)
    if not isinstance(raw, dict):
        raise TemplateError("Template root must be a mapping.")

    tag = _string(raw, "tag", "template")
    if not SAFE_TAG.fullmatch(tag):
        raise TemplateError("template.tag must contain only lowercase letters, numbers, and underscores.")
    raw_output_tag = raw.get("output_tag", tag)
    if not isinstance(raw_output_tag, str) or not raw_output_tag.strip():
        raise TemplateError("template.output_tag must be a non-empty string.")
    output_tag = raw_output_tag
    if not SAFE_TAG.fullmatch(output_tag):
        raise TemplateError("template.output_tag must contain only lowercase letters, numbers, and underscores.")
    if not path.stem.startswith(tag):
        raise TemplateError(f"Template filename must start with its tag '{tag}'.")

    version = _version(raw)
    _require(raw, "building")
    if version == 1:
        _require(raw, "price")
        _require(raw, "localization")
        _require(raw, "icon")

    building = _mapping(raw["building"], "building")
    price = _mapping(raw["price"], "price") if "price" in raw else None
    localization = _mapping(raw.get("localization", {"entries": {}}), "localization")
    icon = _mapping(raw["icon"], "icon") if "icon" in raw and raw["icon"] is not None else None

    key = _string(building, "key", "building")
    mode = str(building.get("mode", "CREATE")).upper()
    if mode not in {"CREATE", "REPLACE", "REPLACE_OR_CREATE", "TRY_REPLACE", "INJECT", "TRY_INJECT", "INJECT_OR_CREATE"}:
        raise TemplateError(f"building.mode is not supported: {mode}.")
    building_body = _string(building, "body", "building")
    prices = _prices(raw, price)
    price_key = prices[0].key if prices else ""
    price_body = prices[0].body if prices else ""
    entries = _mapping(localization.get("entries", {}), "localization.entries")
    advancements = _advancements(raw.get("advancements", []))
    production_methods = _production_methods(raw.get("production_methods", []))
    production_method_slots = _production_method_slots(building.get("production_method_slots", []))
    icon_spec = None if icon is None else _icon(path, icon)

    if icon_spec is not None and icon_spec.size != 512:
        raise TemplateError("Icon source PNG size must be 512 for V1.")
    if icon_spec is not None and not icon_spec.output_dds.endswith(".dds"):
        raise TemplateError("Icon output must be a .dds file.")

    return BuildingTemplate(
        version=version,
        tag=tag,
        output_tag=output_tag,
        key=key,
        mode=mode,
        building_body=building_body.rstrip(),
        price_key=price_key,
        price_body=price_body.strip(),
        prices=prices,
        production_methods=production_methods,
        production_method_slots=production_method_slots,
        localization={str(k): str(v) for k, v in entries.items()},
        advancements=advancements,
        icon=icon_spec,
    )


def _version(raw: dict[str, Any]) -> int:
    value = raw.get("version", 1)
    if not isinstance(value, int) or value not in {1, 2}:
        raise TemplateError("version must be 1 or 2.")
    return value


def _relative_to_template(template_path: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return template_path.parent / path


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TemplateError(f"{name} must be a mapping.")
    return value


def _prices(raw: dict[str, Any], legacy_price: dict[str, Any] | None) -> tuple[PriceSpec, ...]:
    if "prices" in raw:
        value = raw["prices"]
        if value is None:
            return ()
        if not isinstance(value, list):
            raise TemplateError("prices must be a list.")
        prices = []
        for index, raw_price in enumerate(value):
            section = f"prices[{index}]"
            price = _mapping(raw_price, section)
            prices.append(PriceSpec(key=_string(price, "key", section), body=_string(price, "body", section).strip()))
        return tuple(prices)
    if legacy_price is None:
        return ()
    return (
        PriceSpec(
            key=_string(legacy_price, "key", "price"),
            body=_string(legacy_price, "body", "price").strip(),
        ),
    )


def _advancements(value: Any) -> tuple[AdvancementSpec, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise TemplateError("advancements must be a list.")

    advancements: list[AdvancementSpec] = []
    for index, raw_advancement in enumerate(value):
        section = f"advancements[{index}]"
        advancement = _mapping(raw_advancement, section)
        advancements.append(
            AdvancementSpec(
                key=_string(advancement, "key", section),
                body=_string(advancement, "body", section).rstrip(),
            )
        )
    return tuple(advancements)


def _production_methods(value: Any) -> tuple[ProductionMethodSpec, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise TemplateError("production_methods must be a list.")
    methods: list[ProductionMethodSpec] = []
    for index, raw_method in enumerate(value):
        section = f"production_methods[{index}]"
        method = _mapping(raw_method, section)
        methods.append(
            ProductionMethodSpec(
                key=_string(method, "key", section),
                body=_string(method, "body", section).rstrip(),
            )
        )
    return tuple(methods)


def _production_method_slots(value: Any) -> tuple[ProductionMethodSlotSpec, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise TemplateError("building.production_method_slots must be a list.")
    slots: list[ProductionMethodSlotSpec] = []
    for index, raw_slot in enumerate(value):
        section = f"building.production_method_slots[{index}]"
        slot = _mapping(raw_slot, section)
        methods = slot.get("methods")
        if not isinstance(methods, list) or not all(isinstance(method, str) for method in methods):
            raise TemplateError(f"{section}.methods must be a list of strings.")
        slots.append(
            ProductionMethodSlotSpec(
                name=str(slot.get("name", f"slot_{index}")),
                methods=tuple(methods),
            )
        )
    return tuple(slots)


def _icon(template_path: Path, icon: dict[str, Any]) -> IconSpec:
    source_png = icon.get("source_png")
    source_dds = icon.get("source_dds")
    if not isinstance(source_png, str) and not isinstance(source_dds, str):
        raise TemplateError("icon.source_png or icon.source_dds must be set.")
    return IconSpec(
        source_png=None if source_png is None else _relative_to_template(template_path, source_png),
        source_dds=None if source_dds is None else _relative_to_template(template_path, source_dds),
        output_dds=_string(icon, "output_dds", "icon"),
        size=_int(icon, "size", "icon"),
        prompt=str(icon.get("prompt", "")),
    )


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
