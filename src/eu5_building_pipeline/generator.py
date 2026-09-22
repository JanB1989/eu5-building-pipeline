from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

from PIL import Image

from .template import BuildingTemplate, IconSpec, load_template


@dataclass(frozen=True)
class TextFragment:
    kind: str
    content: str


@dataclass(frozen=True)
class BuildingBundle:
    tag: str
    output_tag: str
    key: str
    texts: tuple[TextFragment, ...]
    icon: IconSpec | None


def render_template(template_path: Path) -> BuildingBundle:
    return render_bundle(load_template(template_path))


def render_bundle(template: BuildingTemplate) -> BuildingBundle:
    texts = [TextFragment(kind="building", content=render_building_type(template))]
    if template.prices:
        texts.append(TextFragment(kind="price", content=render_prices(template)))
    if template.production_methods:
        texts.append(TextFragment(kind="production_method", content=render_production_methods(template)))
    if template.advancements:
        texts.append(TextFragment(kind="advancement", content=render_advancements(template)))
    if template.localization:
        texts.append(TextFragment(kind="localization", content=render_localization(template)))
    return BuildingBundle(
        tag=template.tag,
        output_tag=template.output_tag,
        key=template.key,
        texts=tuple(texts),
        icon=template.icon,
    )


def render_building_type(template: BuildingTemplate) -> str:
    key = template.key if template.mode == "CREATE" else f"{template.mode}:{template.key}"
    return f"{key} = {{\n{template.building_body}\n}}\n"


def render_price(template: BuildingTemplate) -> str:
    if not template.prices:
        return ""
    price = template.prices[0]
    return f"{price.key} = {price.body}\n"


def render_prices(template: BuildingTemplate) -> str:
    return "\n\n".join(f"{price.key} = {price.body}" for price in template.prices) + "\n"


def render_production_methods(template: BuildingTemplate) -> str:
    return "\n\n".join(
        f"{method.key} = {{\n{method.body}\n}}" for method in template.production_methods
    ) + "\n"


def render_advancements(template: BuildingTemplate) -> str:
    return "\n\n".join(f"{advancement.key} = {{\n{advancement.body}\n}}" for advancement in template.advancements) + "\n"


def render_localization(template: BuildingTemplate) -> str:
    lines = []
    for key, value in template.localization.items():
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'  {key}: "{escaped}"')
    return "\n".join(lines) + "\n"


def write_dds_icon(
    source_png: Path,
    dds_path: Path,
    *,
    size: int = 512,
    overwrite: bool = False,
) -> bool:
    if dds_path.exists() and not overwrite:
        return False
    if not source_png.exists():
        raise FileNotFoundError(f"Icon source PNG not found: {source_png}")

    with Image.open(source_png) as image:
        icon = image.convert("RGBA")
        if icon.size != (size, size):
            raise ValueError(f"Icon source must be {size}x{size}, got {icon.size}: {source_png}")
        if not _has_transparency(icon):
            raise ValueError(f"Icon source must contain transparency: {source_png}")
        dds_path.parent.mkdir(parents=True, exist_ok=True)
        icon.save(dds_path, format="DDS")
    return True


def write_icon_asset(
    icon: IconSpec,
    dds_path: Path,
    *,
    overwrite: bool = False,
) -> bool:
    if icon.source_dds is not None:
        if dds_path.exists() and not overwrite:
            return False
        if not icon.source_dds.exists():
            raise FileNotFoundError(f"Icon source DDS not found: {icon.source_dds}")
        dds_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(icon.source_dds, dds_path)
        return True
    if icon.source_png is None:
        raise ValueError("Icon has neither source_dds nor source_png.")
    return write_dds_icon(icon.source_png, dds_path, size=icon.size, overwrite=overwrite)


def _has_transparency(image: Image.Image) -> bool:
    alpha = image.getchannel("A")
    min_alpha, max_alpha = alpha.getextrema()
    return min_alpha < 255 and max_alpha > 0
