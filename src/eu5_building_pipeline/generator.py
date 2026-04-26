from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .template import BuildingTemplate, load_template

BOM = b"\xef\xbb\xbf"


@dataclass(frozen=True)
class PlannedFile:
    path: Path
    kind: str


@dataclass
class BuildResult:
    written: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    planned: list[PlannedFile] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dry_run: bool = False

    def summary(self) -> str:
        lines = ["EU5 building generation complete."]
        if self.dry_run:
            lines[0] = "EU5 building dry run complete."
        if self.planned:
            lines.append("Planned:")
            lines.extend(f"  {item.kind}: {item.path}" for item in self.planned)
        if self.written:
            lines.append("Written:")
            lines.extend(f"  {path}" for path in self.written)
        if self.skipped:
            lines.append("Skipped:")
            lines.extend(f"  {path}" for path in self.skipped)
        if self.warnings:
            lines.append("Warnings:")
            lines.extend(f"  {warning}" for warning in self.warnings)
        return "\n".join(lines)


def create_building(
    template_path: Path,
    mod_root: Path,
    *,
    dry_run: bool = False,
    overwrite: bool = False,
) -> BuildResult:
    template = load_template(template_path)
    mod_root = mod_root.resolve()
    result = BuildResult(dry_run=dry_run)

    outputs = _render_outputs(template, mod_root)
    for path, content in outputs.items():
        result.planned.append(PlannedFile(path=path, kind="text"))
        _write_text_bom(path, content, result, dry_run=dry_run, overwrite=overwrite)

    dds_path = mod_root / "in_game" / "gfx" / "interface" / "icons" / "buildings" / template.icon.output_dds
    result.planned.append(PlannedFile(path=dds_path, kind="icon"))
    _write_dds_icon(
        source_png=template.icon.source_png,
        dds_path=dds_path,
        size=template.icon.size,
        result=result,
        dry_run=dry_run,
        overwrite=overwrite,
    )
    return result


def render_building_type(template: BuildingTemplate) -> str:
    return f"{template.key} = {{\n{template.building_body}\n}}\n"


def render_price(template: BuildingTemplate) -> str:
    return f"{template.price_key} = {template.price_body}\n"


def render_localization(template: BuildingTemplate) -> str:
    lines = ["l_english:"]
    for key, value in template.localization.items():
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'  {key}: "{escaped}"')
    return "\n".join(lines) + "\n"


def _render_outputs(template: BuildingTemplate, mod_root: Path) -> dict[Path, str]:
    return {
        mod_root / "in_game" / "common" / "building_types" / f"{template.key}.txt": render_building_type(template),
        mod_root / "in_game" / "common" / "prices" / f"{template.price_key}.txt": render_price(template),
        mod_root / "main_menu" / "localization" / "english" / template.localization_file: render_localization(template),
    }


def _write_text_bom(
    path: Path,
    content: str,
    result: BuildResult,
    *,
    dry_run: bool,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        result.skipped.append(path)
        return
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8-sig", newline="\n")
    if not path.read_bytes().startswith(BOM):
        raise RuntimeError(f"Generated text file is missing UTF-8 BOM: {path}")
    result.written.append(path)


def _write_dds_icon(
    source_png: Path,
    dds_path: Path,
    size: int,
    result: BuildResult,
    *,
    dry_run: bool,
    overwrite: bool,
) -> None:
    if dds_path.exists() and not overwrite:
        result.skipped.append(dds_path)
        return
    if not source_png.exists():
        message = f"Icon source PNG not found; create it before running without --dry-run: {source_png}"
        if dry_run:
            result.warnings.append(message)
            return
        raise FileNotFoundError(message)

    with Image.open(source_png) as image:
        icon = image.convert("RGBA")
        if icon.size != (size, size):
            raise ValueError(f"Icon source must be {size}x{size}, got {icon.size}: {source_png}")
        if not _has_transparency(icon):
            raise ValueError(f"Icon source must contain transparency: {source_png}")
        if dry_run:
            return
        dds_path.parent.mkdir(parents=True, exist_ok=True)
        icon.save(dds_path, format="DDS")
    result.written.append(dds_path)


def _has_transparency(image: Image.Image) -> bool:
    alpha = image.getchannel("A")
    min_alpha, max_alpha = alpha.getextrema()
    return min_alpha < 255 and max_alpha > 0
