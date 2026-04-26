# EU5 Building Pipeline

Generate Europa Universalis 5 building mod files from YAML templates.

The first template copies the `mining_village` building shape from Prosper or Perish and targets a local test mod.

## Usage

```powershell
uv run eu5-building create --template templates/mining_village.yml --mod "C:\Users\Anwender\Documents\Paradox Interactive\Europa Universalis V\mod\BuildingTest"
```

Use `--dry-run` to preview generated paths and `--overwrite` to replace existing outputs.

## Encoding

Generated Paradox `.txt` and localization `.yml` files are written with UTF-8 BOM (`EF BB BF`) using Python's `utf-8-sig` encoding. This is required for EU5 text database and localization compatibility.

## Icon Flow

Templates point to a 512x512 transparent PNG source icon. The pipeline validates the PNG dimensions and alpha channel, then writes the mod-facing `.dds` icon under `in_game/gfx/interface/icons/buildings`.
