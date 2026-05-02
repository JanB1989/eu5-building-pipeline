# EU5 Building Pipeline

Reusable renderer for Europa Universalis 5 building templates.

This package validates tagged building YAML files and renders them into logical building, price,
advancement, localization, and icon outputs. It does not choose mod targets, grouped filenames, or
deployment paths. Concrete mod orchestrators own those decisions.

## Usage

```powershell
uv run eu5-building validate --template path\to\building.yml
uv run eu5-building preview --template path\to\building.yml
```

The normal mod workflow is through `eu5-orchestrator render`, which decides where rendered fragments
are written for a specific mod project.

## Template Shape

Templates declare a safe `tag`, a building, price, localization entries, icon metadata, and optional
advancements:

```yaml
tag: amber

building:
  key: amber_collector
  body: |
    icon = amber_collector

price:
  key: pp_amber_collector_price
  body: "{gold = 100}"

advancements:
  - key: pp_amber_collecting_advance
    body: |
      age = age_2_renaissance
      requires = renaissance_advance

localization:
  entries:
    amber_collector: Amber Collector

icon:
  source_png: assets/icons/amber_collector.png
  output_dds: amber_collector.dds
  size: 512
  prompt: Amber icon prompt.
```

## Icon Flow

Templates point to a 512x512 transparent PNG source icon. The package can convert that PNG to DDS,
but it never regenerates source images. Callers should preserve existing DDS outputs unless an
explicit refresh is requested.

Icon prompts should follow [EU5 building icon design guidance](docs/icon_design.md): simple 2D
painted style, low element count, mostly frontal composition, strong silhouette, and 85-95% canvas
fill so the icon stays readable when downscaled in-game.
