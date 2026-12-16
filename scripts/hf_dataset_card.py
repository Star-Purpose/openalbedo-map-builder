"""Write the Hugging Face dataset card and region index for OpenAlbedo Maps, and optionally push them.

    python scripts/hf_dataset_card.py                # writes data/hf/README.md and data/hf/regions.json
    python scripts/hf_dataset_card.py --push         # also uploads both (needs HF_TOKEN with write access)

The card is generated from data/map_regions.json, so it always matches what is published.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = os.environ.get("HF_DATASET_REPO", "openalbedo/openalbedo-world-map")

CONTINENTS = {
    "africa": "Africa", "antarctica": "Antarctica", "asia": "Asia", "australia-oceania": "Australia and Oceania",
    "central-america": "Central America", "europe": "Europe", "north-america": "North America",
    "russia": "Russia", "south-america": "South America",
}

# Archives that repeat data held in smaller files. Kept so nothing breaks; listed so people can skip them.
COMBINED = {
    "openalbedo-australia-oceania": "all of Australia and Oceania in one file",
    "openalbedo-central-america": "all of Central America in one file",
    "openalbedo-north-america-us-northeast": "the US Northeast states in one file",
    "openalbedo-north-america-us-pacific": "the US Pacific states in one file",
}


def continent_of(region_id: str) -> str:
    rest = region_id.removeprefix("openalbedo-")
    if rest == "eastern-zone":
        return "Asia"
    for key in sorted(CONTINENTS, key=len, reverse=True):
        if rest == key or rest.startswith(key + "-"):
            return CONTINENTS[key]
    return "Other"


def card(manifest: dict) -> str:
    regions = manifest["regions"]
    by_continent = defaultdict(list)
    for r in regions:
        by_continent[continent_of(r["id"])].append(r)
    total_gb = sum(r["size_mb"] for r in regions) / 1000

    rows = []
    for name in sorted(by_continent):
        rs = by_continent[name]
        rows.append(f"| {name} | {len(rs)} | {sum(r['size_mb'] for r in rs) / 1000:.1f} GB |")

    combined = "\n".join(f"- `{rid}.pmtiles`: {why}" for rid, why in COMBINED.items())

    return f"""---
license: odbl
pretty_name: OpenAlbedo Maps
tags:
- geospatial
- maps
- vector-tiles
- pmtiles
- openstreetmap
size_categories:
- n<1K
---

# OpenAlbedo Maps

A free vector map of the whole world, built by OpenAlbedo, a product of Star Purpose ([map builder](https://github.com/Star-Purpose/openalbedo-map-builder)).
{len(regions)} regions, {total_gb:.1f} GB, rebuilt automatically from the latest map data.

Free for everyone, including commercial use. No account and no API key.

## Use it

On a web page, with MapLibre GL JS and the PMTiles plugin:

```html
<link href="https://unpkg.com/maplibre-gl@5/dist/maplibre-gl.css" rel="stylesheet">
<script src="https://unpkg.com/maplibre-gl@5/dist/maplibre-gl.js"></script>
<script src="https://unpkg.com/pmtiles@3/dist/pmtiles.js"></script>
<div id="map" style="height:480px"></div>
<script>
  maplibregl.addProtocol("pmtiles", new pmtiles.Protocol().tile);
  const file = "https://huggingface.co/datasets/{REPO}/resolve/main/openalbedo-eastern-zone.pmtiles";
  new maplibregl.Map({{
    container: "map", center: [85.82, 20.29], zoom: 11,
    style: {{
      version: 8,
      sources: {{ map: {{ type: "vector", url: "pmtiles://" + file, attribution: "OpenAlbedo Maps · © OpenStreetMap contributors" }} }},
      layers: [
        {{ id: "land", type: "background", paint: {{ "background-color": "#f4f3ef" }} }},
        {{ id: "water", type: "fill", source: "map", "source-layer": "water", paint: {{ "fill-color": "#a8c8e6" }} }},
        {{ id: "roads", type: "line", source: "map", "source-layer": "transportation", paint: {{ "line-color": "#ffffff" }} }},
        {{ id: "buildings", type: "fill", source: "map", "source-layer": "building", paint: {{ "fill-color": "#dcd8cf" }} }},
      ],
    }},
  }});
</script>
```

Pick the region file for your place from `regions.json`. Tiles stream straight from Hugging Face,
so there is no server to run. A full styled map (labels, dark theme, search) is in the OpenAlbedo
source: `GET /api/v1/map/style.json?lon=&lat=` on any OpenAlbedo server.

To host it yourself, download any `.pmtiles` file and serve it from a web server or object storage.
It opens in QGIS and in any PMTiles viewer.

## Files

| Continent | Regions | Size |
|---|---|---|
{chr(10).join(rows)}

- `openalbedo-<continent>-<region>.pmtiles`: one region, zoom 0 to 14, OpenMapTiles schema.
- `openalbedo-buildings-<continent>-<region>.pmtiles`: building footprints for the same region
  from Overture Maps (OpenStreetMap joined with Microsoft and Google Open Buildings), one layer
  `buildings`, zoom 13 to 15, with `height` and `num_floors` where known. The map draws these
  in place of OpenStreetMap's buildings, which miss most roofs in India and much of Africa and Asia.
- `regions.json`: every region with its name, bounds, centre, zoom range, size and download URL
  (`buildings_url` when a buildings file exists).
- `region_shapes.json`: the true outline of every region, to find the right file for a point
  (bounding boxes overlap: Manhattan sits inside New Jersey's box).
- `openalbedo_geonames.db.gz`: a worldwide place-name search index (SQLite, from GeoNames).
- `places/places_<square>.db.gz`: shops, colleges, clinics, temples and other named places in
  10-degree squares (`n20e080` is 20-30° N, 80-90° E), SQLite with full-text search, from
  Overture Maps.

Some files cover an area that smaller files also cover. Skip these unless you want one big file:

{combined}

## How it stays fresh

A GitHub Action rebuilds the regions published longest ago every day and writes each one over
its old file, so links never change. The whole world is renewed about every two weeks; place
search data monthly. Buildings files are rebuilt from each monthly Overture release.
`regions.json` and this page are rewritten after every run.

## Licence and credit

The map data is under the [Open Database License (ODbL 1.0)](https://opendatacommons.org/licenses/odbl/1-0/).
When you show the map, credit:

> OpenAlbedo Maps · © OpenStreetMap contributors

With the buildings files, also credit Overture Maps Foundation (ODbL 1.0).
With the land-cover file (openalbedo-landcover.pmtiles), also credit "ESA WorldCover project 2021 /
Contains modified Copernicus Sentinel data (2021)" (CC BY 4.0).

The place-name index is from [GeoNames](https://www.geonames.org/) under CC BY 4.0. The places
squares are from [Overture Maps](https://overturemaps.org/) under CDLA Permissive 2.0.

## Maintainers

Jibitesh Kumar Mishra and Ankita Singh. Report problems on
[GitHub](https://github.com/Star-Purpose/openalbedo-map-builder/issues).
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "map_regions.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "hf"))
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()

    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(card(manifest), encoding="utf-8")
    (out / "regions.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out / 'README.md'} and {out / 'regions.json'} ({len(manifest['regions'])} regions)")

    if not a.push:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set.")
    from huggingface_hub import CommitOperationAdd, HfApi

    HfApi(token=token).create_commit(
        repo_id=REPO, repo_type="dataset", commit_message="Update dataset card and region index",
        operations=[CommitOperationAdd("README.md", str(out / "README.md")),
                    CommitOperationAdd("regions.json", str(out / "regions.json")),
                    CommitOperationAdd("region_shapes.json", str(ROOT / "data" / "map_region_shapes.json"))],
    )
    print(f"pushed to https://huggingface.co/datasets/{REPO}")


if __name__ == "__main__":
    main()
