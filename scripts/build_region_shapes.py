"""Save the true outline of every OpenAlbedo Maps region, so a point finds the right map file.

Bounding boxes overlap badly (Manhattan sits inside New Jersey's box, Dubai inside Iran's), so the
map would pick the wrong region. Geofabrik publishes the extract polygon of every region it serves;
our region files are built from those extracts, so their polygons are exactly what each file covers.

    python scripts/build_region_shapes.py          # writes data/map_region_shapes.json (~1 MB)
"""
import argparse
import json
import sys
from pathlib import Path

import requests
from shapely.geometry import mapping, shape

ROOT = Path(__file__).resolve().parents[1]
INDEX_URL = "https://download.geofabrik.de/index-v1.json"
# Regions built before the continent prefix was added to file names.
LEGACY_IDS = {"asia/india/eastern-zone": "openalbedo-eastern-zone"}


def region_id(pbf_url: str) -> str:
    # e.g. .../africa/algeria/algeria-latest.osm.pbf: the folder is the region's path.
    path = pbf_url.split("download.geofabrik.de/", 1)[1].rsplit("/", 1)[0]
    return LEGACY_IDS.get(path, "openalbedo-" + path.replace("/", "-"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "map_regions.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "map_region_shapes.json"))
    ap.add_argument("--tolerance", type=float, default=0.01, help="simplification in degrees (~1 km)")
    a = ap.parse_args()

    wanted = {r["id"] for r in json.loads(Path(a.manifest).read_text(encoding="utf-8"))["regions"]}
    index = requests.get(INDEX_URL, timeout=120)
    index.raise_for_status()

    shapes = {}
    for f in index.json()["features"]:
        pbf = (f["properties"].get("urls") or {}).get("pbf")
        if not pbf or not f.get("geometry"):
            continue
        rid = region_id(pbf)
        if rid in wanted:
            geom = shape(f["geometry"]).simplify(a.tolerance, preserve_topology=True)
            shapes[rid] = mapping(geom)

    # Rest regions (land Geofabrik serves only inside a parent extract): the outline they were cut to.
    rest = ROOT / "data" / "geofabrik_rest_regions.json"
    if rest.exists():
        for r in json.loads(rest.read_text(encoding="utf-8"))["regions"]:
            shapes["openalbedo-" + r["slug"]] = r["outline"]
    Path(a.out).write_text(json.dumps(shapes, separators=(",", ":")), encoding="utf-8")
    missing = sorted(wanted - set(shapes))
    print(f"{len(shapes)} of {len(wanted)} regions have outlines -> {a.out}")
    if missing:
        print("no outline (bounding box is used):", ", ".join(missing), file=sys.stderr)


if __name__ == "__main__":
    main()
