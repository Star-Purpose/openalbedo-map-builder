"""Land cover for the whole world, so the map is never blank where OpenStreetMap has nothing.

In much of the Sahara, the Sahel, inner Australia or Siberia, OpenStreetMap has a road or two
and no land use at all: our map showed plain white there. ESA WorldCover 2021 (10 m, from
Sentinel-1 and -2, CC BY 4.0) says for every spot on land whether it is trees, shrubs, grass,
crops, built-up, bare sand or rock, snow, wetland, mangroves or moss.

Each of its 2,651 squares of 3 by 3 degrees is read from its smallest stored copy at about
550 m a pixel (only those bytes are downloaded, not the 10 m file), patches under SIEVE pixels
are merged into their neighbours, and the classes are turned into polygons. tippecanoe makes
one file, openalbedo-landcover.pmtiles, layer "landcover_esa" with a "class" field, zooms 0 to
MAX_ZOOM; the map draws it under everything else and enlarges it above that zoom. Water is left
out (OpenStreetMap's water and the ocean polygons are better).

    python scripts/build_worldcover_tiles.py                       # whole world (on a runner)
    python scripts/build_worldcover_tiles.py --tiles N24E012 --geojson-only lc.geojsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://esa-worldcover.s3.amazonaws.com/v200/2021"
GRID_URL = f"{BASE}/esa_worldcover_grid.geojson"
TILE_URL = BASE + "/map/ESA_WorldCover_10m_2021_v200_{name}_Map.tif"
OUT_FILE = "openalbedo-landcover.pmtiles"
LAYER = "landcover_esa"
PIXELS = 600      # per 3-degree square: about 550 m a pixel
SIEVE = 16        # patches smaller than this many pixels (about 5 km2) join their neighbours
MAX_ZOOM = 9
ATTRIBUTION = "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021), CC BY 4.0"

# WorldCover class value -> our class name. 80 (permanent water) is left out.
CLASSES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare",
           70: "snow", 90: "wetland", 95: "mangrove", 100: "moss"}

GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
            "GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "2", "VSI_CACHE": "FALSE"}


def tile_names(grid: Dict[str, Any]) -> List[str]:
    """'N24E012', ... from WorldCover's grid file."""
    return sorted(str(f["properties"]["ll_tile"]) for f in grid.get("features", []))


def read_classes(name: str, pixels: int = PIXELS):
    """The square's classes at `pixels` x `pixels` (most common class per pixel) and its transform."""
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(TILE_URL.format(name=name)) as src:
            data = src.read(1, out_shape=(pixels, pixels), resampling=Resampling.mode)
            transform = src.transform * src.transform.scale(src.width / pixels, src.height / pixels)
    return data, transform


def polygons(data, transform, sieve: int = SIEVE) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """(class name, GeoJSON geometry) for every patch of one class, simplified by half a pixel."""
    from rasterio import features
    from shapely.geometry import mapping, shape

    if sieve > 1:
        data = features.sieve(data, size=sieve)
    tolerance = abs(transform.a) / 2
    for geom, value in features.shapes(data, transform=transform):
        name = CLASSES.get(int(value))
        if name is None:
            continue
        g = shape(geom).simplify(tolerance, preserve_topology=True)
        if not g.is_empty:
            yield name, mapping(g)


def feature_line(name: str, geometry: Dict[str, Any]) -> str:
    def rounded(c):
        return [round(c[0], 5), round(c[1], 5)] if isinstance(c[0], (int, float)) else [rounded(x) for x in c]

    geometry = {"type": geometry["type"], "coordinates": rounded(geometry["coordinates"])}
    return json.dumps({"type": "Feature", "properties": {"class": name}, "geometry": geometry},
                      separators=(",", ":"))


def square_lines(name: str, pixels: int = PIXELS, sieve: int = SIEVE, attempts: int = 4) -> Optional[List[str]]:
    """All feature lines of one square (empty for open water); None if it cannot be read after a few tries."""
    for attempt in range(attempts):
        try:
            data, transform = read_classes(name, pixels)
            return [feature_line(n, g) for n, g in polygons(data, transform, sieve)]
        except Exception as exc:  # network: try again, then give up on this square only
            if attempt == attempts - 1:
                print(f"  {name}: not read ({type(exc).__name__}: {exc})"[:200], file=sys.stderr)
            else:
                time.sleep(5 * (attempt + 1))
    return None


def tippecanoe_command(out: Path, src: Path, tippecanoe: str = "tippecanoe") -> List[str]:
    return [tippecanoe, "-o", str(out), "--force", "-l", LAYER, "-Z0", f"-z{MAX_ZOOM}",
            "-n", "OpenAlbedo land cover", "-N", "ESA WorldCover 2021 classes, for land OpenStreetMap leaves empty",
            "--attribution", ATTRIBUTION, "--read-parallel", "--detect-shared-borders",
            "--coalesce-densest-as-needed", "--simplification=4", "--no-tile-stats", str(src)]


def build(names: Sequence[str], out_dir: Path, workers: int = 16, geojson_only: Optional[Path] = None,
          tippecanoe: str = "tippecanoe") -> Optional[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines_path = geojson_only or out_dir / "landcover.geojsonl"
    started, count, failed = time.time(), 0, 0
    with open(lines_path, "w", encoding="utf-8") as sink, ThreadPoolExecutor(max_workers=workers) as pool:
        for i, lines in enumerate(pool.map(square_lines, names), 1):
            failed += lines is None
            for line in lines or []:
                sink.write(line + "\n")
            count += len(lines)
            if i % 100 == 0 or i == len(names):
                print(f"  {i}/{len(names)} squares, {count:,} patches, {time.time() - started:.0f} s", flush=True)
    print(f"{count:,} patches from {len(names) - failed} of {len(names)} squares -> {lines_path}")
    if failed > max(5, len(names) // 50):
        raise SystemExit(f"{failed} squares could not be read; not publishing a map with holes.")
    if geojson_only:
        return None
    out = out_dir / OUT_FILE
    subprocess.run(tippecanoe_command(out, lines_path, tippecanoe), check=True)
    lines_path.unlink(missing_ok=True)
    print(f"[DONE] {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", help="comma-separated WorldCover squares (e.g. N24E012); default: the whole world")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "sovereign_tiles"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--geojson-only", help="write the polygons here (GeoJSON lines) and stop")
    ap.add_argument("--tippecanoe", default=os.environ.get("TIPPECANOE", "tippecanoe"))
    a = ap.parse_args(argv)
    if a.tiles:
        names = [t.strip() for t in a.tiles.split(",") if t.strip()]
    else:
        import requests

        names = tile_names(requests.get(GRID_URL, timeout=120).json())
    print(f"ESA WorldCover: {len(names)} squares at {PIXELS} px each")
    build(names, Path(a.out_dir), a.workers, Path(a.geojson_only) if a.geojson_only else None, a.tippecanoe)


if __name__ == "__main__":
    main()
