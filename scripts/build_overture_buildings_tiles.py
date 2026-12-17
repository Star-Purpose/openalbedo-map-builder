"""Build the Overture Maps building footprints for one map region, as a second map layer.

    python scripts/build_overture_buildings_tiles.py --region asia/india/eastern-zone
    python scripts/build_overture_buildings_tiles.py --bbox 85.75,20.22,85.90,20.35 --slug bhubaneswar-test

The base map comes from OpenStreetMap, which is missing most buildings in India and much of
Africa and Asia. Overture's building theme (ODbL) joins OpenStreetMap with Microsoft and Google
Open Buildings footprints, so it has far more of them. Roofs are what OpenAlbedo is about, so
the map draws these from zoom 13 wherever a file exists for the region.

One file per Geofabrik region, the same regions as the base map: openalbedo-buildings-<slug>.pmtiles,
with one layer, "buildings", at zooms 13 to 15 (the map overzooms past 15). Each building carries
its height and number of floors where Overture has them.

Why per region rather than 10-degree squares: the map already loads one file per region in view,
so the buildings file is found by the same id with no second index. Geofabrik already splits the
dense countries (India into six zones, the US and Germany into states, Japan into regions), which
keeps the biggest jobs within a free runner's 6 hours; 10-degree squares are empty over sea and
very full over the Ganges plain. Buildings are clipped to the region's outline by their centre,
so a building is drawn once even where region boxes overlap.

Disk: footprints are streamed from Overture straight into tippecanoe, so no GeoJSON is kept on
disk (tippecanoe's own temporary files are the only large ones). Needs the overturemaps package
and tippecanoe 2.17 or newer (for .pmtiles output). Free, no key.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import IO, Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from discover_geofabrik_regions import region_to_slug  # noqa: E402

MAP_INDEX = ROOT / "data" / "map_regions.json"
MAP_SHAPES = ROOT / "data" / "map_region_shapes.json"
OUT_DIR = ROOT / "data" / "sovereign_tiles"
PREFIX = "openalbedo-buildings-"
LAYER = "buildings"
MIN_ZOOM, MAX_ZOOM = 13, 15
ATTRIBUTION = "© OpenStreetMap contributors, Overture Maps Foundation"

BBox = Tuple[float, float, float, float]


def buildings_file_name(slug: str) -> str:
    """'asia-india-eastern-zone' -> 'openalbedo-buildings-asia-india-eastern-zone.pmtiles'."""
    slug = slug.strip().strip("-")
    if not slug or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in slug):
        raise ValueError(f"not a region slug: {slug!r}")
    return f"{PREFIX}{slug}.pmtiles"


def map_ids_for(region: str) -> List[str]:
    """Ids the base map may use for a Geofabrik region: the full slug, then the old short name."""
    ids = [f"openalbedo-{region_to_slug(region)}"]
    last = f"openalbedo-{region.strip('/').split('/')[-1]}"
    if last not in ids:
        ids.append(last)  # early files were named by the last part ("eastern-zone")
    return ids


def parse_bbox(text: str) -> BBox:
    parts = [float(v) for v in text.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise ValueError("bbox needs four numbers: west,south,east,north")
    w, s, e, n = parts
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError(f"bbox out of range or empty: {text}")
    return w, s, e, n


def region_extent(region: str, index_path: Path = MAP_INDEX,
                  shapes_path: Path = MAP_SHAPES) -> Tuple[BBox, Optional[Dict[str, Any]]]:
    """Bounding box and outline (GeoJSON geometry, or None) of a region already on the base map.

    Read from the saved map index; a region published since then is read from its file's header.
    """
    try:
        by_id = {r["id"]: r for r in json.loads(index_path.read_text(encoding="utf-8")).get("regions", [])}
    except (OSError, ValueError):
        by_id = {}
    try:
        shapes = json.loads(shapes_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        shapes = {}
    for rid in map_ids_for(region):
        if rid in by_id:
            return tuple(by_id[rid]["bounds"]), shapes.get(rid)  # type: ignore[return-value]
    for rid in map_ids_for(region):
        bounds = published_bounds(f"{rid}.pmtiles")
        if bounds is not None:
            return bounds, shapes.get(rid)
    raise SystemExit(f"{region} has no base map yet. Build its base map first, or pass --bbox.")


def header_bounds(raw: bytes) -> Optional[BBox]:
    """Bounds from a PMTiles v3 header (bytes 102 to 117), or None."""
    if len(raw) < 127 or raw[:7] != b"PMTiles" or raw[7] != 3:
        return None
    w, s, e, n = (v / 1e7 for v in struct.unpack_from("<iiii", raw, 102))
    return (w, s, e, n) if -180 <= w < e <= 180 and -90 <= s < n <= 90 else None


def published_bounds(file_name: str) -> Optional[BBox]:
    import requests

    repo = os.environ.get("HF_DATASET_REPO", "").strip() or "StarPurpose/openalbedo-world-map"
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{file_name}"
    try:
        r = requests.get(url, headers={"Range": "bytes=0-126"}, timeout=30)
    except requests.RequestException:
        return None
    return header_bounds(r.content[:127]) if r.status_code in (200, 206) else None


def to_wsl_path(p: Path) -> str:
    s = str(p).replace("\\", "/")
    if len(s) > 1 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def tippecanoe_command(out: Path, name: str, description: str, tippecanoe: str = "tippecanoe") -> List[str]:
    """Footprints from standard input into one .pmtiles file."""
    cmd = shlex.split(tippecanoe)
    in_wsl = cmd[0].lower() in ("wsl", "wsl.exe")
    # A Windows path such as D:/x is already absolute; resolve() would prefix it on Linux.
    absolute = str(out)[1:2] == ":" or out.is_absolute()
    out_arg = to_wsl_path(out if absolute else out.resolve()) if in_wsl else str(out)
    # Temporary files go where TMPDIR points (the runner's largest disk).
    temp = [] if in_wsl else ["-t", tempfile.gettempdir()]
    return cmd + temp + [
        "-o", out_arg, "--force",
        "-l", LAYER, "-Z", str(MIN_ZOOM), "-z", str(MAX_ZOOM),
        "-n", name, "-N", description, "-A", ATTRIBUTION,
        # Dense cities: at zoom 13 leave out the smallest roofs rather than fail the tile.
        "--drop-smallest-as-needed",
        "--simplification=2",
        "--no-feature-limit",
        "--quiet",
    ]


def _positive(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, 1) if f == f and f > 0 else None  # drops None, NaN and zero


def feature_line(geometry_json: str, height: Any = None, num_floors: Any = None) -> str:
    props: Dict[str, Any] = {}
    h, f = _positive(height), _positive(num_floors)
    if h is not None:
        props["height"] = h
    if f is not None:
        props["num_floors"] = int(f)
    return '{"type":"Feature","properties":' + json.dumps(props, separators=(",", ":")) + ',"geometry":' + geometry_json + "}\n"


def feature_lines(batches: Iterable[Any], outline: Optional[Dict[str, Any]] = None) -> Iterable[str]:
    """GeoJSONSeq lines from Overture record batches, kept when the building's centre is in the outline."""
    import shapely
    from shapely.geometry import shape

    area = None
    if outline is not None:
        area = shape(outline)
        shapely.prepare(area)
    for batch in batches:
        if batch.num_rows == 0:
            continue
        cols = batch.schema.names
        geoms = shapely.from_wkb(batch.column("geometry").to_pylist())
        none = [None] * batch.num_rows
        heights = batch.column("height").to_pylist() if "height" in cols else none
        floors = batch.column("num_floors").to_pylist() if "num_floors" in cols else none
        keep = [g is not None and not g.is_empty for g in geoms]
        if area is not None:
            if "bbox" in cols:
                bb = [b or {"xmin": 0.0, "xmax": 0.0, "ymin": 0.0, "ymax": 0.0} for b in batch.column("bbox").to_pylist()]
                xs = [(b["xmin"] + b["xmax"]) / 2 for b in bb]
                ys = [(b["ymin"] + b["ymax"]) / 2 for b in bb]
            else:
                pts = shapely.point_on_surface(geoms)
                xs, ys = shapely.get_x(pts), shapely.get_y(pts)
            keep = [k and bool(i) for k, i in zip(keep, shapely.contains_xy(area, xs, ys))]
        texts = shapely.to_geojson(geoms)
        for k, g, h, f in zip(keep, texts, heights, floors):
            if k:
                yield feature_line(g, h, f)


def _patiently(what: str, fn, attempts: int = 6):
    """Calls fn until it works. Overture's catalogue answers "Too Many Requests" when many
    jobs start at once, and one dropped connection fails a read; both pass if we wait."""
    for attempt in range(1, attempts + 1):
        try:
            out = fn()
            if out is not None:
                return out
            print(f"  {what}: no answer; attempt {attempt} of {attempts}", flush=True)
        except Exception as exc:  # the library wraps HTTP 429 and network errors in plain Exception
            print(f"  {what} failed ({exc}); attempt {attempt} of {attempts}", flush=True)
        if attempt < attempts:
            time.sleep(min(300, 20 * 2 ** (attempt - 1)) + random.uniform(0, 15))
    raise SystemExit(f"{what} did not work after {attempts} tries. The next run tries again.")


def overture_batches(bbox: BBox, release: Optional[str] = None):
    from overturemaps import core

    # Opening the dataset reads hundreds of file headers from cloud storage.
    return _patiently("opening Overture", lambda: core.record_batch_reader("building", bbox, release=release))


def write_lines(lines: Iterable[str], sink: IO[str]) -> int:
    n = 0
    for line in lines:
        sink.write(line)
        n += 1
        if n % 1_000_000 == 0:
            print(f"  {n:,} buildings", flush=True)
    return n


def build(slug: str, bbox: BBox, outline: Optional[Dict[str, Any]], out_dir: Path, tippecanoe: str = "tippecanoe",
          geojson: Optional[Path] = None, release: Optional[str] = None) -> Tuple[Optional[Path], int]:
    """Returns (the .pmtiles path, or None when only GeoJSON was asked for or there are no buildings; count)."""
    from overturemaps import core

    release = release or _patiently("finding Overture's latest release", core.get_latest_release)
    out = Path(out_dir) / buildings_file_name(slug)
    started = time.time()
    print(f"{slug}: reading Overture {release} buildings in {bbox}", flush=True)
    lines = feature_lines(overture_batches(bbox, release), outline)
    if geojson is not None:
        geojson.parent.mkdir(parents=True, exist_ok=True)
        with open(geojson, "w", encoding="utf-8", newline="\n") as fh:
            n = write_lines(lines, fh)
        print(f"{slug}: {n:,} buildings to {geojson} in {time.time() - started:.0f}s", flush=True)
        return None, n

    out.parent.mkdir(parents=True, exist_ok=True)
    # The build date makes every build a new file, so an unchanged Overture release still counts
    # as refreshed and the planner moves on to the next oldest region.
    desc = f"Overture Maps buildings, release {release}, built {time.strftime('%Y-%m-%d', time.gmtime())}"
    cmd = tippecanoe_command(out, f"OpenAlbedo buildings {slug}", desc, tippecanoe)
    if shutil.which(cmd[0]) is None:
        raise SystemExit(f"{cmd[0]} not found. Install tippecanoe 2.17 or newer, or use --geojson-only.")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    sink = io.TextIOWrapper(proc.stdin, encoding="utf-8", newline="\n")
    try:
        n = write_lines(lines, sink)
    finally:
        sink.close()
    code = proc.wait()
    if n == 0:
        # tippecanoe stops with an error when it is given nothing; that is not a failure here
        # (an uninhabited reef). An empty file is published, so the region counts as done and the
        # daily planner does not pick it first again every day.
        write_empty(out, bbox, f"OpenAlbedo buildings {slug}", desc)
        print(f"{slug}: no buildings in this region; empty file {out}", flush=True)
        return out, 0
    if code != 0:
        raise SystemExit(f"tippecanoe stopped with code {code}")
    print(f"{slug}: {n:,} buildings, {out.stat().st_size / 1e6:.1f} MB, {time.time() - started:.0f}s -> {out}", flush=True)
    return out, n


def write_empty(out: Path, bbox: BBox, name: str, description: str) -> None:
    """A valid buildings file with no buildings: one blank square at MIN_ZOOM in the middle."""
    import gzip

    from pmtiles.tile import Compression, TileType, zxy_to_tileid
    from pmtiles.writer import Writer

    w, s, e, n = bbox
    lon, lat = (w + e) / 2, (s + n) / 2
    z = MIN_ZOOM
    x = int((lon + 180.0) / 360.0 * 2 ** z)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * 2 ** z)
    e7 = lambda v: int(round(v * 1e7))  # noqa: E731
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        writer = Writer(fh)
        writer.write_tile(zxy_to_tileid(z, x, y), gzip.compress(b""))
        writer.finalize({"tile_type": TileType.MVT, "tile_compression": Compression.GZIP,
                         "min_lon_e7": e7(w), "min_lat_e7": e7(s), "max_lon_e7": e7(e), "max_lat_e7": e7(n),
                         "center_zoom": z, "center_lon_e7": e7(lon), "center_lat_e7": e7(lat)},
                        {"name": name, "description": description, "attribution": ATTRIBUTION,
                         "vector_layers": [{"id": LAYER, "fields": {}, "minzoom": MIN_ZOOM, "maxzoom": MAX_ZOOM}]})


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--region", help="Geofabrik path already on the base map, for example asia/india/eastern-zone")
    where.add_argument("--bbox", help="west,south,east,north (needs --slug)")
    ap.add_argument("--slug", help="name for a --bbox build, for example bhubaneswar-test")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--release", default=None, help="Overture release (default: the latest)")
    ap.add_argument("--tippecanoe", default=os.environ.get("TIPPECANOE", "tippecanoe"),
                    help='tippecanoe command; on Windows for example "wsl /home/me/bin/tippecanoe"')
    ap.add_argument("--geojson-only", metavar="PATH", help="write GeoJSONSeq here and stop (no tippecanoe)")
    a = ap.parse_args(argv)

    if a.region:
        slug = region_to_slug(a.region)
        bbox, outline = region_extent(a.region)
    else:
        if not a.slug:
            ap.error("--bbox needs --slug")
        slug, bbox, outline = a.slug, parse_bbox(a.bbox), None
    buildings_file_name(slug)  # fails early on a bad name
    build(slug, bbox, outline, Path(a.out_dir), a.tippecanoe, Path(a.geojson_only) if a.geojson_only else None, a.release)


if __name__ == "__main__":
    main()
