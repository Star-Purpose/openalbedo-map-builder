"""
OpenAlbedo Maps: a free world vector map built from OpenStreetMap.

The GitHub Action ``expand_world_map.yml`` compiles one PMTiles archive per
Geofabrik region every day with Planetiler (OpenMapTiles schema) and publishes it
to a public Hugging Face dataset. This module keeps a small index of those
archives (id, URL, bounds, zoom range, size) so a browser or an app can find the
archive for any place and read it straight from the CDN with HTTP range requests.
Map squares are never proxied through our servers, so the map costs nothing to serve; only
each archive's small index (header and directories) is kept and served by us, see
``pmtiles_index``, so a square costs one read at Hugging Face instead of four.

Bounds come from each archive's 127-byte PMTiles v3 header.

Buildings: OpenStreetMap misses most buildings in India and much of Africa and Asia, so a
second file per region, ``openalbedo-buildings-<slug>.pmtiles``, holds Overture Maps building
footprints (OpenStreetMap joined with Microsoft and Google Open Buildings; ODbL). It is built by
``scripts/build_overture_buildings_tiles.py``. Where a region has one, the index gives its
``buildings_url`` and the style draws buildings from it from zoom 13 instead of from the base map.
"""

from __future__ import annotations

import json
import math
import logging
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple, Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

HF_DATASET_REPO = os.environ.get(
    "OPENALBEDO_HF_DATASET_REPO", os.environ.get("HF_DATASET_REPO", "StarPurpose/openalbedo-world-map")
).strip()
MANIFEST_PATH = Path(__file__).resolve().parents[2] / "data" / "map_regions.json"
MANIFEST_MAX_AGE_S = 24 * 3600
HEADER_BYTES = 127
OVERVIEW_FILE = "openalbedo-world-overview.pmtiles"  # the whole world up to zoom 8 (scripts/build_world_overview.py)
LANDCOVER_FILE = "openalbedo-landcover.pmtiles"  # ESA WorldCover classes, zooms 0-9 (scripts/build_worldcover_tiles.py)
LANDCOVER_LAYER = "landcover_esa"
LANDCOVER_CREDIT = "ESA WorldCover 2021 (CC BY 4.0)"
BUILDINGS_PREFIX = "openalbedo-buildings-"
BUILDINGS_LAYER = "buildings"  # the one layer in a buildings file
ROADS_PREFIX = "openalbedo-roads-"  # road network for directions (scripts/build_road_graph.py)
LOCAL_TILES_DIR = MANIFEST_PATH.parent / "sovereign_tiles"
CREDIT = "OpenAlbedo Maps · © OpenStreetMap contributors"
CREDIT_WITH_BUILDINGS = "OpenAlbedo Maps · © OpenStreetMap contributors · Overture Maps Foundation"
# Base map files named before the continent prefix: region id -> full slug of its buildings file.
_LEGACY_BUILDINGS_SLUG = {"openalbedo-eastern-zone": "asia-india-eastern-zone"}
_LOCK = threading.Lock()
_MEMO: Dict[str, Any] = {"manifest": None, "loaded_at": 0.0}


def archive_url(path: str, repo: str = HF_DATASET_REPO) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def parse_pmtiles_header(raw: bytes) -> Optional[Dict[str, Any]]:
    """Reads zoom range, bounds and centre from a PMTiles v3 header."""
    if len(raw) < HEADER_BYTES or raw[:7] != b"PMTiles" or raw[7] != 3:
        return None
    min_zoom, max_zoom = raw[100], raw[101]
    min_lon, min_lat, max_lon, max_lat = (v / 1e7 for v in struct.unpack_from("<iiii", raw, 102))
    center_zoom = raw[118]
    c_lon, c_lat = (v / 1e7 for v in struct.unpack_from("<ii", raw, 119))
    if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
        return None
    return {
        "minzoom": int(min_zoom),
        "maxzoom": int(max_zoom),
        "bounds": [round(min_lon, 5), round(min_lat, 5), round(max_lon, 5), round(max_lat, 5)],
        "center": [round(c_lon, 5), round(c_lat, 5), int(center_zoom)],
    }


def is_buildings_file(path: str) -> bool:
    return Path(path).name.startswith(BUILDINGS_PREFIX)


def buildings_file_for(region_id: str) -> str:
    """'openalbedo-europe-malta' -> 'openalbedo-buildings-europe-malta.pmtiles'."""
    slug = _LEGACY_BUILDINGS_SLUG.get(region_id) or (
        region_id[len("openalbedo-"):] if region_id.startswith("openalbedo-") else region_id)
    return f"{BUILDINGS_PREFIX}{slug}.pmtiles"


def roads_file_for(region_id: str) -> str:
    """'openalbedo-europe-malta' -> 'openalbedo-roads-europe-malta.bin'."""
    return buildings_file_for(region_id).replace(BUILDINGS_PREFIX, ROADS_PREFIX, 1).replace(".pmtiles", ".bin")


NAMES_PREFIX = "openalbedo-names-"  # OpenStreetMap names for search (scripts/build_osm_names.py)


def names_file_for(region_id: str) -> str:
    """'openalbedo-europe-malta' -> 'openalbedo-names-europe-malta.db.gz'."""
    return buildings_file_for(region_id).replace(BUILDINGS_PREFIX, NAMES_PREFIX, 1).replace(".pmtiles", ".db.gz")


def _region_name(path: str) -> str:
    slug = Path(path).name[len("openalbedo-"):-len(".pmtiles")] if path.startswith("openalbedo-") else Path(path).stem
    parts = slug.split("-")
    if len(parts) > 1 and parts[-1] == "rest":
        # Land only a parent extract holds ("central-america-rest"): named after the parent.
        parent = "-".join(parts[:-1])
        return "Rest of " + (dict(_CONTINENTS).get(parent) or _region_name(f"openalbedo-{parent}.pmtiles"))
    continents = {"africa", "asia", "europe", "australia", "russia"}
    if parts and parts[0] in continents:
        parts = parts[1:]
    elif len(parts) > 1 and parts[0] in {"north", "south", "central"} and parts[1] == "america":
        parts = parts[2:]
    return " ".join(p.capitalize() for p in parts) or slug


_CONTINENTS = [
    ("north-america", "North America"), ("south-america", "South America"), ("central-america", "Central America"),
    ("africa", "Africa"), ("asia", "Asia"), ("europe", "Europe"), ("australia-oceania", "Australia & Oceania"),
    ("russia", "Russia"), ("antarctica", "Antarctica"),
]


def continent_of(region_id: str) -> str:
    slug = region_id[len("openalbedo-"):] if region_id.startswith("openalbedo-") else region_id
    for prefix, label in _CONTINENTS:
        if slug.startswith(prefix):
            return label
    return "Other"


def _local_buildings() -> Dict[str, str]:
    """Buildings and road files on this server (data/sovereign_tiles), name -> /tiles/ URL. Self-hosting and testing."""
    try:
        files = list(LOCAL_TILES_DIR.glob(f"{BUILDINGS_PREFIX}*.pmtiles")) + list(LOCAL_TILES_DIR.glob(f"{ROADS_PREFIX}*.bin"))
        return {f.name: f"/tiles/{f.name}" for f in files}
    except OSError:
        return {}


def with_public_fields(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Adds continent and download URL to each region (works on older saved indexes too).

    A buildings file on this server is used for a region the published index has none for.
    """
    local = _local_buildings()
    boxes = _wide_region_boxes()
    cells = region_cells()
    overview = manifest.get("overview")
    if not overview and (LOCAL_TILES_DIR / OVERVIEW_FILE).exists():
        # Built on this server and not published yet (scripts/build_world_overview.py).
        overview = {"url": f"/tiles/{OVERVIEW_FILE}", "maxzoom": 8}
    landcover = manifest.get("landcover")
    if not landcover and (LOCAL_TILES_DIR / LANDCOVER_FILE).exists():
        landcover = {"url": f"/tiles/{LANDCOVER_FILE}", "maxzoom": 9}
    regions = []
    for r in manifest.get("regions", []):
        extra: Dict[str, Any] = {"continent": continent_of(r["id"]), "download_url": f"/api/v1/map/regions/{r['id']}/download"}
        if not r.get("buildings_url") and buildings_file_for(r["id"]) in local:
            extra["buildings_url"] = local[buildings_file_for(r["id"])]
        if not r.get("roads_url") and roads_file_for(r["id"]) in local:
            extra["roads_url"] = local[roads_file_for(r["id"])]
        if r["bounds"][2] - r["bounds"][0] > 300 and r["id"] in boxes:
            extra["boxes"] = boxes[r["id"]]
        if r["id"] in cells:
            extra["cells"] = cells[r["id"]]
        regions.append({**r, **extra})
    return {**manifest, "overview": overview, "landcover": landcover, "cell_zoom": CELL_Z, "regions": regions}


def find_region(manifest: Dict[str, Any], region_id: str) -> Optional[Dict[str, Any]]:
    for r in manifest.get("regions", []):
        if r["id"] == region_id:
            return r
    return None


def list_dataset(repo: str = HF_DATASET_REPO, sess: Optional[requests.Session] = None,
                 timeout: float = 15.0, headers: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """Every file of the dataset. Hugging Face lists 1000 files per page and gives the next page in
    the Link header; the dataset has more than 1000 files (regions, roads, buildings, names)."""
    sess = sess or requests.Session()
    url: Optional[str] = f"https://huggingface.co/api/datasets/{repo}/tree/main"
    out: List[Dict[str, Any]] = []
    for _ in range(100):   # 100,000 files at most
        if not url:
            break
        r = sess.get(url, headers=headers or {}, timeout=timeout)
        r.raise_for_status()
        out += [f for f in r.json() if isinstance(f, dict)]
        url = (getattr(r, "links", None) or {}).get("next", {}).get("url")
    return out


HEADER_TRIES = 6


def _read_header(sess: requests.Session, url: str, timeout: float) -> Optional[Dict[str, Any]]:
    """The archive header of one region. The file host answers 429 (too many requests) or 503 to
    hundreds of reads in a row; it is asked again after a wait, so a busy host does not drop regions
    from the index."""
    for i in range(HEADER_TRIES):
        try:
            r = sess.get(url, headers={"Range": f"bytes=0-{HEADER_BYTES - 1}"}, timeout=timeout)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code in (200, 206):
            return parse_pmtiles_header(r.content[:HEADER_BYTES])
        if r is not None and r.status_code not in (429, 500, 502, 503, 504):
            return None
        if i + 1 < HEADER_TRIES:
            try:
                after = float((r.headers or {}).get("Retry-After", 0)) if r is not None else 0.0
            except (TypeError, ValueError):
                after = 0.0
            time.sleep(min(60.0, after if after > 0 else 2.0 ** i))
    return None


# A new index with fewer regions than this share of the old one is taken for a failed read of the
# dataset (the file host was busy, the network dropped) and not used: the old index stays.
KEEP_IF_BELOW = 0.9


def build_manifest(repo: str = HF_DATASET_REPO, workers: int = 24, timeout: float = 15.0) -> Dict[str, Any]:
    """Lists the dataset and reads every archive header. Takes about a minute."""
    sess = requests.Session()
    every = list_dataset(repo, sess=sess, timeout=timeout)
    roads = {Path(str(f.get("path", ""))).name: f for f in every if Path(str(f.get("path", ""))).name.startswith(ROADS_PREFIX)}
    files = [f for f in every if str(f.get("path", "")).endswith(".pmtiles")]
    buildings = {Path(f["path"]).name: f for f in files if is_buildings_file(f["path"])}
    overview_file = next((f for f in files if Path(f["path"]).name == OVERVIEW_FILE), None)
    landcover_file = next((f for f in files if Path(f["path"]).name == LANDCOVER_FILE), None)
    files = [f for f in files if not is_buildings_file(f["path"])
             and Path(f["path"]).name not in (OVERVIEW_FILE, LANDCOVER_FILE)]

    def _one(f: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path = f["path"]
        head = _read_header(sess, archive_url(path, repo), timeout)
        if head is None:
            return None
        region = {
            "id": Path(path).stem,
            "name": _region_name(path),
            "url": archive_url(path, repo),
            "size_mb": round(float(f.get("size", 0)) / 1e6, 1),
            **head,
        }
        b = buildings.get(buildings_file_for(region["id"]))
        if b is not None:
            region["buildings_url"] = archive_url(b["path"], repo)
            region["buildings_size_mb"] = round(float(b.get("size", 0)) / 1e6, 1)
        rd = roads.get(roads_file_for(region["id"]))
        if rd is not None:
            region["roads_url"] = archive_url(rd["path"], repo)
            region["roads_size_mb"] = round(float(rd.get("size", 0)) / 1e6, 1)
        return region

    with ThreadPoolExecutor(max_workers=workers) as pool:
        regions = [r for r in pool.map(_one, files) if r is not None]
    regions.sort(key=lambda r: r["id"])
    overview = None
    if overview_file is not None:
        head = _one(overview_file)
        if head is not None:
            overview = {k: head[k] for k in ("url", "size_mb", "minzoom", "maxzoom")}
    landcover = None
    if landcover_file is not None:
        head = _one(landcover_file)
        if head is not None:
            landcover = {k: head[k] for k in ("url", "size_mb", "minzoom", "maxzoom")}
    return {
        "overview": overview,
        "landcover": landcover,
        "name": "OpenAlbedo Maps",
        "licence": "ODbL 1.0, © OpenStreetMap contributors; buildings © Overture Maps Foundation; land cover © ESA WorldCover 2021 (CC BY 4.0)",
        "schema": "OpenMapTiles (Planetiler); buildings: Overture Maps, layer 'buildings'",
        "source": f"https://huggingface.co/datasets/{repo}",
        "updated_at": int(time.time()),
        "region_count": len(regions),
        "buildings_count": sum(1 for r in regions if r.get("buildings_url")),
        "roads_count": sum(1 for r in regions if r.get("roads_url")),
        "total_size_gb": round(sum(r["size_mb"] + r.get("buildings_size_mb", 0) + r.get("roads_size_mb", 0)
                                   for r in regions) / 1000.0, 1),
        "regions": regions,
    }


def get_manifest(refresh: bool = False) -> Dict[str, Any]:
    """Cached index: memory, then disk (refreshed daily in the background), then a live build."""
    now = time.time()
    with _LOCK:
        memo = _MEMO["manifest"]
        if memo is not None and not refresh and now - _MEMO["loaded_at"] < 600:
            return memo
    manifest = None
    if MANIFEST_PATH.exists() and not refresh:
        try:
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = None
    stale = manifest is None or now - float(manifest.get("updated_at", 0)) > MANIFEST_MAX_AGE_S
    if refresh:
        manifest = _rebuild()
    elif manifest is None:
        # First run on a new server: build in the background and answer now.
        threading.Thread(target=_rebuild, daemon=True).start()
        return {"name": "OpenAlbedo Maps", "regions": [], "region_count": 0, "updated_at": 0, "building": True}
    elif stale:
        threading.Thread(target=_rebuild, daemon=True).start()
    with _LOCK:
        _MEMO["manifest"] = manifest
        _MEMO["loaded_at"] = now
    return manifest


_REBUILD_LOCK = threading.Lock()


def _rebuild() -> Dict[str, Any]:
    if not _REBUILD_LOCK.acquire(blocking=False):
        # Someone else is rebuilding; serve what is on disk (or an empty index).
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"name": "OpenAlbedo Maps", "regions": [], "region_count": 0, "updated_at": 0}
    try:
        manifest = build_manifest()
        try:
            old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = None
        if old and len(manifest["regions"]) < KEEP_IF_BELOW * len(old.get("regions") or []):
            logger.warning("World map index rebuild found %d regions, the old index has %d: keeping the old one.",
                           len(manifest["regions"]), len(old["regions"]))
            return old
        if manifest["regions"]:
            MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = MANIFEST_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
            tmp.replace(MANIFEST_PATH)
            with _LOCK:
                _MEMO["manifest"] = manifest
                _MEMO["loaded_at"] = time.time()
        return manifest
    except Exception as exc:  # network down: keep serving the old index
        logger.warning("World map index rebuild failed: %s", exc)
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"name": "OpenAlbedo Maps", "regions": [], "region_count": 0, "updated_at": 0}
    finally:
        _REBUILD_LOCK.release()


SHAPES_PATH = MANIFEST_PATH.with_name("map_region_shapes.json")
_SHAPES: Optional[Dict[str, Any]] = None


def _region_shapes() -> Dict[str, Any]:
    """True region outlines (scripts/build_region_shapes.py), loaded once. Empty if the file is missing."""
    global _SHAPES
    if _SHAPES is None:
        try:
            from shapely.geometry import shape
            from shapely.prepared import prep
            raw = json.loads(SHAPES_PATH.read_text(encoding="utf-8"))
            _SHAPES = {rid: prep(shape(g)) for rid, g in raw.items()}
        except (OSError, ValueError, ImportError) as exc:
            logger.warning("Region outlines unavailable, using bounding boxes: %s", exc)
            _SHAPES = {}
    return _SHAPES


_BOXES: Optional[Dict[str, List[List[float]]]] = None


def _wide_region_boxes() -> Dict[str, List[List[float]]]:
    """Regions that cross the 180th meridian (Alaska, Fiji, Russia's Far East) have a bounding
    box as wide as the world. For those, one box per part of the outline, so a map knows
    where they really are."""
    global _BOXES
    if _BOXES is None:
        _BOXES = {}
        try:
            raw = json.loads(SHAPES_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return _BOXES
        for rid, g in raw.items():
            polys = g["coordinates"] if g.get("type") == "MultiPolygon" else [g.get("coordinates", [])]
            parts = []
            for poly in polys:
                ring = poly[0] if poly else []
                if ring:
                    xs, ys = [pt[0] for pt in ring], [pt[1] for pt in ring]
                    parts.append([min(xs), min(ys), max(xs), max(ys)])
            if parts and max(b[2] for b in parts) - min(b[0] for b in parts) > 300:
                _BOXES[rid] = parts
    return _BOXES


CELL_Z = 7   # the grid of region_cells: squares of about 300 km
_CELLS: Optional[Dict[str, List[int]]] = None


def region_cells() -> Dict[str, List[int]]:
    """For each region, the zoom-7 map squares its true outline touches (x * 128 + y).

    A map square at a region border lies inside the bounding boxes of several regions, most of
    which have nothing there. With these cells the map reads only the files that do, which
    matters because a square waits for every file it reads (see openalbedo-maps.js)."""
    global _CELLS
    if _CELLS is None:
        _CELLS = {}
        try:
            from shapely.geometry import box, shape
            from shapely.prepared import prep
            raw = json.loads(SHAPES_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError, ImportError):
            return _CELLS
        n = 2 ** CELL_Z

        def lat(j: int) -> float:
            return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * j / n))))

        def row(la: float) -> int:
            la = max(-85.0, min(85.0, la))
            return min(n - 1, int((1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n))

        for rid, g in raw.items():
            try:
                outline = shape(g)
            except Exception:
                continue
            cells = set()
            for part in getattr(outline, "geoms", [outline]):
                w, so, e, no = part.bounds
                pp = prep(part)
                for x in range(int((w + 180) / 360 * n), min(n - 1, int((e + 180) / 360 * n)) + 1):
                    for y in range(row(no), row(so) + 1):
                        if pp.intersects(box(x / n * 360 - 180, lat(y + 1), (x + 1) / n * 360 - 180, lat(y))):
                            cells.add(x * n + y)
            _CELLS[rid] = sorted(cells)
    return _CELLS


def regions_at(manifest: Dict[str, Any], lon: float, lat: float) -> List[Dict[str, Any]]:
    """Archives that cover the point, smallest (most detailed) first.

    Bounding boxes overlap (Manhattan is inside New Jersey's box), so a region with a known
    outline must actually contain the point; the box is only a quick first filter.
    """
    shapes = _region_shapes()
    point = None
    hits = []
    for r in manifest.get("regions", []):
        b = r["bounds"]
        if not (b[0] <= lon <= b[2] and b[1] <= lat <= b[3]):
            continue
        outline = shapes.get(r["id"])
        if outline is not None:
            if point is None:
                from shapely.geometry import Point
                point = Point(lon, lat)
            if not outline.contains(point):
                continue
        hits.append(r)
    hits.sort(key=lambda r: (r["bounds"][2] - r["bounds"][0]) * (r["bounds"][3] - r["bounds"][1]))
    return hits


# Free icon sprite (OpenFreeMap, OpenMapTiles icon names). Icons only; our tiles carry the data.
SPRITE = "https://tiles.openfreemap.org/sprites/ofm_f384/ofm"


# Building height in metres: Overture's height, or 3 m a floor, or OpenMapTiles' render_height, or 6 m.
BUILDING_HEIGHT = ["case",
                   ["has", "height"], ["to-number", ["get", "height"], 6],
                   ["has", "num_floors"], ["*", 3, ["to-number", ["get", "num_floors"], 2]],
                   ["has", "render_height"], ["to-number", ["get", "render_height"], 6],
                   6]


# Land cover under everything (ESA WorldCover): soft colours a little darker than the land, so
# the desert, the forest and the fields read at a glance where OpenStreetMap drew nothing.
LANDCOVER_COLORS = {
    "light": {"tree": "#cfe3bf", "shrub": "#e2e6c4", "grass": "#e4ecc8", "crop": "#efe9cf", "built": "#e6e1dc",
              "bare": "#f1e6cf", "snow": "#fbfdff", "wetland": "#d3e6dd", "mangrove": "#c4dcc2", "moss": "#e1e7d6"},
    "dark": {"tree": "#1b241c", "shrub": "#1f221c", "grass": "#1e231d", "crop": "#22211c", "built": "#212024",
             "bare": "#24211c", "snow": "#2a2c30", "wetland": "#1a2322", "mangrove": "#19221b", "moss": "#1f221f"},
}


def landcover_layers(source: str, theme: str = "light") -> List[Dict[str, Any]]:
    """Fill layers for the land-cover file (LANDCOVER_FILE), to go right above the background.

    Its squares stop at zoom 9; MapLibre enlarges them above that. From zoom 12 they fade, as
    OpenStreetMap's own land use, parks and buildings take over where there are any."""
    colors = LANDCOVER_COLORS.get(theme, LANDCOVER_COLORS["light"])
    match: List[Any] = ["match", ["get", "class"]]
    for name, color in colors.items():
        match += [name, color]
    match.append("rgba(0,0,0,0)")
    return [{"id": f"{source}-landcover-esa", "type": "fill", "source": source, "source-layer": LANDCOVER_LAYER,
             "paint": {"fill-color": match, "fill-antialias": False,
                       "fill-opacity": ["interpolate", ["linear"], ["zoom"], 11, 1, 15, 0.45]}}]


def style_layers(source: str, theme: str = "light", buildings_source: Optional[str] = None) -> List[Dict[str, Any]]:
    """OpenMapTiles-schema layers for one archive source (used by the style and the web page).

    With ``buildings_source`` (a region's Overture buildings file) buildings come from that file
    from zoom 13; the base map's own, sparser OpenStreetMap buildings are not drawn.

    The look follows what people know from everyday street maps: every road has an outline so
    it stands out from the buildings, roads get wider and brighter the more important they are,
    national roads carry a number badge, neighbourhood names are shown in small grey capitals,
    and place icons and names are coloured by kind (health red, food orange, shops blue,
    parks green).
    """
    dark = theme == "dark"
    bsrc = ({"source": buildings_source, "source-layer": BUILDINGS_LAYER} if buildings_source
            else {"source": source, "source-layer": "building"})
    # Light is a full-colour general map. Dark is neutral grey, for heat overlays and night use.
    c = {
        "water": "#1b2a36" if dark else "#a9d3f5",
        "park": "#1a261c" if dark else "#c9e8bd",
        "wood": "#18241a" if dark else "#bfe0ae",
        "residential": "#1a1b1e" if dark else "#f1efe9",
        "commercial": "#211f1f" if dark else "#f7ebe4",
        "industrial": "#1f1f22" if dark else "#ecebf0",
        "civic": "#2a1e21" if dark else "#fbe1e1",
        "school": "#22211b" if dark else "#f6efd9",
        "sand": "#22211c" if dark else "#f4ecd2",
        "building": "#2a2b2f" if dark else "#e2dcd2",
        "building_line": "#36373c" if dark else "#cdc4b6",
        "motorway": "#7a6a45" if dark else "#f7bd52",
        "motorway_case": "#26272b" if dark else "#d9962c",
        "trunk": "#6a5d42" if dark else "#fbd06f",
        "trunk_case": "#26272b" if dark else "#dfa947",
        "primary": "#55524a" if dark else "#fde9a3",
        "primary_case": "#26272b" if dark else "#dcc070",
        "street": "#3a3b40" if dark else "#ffffff",
        "street_case": "#222326" if dark else "#d6cfc2",
        "path": "#4a4b50" if dark else "#c4b9a8",
        "rail": "#55575d" if dark else "#aaa49a",
        "boundary": "#6b6d73" if dark else "#9e94b8",
        "text": "#ececec" if dark else "#202124",
        "text_soft": "#a1a1a6" if dark else "#5f6368",
        "area_text": "#8d8f96" if dark else "#7a7d83",
        "halo": "#161719" if dark else "#ffffff",
        "transit": "#8fb3d9" if dark else "#1a63c8",
        "water_text": "#6f8fa8" if dark else "#3a6ea5",
        "health": "#e88b88" if dark else "#c5221f",
        "food": "#e8a26a" if dark else "#c95f0a",
        "shop": "#8fb0e8" if dark else "#1a63c8",
        "green": "#86c08f" if dark else "#1e7e34",
        "stay": "#d98bb0" if dark else "#b0306b",
        "learn": "#c4ac8a" if dark else "#7b5a36",
        "poi": "#b4b4ba" if dark else "#5f6368",
    }
    s = source
    pre = f"{s}-"
    name = ["coalesce", ["get", "name:en"], ["get", "name_en"], ["get", "name"]]
    halo = {"text-halo-color": c["halo"], "text-halo-width": 1.4}
    cls = ["get", "class"]
    not_tunnel = ["!=", ["get", "brunnel"], "tunnel"]

    def roads(rid: str, classes: List[str], minzoom: int, widths: Dict[str, Tuple[float, float]],
              fill: Any, case: Any) -> List[Dict[str, Any]]:
        """An outline and a fill for some road classes. widths: class -> (width at z10, at z18)."""
        def width(extra: float) -> Any:
            at = lambda i: ["match", cls, *[x for k, w in widths.items() for x in (k, w[i] + extra)], 1 + extra]
            return ["interpolate", ["exponential", 1.6], ["zoom"], 10, at(0), 18, at(1)]
        flt = ["all", ["match", cls, classes, True, False], not_tunnel]
        base = {"type": "line", "source": s, "source-layer": "transportation", "minzoom": minzoom, "filter": flt}
        return [
            {"id": pre + rid + "-case", **base, "layout": {"line-cap": "round", "line-join": "round"},
             "paint": {"line-color": case, "line-width": width(1.5),
                       "line-opacity": ["interpolate", ["linear"], ["zoom"], minzoom, 0.4, minzoom + 1.5, 1]}},
            {"id": pre + rid, **base, "layout": {"line-cap": "round", "line-join": "round"},
             "paint": {"line-color": fill, "line-width": width(0)}},
        ]

    # Health red, food orange, shops blue, outdoors green, hotels pink, learning brown.
    kinds = [
        (["hospital", "pharmacy", "doctors", "dentist", "clinic", "veterinary"], "health"),
        (["restaurant", "fast_food", "cafe", "bar", "pub", "beer", "ice_cream", "bakery", "food_court"], "food"),
        (["shop", "grocery", "clothing_store", "jewelry", "mobile_phone", "hardware", "furniture", "florist",
          "alcohol_shop", "car", "bicycle", "books", "music", "laundry", "atm", "bank"], "shop"),
        (["park", "garden", "zoo", "stadium", "pitch", "sports", "golf", "swimming", "playground", "campsite",
          "attraction", "castle", "monument", "museum", "art_gallery", "theatre", "cinema"], "green"),
        (["lodging", "hotel", "hostel", "motel"], "stay"),
        (["school", "college", "university", "library", "kindergarten"], "learn"),
    ]
    poi_color = ["match", cls, *[x for k, key in kinds for x in (k, c[key])], c["poi"]]

    def poi(minzoom: int, ranks: List[int]) -> Dict[str, Any]:
        return {
            "id": f"{pre}poi-{minzoom}", "type": "symbol", "source": s, "source-layer": "poi", "minzoom": minzoom,
            "filter": ["all", ["has", "name"], [">=", ["coalesce", ["get", "rank"], 99], ranks[0]],
                       ["<", ["coalesce", ["get", "rank"], 99], ranks[1]],
                       ["!", ["match", cls, ["bus", "rail", "railway"], True, False]]],
            "layout": {"icon-image": ["match", ["get", "subclass"], ["florist", "furniture"], ["get", "subclass"], cls],
                       "text-field": name, "text-font": ["Noto Sans Regular"], "text-size": 11.5, "text-anchor": "top",
                       "text-offset": [0, 0.8], "text-optional": True, "text-max-width": 8,
                       "symbol-sort-key": ["coalesce", ["get", "rank"], 99]},
            "paint": {"text-color": poi_color, **halo},
        }

    street_w = {"secondary": (1.6, 16), "tertiary": (1.2, 14), "minor": (0.5, 11), "service": (0.3, 6),
                "track": (0.3, 5), "raceway": (0.5, 8), "busway": (0.5, 10)}
    major_w = {"motorway": (2.4, 20), "trunk": (2.0, 18), "primary": (1.8, 17)}
    road_name_size = ["match", cls, ["motorway", "trunk", "primary"], 12.5, ["secondary", "tertiary"], 12, 11]

    return [
        {"id": pre + "landcover-wood", "type": "fill", "source": s, "source-layer": "landcover",
         "filter": ["match", cls, ["wood", "forest"], True, False], "paint": {"fill-color": c["wood"], "fill-opacity": 0.7}},
        {"id": pre + "landuse-res", "type": "fill", "source": s, "source-layer": "landuse", "minzoom": 10,
         "filter": ["match", cls, ["residential", "suburb", "neighbourhood"], True, False],
         "paint": {"fill-color": c["residential"], "fill-opacity": ["interpolate", ["linear"], ["zoom"], 10, 1, 16, 0.4]}},
        {"id": pre + "landuse-other", "type": "fill", "source": s, "source-layer": "landuse", "minzoom": 11,
         "filter": ["match", cls, ["commercial", "retail", "industrial", "railway", "hospital", "school", "college", "university",
                                   "stadium", "cemetery"], True, False],
         "paint": {"fill-color": ["match", cls,
                                  ["commercial", "retail"], c["commercial"],
                                  ["industrial", "railway"], c["industrial"],
                                  ["hospital"], c["civic"],
                                  ["stadium"], c["park"],
                                  c["school"]]}},
        {"id": pre + "landcover-sand", "type": "fill", "source": s, "source-layer": "landcover",
         "filter": ["match", cls, ["sand", "beach"], True, False], "paint": {"fill-color": c["sand"]}},
        {"id": pre + "landcover-grass", "type": "fill", "source": s, "source-layer": "landcover", "minzoom": 12,
         "filter": ["match", cls, ["grass"], True, False], "paint": {"fill-color": c["park"], "fill-opacity": 0.5}},
        {"id": pre + "park", "type": "fill", "source": s, "source-layer": "park", "paint": {"fill-color": c["park"]}},
        {"id": pre + "water", "type": "fill", "source": s, "source-layer": "water", "paint": {"fill-color": c["water"]}},
        {"id": pre + "waterway", "type": "line", "source": s, "source-layer": "waterway", "minzoom": 8,
         "paint": {"line-color": c["water"], "line-width": ["interpolate", ["linear"], ["zoom"], 8, 0.5, 16, 3]}},
        # Flat buildings with an outline up to zoom 16; from 16 they stand up to their height
        # (flat seen from above, 3D when the map is tilted): the height in metres, else 3 m a
        # floor, else 6 m.
        {"id": pre + "building", "type": "fill", "minzoom": 13, "maxzoom": 16,
         **bsrc,
         "paint": {"fill-color": c["building"], "fill-outline-color": c["building_line"],
                   "fill-opacity": ["interpolate", ["linear"], ["zoom"], 13, 0.5, 14.5, 1]}},
        {"id": pre + "building-3d", "type": "fill-extrusion", "minzoom": 16,
         **bsrc,
         "paint": {"fill-extrusion-color": c["building"],
                   "fill-extrusion-height": ["interpolate", ["linear"], ["zoom"], 16, 0, 16.5, BUILDING_HEIGHT],
                   "fill-extrusion-opacity": 0.85}},
        {"id": pre + "path", "type": "line", "source": s, "source-layer": "transportation", "minzoom": 14,
         "filter": ["all", ["match", cls, ["path"], True, False], not_tunnel],
         "paint": {"line-color": c["path"], "line-width": ["interpolate", ["linear"], ["zoom"], 14, 0.6, 18, 2],
                   "line-dasharray": [2, 1.5]}},
        {"id": pre + "rail", "type": "line", "source": s, "source-layer": "transportation", "minzoom": 9,
         "filter": ["==", cls, "rail"],
         "paint": {"line-color": c["rail"], "line-width": ["interpolate", ["linear"], ["zoom"], 9, 0.6, 18, 2.5]}},
        *roads("road-minor", list(street_w), 11, street_w, c["street"], c["street_case"]),
        *roads("road-major", list(major_w), 5, major_w,
               ["match", cls, "motorway", c["motorway"], "trunk", c["trunk"], c["primary"]],
               ["match", cls, "motorway", c["motorway_case"], "trunk", c["trunk_case"], c["primary_case"]]),
        {"id": pre + "boundary", "type": "line", "source": s, "source-layer": "boundary",
         "filter": ["all", ["<=", ["get", "admin_level"], 4], ["!=", ["get", "maritime"], 1]],
         "paint": {"line-color": c["boundary"],
                   "line-width": ["match", ["get", "admin_level"], 2, 1.6, 1],
                   "line-dasharray": [4, 2]}},
        {"id": pre + "road-label", "type": "symbol", "source": s, "source-layer": "transportation_name", "minzoom": 12,
         "filter": ["any", ["match", cls, ["motorway", "trunk", "primary", "secondary"], True, False], [">=", ["zoom"], 14]],
         "layout": {"symbol-placement": "line", "text-field": name, "text-size": road_name_size,
                    "text-font": ["Noto Sans Regular"], "symbol-spacing": 350},
         "paint": {"text-color": c["text_soft"], **halo}},
        # National and state road numbers in a badge, like NH16.
        {"id": pre + "road-shield", "type": "symbol", "source": s, "source-layer": "transportation_name", "minzoom": 8,
         "filter": ["all", ["has", "ref"], ["<=", ["coalesce", ["get", "ref_length"], 9], 6],
                    ["match", cls, ["motorway", "trunk", "primary"], True, False]],
         "layout": {"symbol-placement": "line", "symbol-spacing": 500, "text-field": ["get", "ref"],
                    "text-font": ["Noto Sans Regular"], "text-size": 10, "text-rotation-alignment": "viewport",
                    "icon-image": ["concat", "road_", ["to-string", ["coalesce", ["get", "ref_length"], 3]]],
                    "icon-rotation-alignment": "viewport", "icon-text-fit": "both", "icon-text-fit-padding": [1, 2, 1, 2]},
         "paint": {"text-color": "#202124"}},
        {"id": pre + "water-name", "type": "symbol", "source": s, "source-layer": "water_name", "minzoom": 7,
         "filter": ["match", ["geometry-type"], ["Point", "MultiPoint"], True, False],
         "layout": {"text-field": name, "text-font": ["Noto Sans Italic"], "text-size": 12, "text-max-width": 6},
         "paint": {"text-color": c["water_text"], **halo}},
        {"id": pre + "water-name-line", "type": "symbol", "source": s, "source-layer": "water_name", "minzoom": 7,
         "filter": ["match", ["geometry-type"], ["LineString", "MultiLineString"], True, False],
         "layout": {"symbol-placement": "line", "text-field": name, "text-font": ["Noto Sans Italic"], "text-size": 12},
         "paint": {"text-color": c["water_text"], **halo}},
        {"id": pre + "housenumber", "type": "symbol", "source": s, "source-layer": "housenumber", "minzoom": 17,
         "layout": {"text-field": ["get", "housenumber"], "text-font": ["Noto Sans Regular"], "text-size": 10},
         "paint": {"text-color": c["text_soft"], "text-halo-color": c["halo"], "text-halo-width": 1}},
        # Places people look for: shops, schools, hospitals, temples, stations. Busier places
        # (lower rank) appear first as you zoom in. Icons come from the free OpenFreeMap sprite.
        poi(14, [1, 4]), poi(15, [4, 12]), poi(16, [12, 30]), poi(17, [30, 9999]),
        {"id": pre + "poi-transit", "type": "symbol", "source": s, "source-layer": "poi", "minzoom": 13,
         "filter": ["match", cls, ["bus", "rail", "railway"], True, False],
         "layout": {"icon-image": ["to-string", cls], "icon-size": 0.9, "text-field": name,
                    "text-font": ["Noto Sans Regular"], "text-size": 11.5, "text-anchor": "left", "text-offset": [0.9, 0],
                    "text-optional": True, "text-max-width": 9},
         "paint": {"text-color": c["transit"], **halo}},
        {"id": pre + "airport", "type": "symbol", "source": s, "source-layer": "aerodrome_label", "minzoom": 9,
         "layout": {"icon-image": "airport_11", "text-field": name, "text-font": ["Noto Sans Regular"], "text-size": 12,
                    "text-anchor": "top", "text-offset": [0, 0.7], "text-optional": True, "text-max-width": 9},
         "paint": {"text-color": c["transit"], **halo}},
        # Neighbourhoods and areas: small grey capitals, under the town and city names.
        {"id": pre + "place-area", "type": "symbol", "source": s, "source-layer": "place", "minzoom": 11,
         "filter": ["match", cls, ["suburb", "quarter", "neighbourhood"], True, False],
         "layout": {"text-field": ["upcase", name], "text-font": ["Noto Sans Regular"], "text-letter-spacing": 0.08,
                    "text-size": ["match", cls, "suburb", 11.5, 10.5], "text-max-width": 7,
                    "symbol-sort-key": ["coalesce", ["get", "rank"], 99]},
         "paint": {"text-color": c["area_text"], **halo}},
        {"id": pre + "place", "type": "symbol", "source": s, "source-layer": "place",
         "filter": ["!", ["match", cls, ["suburb", "quarter", "neighbourhood"], True, False]],
         "layout": {"text-field": name, "text-max-width": 8,
                    "text-font": ["match", cls, ["city", "state", "country"], ["literal", ["Noto Sans Bold"]], ["literal", ["Noto Sans Regular"]]],
                    "text-size": ["match", cls, "country", 15, "state", 13, "city", 17, "town", 14.5, "village", 12.5, 11.5],
                    "text-transform": ["match", cls, "state", "uppercase", "none"],
                    "symbol-sort-key": ["coalesce", ["get", "rank"], 99]},
         "paint": {"text-color": ["match", cls, "state", c["text_soft"], c["text"]], **halo}},
    ]


def build_style(region: Optional[Dict[str, Any]], theme: str = "light") -> Dict[str, Any]:
    """A complete MapLibre style v8 for one region archive (pmtiles:// protocol)."""
    dark = theme == "dark"
    style: Dict[str, Any] = {
        "version": 8,
        "name": f"OpenAlbedo Maps ({'dark' if dark else 'light'})",
        "glyphs": "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
        "sprite": SPRITE,
        "sources": {},
        "layers": [{"id": "background", "type": "background", "paint": {"background-color": "#161719" if dark else "#f6f4ef"}}],
        "metadata": {"openalbedo:licence": "ODbL 1.0, © OpenStreetMap contributors"},
    }
    if region is not None:
        buildings = region.get("buildings_url")
        style["sources"]["openalbedo"] = {
            "type": "vector",
            "url": f"pmtiles://{region['url']}",
            "attribution": CREDIT_WITH_BUILDINGS if buildings else CREDIT,
        }
        if buildings:
            style["sources"]["openalbedo-buildings"] = {"type": "vector", "url": f"pmtiles://{buildings}"}
            style["metadata"]["openalbedo:licence"] = "ODbL 1.0, © OpenStreetMap contributors, Overture Maps Foundation"
        style["layers"] += style_layers("openalbedo", theme, "openalbedo-buildings" if buildings else None)
        style["center"] = region["center"][:2]
        style["zoom"] = max(region["minzoom"], min(region["center"][2], 12))
    return style
