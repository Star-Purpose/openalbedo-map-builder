"""
Pick which OpenAlbedo Maps regions to build next.

Every Geofabrik leaf region becomes one .pmtiles file on the Hugging Face dataset. Each run:

    missing regions first, then the regions whose published file is oldest.

So once the whole world is built, the daily run keeps overwriting the stalest regions with
fresh OpenStreetMap data, and the full map is renewed every couple of weeks without anyone
starting it.

    python scripts/discover_geofabrik_regions.py --mode update --batch-size 40
    python scripts/discover_geofabrik_regions.py --mode full --chunk 0 --chunks 3
    python scripts/discover_geofabrik_regions.py --save-list      # refresh data/geofabrik_regions.json
    python scripts/discover_geofabrik_regions.py --kind buildings --batch-size 20

--kind buildings plans the Overture buildings layer (openalbedo-buildings-<slug>.pmtiles) the same
way, for regions whose base map is already published. Overture releases monthly, so a buildings
file is rebuilt once it is 30 days old. --kind roads plans the road networks for directions
(openalbedo-roads-<slug>.bin) the same way; they are rebuilt once 14 days old.

GitHub's runners are sometimes refused by Geofabrik. The region list is then read from
data/geofabrik_regions.json, saved in the repository, so a run never stops at this step.

Rest regions. Geofabrik serves some land only inside a parent extract: the Lesser Antilles,
Cayman and Turks and Caicos only in central-america, Saint Petersburg's district only in
russia/northwestern-fed-district (its one child is Kaliningrad), San Marino only in italy. For
every parent, the part of its outline that none of our leaf regions covers and where GeoNames
has a populated place becomes one more region, "<parent>/rest": the parent extract cut to that
outline with osmium. --save-list works them out again and keeps them, with their outlines, in
data/geofabrik_rest_regions.json.
"""

import argparse
import datetime as dt
import json
import logging
import os
import socket
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
GEOFABRIK_INDEX_URL = "https://download.geofabrik.de/index-v1-nogeom.json"
SAVED_LIST = ROOT / "data" / "geofabrik_regions.json"
REST_LIST = ROOT / "data" / "geofabrik_rest_regions.json"
GEOFABRIK_SHAPES_URL = "https://download.geofabrik.de/index-v1.json"
PLACES_URL = "https://download.geonames.org/export/dump/cities1000.zip"  # CC BY 4.0
REST = "rest"
MAX_PARENT_MB = 7000  # a rest region downloads its whole parent; asia (16 GB) is too much
USER_AGENT = "OpenAlbedoMaps/1.0 (+https://github.com/StarPurpose/OpenAlbedo)"
MAX_PBF_MB = 2200  # what a free runner builds within its disk and time limits
MAP_PREFIX = "openalbedo-"
BUILDINGS_PREFIX = "openalbedo-buildings-"
ROADS_PREFIX = "openalbedo-roads-"
NAMES_PREFIX = "openalbedo-names-"  # built by the roads job from the same download

# Geofabrik bundles that repeat smaller regions we already build one by one.
BUNDLES = {
    "europe/alps", "europe/britain-and-ireland", "europe/dach", "asia/sea",
    "north-america/us-midwest", "north-america/us-northeast", "north-america/us-pacific",
    "north-america/us-south", "north-america/us-west",
    "africa/south-africa",  # inside africa/south-africa-and-lesotho
}

# Geofabrik drops some runners' IPv6; ask for IPv4 only.
_orig_getaddrinfo = socket.getaddrinfo
socket.getaddrinfo = lambda host, port, family=0, *a, **k: _orig_getaddrinfo(host, port, socket.AF_INET, *a, **k)


def region_to_slug(region_path: str) -> str:
    """'europe/georgia' -> 'europe-georgia'; repeated parts are dropped ('us/utah/utah')."""
    parts = [p for p in region_path.strip("/").split("/") if p]
    dedup: List[str] = []
    for p in parts:
        if not dedup or dedup[-1] != p:
            dedup.append(p)
    return "-".join(dedup)


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])))
    return s


def fetch_region_list(sess: requests.Session) -> List[Dict[str, str]]:
    """Leaf regions from Geofabrik's index: [{"id", "slug", "pbf_url"}]."""
    data = sess.get(GEOFABRIK_INDEX_URL, timeout=60).json()
    feats = data.get("features", [])
    parents = {str(f["properties"]["parent"]) for f in feats if (f.get("properties") or {}).get("parent")}
    prefix, suffix = "https://download.geofabrik.de/", "-latest.osm.pbf"
    out = []
    for f in feats:
        p = f.get("properties") or {}
        rid = str(p.get("id", "")).strip("/")
        url = str((p.get("urls") or {}).get("pbf", ""))
        if not rid or rid in parents or rid.startswith("antarctica") or rid == "planet":
            continue
        if not (url.startswith(prefix) and url.endswith(suffix)):
            continue
        path = url[len(prefix):-len(suffix)]
        if path.rsplit("/", 1)[0] in BUNDLES or path in BUNDLES:
            continue
        out.append({"id": path, "slug": region_to_slug(path), "pbf_url": url})
    return sorted(out, key=lambda r: r["id"])


def load_regions(sess: requests.Session) -> List[Dict[str, str]]:
    """Geofabrik's leaf regions, then our rest regions."""
    regions = None
    try:
        regions = fetch_region_list(sess)
        if len(regions) <= 100:
            regions = None
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Geofabrik index not reachable (%s); using the saved list", exc)
    if regions is None:
        regions = json.loads(SAVED_LIST.read_text(encoding="utf-8"))["regions"]
    ids = {r["id"] for r in regions}
    return regions + [{k: r[k] for k in ("id", "slug", "pbf_url", "clip")}
                      for r in load_rest_regions() if r["id"] not in ids]


def load_rest_regions(path: Path = REST_LIST) -> List[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))["regions"]
    except (OSError, ValueError, KeyError):
        return []


def rest_regions(features: List[Dict[str, Any]], leaf_urls: Iterable[str], places: List[Tuple[float, float]],
                 sizes_mb: Optional[Dict[str, float]] = None, max_parent_mb: float = MAX_PARENT_MB,
                 sliver: float = 0.005) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Land that only a parent extract holds: (rest regions, parents skipped as too big).

    features: Geofabrik's index-v1.json features (with outlines). leaf_urls: pbf addresses of the
    leaf regions we build. places: (lon, lat) of populated places. Parents are taken smallest
    first, and each keeps only what no leaf and no smaller parent's rest already holds, so no
    place is built twice. Parts with no populated place (sea, slivers between two outlines) are
    left out. The outline is widened by `sliver` degrees so a coast on the cut is not lost.
    """
    from shapely.geometry import MultiPolygon, Point, mapping, shape
    from shapely.ops import unary_union
    from shapely.strtree import STRtree
    from shapely.validation import make_valid

    leaf_urls = set(leaf_urls)
    by_id = {str(f["properties"]["id"]): f for f in features if f.get("geometry")}
    outline = {i: make_valid(shape(f["geometry"])) for i, f in by_id.items()}
    parents = {str(f["properties"].get("parent")) for f in by_id.values() if f["properties"].get("parent")}
    covered = unary_union([outline[i] for i, f in by_id.items()
                           if (f["properties"].get("urls") or {}).get("pbf") in leaf_urls])
    points = [Point(lon, lat) for lon, lat in places]
    tree = STRtree(points)
    prefix, suffix = "https://download.geofabrik.de/", "-latest.osm.pbf"
    found, skipped = [], []
    for pid in sorted((p for p in parents if p in by_id), key=lambda p: outline[p].area):
        url = str((by_id[pid]["properties"].get("urls") or {}).get("pbf", ""))
        if not (url.startswith(prefix) and url.endswith(suffix)):
            continue
        gap = outline[pid].difference(covered).buffer(-sliver).buffer(sliver)
        parts = [g for g in getattr(gap, "geoms", [gap])
                 if not g.is_empty and len(tree.query(g, predicate="contains"))]
        if not parts:
            continue
        kept = unary_union(parts)
        covered = unary_union([covered, kept])
        path = url[len(prefix):-len(suffix)]
        rid = f"{path}/{REST}"
        size = (sizes_mb or {}).get(url, -1.0)
        entry = {"id": rid, "slug": region_to_slug(rid), "pbf_url": url, "clip": True,
                 "parent": path, "parent_mb": round(size, 1),
                 "places": sum(len(tree.query(g, predicate="contains")) for g in parts)}
        if size > max_parent_mb:
            skipped.append(entry)
            continue
        wide = kept.buffer(sliver).simplify(sliver / 2, preserve_topology=True)
        if wide.geom_type == "Polygon":
            wide = MultiPolygon([wide])
        entry["outline"] = mapping(wide)
        found.append(entry)
    return sorted(found, key=lambda r: r["id"]), sorted(skipped, key=lambda r: r["id"])


def read_places(raw_zip: bytes) -> List[Tuple[float, float]]:
    """(lon, lat) of every place in GeoNames' cities1000."""
    import io
    import zipfile

    with zipfile.ZipFile(io.BytesIO(raw_zip)) as z:
        text = z.read("cities1000.txt").decode("utf-8")
    out = []
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) > 5:
            out.append((float(f[5]), float(f[4])))
    return out


def save_rest_list(sess: requests.Session, leaf_urls: Iterable[str]) -> List[Dict[str, Any]]:
    features = sess.get(GEOFABRIK_SHAPES_URL, timeout=180).json()["features"]
    places = read_places(sess.get(PLACES_URL, timeout=180).content)
    leaf_urls = set(leaf_urls)
    candidates = [str((f["properties"].get("urls") or {}).get("pbf", "")) for f in features
                  if f["properties"].get("id") in {str(g["properties"].get("parent")) for g in features}]
    sizes = {u: _size_mb(sess, u) for u in candidates if u}
    found, skipped = rest_regions(features, leaf_urls, places, sizes)
    REST_LIST.write_text(json.dumps({"source": GEOFABRIK_SHAPES_URL, "places": PLACES_URL,
                                     "saved": dt.date.today().isoformat(), "max_parent_mb": MAX_PARENT_MB,
                                     "skipped_parent_too_big": skipped, "regions": found},
                                    separators=(",", ":")), encoding="utf-8")
    return found


def file_kind(name: str) -> Optional[str]:
    """'map', 'buildings', 'roads', 'names', or None for a file name on the dataset."""
    if name.startswith(ROADS_PREFIX) and name.endswith(".bin"):
        return "roads"
    if name.startswith(NAMES_PREFIX) and name.endswith(".db.gz"):
        return "names"
    if not name.endswith(".pmtiles"):
        return None
    if name.startswith(BUILDINGS_PREFIX):
        return "buildings"
    return "map" if name.startswith(MAP_PREFIX) else None


def slug_of(name: str) -> str:
    """'openalbedo-buildings-europe-malta.pmtiles', 'openalbedo-roads-europe-malta.bin' -> 'europe-malta'."""
    kind = file_kind(name)
    prefix = {"buildings": BUILDINGS_PREFIX, "roads": ROADS_PREFIX, "names": NAMES_PREFIX}.get(kind or "", MAP_PREFIX)
    end = len(name) - len(".db.gz") if kind == "names" else name.rindex(".")
    return name[len(prefix):end]


def published_dates(repo_id: str, token: str, kind: str = "map") -> Dict[str, dt.datetime]:
    """slug -> when its .pmtiles file of this kind ('map' or 'buildings') was last written on Hugging Face."""
    from huggingface_hub import HfApi

    api = HfApi(token=token or None)
    out = {}
    for f in api.list_repo_tree(repo_id, repo_type="dataset", expand=True):
        name = Path(getattr(f, "path", "")).name
        if file_kind(name) != kind:
            continue
        commit = getattr(f, "last_commit", None)
        when = getattr(commit, "date", None) or dt.datetime(2000, 1, 1, tzinfo=dt.timezone.utc)
        out[slug_of(name)] = when
    return out


ROADS_VERSION = 2   # road files of an older format lack roundabouts and the main-road layer


def roads_versions(repo_id: str, token: str, slugs: Iterable[str], workers: int = 16) -> Dict[str, int]:
    """slug -> format version of its published road file, from its first 64 bytes (the index starts
    with "version"). A file that cannot be read is left out: the age rule decides for it."""
    import re
    from concurrent.futures import ThreadPoolExecutor

    sess = _session()
    headers = {"Range": "bytes=0-63"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def one(slug: str) -> Tuple[str, Optional[int]]:
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/openalbedo-roads-{slug}.bin"
        try:
            r = sess.get(url, headers=headers, timeout=30)
        except requests.RequestException:
            return slug, None
        if r.status_code not in (200, 206) or r.content[:8] != b"OAROADS1":
            return slug, None
        m = re.search(rb'"version":(\d+)', r.content[12:64])
        return slug, int(m.group(1)) if m else 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return {s: v for s, v in pool.map(one, list(slugs)) if v is not None}


def oldest_first(regions: List[Dict[str, str]], dates: Dict[str, dt.datetime], max_age_days: float,
                 now: dt.datetime) -> List[Dict[str, str]]:
    """Regions with no file first, then files older than max_age_days, oldest first."""
    missing = [r for r in regions if _published_as(r, dates) is None]
    stale = sorted((r for r in regions if _published_as(r, dates) is not None), key=lambda r: _published_as(r, dates))
    stale = [r for r in stale if (now - _published_as(r, dates)).total_seconds() > max_age_days * 86400]
    return missing + stale


def _published_as(region: Dict[str, str], dates: Dict[str, dt.datetime]) -> Optional[dt.datetime]:
    # Early files were named by the last part only ("eastern-zone").
    return dates.get(region["slug"]) or dates.get(region["id"].split("/")[-1])


def _size_mb(sess: requests.Session, url: str) -> float:
    try:
        r = sess.head(url, allow_redirects=True, timeout=15)
        return int(r.headers.get("Content-Length") or 0) / 1048576 if r.ok else -1.0
    except requests.RequestException:
        return -1.0  # unknown: try to build it anyway


def plan(mode: str, batch_size: int, chunk: int, chunks: int, max_age_days: float) -> List[str]:
    sess = _session()
    regions = load_regions(sess)
    repo = os.environ.get("HF_DATASET_REPO", "").strip() or "StarPurpose/openalbedo-world-map"
    try:
        dates = published_dates(repo, os.environ.get("HF_TOKEN", "").strip())
    except Exception as exc:  # listing failed: treat everything as published long ago
        logger.warning("Could not list %s: %s", repo, exc)
        dates = {}
    if mode == "full":
        ids = [r["id"] for r in regions]
        return ids[chunk::chunks]

    now = dt.datetime.now(dt.timezone.utc)
    picked: List[str] = []
    for r in oldest_first(regions, dates, max_age_days, now):
        if len(picked) >= batch_size:
            break
        if not r.get("clip") and 0 <= _size_mb(sess, r["pbf_url"]) > MAX_PBF_MB:
            continue  # too big for a free runner; Geofabrik splits these into smaller regions
        picked.append(r["id"])
    return picked


def plan_buildings(mode: str, batch_size: int, chunk: int, chunks: int, max_age_days: float,
                   kind: str = "buildings") -> List[str]:
    """Regions whose buildings (or roads) file is missing or oldest, among regions with a published base map."""
    regions = load_regions(_session())
    repo = os.environ.get("HF_DATASET_REPO", "").strip() or "StarPurpose/openalbedo-world-map"
    token = os.environ.get("HF_TOKEN", "").strip()
    try:
        maps = published_dates(repo, token, "map")
        buildings = published_dates(repo, token, kind)
        if kind == "roads":
            # The roads job also writes the names for search; a region with roads but no names
            # file is not done yet. Count the older of the two.
            names = published_dates(repo, token, "names")
            buildings = {s: min(d, names[s]) for s, d in buildings.items() if s in names}
    except Exception as exc:  # cannot tell which maps exist: build nothing rather than guess
        logger.warning("Could not list %s: %s", repo, exc)
        return []
    with_map = [r for r in regions if _published_as(r, maps) is not None]
    if mode == "full":
        return [r["id"] for r in with_map][chunk::chunks]
    # Buildings files always use the full slug, so the short legacy name does not count here.
    dates = {r["slug"]: buildings[r["slug"]] for r in with_map if r["slug"] in buildings}
    now = dt.datetime.now(dt.timezone.utc)
    order = oldest_first(with_map, dates, max_age_days, now)
    if kind == "roads":
        # Missing first, then files of an older format (oldest first), then the rest by age.
        versions = roads_versions(repo, token, dates)
        old = sorted((r for r in with_map if versions.get(r["slug"], ROADS_VERSION) < ROADS_VERSION),
                     key=lambda r: dates[r["slug"]])
        missing = [r for r in with_map if r["slug"] not in dates]
        first = missing + old
        order = first + [r for r in order if r not in first]
    return [r["id"] for r in order][:batch_size]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["update", "full"], default="update")
    ap.add_argument("--batch-size", type=int, default=40, help="update mode: regions per run (max 250)")
    ap.add_argument("--kind", choices=["map", "buildings", "roads"], default="map",
                    help="map = OpenStreetMap base map; buildings = Overture buildings layer; roads = road network for directions")
    ap.add_argument("--max-age-days", type=float, default=None,
                    help="update mode: leave files newer than this (default 7 for map, 30 for buildings)")
    ap.add_argument("--chunk", type=int, default=0, help="full mode: which part of the list")
    ap.add_argument("--chunks", type=int, default=1, help="full mode: in how many parts")
    ap.add_argument("--save-list", action="store_true",
                    help="save Geofabrik's region list to data/geofabrik_regions.json and the rest regions to "
                         "data/geofabrik_rest_regions.json")
    a = ap.parse_args()
    if a.save_list:
        regions = fetch_region_list(_session())
        SAVED_LIST.write_text(json.dumps({"source": GEOFABRIK_INDEX_URL, "saved": dt.date.today().isoformat(),
                                          "regions": regions}, indent=1), encoding="utf-8")
        print(f"Saved {len(regions)} regions to {SAVED_LIST}")
        rest = save_rest_list(_session(), [r["pbf_url"] for r in regions])
        print(f"Saved {len(rest)} rest regions to {REST_LIST}: " + ", ".join(r["id"] for r in rest))
        return
    max_age = a.max_age_days if a.max_age_days is not None else {"buildings": 30.0, "roads": 14.0}.get(a.kind, 7.0)
    args = (a.mode, max(1, min(250, a.batch_size)), a.chunk, max(1, a.chunks), max_age)
    print(json.dumps(plan(*args) if a.kind == "map" else plan_buildings(*args, kind=a.kind)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
