"""
Zero-Cost Sovereign OpenAlbedo PMTiles Builder (Geofabrik OSM + Planetiler).

Compiles any free Geofabrik state/country OpenStreetMap PBF (roads, lanes, colonies,
town labels, amenities) into a single standalone `.pmtiles` file owned 100% locally.
Falls back to an independent OpenStreetMap.fr extract when Geofabrik is unreachable.

Example (Eastern India ~140 MB PBF -> sovereign vector basemap):
    python infrastructure/sovereign_tiles/build_sovereign_map.py --region asia/india/eastern-zone --execute
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from urllib.parse import urljoin
import requests
from requests.adapters import HTTPAdapter
import socket
import urllib3
from urllib3.util.retry import Retry

# Force process-wide IPv4 socket resolution on cloud runners where Geofabrik drops runner IPv6
try:
    _orig_getaddrinfo = socket.getaddrinfo
    def _getaddrinfo_ipv4_only(host, port, family=0, type=0, proto=0, flags=0):
        return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
    socket.getaddrinfo = _getaddrinfo_ipv4_only
except Exception:
    pass

PLANETILER_URL = "https://github.com/onthegomap/planetiler/releases/download/v0.8.4/planetiler.jar"
GEOFABRIK_BASE = "https://download.geofabrik.de"
# Independent extract providers used when Geofabrik refuses connections from a runner IP.
OPENSTREETMAP_FR_BASE = "https://download.openstreetmap.fr/extracts"
BBBIKE_BASE = "https://download.bbbike.org/osm/bbbike"
# Land Geofabrik serves only inside a parent extract ("<parent>/rest"): the parent is
# downloaded and cut to this outline with osmium. See scripts/discover_geofabrik_regions.py.
REST_LIST = Path(__file__).resolve().parents[2] / "data" / "geofabrik_rest_regions.json"
BROWSER_USER_AGENT = "OpenAlbedoMaps/1.0 (+https://github.com/Star-Purpose/OpenAlbedo)"  # say who we are

_INDEX_CACHE = None


def get_geofabrik_index() -> List[Dict[str, Any]]:
    global _INDEX_CACHE
    if _INDEX_CACHE is not None:
        return _INDEX_CACHE
    urls = [
        f"{GEOFABRIK_BASE}/index-v1-nogeom.json",
        "http://download.geofabrik.de/index-v1-nogeom.json",
    ]
    for url in urls:
        try:
            sess = requests.Session()
            sess.headers.update({"User-Agent": BROWSER_USER_AGENT})
            r = sess.get(url, timeout=12)
            if r.status_code == 200:
                _INDEX_CACHE = r.json().get("features", [])
                return _INDEX_CACHE
        except Exception:
            pass
    return []


def resolve_geofabrik_pbf_url(region: str) -> str:
    raw_clean = region.strip("/")
    raw_parts = [p for p in raw_clean.split("/") if p]
    parts = []
    for p in raw_parts:
        if not parts or parts[-1] != p:
            parts.append(p)

    clean_region = "/".join(parts)
    leaf = parts[-1] if parts else clean_region

    index = get_geofabrik_index()
    if index:
        # 1. Exact match on URL suffix: the path as given ("north-america/us/georgia/georgia"),
        # then with repeated parts dropped.
        for target_suffix in (f"/{raw_clean}-latest.osm.pbf", f"/{clean_region}-latest.osm.pbf"):
            for feat in index:
                pbf = feat.get("properties", {}).get("urls", {}).get("pbf", "")
                if pbf.endswith(target_suffix):
                    return pbf

        # 2. Match on feature id, inside the same continent: a bare "georgia" is the country,
        # never the US state.
        for feat in index:
            fid = feat.get("properties", {}).get("id", "")
            pbf = feat.get("properties", {}).get("urls", {}).get("pbf", "")
            if fid and pbf and (fid == clean_region or fid == leaf) and f"/{parts[0]}/" in pbf + "/":
                return pbf

        # 3. Match on leaf name in PBF URL
        target_leaf_suffix = f"/{leaf}-latest.osm.pbf"
        for feat in index:
            pbf = feat.get("properties", {}).get("urls", {}).get("pbf", "")
            if pbf.endswith(target_leaf_suffix):
                if any(p in pbf for p in parts[:2]):
                    return pbf

    # Fallback to direct construction
    return f"{GEOFABRIK_BASE}/{clean_region}-latest.osm.pbf"


def _dedup_region_parts(region_path: str) -> List[str]:
    parts = [p for p in region_path.strip("/").split("/") if p]
    dedup: List[str] = []
    for p in parts:
        if not dedup or dedup[-1] != p:
            dedup.append(p)
    return dedup


def _extract_name_key(name: str) -> str:
    """Normalize provider-specific names so 'a-and-b', 'a_b' and 'ab' compare equal."""
    tokens = [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t and t != "and"]
    return "".join(tokens)


def _osm_fr_name(part: str, drop_and: bool = False) -> str:
    tokens = [t for t in re.split(r"[-_]+", part.lower()) if t]
    if drop_and:
        tokens = [t for t in tokens if t != "and"]
    return "_".join(tokens)


def _direct_osm_fr_urls(region: str) -> List[str]:
    """Construct likely OpenStreetMap.fr URLs without needing their index page."""
    parts = _dedup_region_parts(region)
    if not parts:
        return []
    leaf = parts[-1]
    urls: List[str] = []
    for depth in range(len(parts), 0, -1):
        dirs = [_osm_fr_name(p) for p in parts[: depth - 1]]
        for drop_and in (False, True):
            name = _osm_fr_name(leaf, drop_and=drop_and)
            path = "/".join(dirs + [name])
            urls.append(f"{OPENSTREETMAP_FR_BASE}/{path}-latest.osm.pbf")
    return urls


def _bbbike_extract_urls(region: str) -> List[str]:
    """
    Best-effort BBBike fallback. BBBike covers cities and some regions, so this
    only produces candidate URLs; they are tried last and skipped if they 404.
    """
    parts = _dedup_region_parts(region)
    if not parts:
        return []
    leaf = parts[-1]
    city = "".join(t.capitalize() for t in re.split(r"[-_]+", leaf) if t)
    seen: set[str] = set()
    urls: List[str] = []
    for name in {leaf, leaf.replace("-", "_"), leaf.replace("_", "-")}:
        if name in seen:
            continue
        seen.add(name)
        path = f"{city}/{name}"
        urls.append(f"{BBBIKE_BASE}/{path}/{name}.osm.pbf")
    return urls


def _osm_fr_extract_urls(region: str) -> List[str]:
    """
    Find the equivalent extract on OpenStreetMap.fr.

    The index is only consulted on fallback, and the search stays inside the
    requested continent (plus one nested directory level) to avoid crawling.
    """
    parts = _dedup_region_parts(region)
    if not parts:
        return []
    leaf_key = _extract_name_key(parts[-1])
    part_keys = {_extract_name_key(p) for p in parts}
    continent = _osm_fr_name(parts[0])

    sess = requests.Session()
    sess.headers.update({"User-Agent": BROWSER_USER_AGENT})
    found: List[str] = []
    try:
        queue = [(f"{OPENSTREETMAP_FR_BASE}/{continent}/", 0)]
        seen = set()
        while queue and len(found) < 4:
            url, depth = queue.pop(0)
            if url in seen or depth > 2:
                continue
            seen.add(url)
            try:
                r = sess.get(url, timeout=12)
                if r.status_code != 200:
                    continue
            except Exception:
                continue

            for href in re.findall(r'href=["\']([^"\']+)["\']', r.text, flags=re.I):
                href = href.split("?", 1)[0]
                if not href or href.startswith("/") or href.startswith(".."):
                    continue
                if href.endswith(".osm.pbf"):
                    name = href.rsplit("/", 1)[-1]
                    name = re.sub(r"-latest\.osm\.pbf$|\.osm\.pbf$", "", name)
                    if _extract_name_key(name) == leaf_key:
                        found.append(urljoin(url, href))
                elif href.endswith("/"):
                    dir_key = _extract_name_key(href.strip("/").rsplit("/", 1)[-1])
                    if dir_key in part_keys or depth == 0:
                        queue.append((urljoin(url, href), depth + 1))
    finally:
        sess.close()

    # Prefer dated '-latest' files, then keep provider order stable.
    found.sort(key=lambda u: (not u.endswith("-latest.osm.pbf"), u))
    deduped: List[str] = []
    for url in found + _direct_osm_fr_urls(region):
        if url not in deduped:
            deduped.append(url)
    return deduped


def _looks_like_osm_pbf(path: Path) -> bool:
    """OSM PBF blobs start with a small 4-byte big-endian header length then 0x0a."""
    try:
        with open(path, "rb") as f:
            header = f.read(5)
        if len(header) < 5 or header[4] != 0x0A:
            return False
        return 0 < int.from_bytes(header[:4], "big") < 1024 * 1024
    except Exception:
        return False


def rest_region(region: str, path: Path = REST_LIST) -> Optional[Dict[str, Any]]:
    """The rest region with this id (with its parent's pbf address and outline), or None."""
    try:
        regions = json.loads(path.read_text(encoding="utf-8"))["regions"]
    except (OSError, ValueError, KeyError):
        return None
    return next((r for r in regions if r["id"] == region.strip("/")), None)


def osmium_extract_command(parent_pbf: Path, outline_file: Path, out_pbf: Path) -> List[str]:
    # --set-bounds: the header's box becomes the outline's, so Planetiler tiles only that box.
    return ["osmium", "extract", "--polygon", str(outline_file), "--set-bounds", "--overwrite",
            "-o", str(out_pbf), str(parent_pbf)]


def cut_out_rest(rest: Dict[str, Any], parent_pbf: Path, out_pbf: Path) -> None:
    """Cut the parent extract to the rest region's outline, then drop the parent to free disk."""
    if shutil.which("osmium") is None:
        raise RuntimeError("osmium-tool is needed for a rest region (apt-get install osmium-tool)")
    outline_file = out_pbf.with_name(out_pbf.name.replace(".osm.pbf", "-outline.geojson"))
    outline_file.write_text(json.dumps({"type": "Feature", "properties": {}, "geometry": rest["outline"]}),
                            encoding="utf-8")
    print(f"Cutting {parent_pbf.name} to {rest['id']} ...")
    subprocess.run(osmium_extract_command(parent_pbf, outline_file, out_pbf), check=True)
    parent_pbf.unlink(missing_ok=True)
    outline_file.unlink(missing_ok=True)


def region_to_slug(region_path: str) -> str:
    parts = [p for p in region_path.strip("/").split("/") if p]
    dedup = []
    for p in parts:
        if not dedup or dedup[-1] != p:
            dedup.append(p)
    return "-".join(dedup)


def _download_atomic(url: str, dest: Path) -> None:
    tmp = dest.parent / f".tmp_{dest.name}"
    tmp.unlink(missing_ok=True)

    # 1. First attempt: System curl -4 -sSL (100% bulletproof on GitHub Actions cloud runners)
    if shutil.which("curl"):
        try:
            cmd = [
                "curl", "-4", "-sSL", "--fail",
                "-A", BROWSER_USER_AGENT,
                "--connect-timeout", "20",
                "--retry", "3",
                "-o", str(tmp),
                url
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            # A small island's whole map is a few kilobytes, so check the file, not its size.
            if res.returncode == 0 and tmp.exists() and (_looks_like_osm_pbf(tmp) or tmp.stat().st_size > 100_000):
                os.replace(tmp, dest)
                return
        except Exception:
            tmp.unlink(missing_ok=True)

    # 2. Second attempt: Python requests session with IPv4 socket forcing
    try:
        import urllib3.util.connection
        urllib3.util.connection.HAS_IPV6 = False
        urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET
    except Exception:
        pass

    sess = requests.Session()
    sess.headers.update({"User-Agent": BROWSER_USER_AGENT})
    retry = Retry(total=3, connect=3, read=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    sess.mount("https://", HTTPAdapter(max_retries=retry))
    sess.mount("http://", HTTPAdapter(max_retries=retry))
    last_exc = None
    try:
        with sess.get(url, stream=True, timeout=(20, 300), allow_redirects=True) as r:
            if r.status_code == 404:
                raise FileNotFoundError(f"HTTP 404 Not Found: {url}")
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=262144):
                    if chunk:
                        f.write(chunk)
            if tmp.exists() and (_looks_like_osm_pbf(tmp) or tmp.stat().st_size > 100_000):
                os.replace(tmp, dest)
                return
            raise RuntimeError("the answer was not a map file")
    except FileNotFoundError:
        raise
    except Exception as exc:  # noqa: BLE001 (reported to the caller, which tries the next source)
        last_exc = exc
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Failed downloading {url}: {last_exc}")
    finally:
        sess.close()
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Build sovereign OpenAlbedo .pmtiles basemap ($0 cost)")
    parser.add_argument("--region", default="asia/india/eastern-zone", help="Geofabrik region path (e.g. asia/india)")
    parser.add_argument("--out-dir", default="data/sovereign_tiles", help="Output directory for .pbf and .pmtiles")
    parser.add_argument("--execute", action="store_true", help="Actually download & invoke Planetiler (requires Java 21+)")
    parser.add_argument("--download-only", action="store_true",
                        help="With --execute: only download the region's .osm.pbf (for the road network build)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = region_to_slug(args.region)
    pbf_path = out_dir / f"{slug}-latest.osm.pbf"
    pmtiles_path = out_dir / f"openalbedo-{slug}.pmtiles"
    jar_path = out_dir / "planetiler.jar"

    rest = rest_region(args.region)
    pbf_url = rest["pbf_url"] if rest else resolve_geofabrik_pbf_url(args.region)
    cmd = [
        "java", "-Xmx4g", "-jar", str(jar_path),
        "--download=true",
        f"--osm-path={pbf_path}",
        f"--output={pmtiles_path}",
        "--force",
    ]

    print(f"Geofabrik Source : {pbf_url}")
    print(f"Target Archive   : {pmtiles_path}")
    print(f"Java Available   : {shutil.which('java') is not None}")
    print("Build Command    :", " ".join(cmd))

    if not args.execute:
        print("\nDry-run complete. Pass --execute (with Java 21+ installed) to download & build locally.")
        return

    if shutil.which("java") is None and not args.download_only:
        raise RuntimeError("Java 21+ is required on PATH to run Planetiler.")

    if not args.download_only and (not jar_path.exists() or jar_path.stat().st_size < 1_000_000):
        print(f"Downloading Planetiler -> {jar_path} ...")
        _download_atomic(PLANETILER_URL, jar_path)

    if not pbf_path.exists() or pbf_path.stat().st_size == 0:
        # A rest region downloads its parent first and cuts it afterwards.
        target = out_dir / f"{slug}-parent.osm.pbf" if rest else pbf_path
        print(f"Downloading Geofabrik PBF -> {target} ...")

        parts = [p for p in args.region.strip("/").split("/") if p]
        dedup_parts = []
        for p in parts:
            if not dedup_parts or dedup_parts[-1] != p:
                dedup_parts.append(p)
        single_rel = f"{'/'.join(dedup_parts)}-latest.osm.pbf"

        mirrors = [pbf_url, pbf_url.replace("https://", "http://")]
        if not rest:
            mirrors += [
                f"https://download.geofabrik.de/{single_rel}",
                f"http://download.geofabrik.de/{single_rel}",
            ]
            # Different hosts: essential when a runner's egress IP is refused by Geofabrik.
            mirrors.extend(_osm_fr_extract_urls(args.region))
            mirrors.extend(_bbbike_extract_urls(args.region))
        unique_mirrors = []
        for m in mirrors:
            if m not in unique_mirrors:
                unique_mirrors.append(m)

        # Geofabrik sometimes refuses a runner for a few minutes. Go through every source,
        # wait, and go through them again before giving up; the next run retries anyway.
        last_err = None
        refused = None  # a real failure (refused, rate limited), kept over a mirror's "not here"
        for wait_s in (0, 90, 300):
            if wait_s:
                print(f"[WARN] No source answered; waiting {wait_s} s before trying again...")
                time.sleep(wait_s)
            for m_url in unique_mirrors:
                try:
                    _download_atomic(m_url, target)
                    last_err = None
                    break
                except FileNotFoundError as exc:
                    last_err = exc  # this source does not carry the region
                except Exception as exc:
                    last_err = refused = exc
                    print(f"[WARN] {m_url} failed ({exc}); trying the next source...")
            if last_err is None:
                break
        if last_err is not None:
            raise refused or last_err
        if not _looks_like_osm_pbf(target):
            raise RuntimeError(f"Downloaded file is not a valid OSM PBF: {target}")
        if rest:
            cut_out_rest(rest, target, pbf_path)

    if args.download_only:
        print(f"[DONE] Downloaded {pbf_path}")
        return
    subprocess.run(cmd, check=True)
    if not pmtiles_path.exists() or pmtiles_path.stat().st_size < 1024:
        raise RuntimeError(f"Planetiler produced missing or invalid archive: {pmtiles_path}")
    with open(pmtiles_path, "rb") as f:
        if not f.read(7).startswith(b"PMTiles"):
            raise RuntimeError(f"Output file does not have a valid PMTiles header: {pmtiles_path}")
    print(f"\n[DONE] Built sovereign OpenAlbedo vector basemap at {pmtiles_path}")


if __name__ == "__main__":
    main()
