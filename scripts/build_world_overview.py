"""Builds openalbedo-world-overview.pmtiles: the whole world, zooms 0 to 8, in one file.

The map shows this file below zoom 9 and wherever no region file has squares (the open sea,
places not built yet), so a world view or a long jump draws from one file with one read per
square, and no other map service is needed.

    # 1. Land and sea: Planetiler with a tiny OpenStreetMap file, the world's water polygons and
    #    Natural Earth (coastlines, lakes, rivers, borders at zooms 0-4).
    java -Xmx12g -jar planetiler.jar --download --osm-path=monaco-latest.osm.pbf \\
         --bounds=world --maxzoom=8 --output=world-base.pmtiles
    # 2. Everything else from our 511 region files on Hugging Face (their own zooms 0-8):
    python scripts/build_world_overview.py --base world-base.pmtiles \\
         --out data/sovereign_tiles/openalbedo-world-overview.pmtiles

The region squares of zooms 0-8 are stored together at the start of each region file
(Planetiler writes squares in tile-id order), so each region costs three or four range reads.
Squares are joined layer by layer (openalbedo.engine.tile_join). Two kinds of features are
left out of the region squares because the base already has them for the whole world: the
ocean, and borders at zooms 0-4 (Natural Earth).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    """One module of openalbedo/engine, loaded by its path: the package itself imports the
    rooftop models (numpy, torch), which the build machine does not need or install."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"_oa_{name}", ROOT / "openalbedo" / "engine" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_index, _join = _module("pmtiles_index"), _module("tile_join")
FIRST_READ, parse_header, read_directory = _index.FIRST_READ, _index.parse_header, _index.read_directory
Layer, join_tiles = _join.Layer, _join.join_tiles

MAX_Z = 8
LIMIT = sum(4 ** z for z in range(MAX_Z + 1))   # tile ids below this are zooms 0-8
OUT_NAME = "openalbedo-world-overview.pmtiles"


def tile_id_to_zxy(tile_id: int) -> Tuple[int, int, int]:
    from pmtiles.tile import tileid_to_zxy
    return tileid_to_zxy(tile_id)


def keep_region_feature(z: int):
    def keep(layer: Layer, feature: bytes) -> bool:
        if layer.name == "water" and layer.value_of(feature, "class") == "ocean":
            return False
        if layer.name == "boundary" and z <= 4:
            return False
        return True
    return keep


class Region:
    """The zooms 0-8 of one region file: entries (tile_id, offset, length) into its bytes on disk."""

    def __init__(self, name: str, url: str):
        self.name, self.url = name, url
        self.entries: List[Tuple[int, int, int]] = []
        self.path: Optional[Path] = None
        self.compression = 2

    def fetch(self, sess: requests.Session, tmp: Path) -> int:
        def ranged(offset: int, length: int) -> bytes:
            for attempt in range(4):
                try:
                    r = sess.get(self.url, headers={"Range": f"bytes={offset}-{offset + length - 1}"}, timeout=120)
                    if r.status_code in (200, 206):
                        return r.content if r.status_code == 206 else r.content[offset:offset + length]
                    if r.status_code == 404:
                        raise FileNotFoundError(self.url)
                except requests.RequestException:
                    pass
                time.sleep(2 * (attempt + 1))
            raise IOError(f"could not read {self.url}")

        head = ranged(0, FIRST_READ)
        h = parse_header(head)
        if h is None:
            raise ValueError(f"{self.name} is not a PMTiles v3 file")
        self.compression = h["tile_compression"]
        ic = h["internal_compression"]
        root = read_directory(ranged(h["root_offset"], h["root_length"]) if h["root_offset"] + h["root_length"] > len(head)
                              else head[h["root_offset"]:h["root_offset"] + h["root_length"]], ic)
        entries = []
        for e in root:
            if e[0] >= LIMIT:
                break
            if e[3] > 0:
                entries.append(e)
            else:   # a leaf directory; its first tile id is e[0]
                leaf = read_directory(ranged(h["leaf_offset"] + e[1], e[2]), ic)
                entries += [x for x in leaf if x[0] < LIMIT and x[3] > 0]
        entries = [e for e in entries if e[0] < LIMIT]
        if not entries:
            return 0
        start = min(e[1] for e in entries)
        end = max(e[1] + e[2] for e in entries)
        data = ranged(h["tile_data_offset"] + start, end - start)
        self.path = tmp / f"{self.name}.bin"
        self.path.write_bytes(data)
        for tid, off, length, run in entries:
            for i in range(run):
                if tid + i < LIMIT:
                    self.entries.append((tid + i, off - start, length))
        return len(data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="world-base.pmtiles from Planetiler (land and sea)")
    ap.add_argument("--out", default=str(ROOT / "data" / "sovereign_tiles" / OUT_NAME))
    ap.add_argument("--manifest", default=str(ROOT / "data" / "map_regions.json"),
                    help="the region index (data/map_regions.json or a URL of /api/v1/map/regions)")
    ap.add_argument("--limit", type=int, default=0, help="only this many regions (for a quick test)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    from pmtiles.reader import MmapSource, Reader, all_tiles
    from pmtiles.tile import Compression, TileType, zxy_to_tileid
    from pmtiles.writer import Writer

    if a.manifest.startswith("http"):
        manifest = requests.get(a.manifest, timeout=60).json()
    else:
        manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    regions = [Region(r["url"].rsplit("/", 1)[-1][:-len(".pmtiles")], r["url"]) for r in manifest["regions"]]
    if a.limit:
        regions = regions[:a.limit]

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="world-overview-") as tmpdir:
        tmp = Path(tmpdir)
        sess = requests.Session()
        def fetch(r: Region) -> int:
            try:
                return r.fetch(sess, tmp)
            except (OSError, ValueError) as exc:   # removed from the dataset since the index was written
                print(f"  skipped {r.name}: {exc}", flush=True)
                r.entries = []
                return -1

        with ThreadPoolExecutor(a.workers) as pool:
            sizes = list(pool.map(fetch, regions))
        missed = sum(1 for x in sizes if x < 0)
        if missed > max(5, len(regions) // 20):
            raise SystemExit(f"{missed} region files could not be read; not building a world overview without them")
        sizes = [max(0, x) for x in sizes]
        print(f"read zooms 0-{MAX_Z} of {len(regions)} region files: {sum(sizes) / 1e6:.0f} MB in {time.time() - t0:.0f} s", flush=True)

        # tile id -> pieces (region, offset, length)
        pieces: Dict[int, List[Tuple[Region, int, int]]] = {}
        for r in regions:
            for tid, off, length in r.entries:
                pieces.setdefault(tid, []).append((r, off, length))

        with open(a.base, "rb") as bf:
            base_reader = Reader(MmapSource(bf))
            bh = base_reader.header()
            base_tiles = {zxy_to_tileid(*zxy): data for zxy, data in all_tiles(MmapSource(bf))}
        print(f"base: {len(base_tiles)} squares", flush=True)

        def unzip(data: bytes, compression) -> bytes:
            return gzip.decompress(data) if getattr(compression, "value", compression) == 2 else data

        handles: Dict[str, object] = {}

        def piece(r: Region, off: int, length: int) -> bytes:
            fh = handles.get(r.name)
            if fh is None:
                fh = handles[r.name] = open(r.path, "rb")
            fh.seek(off)
            return unzip(fh.read(length), r.compression)

        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out.with_suffix(".tmp")
        t1 = time.time()
        written = total = biggest = 0
        with open(tmp_out, "wb") as f:
            w = Writer(f)
            for tid in sorted(set(base_tiles) | set(pieces)):
                z = tile_id_to_zxy(tid)[0]
                parts = []
                if tid in base_tiles:
                    parts.append((unzip(base_tiles[tid], bh["tile_compression"]), None))
                keep = keep_region_feature(z)
                parts += [(piece(r, off, n), keep) for r, off, n in pieces.get(tid, [])]
                tile = join_tiles(parts)
                if not tile:
                    continue
                gz = gzip.compress(tile, 9)
                w.write_tile(tid, gz)
                written += 1
                total += len(gz)
                biggest = max(biggest, len(gz))
                if written % 5000 == 0:
                    print(f"  {written} squares, {total / 1e6:.0f} MB, {time.time() - t1:.0f} s", flush=True)
            for fh in handles.values():
                fh.close()
            w.finalize({
                "tile_type": TileType.MVT,
                "tile_compression": Compression.GZIP,
                "min_zoom": 0, "max_zoom": MAX_Z,
                "min_lon_e7": -1800000000, "min_lat_e7": -850511287,
                "max_lon_e7": 1800000000, "max_lat_e7": 850511287,
                "center_zoom": 2, "center_lon_e7": 150000000, "center_lat_e7": 220000000,
            }, {
                "name": "OpenAlbedo Maps world overview",
                "description": f"The whole world, zooms 0-{MAX_Z}: Natural Earth, OpenStreetMap water polygons and "
                               f"the zooms 0-{MAX_Z} of every OpenAlbedo Maps region file.",
                "attribution": "© OpenStreetMap contributors, Natural Earth",
                "licence": "ODbL 1.0",
                "regions": len(regions),
                "built_at": int(time.time()),
            })
        tmp_out.replace(out)
    print(f"wrote {out}: {written} squares, {out.stat().st_size / 1e6:.0f} MB, largest square "
          f"{biggest / 1e3:.0f} KB, in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
