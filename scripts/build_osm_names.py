"""Every named place in a region's OpenStreetMap file, ready for search.

    python scripts/build_osm_names.py --pbf data/sovereign_tiles/asia-india-eastern-zone-latest.osm.pbf \\
        --slug asia-india-eastern-zone

Writes data/sovereign_tiles/openalbedo-names-<slug>.db.gz: the same table and full-text index
as the places files (openalbedo/ingestion/places_index.py), so search reads it the same way.

Why: our other place data (Overture) is strong on businesses but thin on what people most
often look for by name: neighbourhoods ("Jaydev Vihar"), campuses and their blocks ("ITER
C Block"), temples, stations. OpenStreetMap has those, drawn where they really are. Until
now search asked a public OpenStreetMap search service for them, which is often slow or
down; with this file the answer is on our own server.

Kept: named places (city to neighbourhood), campuses, hospitals, places of worship, stations,
airports, parks, landmarks, named buildings, malls, government offices and the like. An
area (a campus drawn as an outline) is placed at the middle of its outline. Other names
(name:en, alt_name, old_name, short_name, official_name) are searchable but not shown.

Data: OpenStreetMap contributors, ODbL. Needs pyosmium.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import shutil
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# places_index.py on its own: the openalbedo.ingestion package's __init__ needs the satellite
# and imaging libraries (scipy and more), which the lean build machines do not install.
_spec = importlib.util.spec_from_file_location("places_index", ROOT / "openalbedo" / "ingestion" / "places_index.py")
_places_index = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_places_index)
create, fold = _places_index.create, _places_index.fold

OUT_DIR = ROOT / "data" / "sovereign_tiles"
PREFIX = "openalbedo-names-"

ANY = None  # every value of this key
# Checked in this order; the first key that matches says what the place is.
KEEP: Tuple[Tuple[str, Optional[set]], ...] = (
    ("place", {"city", "town", "village", "hamlet", "suburb", "quarter", "neighbourhood", "locality",
               "island", "borough", "municipality", "city_block", "square"}),
    ("aeroway", {"aerodrome", "terminal"}),
    ("railway", {"station", "halt"}),
    ("public_transport", {"station"}),
    ("amenity", {"university", "college", "school", "kindergarten", "hospital", "clinic", "doctors",
                 "place_of_worship", "bus_station", "townhall", "library", "police", "fire_station",
                 "cinema", "theatre", "marketplace", "courthouse", "post_office", "community_centre",
                 "arts_centre", "ferry_terminal", "prison", "stadium", "events_venue", "conference_centre",
                 "bank", "fuel", "pharmacy", "restaurant", "cafe", "fast_food"}),
    ("healthcare", ANY),
    ("tourism", ANY),
    ("historic", ANY),
    ("leisure", {"park", "stadium", "garden", "sports_centre", "water_park", "nature_reserve",
                 "golf_course", "playground", "pitch", "swimming_pool", "zoo"}),
    ("shop", {"mall", "department_store", "supermarket"}),
    ("office", {"government", "diplomatic", "educational_institution"}),
    ("military", ANY),
    ("natural", {"peak", "water", "beach", "bay", "cape", "volcano", "glacier", "wood"}),
    ("landuse", {"residential", "commercial", "retail", "industrial", "military", "education", "religious"}),
    ("man_made", {"tower", "lighthouse", "bridge", "dam", "pier"}),
    ("building", ANY),
)
OTHER_NAMES = ("name:en", "int_name", "alt_name", "old_name", "short_name", "official_name", "loc_name")
CONFIDENCE = 0.95  # drawn by people on the spot; Overture's own scores are mostly 0.5 to 0.9


# Categories that would be ambiguous as a bare value ("station" is a train or a bus station),
# named as Overture names them so "nearest of a kind" reads both sources the same way.
_CATEGORY = {
    "railway=station": "train_station", "railway=halt": "train_station",
    "public_transport=station": "transit_station", "amenity=bus_station": "bus_station",
    "aeroway=aerodrome": "airport", "aeroway=terminal": "airport_terminal",
}


def classify(tags) -> Optional[Tuple[str, str]]:
    """(kind "key=value", category) for a feature worth searching, else None."""
    for key, values in KEEP:
        v = tags.get(key)
        if not v or v == "no":
            continue
        if values is ANY or v in values:
            kind = f"{key}={v}"
            if kind == "public_transport=station" and tags.get("railway") in ("station", "halt"):
                kind = f"railway={tags['railway']}"
            return kind, _CATEGORY.get(kind, v)
    return None


def address(tags) -> str:
    parts = []
    for k in ("addr:street", "addr:suburb", "addr:city", "is_in:city", "addr:district"):
        v = tags.get(k)
        if v and v not in parts:
            parts.append(v)
    return ", ".join(parts)


def search_text(tags, name: str, addr: str) -> str:
    others = [tags.get(k) for k in OTHER_NAMES if tags.get(k)]
    return fold(" ".join([name, *others, addr]))


def extract(pbf: Path) -> Iterable[Tuple[str, str, str, str, float, float, str, str]]:
    """(name, kind, category, address, lat, lon, folded text, other names joined by ";", Wikidata id)
    for every kept feature."""
    import osmium

    rows = []

    class Names(osmium.SimpleHandler):
        def _add(self, tags, lat: float, lon: float) -> None:
            name = tags.get("name") or tags.get("name:en")
            if not name:
                return
            what = classify(tags)
            if what is None:
                return
            addr = address(tags)
            others = ";".join(dict.fromkeys(tags.get(k) for k in OTHER_NAMES if tags.get(k) and tags.get(k) != name))
            wikidata = tags.get("wikidata") or ""
            rows.append((name, what[0], what[1], addr, lat, lon, search_text(tags, name, addr), others,
                         wikidata if wikidata.startswith("Q") else ""))

        def node(self, n):
            if n.tags and n.location.valid():
                self._add(n.tags, n.location.lat, n.location.lon)

        def area(self, a):
            # Closed ways and multipolygons: the middle of the outer outline's corners.
            try:
                xs, ys = [], []
                for ring in a.outer_rings():
                    for nr in ring:
                        if nr.location.valid():
                            xs.append(nr.location.lon)
                            ys.append(nr.location.lat)
                if xs:
                    self._add(a.tags, sum(ys) / len(ys), sum(xs) / len(xs))
            except osmium.InvalidLocationError:
                pass

    Names().apply_file(str(pbf), locations=True)
    return rows


def write(rows, out_db: Path, bbox: Optional[Tuple[float, float, float, float]] = None) -> int:
    conn = create(out_db)
    conn.execute("ALTER TABLE places ADD COLUMN alt TEXT")  # other names, shown nowhere, used to rank
    # The Wikidata item mappers linked: the same place in another source (the place graph's
    # crosswalk, and the exact spot for the map benchmark's answer key).
    conn.execute("ALTER TABLE places ADD COLUMN wikidata TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS places_wikidata ON places (wikidata) WHERE wikidata IS NOT NULL")
    cur = conn.cursor()
    seen = set()
    n = 0
    xs, ys = [], []
    for name, kind, cat, addr, lat, lon, text, alt, wikidata in rows:
        key = (fold(name), round(lat, 4), round(lon, 4))  # a node and an outline of the same place
        if key in seen:
            continue
        seen.add(key)
        cur.execute("INSERT INTO places (name, kind, category, address, lat, lon, confidence, alt, wikidata) "
                    "VALUES (?,?,?,?,?,?,?,?,?)", (name, kind, cat, addr, lat, lon, CONFIDENCE, alt, wikidata or None))
        cur.execute("INSERT INTO places_fts (rowid, folded) VALUES (?, ?)", (cur.lastrowid, text))
        xs.append(lon)
        ys.append(lat)
        n += 1
    if bbox is None and xs:
        bbox = (min(xs), min(ys), max(xs), max(ys))
    if bbox is not None:
        cur.execute("INSERT INTO meta VALUES ('bbox', ?)", (",".join(f"{v:.5f}" for v in bbox),))
    cur.execute("INSERT INTO meta VALUES ('source', 'OpenStreetMap contributors, ODbL')")
    conn.commit()
    conn.execute("INSERT INTO places_fts(places_fts) VALUES ('optimize')")
    conn.commit()
    conn.close()
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pbf", required=True, type=Path)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = ap.parse_args()
    started = time.time()
    rows = extract(a.pbf)
    db = a.out_dir / f"{PREFIX}{a.slug}.db"
    n = write(rows, db)
    gz = db.with_suffix(".db.gz")
    with open(db, "rb") as src, gzip.open(gz, "wb", compresslevel=9) as dst:
        shutil.copyfileobj(src, dst)
    db.unlink()
    print(f"{a.slug}: {n:,} named places, {gz.stat().st_size / 1e6:.1f} MB, {time.time() - started:.0f} s")
    if n == 0:
        raise SystemExit("No named places found; not publishing an empty file.")


if __name__ == "__main__":
    main()
