"""Build a local places index for one area from Overture Maps places.

    python scripts/build_places_index.py --name odisha --bbox 81.3 17.7 87.6 22.7

Writes data/places/places_<name>.db. Free: reads Overture's public files, no key. The area
is read in tiles, and a tile that fails on a dropped connection is tried again.
"""
import argparse
import sys
import time
from pathlib import Path


def _load_places_index():
    """Load openalbedo/ingestion/places_index.py on its own: the package's __init__ pulls in
    imaging libraries a cloud runner building places does not need."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "openalbedo" / "ingestion" / "places_index.py"
    spec = importlib.util.spec_from_file_location("places_index", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


places_index = _load_places_index()


def _address(addrs) -> str:
    if not addrs:
        return ""
    a = addrs[0] or {}
    parts = [a.get("freeform"), a.get("locality"), a.get("region")]
    return ", ".join(p for p in parts if p)


def _first(values):
    """The first phone number or website, if any."""
    for v in values or []:
        if v and str(v).strip():
            return str(v).strip()[:200]
    return None


def frange(a, b, step):
    x = a
    while x < b:
        yield x
        x += step


def read_tile(om, box, min_confidence):
    x0, y0, x1, y1 = box
    rows = []
    for batch in om.record_batch_reader("place", box):
        cols = [c for c in ("names", "basic_category", "addresses", "bbox", "confidence", "phones", "websites")
                if c in batch.schema.names]
        for r in batch.select(cols).to_pylist():
            conf = r.get("confidence") or 0.0
            b = r.get("bbox") or {}
            lon, lat = b.get("xmin"), b.get("ymin")
            # Keep each place in exactly one tile.
            if conf < min_confidence or lon is None or not (x0 <= lon < x1 and y0 <= lat < y1):
                continue
            rows.append(((r.get("names") or {}).get("primary"), r.get("basic_category"),
                         _address(r.get("addresses")), lat, lon, conf, _first(r.get("phones")), _first(r.get("websites"))))
    return rows


def build(name, bbox, tile=3.0, min_confidence=0.5, out_dir=None, log=print):
    """Build places_<name>.db for one box. Returns (path, places, boxes that failed)."""
    import overturemaps.core as om

    out_dir = Path(out_dir or places_index.PLACES_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"places_{name}.tmp.db"
    out.unlink(missing_ok=True)
    conn = places_index.create(out)
    t0, total = time.time(), 0
    x0, y0, x1, y1 = bbox
    tiles = [(x, y, min(x + tile, x1), min(y + tile, y1)) for x in frange(x0, x1, tile) for y in frange(y0, y1, tile)]
    failed = []
    for i, box in enumerate(tiles, 1):
        for attempt in range(4):
            try:
                total += places_index.add_rows(conn, read_tile(om, box, min_confidence))
                conn.commit()
                break
            except OSError as exc:
                log(f"tile {i} attempt {attempt + 1} failed: {str(exc)[:150]}")
                time.sleep(5 * (attempt + 1))
        else:
            failed.append(box)
            log(f"tile {i} skipped after four tries")
        log(f"{name}: {total:,} places, tile {i}/{len(tiles)}, {time.time() - t0:.0f} s")
    conn.execute("INSERT INTO meta VALUES ('bbox', ?)", (",".join(str(x) for x in bbox),))
    conn.execute("INSERT INTO meta VALUES ('source', ?)", (places_index.CREDIT,))
    conn.commit()
    conn.execute("INSERT INTO places_fts(places_fts) VALUES ('optimize')")
    conn.commit()
    conn.close()
    final = out_dir / f"places_{name}.db"
    out.replace(final)
    return final, total, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    ap.add_argument("--min-confidence", type=float, default=0.5)
    ap.add_argument("--tile", type=float, default=3.0, help="tile size in degrees")
    ap.add_argument("--out-dir", default=None, help="default data/places")
    args = ap.parse_args()
    final, _, failed = build(args.name, args.bbox, args.tile, args.min_confidence, args.out_dir,
                             log=lambda m: print(m, flush=True))
    print(f"Wrote {final} ({final.stat().st_size / 1e6:.1f} MB)")
    for b in failed:
        print("Missing tile, build it on its own: --bbox " + " ".join(f"{v:g}" for v in b))


if __name__ == "__main__":
    main()
