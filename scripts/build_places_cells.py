"""Build the world places dataset in 10-degree squares, for the Hugging Face dataset.

    python scripts/build_places_cells.py --job 3 --jobs 24 --out-dir data/places_cells

Each square becomes places_<cell>.db.gz (for example places_n20e080.db.gz: 20-30° N,
80-90° E). Squares with no places are skipped. The app downloads a square the first time
someone searches inside it, so a server never holds the whole world. Overture Maps places,
CDLA Permissive 2.0; free, no key.
"""
import argparse
import gzip
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_places_index import build, places_index  # noqa: E402

CELL_DEG, cell_name = places_index.CELL_DEG, places_index.cell_name


def all_cells():
    for lat in range(-60, 84, CELL_DEG):
        for lon in range(-180, 180, CELL_DEG):
            yield lon, lat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--jobs", type=int, required=True)
    ap.add_argument("--out-dir", default="data/places_cells")
    a = ap.parse_args()
    out = Path(a.out_dir)
    work = out / "work"
    cells = [c for i, c in enumerate(all_cells()) if i % a.jobs == a.job]
    failed_all = []
    for lon, lat in cells:
        name = cell_name(lat, lon)
        db, n, failed = build(name, (lon, lat, lon + CELL_DEG, min(lat + CELL_DEG, 84)), tile=5.0, out_dir=work,
                              log=lambda m: print(m, flush=True))
        failed_all += failed
        if n == 0:
            db.unlink()
            continue
        with open(db, "rb") as src, gzip.open(out / f"{db.name}.gz", "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        db.unlink()
        print(f"{name}: {n:,} places", flush=True)
    shutil.rmtree(work, ignore_errors=True)
    for b in failed_all:
        print("::warning::Missing part " + " ".join(f"{v:g}" for v in b))


if __name__ == "__main__":
    main()
