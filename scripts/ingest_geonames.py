"""
Ingests free GeoNames global settlement & locality dumps into OpenAlbedo's own
self-hosted SQLite FTS5 search database (`data/openalbedo_geonames.db`).

Usage:
    python scripts/ingest_geonames.py --country IN             # ~15 MB (600k+ Indian places)
    python scripts/ingest_geonames.py --country allCountries   # ~380 MB (12M+ Global places)
"""

import argparse
import importlib.util
from pathlib import Path


def _load_geonames_store():
    """Load GeoNamesStore directly without triggering heavy geospatial __init__ imports."""
    mod_path = Path(__file__).resolve().parents[1] / "openalbedo" / "ingestion" / "geonames.py"
    spec = importlib.util.spec_from_file_location("openalbedo_geonames_standalone", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GeoNamesStore


def main():
    parser = argparse.ArgumentParser(description="Ingest GeoNames into OpenAlbedo self-hosted FTS5 store")
    parser.add_argument("--country", default="IN", help="Country code (e.g. IN, US, FR) or 'allCountries'")
    args = parser.parse_args()

    GeoNamesStore = _load_geonames_store()
    store = GeoNamesStore()
    print(f"Downloading & indexing GeoNames ({args.country}) into {store.db_path} ...")
    stats = store.ingest_country_dump(args.country)
    print(f"[DONE] Indexed {stats['indexed_places']:,} places in {stats['elapsed_seconds']}s (DB total: {stats['total_places_in_db']:,}).")


if __name__ == "__main__":
    main()
