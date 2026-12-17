"""A local index of named places (shops, colleges, clinics, hotels...) for instant search.

Built from Overture Maps places (CDLA Permissive 2.0, from Meta, Microsoft and others), which
lists many more local businesses than OpenStreetMap does in India. One SQLite file per area,
full-text searched in a few milliseconds, so search does not wait on an outside service for
places we already know.

    python scripts/build_places_index.py --name odisha --bbox 81.3 17.7 87.6 22.7

The rest of the world is published on our Hugging Face dataset in 10-degree squares
(places/places_n20e080.db.gz). A square is downloaded the first time someone searches
inside it, in the background, so a server only keeps the parts of the world people use.
"""
from __future__ import annotations

import logging
import math
import os
import re
import sqlite3
import threading
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

PLACES_DIR = Path(os.environ.get("OPENALBEDO_PLACES_DIR") or Path(__file__).resolve().parents[2] / "data" / "places")
CREDIT = "Overture Maps Foundation (CDLA Permissive 2.0)"
CELL_DEG = 10
MAX_NAME_REGIONS = 4  # names files read around one point: its region and border neighbours
HF_REPO = os.environ.get("OPENALBEDO_HF_DATASET_REPO", os.environ.get("HF_DATASET_REPO", "StarPurpose/openalbedo-world-map")).strip()


def cell_name(lat: float, lon: float) -> str:
    """The 10-degree square holding a point: 20.3 N, 85.8 E -> 'n20e080'."""
    la = int(math.floor(lat / CELL_DEG) * CELL_DEG)
    lo = int(math.floor(lon / CELL_DEG) * CELL_DEG)
    return f"{'n' if la >= 0 else 's'}{abs(la):02d}{'e' if lo >= 0 else 'w'}{abs(lo):03d}"


def _download_from_hub() -> bool:
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("OPENALBEDO_PLACES_FROM_HF", "1") == "0":
        return False
    return bool(HF_REPO)

# Overture basic categories to the kinds our search ranking already understands.
_KIND = {
    "college_university": "amenity=university", "school": "amenity=school", "hospital": "amenity=hospital",
    "clinic": "amenity=clinic", "religious_organization": "amenity=place_of_worship",
    "hindu_temple": "amenity=place_of_worship", "mosque": "amenity=place_of_worship", "church": "amenity=place_of_worship",
    "park": "leisure=park", "airport": "aeroway=aerodrome", "train_station": "railway=station",
    "museum": "tourism=museum", "landmark_and_historical_building": "historic=monument", "stadium_arena": "leisure=stadium",
}


def fold(text: str) -> str:
    """Lower case, accents removed, punctuation to spaces."""
    t = "".join(c for c in unicodedata.normalize("NFKD", str(text or "")) if not unicodedata.combining(c)).casefold()
    return re.sub(r"[^\w]+", " ", t).strip()


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.execute("PRAGMA query_only = 0")
    return conn


def create(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = _connect(path)
    conn.executescript(
        """
        CREATE TABLE places (id INTEGER PRIMARY KEY, name TEXT, kind TEXT, category TEXT, address TEXT,
                             lat REAL, lon REAL, confidence REAL, phone TEXT, website TEXT);
        CREATE VIRTUAL TABLE places_fts USING fts5(folded, content='', tokenize='unicode61');
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        -- "What is near here?" reads a small box of places, by kind or of any kind.
        CREATE INDEX places_lat ON places (lat, lon);
        CREATE INDEX places_cat ON places (category, lat);
        """
    )
    return conn


def add_rows(conn: sqlite3.Connection, rows: Iterable[Tuple]) -> int:
    """rows: (name, category, address, lat, lon, confidence), optionally followed by phone and website."""
    n = 0
    cur = conn.cursor()
    for name, cat, addr, lat, lon, conf, *contact in rows:
        if not name:
            continue
        phone, website = (list(contact) + [None, None])[:2]
        cur.execute("INSERT INTO places (name, kind, category, address, lat, lon, confidence, phone, website) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (name, _KIND.get(cat or "", f"shop={cat}" if cat else ""), cat, addr, lat, lon, conf, phone, website))
        cur.execute("INSERT INTO places_fts (rowid, folded) VALUES (?, ?)", (cur.lastrowid, fold(f"{name} {addr or ''}")))
        n += 1
    return n


def _has_location_index(path: Path) -> bool:
    try:
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return c.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='places_lat'").fetchone() is not None
        finally:
            c.close()
    except sqlite3.Error:
        return True  # unreadable: leave it alone


def add_location_index(paths: Iterable[Path]) -> None:
    """Adds the indexes "what is near here?" needs to files built before they existed. Runs once per file."""
    for path in paths:
        try:
            c = sqlite3.connect(str(path), timeout=60)
            try:
                c.execute("CREATE INDEX IF NOT EXISTS places_lat ON places (lat, lon)")
                c.execute("CREATE INDEX IF NOT EXISTS places_cat ON places (category, lat)")
                c.commit()
            finally:
                c.close()
            logger.info("Places %s: location index added", path.name)
        except sqlite3.Error as exc:
            logger.warning("Places %s: location index not added: %s", path.name, exc)
