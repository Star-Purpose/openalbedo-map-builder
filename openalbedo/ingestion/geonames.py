"""
OpenAlbedo Self-Hosted Global Locality Database (GeoNames + SQLite FTS5).

Ingests official free GeoNames dumps (`IN.zip` ~12 MB for 600k+ Indian places, or
`allCountries.zip` ~380 MB for 12M+ populated places across every country on Earth)
into a single indexed SQLite FTS5 store (`data/openalbedo_geonames.db`) for <10 ms
self-hosted search with zero external API dependencies.
"""

from contextlib import closing
import gzip
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GEONAMES_DB = _REPO_ROOT / "data" / "openalbedo_geonames.db"
GEONAMES_BASE_URL = "https://download.geonames.org/export/dump"


def _http_session() -> requests.Session:
    sess = requests.Session()
    retry = Retry(total=4, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])
    sess.mount("https://", HTTPAdapter(max_retries=retry))
    return sess


class GeoNamesStore:
    """Thread-safe SQLite FTS5 global locality & settlement search engine."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_GEONAMES_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema(self.db_path)

    def _connect(self, target_path: Optional[Path] = None) -> sqlite3.Connection:
        p = target_path or self.db_path
        conn = sqlite3.connect(str(p), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    def _init_schema(self, target_path: Optional[Path] = None) -> None:
        with self._lock, closing(self._connect(target_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS geonames_places (
                    geonameid INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    asciiname TEXT NOT NULL,
                    alternatenames TEXT DEFAULT '',
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    feature_class TEXT DEFAULT '',
                    feature_code TEXT DEFAULT '',
                    country_code TEXT DEFAULT '',
                    admin1_code TEXT DEFAULT '',
                    population INTEGER DEFAULT 0,
                    admin2_code TEXT DEFAULT ''
                )
                """
            )
            # Databases built before districts were kept get the column, empty until rebuilt.
            cols = {r[1] for r in conn.execute("PRAGMA table_info(geonames_places)")}
            if "admin2_code" not in cols:
                conn.execute("ALTER TABLE geonames_places ADD COLUMN admin2_code TEXT DEFAULT ''")
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS geonames_fts USING fts5(
                    name,
                    asciiname,
                    alternatenames,
                    content='geonames_places',
                    content_rowid='geonameid',
                    tokenize='unicode61'
                )
                """
            )
            conn.commit()

    def count_places(self) -> int:
        try:
            with closing(self._connect()) as conn:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM geonames_places").fetchone()
                return int(row["cnt"]) if row else 0
        except sqlite3.Error as exc:
            logger.warning("GeoNames count failed: %s", exc)
            return 0

    def has_world_cities(self) -> bool:
        try:
            with closing(self._connect()) as conn:
                return conn.execute("SELECT 1 FROM geonames_places WHERE country_code != 'IN' LIMIT 1").fetchone() is not None
        except sqlite3.Error:
            return False

    def ingest_tsv_lines(self, lines_iter, batch_size: int = 10000, target_path: Optional[Path] = None,
                         alt_chars: int = 240) -> int:
        """Streams GeoNames tab-separated lines into SQLite + FTS5 using bulk staging without blocking live searches."""
        inserted = 0
        batch = []
        dest = target_path or self.db_path
        with closing(self._connect(dest)) as conn:
            for raw_line in lines_iter:
                if isinstance(raw_line, bytes):
                    line = raw_line.decode("utf-8", errors="replace")
                else:
                    line = raw_line
                if not line or line.startswith("#"):
                    continue
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 15:
                    continue
                try:
                    gid = int(parts[0])
                    name = parts[1].strip()
                    asciiname = parts[2].strip() or name
                    # Countries, states and continents keep every name ("Bavaria", "Bayern",
                    # "Oromia"): few rows, and people search them in many languages.
                    region = parts[7].startswith(("PCL", "ADM1", "CONT"))
                    altnames = parts[3] if region else parts[3][:alt_chars]
                    lat = float(parts[4])
                    lon = float(parts[5])
                    fclass = parts[6]
                    fcode = parts[7]
                    cc = parts[8]
                    a1 = parts[10]
                    a2 = parts[11]
                    pop = int(parts[14]) if parts[14] else 0
                except (ValueError, IndexError):
                    continue

                if fclass not in {"P", "S", "A", "L", "T"}:
                    continue

                batch.append((gid, name, asciiname, altnames, lat, lon, fclass, fcode, cc, a1, pop, a2))
                if len(batch) >= batch_size:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO geonames_places
                        (geonameid, name, asciiname, alternatenames, lat, lon, feature_class, feature_code, country_code, admin1_code, population, admin2_code)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        batch,
                    )
                    inserted += len(batch)
                    batch.clear()

            if batch:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO geonames_places
                    (geonameid, name, asciiname, alternatenames, lat, lon, feature_class, feature_code, country_code, admin1_code, population, admin2_code)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )
                inserted += len(batch)

            conn.execute("INSERT INTO geonames_fts(geonames_fts) VALUES('rebuild')")
            conn.commit()
        return inserted

    def ingest_country_dump(self, country_code: str = "IN") -> Dict[str, Any]:
        """Downloads and ingests a GeoNames country dump atomically via a temporary DB."""
        t0 = time.time()
        cc = str(country_code).strip()
        if cc.lower() == "allcountries":
            filename = "allCountries"
        elif re.fullmatch(r"[A-Za-z]{2,3}", cc):
            filename = cc.upper()
        else:
            raise ValueError(
                f"Invalid GeoNames country code {country_code!r}; expected a 2-3 letter code or 'allCountries'."
            )
        url = f"{GEONAMES_BASE_URL}/{filename}.zip"

        tmp_zip = self.db_path.parent / f".tmp_{filename}.zip"
        tmp_db = self.db_path.parent / f".tmp_{self.db_path.name}"
        try:
            sess = _http_session()
            with sess.get(url, stream=True, timeout=(15, 120)) as r:
                r.raise_for_status()
                expected_len = int(r.headers.get("Content-Length") or 0)
                with open(tmp_zip, "wb") as f:
                    for chunk in r.iter_content(chunk_size=131072):
                        if chunk:
                            f.write(chunk)
                if expected_len > 0 and tmp_zip.stat().st_size != expected_len:
                    raise IOError(f"Incomplete GeoNames download: got {tmp_zip.stat().st_size} vs {expected_len} bytes.")

            if tmp_db.exists():
                tmp_db.unlink()
            self._init_schema(tmp_db)
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                txt_name = f"{filename}.txt"
                if txt_name not in zf.namelist():
                    txt_name = zf.namelist()[0]
                with zf.open(txt_name, "r") as member:
                    count = self.ingest_tsv_lines(member, target_path=tmp_db)
            if count <= 0:
                raise ValueError(f"GeoNames ingestion yielded 0 records from {url}")
            with self._lock:
                os.replace(tmp_db, self.db_path)
        finally:
            tmp_zip.unlink(missing_ok=True)
            tmp_db.unlink(missing_ok=True)

        return {
            "source": url,
            "indexed_places": count,
            "total_places_in_db": self.count_places(),
            "elapsed_seconds": round(time.time() - t0, 2),
        }
