"""
The index part of each map file, kept on our server so the first square of a map draws fast.

A PMTiles file on Hugging Face is read by byte ranges, and the first square of a region costs a
chain of reads that each wait for the one before: the header and root directory, then a leaf
directory, then the square itself. From India each read is a redirect at huggingface.co and a
fetch from its CDN, so the chain took 3-5 seconds.

Everything but the tile data (header, root directory, metadata, leaf directories) is small
and the same for every visitor. This module reads those bytes from Hugging Face once, keeps them
in memory and on disk, and hands them to the browser from our server. The browser then fetches
only the squares themselves from Hugging Face: one read per square. Squares are never served
from here, so the cost stays at zero; if our server is down the browser reads the index from
Hugging Face as before.

Each cached file carries a version: the last part of the URL Hugging Face redirects to, which
changes when the file is rebuilt. The browser compares it with the version it sees for the
squares and reads everything from Hugging Face if they differ.
"""

from __future__ import annotations

import gzip
import logging
import os
import re
import struct
import threading
import time
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

HEADER_SIZE = 127
FIRST_READ = 16384           # what pmtiles.js reads first: header and root directory
MAX_READ = 8 * 1024 * 1024   # one directory read; a leaf directory is a few hundred KB at most
CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "pmtiles_index"
MEMORY_BYTES = 96 * 1024 * 1024
DISK_BYTES = 1024 * 1024 * 1024   # all leaf directories of the 751 files today: 164 MB
RECHECK_S = 6 * 3600         # how often a file's version is checked against Hugging Face
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,160}$")


def parse_header(raw: bytes) -> Optional[Dict[str, int]]:
    """The offsets of a PMTiles v3 header (spec v3, little-endian)."""
    if len(raw) < HEADER_SIZE or raw[:7] != b"PMTiles" or raw[7] != 3:
        return None
    names = ("root_offset", "root_length", "metadata_offset", "metadata_length",
             "leaf_offset", "leaf_length", "tile_data_offset", "tile_data_length")
    h = dict(zip(names, struct.unpack_from("<8Q", raw, 8)))
    h["internal_compression"] = raw[97]
    h["tile_compression"] = raw[98]
    h["min_zoom"], h["max_zoom"] = raw[100], raw[101]
    return h


def is_index_range(h: Dict[str, int], offset: int, length: int) -> bool:
    """True when the range lies inside the header and root, the metadata or the leaf directories.

    Planetiler writes the leaf directories after the tile data, so this is not simply "before the
    tile data"."""
    end = offset + length
    if offset == 0 and length <= FIRST_READ:   # pmtiles.js's first read: header and root
        return True
    parts = [(0, HEADER_SIZE), (h["root_offset"], h["root_length"]),
             (h["metadata_offset"], h["metadata_length"]), (h["leaf_offset"], h["leaf_length"])]
    return any(start <= offset and end <= start + size for start, size in parts if size > 0)


def _decompress(data: bytes, compression: int) -> bytes:
    if compression in (0, 1):   # unknown, none
        return data
    if compression == 2:        # gzip
        return gzip.decompress(data)
    raise ValueError(f"PMTiles compression {compression} is not supported here")


def _varints(buf: bytes):
    pos, n = 0, len(buf)
    while pos < n:
        shift = value = 0
        while True:
            b = buf[pos]
            pos += 1
            value |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                break
        yield value


def read_directory(data: bytes, compression: int) -> List[Tuple[int, int, int, int]]:
    """A directory as (tile_id, offset, length, run_length) entries, as in the PMTiles spec."""
    it = _varints(_decompress(data, compression))
    count = next(it)
    ids, last = [], 0
    for _ in range(count):
        last += next(it)
        ids.append(last)
    runs = [next(it) for _ in range(count)]
    lengths = [next(it) for _ in range(count)]
    offsets: List[int] = []
    for i in range(count):
        v = next(it)
        offsets.append(offsets[-1] + lengths[i - 1] if v == 0 and i > 0 else v - 1)
    return list(zip(ids, offsets, lengths, runs))


def zxy_to_tile_id(z: int, x: int, y: int) -> int:
    """The Hilbert-curve tile id of the PMTiles spec."""
    acc = sum(4 ** i for i in range(z))
    n = 2 ** z
    d, tx, ty, s = 0, x, y, n // 2
    while s > 0:
        rx = 1 if tx & s else 0
        ry = 1 if ty & s else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                tx, ty = s - 1 - tx, s - 1 - ty
            tx, ty = ty, tx
        s //= 2
    return acc + d


def find_entry(directory: List[Tuple[int, int, int, int]], tile_id: int) -> Optional[Tuple[int, int, int, int]]:
    lo, hi = 0, len(directory) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if directory[mid][0] < tile_id:
            lo = mid + 1
        elif directory[mid][0] > tile_id:
            hi = mid - 1
        else:
            return directory[mid]
    if hi >= 0:
        e = directory[hi]
        if e[3] == 0 or tile_id - e[0] < e[3]:
            return e
    return None


def version_of(final_url: str) -> str:
    """The file's version: the last part of the path Hugging Face redirects to (its content hash)."""
    return urlparse(final_url).path.rstrip("/").rsplit("/", 1)[-1]


class IndexCache:
    """Header, directories and metadata of map files, read from Hugging Face once."""

    def __init__(self, cache_dir: Path = CACHE_DIR, memory_bytes: int = MEMORY_BYTES,
                 disk_bytes: int = DISK_BYTES, session: Optional[requests.Session] = None):
        self.cache_dir = cache_dir
        self.memory_bytes = memory_bytes
        self.disk_bytes = disk_bytes
        self.session = session or requests.Session()
        self._lock = threading.Lock()
        self._files: Dict[str, Dict[str, Any]] = {}  # name -> {url, version, header, checked}
        self._mem: "OrderedDict[Tuple[str, str, int, int], bytes]" = OrderedDict()
        self._mem_size = 0
        self._file_locks: Dict[str, threading.Lock] = {}
        self._disk_writes = 0

    # --- reading from Hugging Face -------------------------------------------------------

    def _fetch(self, url: str, offset: int, length: int) -> Tuple[bytes, str]:
        headers = {"Range": f"bytes={offset}-{offset + length - 1}"}
        tok = os.environ.get("HF_TOKEN", "").strip()
        if tok and urlparse(url).hostname == "huggingface.co":
            headers["Authorization"] = f"Bearer {tok}"
        r = self.session.get(url, headers=headers, timeout=20)
        if r.status_code not in (200, 206):
            raise IOError(f"Hugging Face answered {r.status_code} for {url}")
        data = r.content
        if r.status_code == 200:   # a server that ignores ranges
            data = data[offset:offset + length]
        return data, version_of(r.url)

    def _file_lock(self, name: str) -> threading.Lock:
        with self._lock:
            return self._file_locks.setdefault(name, threading.Lock())

    def _disk_path(self, name: str, version: str, offset: int, length: int) -> Path:
        return self.cache_dir / name / version / f"{offset}-{length}.bin"

    def _load_file(self, name: str, url: str) -> Dict[str, Any]:
        """Header and version of a file, from memory, disk or Hugging Face."""
        with self._lock:
            f = self._files.get(name)
        now = time.time()
        if f and f["url"] == url and now - f["checked"] < RECHECK_S:
            return f
        with self._file_lock(name):
            with self._lock:
                f = self._files.get(name)
            if f and f["url"] == url and now - f["checked"] < RECHECK_S:
                return f
            if f is None and self.cache_dir.exists():
                f = self._file_from_disk(name, url)
                if f and now - f["checked"] < RECHECK_S:
                    with self._lock:
                        self._files[name] = f
                    return f
            try:
                head, version = self._fetch(url, 0, FIRST_READ)
            except (requests.RequestException, IOError):
                if f:   # Hugging Face unreachable: keep what we have
                    return f
                raise
            header = parse_header(head)
            if header is None:
                raise ValueError(f"{name} is not a PMTiles v3 file")
            f = {"url": url, "version": version, "header": header, "checked": now}
            self._put(name, version, 0, FIRST_READ, head)
            self._write_disk(name, version, 0, FIRST_READ, head, mark_current=True)
            with self._lock:
                self._files[name] = f
            return f

    def _file_from_disk(self, name: str, url: str) -> Optional[Dict[str, Any]]:
        marker = self.cache_dir / name / "current"
        try:
            version = marker.read_text(encoding="utf-8").strip()
            checked = marker.stat().st_mtime
            head = self._disk_path(name, version, 0, FIRST_READ).read_bytes()
        except OSError:
            return None
        header = parse_header(head)
        if header is None:
            return None
        self._put(name, version, 0, FIRST_READ, head)
        return {"url": url, "version": version, "header": header, "checked": checked}

    # --- the two cache levels -------------------------------------------------------------

    def _put(self, name: str, version: str, offset: int, length: int, data: bytes) -> None:
        key = (name, version, offset, length)
        with self._lock:
            if key in self._mem:
                self._mem.move_to_end(key)
                return
            self._mem[key] = data
            self._mem_size += len(data)
            while self._mem_size > self.memory_bytes and len(self._mem) > 1:
                _, old = self._mem.popitem(last=False)
                self._mem_size -= len(old)

    def _get_mem(self, key: Tuple[str, str, int, int]) -> Optional[bytes]:
        with self._lock:
            data = self._mem.get(key)
            if data is not None:
                self._mem.move_to_end(key)
            return data

    def _write_disk(self, name: str, version: str, offset: int, length: int, data: bytes,
                    mark_current: bool = False) -> None:
        try:
            path = self._disk_path(name, version, offset, length)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
            if mark_current:
                (self.cache_dir / name / "current").write_text(version, encoding="utf-8")
            self._disk_writes += 1
            if self._disk_writes % 200 == 0:
                threading.Thread(target=self.trim_disk, daemon=True).start()
        except OSError as exc:  # a full or read-only disk only loses the speed-up
            logger.info("Map index cache not written: %s", exc)

    def trim_disk(self) -> None:
        """Drops the least recently used pieces once the disk cache passes its size."""
        try:
            pieces = [(p.stat().st_atime, p.stat().st_size, p) for p in self.cache_dir.rglob("*.bin")]
        except OSError:
            return
        total = sum(s for _, s, _ in pieces)
        for _, size, path in sorted(pieces):
            if total <= self.disk_bytes:
                break
            try:
                path.unlink()
                total -= size
            except OSError:
                pass

    # --- what the API serves --------------------------------------------------------------

    def read(self, name: str, url: str, offset: int, length: int, _retry: bool = True) -> Tuple[bytes, str]:
        """Bytes of the file's index part (header, root, metadata or leaf directories) and the file version.

        Raises PermissionError for a range that reaches into the tile data, which is never served
        from here.
        """
        if not _NAME_RE.match(name):
            raise ValueError("bad file name")
        if offset < 0 or length <= 0 or length > MAX_READ:
            raise PermissionError("range not allowed")
        f = self._load_file(name, url)
        h, version = f["header"], f["version"]
        if not is_index_range(h, offset, length):
            raise PermissionError("tile data is read from Hugging Face, not from here")
        key = (name, version, offset, length)
        data = self._get_mem(key)
        if data is None and offset == 0 and length <= FIRST_READ:
            first = self._get_mem((name, version, 0, FIRST_READ))
            if first is not None:
                data = first[:length]
        if data is None:
            data = self._from_leaf_section(name, version, h, offset, length)
        if data is None:
            try:
                data = self._disk_path(name, version, offset, length).read_bytes()
            except OSError:
                data = None
            if data is None:
                data, got = self._fetch(url, offset, length)
                if got != version:   # rebuilt on Hugging Face since we read its header
                    with self._lock:
                        self._files.pop(name, None)
                    if not _retry:
                        raise IOError(f"{name} changed while it was read")
                    try:
                        (self.cache_dir / name / "current").unlink()
                    except OSError:
                        pass
                    return self.read(name, url, offset, length, _retry=False)
                self._write_disk(name, version, offset, length, data)
            self._put(name, version, offset, length, data)
        return data, version

    def _leaf_path(self, name: str, version: str) -> Path:
        return self.cache_dir / name / version / "leaves.bin"

    def _from_leaf_section(self, name: str, version: str, h: Dict[str, int], offset: int, length: int) -> Optional[bytes]:
        """A leaf directory cut from the file's whole leaf section, when that was read before."""
        start, size = h["leaf_offset"], h["leaf_length"]
        if size <= 0 or not (start <= offset and offset + length <= start + size):
            return None
        try:
            with open(self._leaf_path(name, version), "rb") as fh:
                fh.seek(offset - start)
                data = fh.read(length)
        except OSError:
            return None
        return data if len(data) == length else None

    def read_leaf_section(self, name: str, url: str) -> bool:
        """Reads all leaf directories of a file in one read (a few hundred KB, at most ~11 MB), so
        the first visitor of any place gets its directory from here without waiting."""
        f = self._load_file(name, url)
        h, version = f["header"], f["version"]
        path = self._leaf_path(name, version)
        if h["leaf_length"] <= 0 or path.exists():
            return True
        data, got = self._fetch(url, h["leaf_offset"], h["leaf_length"])
        if got != version or len(data) != h["leaf_length"]:
            return False
        self._write_disk(name, version, h["leaf_offset"], h["leaf_length"], data)
        try:
            self._disk_path(name, version, h["leaf_offset"], h["leaf_length"]).replace(path)
        except OSError:
            return False
        return True

    def warm(self, files: List[Tuple[str, str]], workers: int = 8, leaves: bool = True) -> int:
        """Reads the header and root directory of every file, then (with leaves) all their leaf
        directories, so no visitor waits for them. Returns how many files are ready."""
        from concurrent.futures import ThreadPoolExecutor

        def _head(item: Tuple[str, str]) -> bool:
            try:
                self.read(item[0], item[1], 0, FIRST_READ)
                return True
            except Exception:  # one missing file must not stop the rest
                return False

        def _leaves(item: Tuple[str, str]) -> bool:
            try:
                return self.read_leaf_section(item[0], item[1])
            except Exception:
                return False

        with ThreadPoolExecutor(max_workers=workers) as pool:
            ready = sum(pool.map(_head, files))
            if leaves:
                ready = sum(pool.map(_leaves, files))
        return ready


_CACHE: Optional[IndexCache] = None


def get_cache() -> IndexCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = IndexCache()
    return _CACHE
