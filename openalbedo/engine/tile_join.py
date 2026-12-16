"""
Joins map squares (Mapbox Vector Tiles) from several files into one, layer by layer.

Where region files meet, each has a square for the same place, and each square has its own
"place", "water", "transportation" layers. A square holding two layers of one name draws only
one of them, so the features of each name go into one layer, their keys and values renumbered
into one table. Geometry bytes are copied as they are: nothing is decoded or simplified.

The browser does the same for squares at region borders (openalbedo-maps.js, joinTiles); the
world overview build (scripts/build_world_overview.py) uses this for every square up to zoom 8.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple


def _varint(buf: bytes, pos: int) -> Tuple[int, int]:
    value = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return value, pos


def _put_varint(out: bytearray, value: int) -> None:
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)


def _fields(buf: bytes, start: int = 0, end: Optional[int] = None) -> Iterator[Tuple[int, int, int, int]]:
    """(field, wire type, start, end) of each field; for type 2, start..end is the payload."""
    end = len(buf) if end is None else end
    pos = start
    while pos < end:
        key, pos = _varint(buf, pos)
        f, t = key >> 3, key & 7
        if t == 2:
            n, pos = _varint(buf, pos)
            yield f, t, pos, pos + n
            pos += n
            continue
        s = pos
        if t == 0:
            _, pos = _varint(buf, pos)
        elif t == 1:
            pos += 8
        elif t == 5:
            pos += 4
        else:
            raise ValueError("not a vector tile")
        yield f, t, s, pos


def _put_field(out: bytearray, f: int, payload: bytes) -> None:
    _put_varint(out, f * 8 + 2)
    _put_varint(out, len(payload))
    out += payload


class Layer:
    __slots__ = ("name", "version", "extent", "keys", "values", "features", "raw")

    def __init__(self) -> None:
        self.name, self.version, self.extent = "", 2, 4096
        self.keys: List[str] = []
        self.values: List[bytes] = []
        self.features: List[bytes] = []
        self.raw: Optional[bytes] = None

    def value_of(self, feature: bytes, key: str) -> Optional[str]:
        """A feature's string value for key, or None."""
        try:
            k = self.keys.index(key)
        except ValueError:
            return None
        for f, t, s, e in _fields(feature):
            if f == 2 and t == 2:
                pos, n = s, 0
                while pos < e:
                    v, pos = _varint(feature, pos)
                    if n % 2 == 0 and v == k:
                        val, pos = _varint(feature, pos)
                        for vf, vt, vs, ve in _fields(self.values[val]):
                            if vf == 1 and vt == 2:
                                return self.values[val][vs:ve].decode("utf-8", "replace")
                        return None
                    n += 1
        return None


def read_layers(tile: bytes) -> List[Layer]:
    layers = []
    for f, t, s, e in _fields(tile):
        if f != 3 or t != 2:
            continue
        L = Layer()
        L.raw = tile[s:e]
        for lf, lt, ls, le in _fields(tile, s, e):
            if lf == 1:
                L.name = tile[ls:le].decode("utf-8")
            elif lf == 2:
                L.features.append(tile[ls:le])
            elif lf == 3:
                L.keys.append(tile[ls:le].decode("utf-8"))
            elif lf == 4:
                L.values.append(tile[ls:le])
            elif lf == 5:
                L.extent = _varint(tile, ls)[0]
            elif lf == 15:
                L.version = _varint(tile, ls)[0]
        layers.append(L)
    return layers


def write_layer(L: Layer) -> bytes:
    out = bytearray()
    _put_varint(out, 15 * 8)
    _put_varint(out, L.version)
    _put_field(out, 1, L.name.encode("utf-8"))
    for feat in L.features:
        _put_field(out, 2, feat)
    for k in L.keys:
        _put_field(out, 3, k.encode("utf-8"))
    for v in L.values:
        _put_field(out, 4, v)
    _put_varint(out, 5 * 8)
    _put_varint(out, L.extent)
    return bytes(out)


def join_layers(layers: List[Layer]) -> Layer:
    """One layer with every feature of these same-named layers; a feature repeated in two files
    (regions overlap a little at their borders) is kept once."""
    J = Layer()
    J.name, J.version, J.extent = layers[0].name, layers[0].version, layers[0].extent
    k_at: Dict[str, int] = {}
    v_at: Dict[bytes, int] = {}
    seen = set()
    for L in layers:
        if L.extent != J.extent:
            continue
        km = [k_at.setdefault(k, len(k_at)) for k in L.keys]
        vm = [v_at.setdefault(v, len(v_at)) for v in L.values]
        for feat in L.features:
            out = bytearray()
            for f, t, s, e in _fields(feat):
                if f == 2 and t == 2:
                    tags = bytearray()
                    pos, n = s, 0
                    while pos < e:
                        v, pos = _varint(feat, pos)
                        _put_varint(tags, vm[v] if n % 2 else km[v])
                        n += 1
                    _put_field(out, 2, bytes(tags))
                elif t == 2:
                    _put_field(out, f, feat[s:e])
                else:
                    _put_varint(out, f * 8 + t)
                    out += feat[s:e]
            b = bytes(out)
            if b not in seen:
                seen.add(b)
                J.features.append(b)
    J.keys = list(k_at)
    J.values = list(v_at)
    return J


FeatureFilter = Callable[[Layer, bytes], bool]


def join_tiles(tiles: Iterable[Tuple[bytes, Optional[FeatureFilter]]]) -> bytes:
    """One tile from several. Each comes with an optional keep(layer, feature) filter."""
    by_name: Dict[str, List[Layer]] = {}
    for data, keep in tiles:
        for L in read_layers(data):
            if keep is not None:
                kept = [f for f in L.features if keep(L, f)]
                if len(kept) != len(L.features):
                    L.features, L.raw = kept, None
                if not kept:
                    continue
            by_name.setdefault(L.name, []).append(L)
    out = bytearray()
    for name, layers in by_name.items():
        if len(layers) == 1:
            body = layers[0].raw if layers[0].raw is not None else write_layer(layers[0])
        else:
            body = write_layer(join_layers(layers))
        _put_field(out, 3, body)
    return bytes(out)
