"""Build the road network of one map region, for directions in the browser.

    python scripts/build_road_graph.py --pbf data/sovereign_tiles/asia-india-eastern-zone-latest.osm.pbf \\
        --slug asia-india-eastern-zone

Writes data/sovereign_tiles/openalbedo-roads-<slug>.bin. Directions are worked out on the user's own
phone or browser from this file, so they cost nothing to serve, keep working offline once the area is
loaded, and no trip leaves the device.

The file is split into squares of 0.25 degrees (about 28 km). A route in a city needs only a few of
them, and the browser reads just those with HTTP range requests, the same way the map reads its tiles.
One file per region keeps the dataset to a few hundred files.

Layout (little-endian):

    b"OAROADS1"  u32 index length  index (JSON)  square, square, ...   (each square gzip-compressed)

The index lists every square: "ix_iy" -> [offset, length, first node id, node count], where ix and iy
are floor(lon / 0.25) and floor(lat / 0.25). Node ids run square by square, so the square holding any
node is found from the index alone. A square, once decompressed:

    u32 nodes n, u32 edges m, u32 shape points g, u32 names bytes
    i32 lat[n], i32 lon[n]                 micro-degrees
    u32 first_edge[n + 1]                  edges of node i are first_edge[i] .. first_edge[i + 1] - 1
    u32 to[m]                              node id (may be in another square)
    u32 length_dm[m]                       decimetres
    u32 name[m]                            index into names, 0xFFFFFFFF for none
    u32 first_point[m + 1]                 shape points of edge e, between its two ends
    i32 points[2 g]                        lat, lon pairs, micro-degrees
    u8 speed[m]                            km/h by car
    u8 modes[m]                            1 car, 2 bicycle, 4 on foot, in this direction;
                                           8 marks a roundabout (for "take the 2nd exit")
    u8 road_class[m]                       index into CLASSES
    names                                  JSON list of road names

Main roads for long routes. A route of a few hundred kilometres would otherwise read every street of
every square along the way (about 1 MB each). So the file also holds a second, much smaller layer:
motorways, trunk, primary and secondary roads only, in squares of 1 degree, with the stretches between
main-road junctions joined into one link (cut at the first junction past CHAIN_M, so no link jumps past
a town). The
router uses it away from both ends of a route; near the ends it uses every street. The index lists it
under "far": {"cell_deg": 1, "max_class": 3, "chain_m": ..., "cells": {"ix_iy": [offset, length, nodes]}}.
A far square has the layout above with two more columns, so its nodes keep their ids from the full
layer and a route can move between the two at any main-road junction:

    u32 id[n]                              after the four counts: node ids, ascending
    ...                                    then lat, lon, first_edge ... as above, and after points:
    i32 to_lat[m], i32 to_lon[m]           where each link ends, before speed / modes / road_class

speed is the average over the joined link. Neighbouring region files share the junctions near their
border (Geofabrik keeps whole ways), at the same coordinates: the router joins files there.

Data: OpenStreetMap contributors, ODbL. Needs pyosmium and numpy.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import struct
import sys
import time
from array import array
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "sovereign_tiles"
MAGIC = b"OAROADS1"
CELL_DEG = 0.25
FAR_DEG = 1.0        # squares of the main-road layer
FAR_MAX_CLASS = 3    # motorway, trunk, primary, secondary (and their links)
CHAIN_M = 5000.0     # longest joined main-road link
# 2: roundabout flags and the main-road layer. "version" is the index's first key, so the daily
# planner reads it from the first bytes of a published file (discover_geofabrik_regions.py).
FORMAT_VERSION = 2
CAR, BIKE, FOOT = 1, 2, 4
ROUNDABOUT = 8      # not a mode: a flag in the same byte, so older routers simply ignore it
NO_NAME = 0xFFFFFFFF

CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "service",
           "living_street", "road", "track", "path", "footway", "cycleway", "pedestrian", "steps", "bridleway"]
# Usual car speeds in km/h where a road has no speed limit. Set for Indian roads; real limits win.
CAR_SPEED = {"motorway": 80, "trunk": 60, "primary": 50, "secondary": 40, "tertiary": 35, "unclassified": 30,
             "residential": 25, "service": 15, "living_street": 10, "road": 25, "track": 15}
NO_ACCESS = {"no", "private", "agricultural", "forestry", "delivery", "military"}


def road_class(highway: str) -> Optional[str]:
    """'primary_link' -> 'primary'; None for things that are not ways people travel on."""
    base = highway[:-5] if highway.endswith("_link") else highway
    return base if base in CLASSES else None


def parse_speed(text: Optional[str]) -> Optional[int]:
    """'50', '50 km/h', '30 mph' -> km/h; None for anything else ('signals', 'none')."""
    if not text:
        return None
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kmh|kph)?\s*$", text.split(";")[0])
    if not m:
        return None
    v = float(m.group(1)) * (1.609 if m.group(2) == "mph" else 1.0)
    return int(min(max(v, 5), 130))


def modes(tags: Dict[str, str], cls: str) -> Tuple[int, int]:
    """Who may use a way (car, bicycle, on foot), forwards and backwards along it."""
    access = tags.get("access", "")
    car = cls in CAR_SPEED and access not in NO_ACCESS
    if tags.get("motor_vehicle") in NO_ACCESS or tags.get("motorcar") in NO_ACCESS:
        car = False
    if tags.get("motor_vehicle") == "yes" or tags.get("motorcar") == "yes":
        car = cls in CAR_SPEED
    bike = cls not in ("motorway", "steps", "footway", "pedestrian") and access not in NO_ACCESS
    if tags.get("bicycle") in ("yes", "designated", "permissive"):
        bike = True
    elif tags.get("bicycle") in NO_ACCESS or tags.get("bicycle") == "use_sidepath":
        bike = False
    foot = cls not in ("motorway",) and access not in NO_ACCESS
    if tags.get("foot") in ("yes", "designated", "permissive"):
        foot = True
    elif tags.get("foot") in NO_ACCESS or tags.get("foot") == "use_sidepath":
        foot = False

    oneway = tags.get("oneway", "")
    if tags.get("junction") in ("roundabout", "circular") or cls == "motorway":
        oneway = oneway or "yes"
    fwd = back = 0
    fwd |= CAR if car else 0
    fwd |= BIKE if bike else 0
    fwd |= FOOT if foot else 0
    back = fwd
    if oneway in ("yes", "true", "1"):
        back &= ~CAR
        if tags.get("oneway:bicycle") != "no":
            back &= ~BIKE
    elif oneway == "-1":
        fwd &= ~CAR
        if tags.get("oneway:bicycle") != "no":
            fwd &= ~BIKE
    return fwd, back


def cell_key(lat: float, lon: float) -> str:
    return f"{math.floor(lon / CELL_DEG)}_{math.floor(lat / CELL_DEG)}"


class _Ways:
    """Every way people travel on, with node ids and positions, read in one pass."""

    def __init__(self):
        self.refs = array("q")
        self.lat = array("i")
        self.lon = array("i")
        self.way_start = array("q", [0])
        self.cls = array("B")
        self.fwd = array("B")
        self.back = array("B")
        self.speed = array("B")
        self.name = array("I")
        self.names: Dict[str, int] = {}

    def add(self, tags: Dict[str, str], nodes: List[Tuple[int, float, float]]) -> None:
        cls = road_class(tags.get("highway", ""))
        if cls is None or tags.get("area") == "yes" or len(nodes) < 2:
            return
        if tags.get("highway") == "construction" or tags.get("construction"):
            return
        fwd, back = modes(tags, cls)
        if not (fwd or back):
            return
        if tags.get("junction") in ("roundabout", "circular"):
            fwd |= ROUNDABOUT if fwd else 0
            back |= ROUNDABOUT if back else 0
        speed = parse_speed(tags.get("maxspeed")) or CAR_SPEED.get(cls, 10)
        name = tags.get("name:en") or tags.get("name") or ""
        ref = tags.get("ref") or ""
        label = f"{name} ({ref})" if name and ref and ref not in name else (name or ref)
        nid = NO_NAME
        if label:
            nid = self.names.setdefault(label, len(self.names))
        for ref_id, la, lo in nodes:
            self.refs.append(ref_id)
            self.lat.append(int(round(la * 1e6)))
            self.lon.append(int(round(lo * 1e6)))
        self.way_start.append(len(self.refs))
        self.cls.append(CLASSES.index(cls))
        self.fwd.append(fwd)
        self.back.append(back)
        self.speed.append(min(speed, 255))
        self.name.append(nid)


def read_pbf(path: Path, log=print) -> _Ways:
    import osmium

    ways = _Ways()

    class Handler(osmium.SimpleHandler):
        def way(self, w):
            if "highway" not in w.tags:
                return
            try:
                nodes = [(n.ref, n.lat, n.lon) for n in w.nodes]
            except osmium.InvalidLocationError:
                nodes = [(n.ref, n.lat, n.lon) for n in w.nodes if n.location.valid()]
            ways.add({t.k: t.v for t in w.tags}, nodes)

    started = time.time()
    Handler().apply_file(str(path), locations=True, idx="flex_mem")
    log(f"read {len(ways.way_start) - 1:,} ways, {len(ways.refs):,} way nodes in {time.time() - started:.0f}s")
    return ways


def _haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371008.8 * 2 * np.arcsin(np.sqrt(np.minimum(1.0, a)))


class NoRoads(SystemExit):
    """The region has no road anyone may travel on (an uninhabited island)."""


def build_graph(ways: _Ways, log=print) -> Dict[str, object]:
    """Junctions become nodes; the stretches of way between them become edges, both directions."""
    refs = np.frombuffer(ways.refs, dtype=np.int64)
    lat = np.frombuffer(ways.lat, dtype=np.int32)
    lon = np.frombuffer(ways.lon, dtype=np.int32)
    starts = np.frombuffer(ways.way_start, dtype=np.int64)
    if len(refs) == 0:
        raise NoRoads("No roads in this file.")

    uniq, inverse, counts = np.unique(refs, return_inverse=True, return_counts=True)
    is_node = counts[inverse] > 1                 # shared by two ways, or used twice by one
    is_node[starts[:-1]] = True                   # way ends
    is_node[starts[1:] - 1] = True

    # Number the junctions square by square, so a square's nodes have consecutive ids.
    pos = np.nonzero(is_node)[0]
    node_ref, first_pos = np.unique(refs[pos], return_index=True)
    node_pos = pos[first_pos]
    n_lat, n_lon = lat[node_pos], lon[node_pos]
    ix = np.floor(n_lon / 1e6 / CELL_DEG).astype(np.int64)
    iy = np.floor(n_lat / 1e6 / CELL_DEG).astype(np.int64)
    order = np.lexsort((n_lat, iy, ix))
    node_ref, n_lat, n_lon, ix, iy = node_ref[order], n_lat[order], n_lon[order], ix[order], iy[order]
    node_id_of_ref = dict(zip(node_ref.tolist(), range(len(node_ref))))
    log(f"{len(node_ref):,} junctions")

    seg = np.zeros(len(refs), dtype=np.float64)   # metres from the previous point of the same way
    seg[1:] = _haversine_m(lat[:-1] / 1e6, lon[:-1] / 1e6, lat[1:] / 1e6, lon[1:] / 1e6)
    seg[starts[:-1]] = 0.0
    cum = np.cumsum(seg)

    e_from, e_to, e_len, e_speed, e_modes, e_cls, e_name, e_pts = [], [], [], [], [], [], [], []
    is_node_l = is_node
    for w in range(len(starts) - 1):
        a, b = int(starts[w]), int(starts[w + 1])
        stops = np.nonzero(is_node_l[a:b])[0] + a
        fwd, back, spd, cls, nm = ways.fwd[w], ways.back[w], ways.speed[w], ways.cls[w], ways.name[w]
        for s, t in zip(stops[:-1], stops[1:]):
            u, v = node_id_of_ref[int(refs[s])], node_id_of_ref[int(refs[t])]
            if u == v and t - s < 2:
                continue
            length = float(cum[t] - cum[s])
            inner = (int(s) + 1, int(t))
            if fwd:
                e_from.append(u); e_to.append(v); e_modes.append(fwd); e_pts.append((inner, False))
                e_len.append(length); e_speed.append(spd); e_cls.append(cls); e_name.append(nm)
            if back:
                e_from.append(v); e_to.append(u); e_modes.append(back); e_pts.append((inner, True))
                e_len.append(length); e_speed.append(spd); e_cls.append(cls); e_name.append(nm)
    log(f"{len(e_from):,} one-way edges")
    return {"node_lat": n_lat, "node_lon": n_lon, "ix": ix, "iy": iy, "e_from": np.asarray(e_from, dtype=np.int64),
            "e_to": e_to, "e_len": e_len, "e_speed": e_speed, "e_modes": e_modes, "e_cls": e_cls, "e_name": e_name,
            "e_pts": e_pts, "lat": lat, "lon": lon, "names": list(ways.names)}


def _cell_blob(g: Dict[str, object], node_ids: np.ndarray, edges: np.ndarray) -> bytes:
    """One square, as laid out in the module notes, before compression."""
    first = int(node_ids[0])
    n, m = len(node_ids), len(edges)
    e_from = g["e_from"][edges] - first
    first_edge = np.zeros(n + 1, dtype=np.uint32)
    np.add.at(first_edge, e_from + 1, 1)
    first_edge = np.cumsum(first_edge, dtype=np.uint32)

    names_local: Dict[int, int] = {}
    names_out: List[str] = []
    name_col = np.empty(m, dtype=np.uint32)
    to = np.empty(m, dtype=np.uint32)
    length_dm = np.empty(m, dtype=np.uint32)
    speed = np.empty(m, dtype=np.uint8)
    modes_col = np.empty(m, dtype=np.uint8)
    cls = np.empty(m, dtype=np.uint8)
    first_point = np.zeros(m + 1, dtype=np.uint32)
    pts: List[np.ndarray] = []
    lat, lon = g["lat"], g["lon"]
    for k, e in enumerate(edges.tolist()):
        to[k] = g["e_to"][e]
        length_dm[k] = min(int(round(g["e_len"][e] * 10)), 0xFFFFFFFF)
        speed[k] = g["e_speed"][e]
        modes_col[k] = g["e_modes"][e]
        cls[k] = g["e_cls"][e]
        nm = g["e_name"][e]
        if nm == NO_NAME:
            name_col[k] = NO_NAME
        else:
            if nm not in names_local:
                names_local[nm] = len(names_out)
                names_out.append(g["names"][nm])
            name_col[k] = names_local[nm]
        (a, b), rev = g["e_pts"][e]
        if b > a:
            p = np.empty(2 * (b - a), dtype=np.int32)
            la, lo = lat[a:b], lon[a:b]
            if rev:
                la, lo = la[::-1], lo[::-1]
            p[0::2], p[1::2] = la, lo
            pts.append(p)
        first_point[k + 1] = first_point[k] + (b - a)
    points = np.concatenate(pts) if pts else np.empty(0, dtype=np.int32)
    names_bytes = json.dumps(names_out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    parts = [struct.pack("<IIII", n, m, int(first_point[-1]), len(names_bytes)),
             g["node_lat"][node_ids].astype(np.int32).tobytes(), g["node_lon"][node_ids].astype(np.int32).tobytes(),
             first_edge.tobytes(), to.tobytes(), length_dm.tobytes(), name_col.tobytes(), first_point.tobytes(),
             points.astype(np.int32).tobytes(), speed.tobytes(), modes_col.tobytes(), cls.tobytes(), names_bytes]
    return b"".join(parts)


def far_layer(g: Dict[str, object], log=print) -> Dict[str, Tuple[List[int], list]]:
    """The main-road layer: links between main-road junctions, grouped by the 1-degree square of their
    start. Returns square key -> (nodes, links): every kept junction in the square (also those with no
    link out, such as the end of a one-way road, so the router knows the main roads stop there) and
    [(from, to, length_m, seconds_by_car, modes, class, name, points)], where points index the way-point
    arrays (lat, lon) in order between the two ends, and -1 - node for a joined junction.

    A node is kept when it is not simply a point along one road: it has other than two main-road
    neighbours, or the road changes name, modes or one-way-ness there. Long stretches are cut at the
    first junction past CHAIN_M, so that a route never needs to stop in the middle of a link to reach
    a nearby place."""
    cls = np.asarray(g["e_cls"], dtype=np.int64)
    major = np.nonzero(cls <= FAR_MAX_CLASS)[0]
    e_from, e_to = g["e_from"], np.asarray(g["e_to"], dtype=np.int64)
    outs: Dict[int, List[int]] = {}
    ins: Dict[int, List[int]] = {}
    for e in major.tolist():
        outs.setdefault(int(e_from[e]), []).append(e)
        ins.setdefault(int(e_to[e]), []).append(e)
    names, modes = g["e_name"], g["e_modes"]

    def sig(e: int) -> Tuple[int, int]:
        return names[e], modes[e]

    def is_chain(v: int) -> bool:
        o, i = outs.get(v, []), ins.get(v, [])
        nb = {int(e_to[e]) for e in o} | {int(e_from[e]) for e in i}
        if len(nb) != 2 or v in nb:
            return False
        a, b = sorted(nb)
        if len(o) == 1 and len(i) == 1:                       # one way through
            return int(e_from[i[0]]) != int(e_to[o[0]]) and sig(i[0]) == sig(o[0])
        if len(o) == 2 and len(i) == 2:                       # both ways through
            fwd = {int(e_to[e]): e for e in o}
            back = {int(e_from[e]): e for e in i}
            return set(fwd) == {a, b} == set(back) and sig(back[a]) == sig(fwd[b]) and sig(back[b]) == sig(fwd[a])
        return False

    nodes = set(outs) | set(ins)
    kept = {v for v in nodes if not is_chain(v)}
    # Cut long stretches, and closed loops of plain road with no junction at all.
    walked: set = set()

    def cut_from(k: int) -> None:
        for e in outs.get(k, []):
            prev, v, run = k, int(e_to[e]), g["e_len"][e]
            while v not in kept and v not in walked:
                walked.add(v)
                if run >= CHAIN_M:
                    kept.add(v)
                    run = 0.0
                nxt = [x for x in outs[v] if int(e_to[x]) != prev]
                if not nxt:
                    break
                e = nxt[0]
                run += g["e_len"][e]
                prev, v = v, int(e_to[e])

    for k in list(kept):
        cut_from(k)
    for v in nodes:
        if v not in kept and v not in walked:
            kept.add(v)
            cut_from(v)

    # Links from every kept node, following plain points to the next kept node.
    lat, lon = g["node_lat"], g["node_lon"]
    squares: Dict[str, Tuple[List[int], list]] = {}

    def square_of(v: int) -> Tuple[List[int], list]:
        key = f"{math.floor(lon[v] / 1e6 / FAR_DEG)}_{math.floor(lat[v] / 1e6 / FAR_DEG)}"
        return squares.setdefault(key, ([], []))

    for k in sorted(kept):
        square_of(k)[0].append(k)
        for e in outs.get(k, []):
            pts: List[int] = []
            length = seconds = 0.0
            prev, cur = k, e
            while True:
                (a, b), rev = g["e_pts"][cur]
                pts.extend(range(b - 1, a - 1, -1) if rev else range(a, b))
                length += g["e_len"][cur]
                seconds += g["e_len"][cur] / max(g["e_speed"][cur], 1) * 3.6
                v = int(e_to[cur])
                if v in kept:
                    break
                pts.append(-1 - v)                            # a joined node: its own position
                nxt = [x for x in outs[v] if int(e_to[x]) != prev]
                prev, cur = v, nxt[0]
            square_of(k)[1].append((k, v, length, seconds, modes[e], int(cls[e]), names[e], pts))
    log(f"main-road layer: {len(kept):,} junctions, {sum(len(x[1]) for x in squares.values()):,} links "
        f"(from {len(major):,}), {len(squares)} squares")
    return squares


def _far_blob(g: Dict[str, object], nodes: List[int], links: list) -> bytes:
    """One square of the main-road layer, as laid out in the module notes, before compression."""
    links = sorted(links, key=lambda x: x[0])
    ids = sorted(nodes)
    pos = {v: i for i, v in enumerate(ids)}
    n, m = len(ids), len(links)
    first_edge = np.zeros(n + 1, dtype=np.uint32)
    for x in links:
        first_edge[pos[x[0]] + 1] += 1
    first_edge = np.cumsum(first_edge, dtype=np.uint32)
    names_local: Dict[int, int] = {}
    names_out: List[str] = []
    to = np.empty(m, dtype=np.uint32)
    to_lat = np.empty(m, dtype=np.int32)
    to_lon = np.empty(m, dtype=np.int32)
    length_dm = np.empty(m, dtype=np.uint32)
    name_col = np.empty(m, dtype=np.uint32)
    speed = np.empty(m, dtype=np.uint8)
    modes_col = np.empty(m, dtype=np.uint8)
    cls = np.empty(m, dtype=np.uint8)
    first_point = np.zeros(m + 1, dtype=np.uint32)
    pts: List[int] = []
    lat, lon, n_lat, n_lon = g["lat"], g["lon"], g["node_lat"], g["node_lon"]
    for k, (u, v, length, seconds, md, c, nm, p) in enumerate(links):
        to[k], to_lat[k], to_lon[k] = v, n_lat[v], n_lon[v]
        length_dm[k] = min(int(round(length * 10)), 0xFFFFFFFF)
        speed[k] = max(1, min(255, int(round(length / seconds * 3.6)) if seconds > 0 else 1))
        modes_col[k], cls[k] = md, c
        if nm == NO_NAME:
            name_col[k] = NO_NAME
        else:
            if nm not in names_local:
                names_local[nm] = len(names_out)
                names_out.append(g["names"][nm])
            name_col[k] = names_local[nm]
        for i in p:
            if i < 0:
                pts.extend((int(n_lat[-1 - i]), int(n_lon[-1 - i])))
            else:
                pts.extend((int(lat[i]), int(lon[i])))
        first_point[k + 1] = len(pts) // 2
    names_bytes = json.dumps(names_out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ids_a = np.asarray(ids, dtype=np.uint32)
    parts = [struct.pack("<IIII", n, m, int(first_point[-1]), len(names_bytes)), ids_a.tobytes(),
             n_lat[ids_a].astype(np.int32).tobytes(), n_lon[ids_a].astype(np.int32).tobytes(),
             first_edge.tobytes(), to.tobytes(), length_dm.tobytes(), name_col.tobytes(), first_point.tobytes(),
             np.asarray(pts, dtype=np.int32).tobytes(), to_lat.tobytes(), to_lon.tobytes(),
             speed.tobytes(), modes_col.tobytes(), cls.tobytes(), names_bytes]
    return b"".join(parts)


def write_file(g: Dict[str, object], out: Path, slug: str, log=print) -> Dict[str, object]:
    n_nodes = len(g["node_lat"])
    ix, iy = g["ix"], g["iy"]
    # Edges by their start node; nodes are already in square order.
    e_order = np.argsort(g["e_from"], kind="stable")
    e_from_sorted = g["e_from"][e_order]
    keys = ix * 1_000_000 + iy
    boundaries = np.nonzero(np.diff(keys))[0] + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [n_nodes]])
    blobs, cells = [], {}
    for s, e in zip(starts.tolist(), ends.tolist()):
        node_ids = np.arange(s, e)
        lo, hi = np.searchsorted(e_from_sorted, [s, e])
        blob = gzip.compress(_cell_blob(g, node_ids, e_order[lo:hi]), compresslevel=9, mtime=0)
        cells[f"{int(ix[s])}_{int(iy[s])}"] = [0, len(blob), s, e - s]
        blobs.append(blob)
    far_cells: Dict[str, list] = {}
    for key, (nodes, links) in sorted(far_layer(g, log).items()):
        blob = gzip.compress(_far_blob(g, nodes, links), compresslevel=9, mtime=0)
        far_cells[key] = [0, len(blob), len(nodes)]
        blobs.append(blob)
    lat, lon = g["node_lat"] / 1e6, g["node_lon"] / 1e6
    index = {"version": FORMAT_VERSION, "region": slug, "cell_deg": CELL_DEG, "classes": CLASSES,
             "modes": {"car": CAR, "bicycle": BIKE, "foot": FOOT}, "flags": {"roundabout": ROUNDABOUT},
             "bounds": [round(float(lon.min()), 5), round(float(lat.min()), 5), round(float(lon.max()), 5), round(float(lat.max()), 5)],
             "nodes": n_nodes, "edges": int(len(g["e_from"])),
             "built": time.strftime("%Y-%m-%d", time.gmtime()),
             "source": "© OpenStreetMap contributors (ODbL)", "cells": cells,
             "far": {"cell_deg": FAR_DEG, "max_class": FAR_MAX_CLASS, "chain_m": CHAIN_M, "cells": far_cells}}
    # Offsets depend on the index length, which depends on the offsets: two passes settle it.
    for _ in range(3):
        head = json.dumps(index, separators=(",", ":")).encode("utf-8")
        offset = len(MAGIC) + 4 + len(head)
        for ref, blob in zip(list(cells.values()) + list(far_cells.values()), blobs):
            ref[0] = offset
            offset += len(blob)
        if len(json.dumps(index, separators=(",", ":")).encode("utf-8")) == len(head):
            break
    head = json.dumps(index, separators=(",", ":")).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        fh.write(MAGIC + struct.pack("<I", len(head)) + head)
        for blob in blobs:
            fh.write(blob)
    tmp.replace(out)
    log(f"{out.name}: {len(cells):,} squares, {out.stat().st_size / 1e6:.1f} MB")
    return index


def write_empty(out: Path, slug: str, log=print) -> Dict[str, object]:
    """A valid road file with no roads, for a region that has none: the region counts as done, so
    the daily run does not try it again every day, and directions there say there is no road."""
    index = {"version": FORMAT_VERSION, "region": slug, "cell_deg": CELL_DEG, "classes": CLASSES,
             "modes": {"car": CAR, "bicycle": BIKE, "foot": FOOT}, "flags": {"roundabout": ROUNDABOUT},
             "bounds": None, "nodes": 0, "edges": 0, "built": time.strftime("%Y-%m-%d", time.gmtime()),
             "source": "© OpenStreetMap contributors (ODbL)", "cells": {},
             "far": {"cell_deg": FAR_DEG, "max_class": FAR_MAX_CLASS, "chain_m": CHAIN_M, "cells": {}}}
    head = json.dumps(index, separators=(",", ":")).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(MAGIC + struct.pack("<I", len(head)) + head)
    log(f"{out.name}: no roads in this region, empty file written")
    return index


def roads_file_name(slug: str) -> str:
    slug = slug.strip().strip("-")
    if not slug or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in slug):
        raise ValueError(f"not a region slug: {slug!r}")
    return f"openalbedo-roads-{slug}.bin"


def main(argv: Optional[Iterable[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pbf", required=True, help="the region's .osm.pbf")
    ap.add_argument("--slug", required=True, help="region slug, for example asia-india-eastern-zone")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    a = ap.parse_args(list(argv) if argv is not None else None)
    log = lambda m: print(m, flush=True)  # noqa: E731
    started = time.time()
    out = Path(a.out_dir) / roads_file_name(a.slug)
    try:
        graph = build_graph(read_pbf(Path(a.pbf), log), log)
    except NoRoads:
        write_empty(out, a.slug, log)
    else:
        write_file(graph, out, a.slug, log)
    log(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
