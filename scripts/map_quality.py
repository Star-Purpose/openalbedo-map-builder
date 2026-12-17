"""How complete is each region of the map? Written after every daily run.

    python scripts/map_quality.py                       # prints the summary
    python scripts/map_quality.py --out data/map_quality.json --summary "$GITHUB_STEP_SUMMARY"

A region scores out of 100:
  40  its base map exists, less 1 a day once it is more than 30 days old (at most 20 off)
  30  it has an Overture buildings file
  30  it has a road network for directions
The weakest regions are listed first, so the founders can see each morning what is missing.
The daily job already rebuilds missing files first and the oldest next; this report shows
whether that is working.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

REPO = os.environ.get("HF_DATASET_REPO") or "StarPurpose/openalbedo-world-map"
MAP, BUILDINGS, ROADS = "openalbedo-", "openalbedo-buildings-", "openalbedo-roads-"
LEGACY = {"eastern-zone": "asia-india-eastern-zone"}  # the first map file kept its short name


def kind_and_slug(name: str) -> Optional[Tuple[str, str]]:
    if name.startswith(BUILDINGS) and name.endswith(".pmtiles"):
        return "buildings", name[len(BUILDINGS):-8]
    if name.startswith(ROADS) and name.endswith(".bin"):
        return "roads", name[len(ROADS):-4]
    if name.startswith(MAP) and name.endswith(".pmtiles"):
        slug = name[len(MAP):-8]
        return "map", LEGACY.get(slug, slug)
    return None


def score(files: Iterable[Tuple[str, int, Optional[dt.datetime]]], now: dt.datetime) -> Dict[str, Any]:
    """files: (name, bytes, last written). Returns the report."""
    regions: Dict[str, Dict[str, Any]] = {}
    for name, size, when in files:
        ks = kind_and_slug(name)
        if ks is None:
            continue
        kind, slug = ks
        r = regions.setdefault(slug, {"region": slug})
        r[kind + "_mb"] = round(size / 1e6, 1)
        if when is not None:
            r[kind + "_age_days"] = max(0, (now - when).days)
    out: List[Dict[str, Any]] = []
    for slug, r in regions.items():
        if "map_mb" not in r:
            continue  # buildings or roads left over for a region we no longer publish
        age = r.get("map_age_days", 0)
        s = 40 - min(20, max(0, age - 30)) + (30 if "buildings_mb" in r else 0) + (30 if "roads_mb" in r else 0)
        r["score"] = s
        r["missing"] = [k for k in ("buildings", "roads") if k + "_mb" not in r]
        out.append(r)
    out.sort(key=lambda r: (r["score"], r["region"]))
    n = len(out)
    return {
        "updated_at": now.isoformat(timespec="seconds"),
        "regions": n,
        "average_score": round(sum(r["score"] for r in out) / n, 1) if n else 0,
        "complete": sum(1 for r in out if r["score"] >= 100),
        "without_buildings": sum(1 for r in out if "buildings" in r["missing"]),
        "without_roads": sum(1 for r in out if "roads" in r["missing"]),
        "leftovers": sorted(s for s, r in regions.items() if "map_mb" not in r),
        "by_region": out,
    }


def summary_markdown(rep: Dict[str, Any], weakest: int = 15) -> str:
    lines = [
        "## OpenAlbedo Maps: how complete the map is",
        "",
        f"{rep['regions']} regions, average score **{rep['average_score']} / 100**, "
        f"{rep['complete']} complete.",
        f"Without buildings: {rep['without_buildings']}. Without roads for directions: {rep['without_roads']}.",
    ]
    if rep["leftovers"]:
        lines.append(f"Buildings or roads with no map (left over): {', '.join(rep['leftovers'])}.")
    lines += ["", f"### The {weakest} weakest regions", "", "| Region | Score | Missing | Map age (days) |", "|---|---|---|---|"]
    for r in rep["by_region"][:weakest]:
        lines.append(f"| {r['region']} | {r['score']} | {', '.join(r['missing']) or '-'} | {r.get('map_age_days', '?')} |")
    return "\n".join(lines) + "\n"


def published_files(repo: str = REPO) -> List[Tuple[str, int, Optional[dt.datetime]]]:
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    out = []
    for f in api.list_repo_tree(repo, repo_type="dataset", expand=True):
        if not hasattr(f, "size") or "/" in f.path:
            continue
        lc = getattr(f, "last_commit", None)
        when = getattr(lc, "date", None) if lc is not None else None
        if isinstance(when, dt.datetime) and when.tzinfo is None:
            when = when.replace(tzinfo=dt.timezone.utc)
        out.append((f.path, int(f.size or 0), when))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="write the full report here (JSON)")
    ap.add_argument("--summary", help="append a Markdown summary here (the GitHub run page)")
    a = ap.parse_args()
    rep = score(published_files(), dt.datetime.now(dt.timezone.utc))
    text = summary_markdown(rep)
    print(text)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    if a.summary:
        with open(a.summary, "a", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
