"""Remove the map files on Hugging Face that repeat regions we already publish one by one.

    python scripts/hf_remove_duplicates.py            # only lists what it would remove
    python scripts/hf_remove_duplicates.py --apply    # removes them in one commit (needs HF_TOKEN)

The bundles were built before the daily job learned to skip Geofabrik's bundles. Every place
in them is also in a smaller regional file, so removing them loses nothing, saves about 5 GB,
and stops an app from picking a bundle when it should pick the region. South Africa is also
published inside "South Africa and Lesotho", so its own three files (map, buildings, roads)
repeat 1.7 GB. The daily workflow runs this with --apply, so a file listed here never comes back. The removal is
one commit on the dataset, so it can be undone from the dataset's history.
"""
import argparse
import os
import sys

from huggingface_hub import CommitOperationDelete, HfApi

REPO = os.environ.get("HF_DATASET_REPO") or "StarPurpose/openalbedo-world-map"
BUNDLES = [
    "openalbedo-australia-oceania.pmtiles",
    "openalbedo-central-america.pmtiles",
    "openalbedo-north-america-us-northeast.pmtiles",
    "openalbedo-north-america-us-pacific.pmtiles",
    "openalbedo-africa-south-africa.pmtiles",
    "openalbedo-buildings-africa-south-africa.pmtiles",
    "openalbedo-roads-africa-south-africa.bin",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    present = {f.path: f.size for f in api.list_repo_tree(REPO, repo_type="dataset") if hasattr(f, "size")}
    found = [p for p in BUNDLES if p in present]
    for p in found:
        print(f"{p}  {present[p] / 1e9:.2f} GB")
    print(f"{len(found)} files, {sum(present[p] for p in found) / 1e9:.2f} GB")
    if not found or not a.apply:
        return
    if not os.environ.get("HF_TOKEN"):
        sys.exit("Set HF_TOKEN (a write token for the dataset) first.")
    api.create_commit(repo_id=REPO, repo_type="dataset", commit_message="Remove bundle files that repeat smaller regions",
                      operations=[CommitOperationDelete(p) for p in found])
    print("Removed. regions.json and the dataset page are rewritten on the next workflow run.")


if __name__ == "__main__":
    main()
