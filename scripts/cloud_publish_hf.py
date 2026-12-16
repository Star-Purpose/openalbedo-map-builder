"""
Uploads compiled OpenAlbedo Sovereign World Map artifacts (.pmtiles, .db.gz)
directly to a Hugging Face Dataset repository ($0 free hosting) with artifact
validation and exponential-backoff retries for concurrent CI matrix uploads.

Required environment variables:
    HF_TOKEN         Hugging Face Write Access Token
    HF_DATASET_REPO  Target dataset repo, e.g. 'JIBITESH/openalbedo-world-map'
"""

import argparse
import hashlib
import os
from pathlib import Path
import time


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _remote_matches_sha256(api, repo_id: str, dest: str, local_sha256: str) -> bool:
    """Returns True if the destination path already exists on Hugging Face with the same SHA-256."""
    try:
        infos = api.get_paths_info(repo_id=repo_id, paths=[dest], repo_type="dataset")
        if not infos:
            return False
        info = infos[0]
        lfs = getattr(info, "lfs", None)
        remote_oid = getattr(lfs, "sha256", None) if lfs is not None else None
        if not remote_oid and isinstance(lfs, dict):
            remote_oid = lfs.get("sha256")
        return bool(remote_oid and remote_oid == local_sha256)
    except Exception:
        return False


def _validate_artifact(local_path: Path) -> None:
    if not local_path.exists() or not local_path.is_file():
        raise FileNotFoundError(f"Artifact not found or not a file: {local_path}")
    size = local_path.stat().st_size
    if size <= 0:
        raise ValueError(f"Artifact is empty (0 bytes): {local_path}")
    with open(local_path, "rb") as f:
        magic = f.read(7)
    if local_path.suffix == ".pmtiles" and not magic.startswith(b"PMTiles"):
        raise ValueError(f"Invalid PMTiles header in {local_path} (got {magic!r})")
    if local_path.name.startswith("openalbedo-roads-") and magic != b"OAROADS":
        raise ValueError(f"Invalid road network header in {local_path} (got {magic!r})")
    if local_path.suffix == ".gz" and not magic.startswith(b"\x1f\x8b"):
        raise ValueError(f"Invalid gzip header in {local_path} (got {magic[:2]!r})")


def main():
    parser = argparse.ArgumentParser(description="Upload OpenAlbedo map files to Hugging Face Dataset ($0 hosting)")
    parser.add_argument("--file", required=True, help="Local file path inside runner/server to upload")
    parser.add_argument("--path-in-repo", default="", help="Destination filename inside HF dataset repo")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip()
    repo_id = os.environ.get("HF_DATASET_REPO", "").strip()
    if not token or not repo_id:
        raise RuntimeError("Missing HF_TOKEN or HF_DATASET_REPO environment variables.")

    local_path = Path(args.file)
    _validate_artifact(local_path)

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    dest = args.path_in_repo.strip() or local_path.name
    size_mb = local_path.stat().st_size / (1024 * 1024)
    local_sha256 = _sha256_file(local_path)

    max_attempts = 6
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
            if _remote_matches_sha256(api, repo_id, dest, local_sha256):
                print(f"[SKIP] {dest} is already up-to-date on Hugging Face (sha256={local_sha256[:12]}...).")
                return
            print(f"[{attempt}/{max_attempts}] Uploading {local_path} ({size_mb:.2f} MB) -> huggingface.co/datasets/{repo_id}/{dest} ...")
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=dest,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"OpenAlbedo automated cloud map update: {dest}",
            )
            print(f"[DONE] Live public URL: https://huggingface.co/datasets/{repo_id}/resolve/main/{dest}")
            return
        except Exception as exc:
            last_exc = exc
            if attempt == max_attempts:
                break
            wait_s = min(60, 2 ** attempt)
            print(f"[WARN] HF upload attempt {attempt} failed ({exc}); retrying in {wait_s}s...")
            time.sleep(wait_s)

    raise RuntimeError(f"HF upload failed after {max_attempts} attempts: {last_exc}")


if __name__ == "__main__":
    main()
