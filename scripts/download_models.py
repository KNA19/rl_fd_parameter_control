"""Download the five fr_sarl_v1 thesis models from the GitHub Release and verify them.

The thesis models (``fr_ppo_seed_2026.zip`` ... ``fr_ppo_seed_2030.zip``) are no longer
stored in git. They are attached to the GitHub Release made from the ``v1.0-thesis`` tag.
This script puts them back where the code expects them,
``outputs/experiments/fr_sarl_v1/models/``, and checks every file's SHA-256 against
``scripts/fr_sarl_v1_models.sha256`` (committed to the repository).

Standard library only, so it runs before any dependency is installed:

    python scripts/download_models.py               # download missing models, verify all
    python scripts/download_models.py --verify-only # only check files already on disk

Safety rules:
- A file already present with the right checksum is left alone.
- A file already present with a *wrong* checksum is never overwritten; the script stops
  with an error so you can look at it.
- A download is written to a temporary file and only moved into place after its
  checksum matches.

Exit code 0 means every model is present and verified.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKSUMS = PROJECT_ROOT / "scripts" / "fr_sarl_v1_models.sha256"
DEFAULT_DEST = PROJECT_ROOT / "outputs" / "experiments" / "fr_sarl_v1" / "models"
DEFAULT_REPO = "KNA19/rl_fd_parameter_control"
DEFAULT_TAG = "v1.0-thesis"
CHUNK_SIZE = 1 << 16


def read_checksums(path: Path) -> dict[str, str]:
    """Read a ``sha256sum``-style file: ``<64 hex>  <file name>`` per line."""
    checksums: dict[str, str] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"{path}:{line_number}: expected '<sha256>  <file name>', got {raw_line!r}")
        digest, name = parts
        checksums[name.lstrip("*")] = digest.lower()
    if not checksums:
        raise ValueError(f"{path}: no checksums found")
    return checksums


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, expected: str) -> None:
    """Download ``url`` to a temp file next to ``target``; move it in place if the hash matches."""
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "frsarl-download-models"})
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".part", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(request, timeout=60) as response:
            for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
                digest.update(chunk)
                out.write(chunk)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(f"checksum mismatch for downloaded {target.name}: expected {expected}, got {actual}")
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="folder for the model zips (default: %(default)s)")
    parser.add_argument("--checksums", type=Path, default=DEFAULT_CHECKSUMS, help="sha256sum-style file (default: %(default)s)")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/name (default: %(default)s)")
    parser.add_argument("--tag", default=DEFAULT_TAG, help="release tag (default: %(default)s)")
    parser.add_argument("--verify-only", action="store_true", help="do not download; only verify files on disk")
    args = parser.parse_args(argv)

    checksums = read_checksums(args.checksums)
    base_url = f"https://github.com/{args.repo}/releases/download/{args.tag}"
    failures = 0

    for name, expected in sorted(checksums.items()):
        target = args.dest / name
        if target.exists():
            actual = sha256_of(target)
            if actual == expected:
                print(f"ok        {name}")
            else:
                print(f"MISMATCH  {name}: expected {expected}, found {actual}. Not overwritten; inspect or move it.")
                failures += 1
            continue
        if args.verify_only:
            print(f"MISSING   {name}")
            failures += 1
            continue
        url = f"{base_url}/{name}"
        try:
            download(url, target, expected)
            print(f"download  {name} (verified)")
        except (urllib.error.URLError, OSError, ValueError) as error:
            print(f"FAILED    {name} from {url}: {error}")
            failures += 1

    if failures:
        print(f"\n{failures} of {len(checksums)} model file(s) are missing or invalid.")
        return 1
    print(f"\nAll {len(checksums)} model files present and verified in {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
