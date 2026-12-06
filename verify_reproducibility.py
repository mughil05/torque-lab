"""Verify the locally available source checkout and database against the lockfile."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCKFILE = ROOT / "reproducibility.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision(source_dir: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(source_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def git_remote_url(source_dir: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(source_dir), "remote", "get-url", "origin"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def verify_reproducibility(
    lockfile: Path = LOCKFILE,
    source_dir: Path | None = None,
    database: Path | None = None,
) -> dict[str, str]:
    lock = json.loads(lockfile.read_text(encoding="utf-8"))
    source_dir = source_dir or ROOT / lock["source_directory"]
    database = database or ROOT / lock["database_path"]
    expected_revision = lock["source_revision"]
    expected_sha256 = lock["database_sha256"]
    expected_repository = lock["source_repository"]

    if not source_dir.is_dir():
        raise ValueError(f"Upstream source checkout not found: {source_dir}")
    try:
        actual_repository = git_remote_url(source_dir)
        actual_revision = git_revision(source_dir)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"Could not read Git revision from {source_dir}: {exc}") from exc
    if actual_repository != expected_repository:
        raise ValueError(
            "Upstream source URL mismatch: "
            f"expected {expected_repository}, found {actual_repository}"
        )
    if actual_revision != expected_revision:
        raise ValueError(
            "Upstream source revision mismatch: "
            f"expected {expected_revision}, found {actual_revision}"
        )

    if not database.is_file():
        raise ValueError(f"Upstream database not found: {database}")
    actual_sha256 = sha256_file(database)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "Upstream database SHA-256 mismatch: "
            f"expected {expected_sha256}, found {actual_sha256}"
        )
    return {
        "source_repository": actual_repository,
        "source_revision": actual_revision,
        "database_sha256": actual_sha256,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lockfile", type=Path, default=LOCKFILE)
    parser.add_argument("--source-dir", type=Path, help="override upstream checkout path")
    parser.add_argument("--database", type=Path, help="override SQLite database path")
    args = parser.parse_args()
    try:
        verified = verify_reproducibility(args.lockfile, args.source_dir, args.database)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Reproducibility verification failed: {exc}", file=sys.stderr)
        return 1
    print(f"Verified upstream repository: {verified['source_repository']}")
    print(f"Verified upstream revision: {verified['source_revision']}")
    print(f"Verified database SHA-256: {verified['database_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
