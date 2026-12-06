"""Fetch the exact upstream revision recorded in reproducibility.json."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from verify_reproducibility import LOCKFILE, ROOT, verify_reproducibility


def prepare_source(lockfile: Path = LOCKFILE, *, rights_confirmed: bool = False) -> dict[str, str]:
    if not rights_confirmed:
        raise PermissionError(
            "Source acquisition is disabled until you have independently confirmed the rights "
            "for the third-party data. Use the synthetic demo or provide an authorized local copy."
        )
    lock = json.loads(lockfile.read_text(encoding="utf-8"))
    destination = ROOT / lock["source_directory"]
    database = ROOT / lock["database_path"]
    if destination.exists():
        try:
            return verify_reproducibility(lockfile, destination, database)
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(
                f"Source directory already exists but does not match the lockfile: {destination}. "
                "It was left untouched; move it yourself before preparing a clean checkout."
            ) from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".torquelab-source-", dir=destination.parent))
    try:
        subprocess.run(
            ["git", "clone", "--no-checkout", lock["source_repository"], str(temporary)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(temporary), "checkout", "--detach", lock["source_revision"]],
            check=True,
        )
        temporary_database = temporary / Path(lock["database_path"]).relative_to(
            lock["source_directory"]
        )
        verified = verify_reproducibility(lockfile, temporary, temporary_database)
        temporary.rename(destination)
        return verified
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError):
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rights-confirmed", action="store_true",
        help="Confirm that you have independently verified rights to acquire and use the source data.",
    )
    args = parser.parse_args()
    try:
        verified = prepare_source(rights_confirmed=args.rights_confirmed)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, json.JSONDecodeError, PermissionError) as exc:
        print(f"Source preparation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Prepared upstream revision: {verified['source_revision']}")
    print(f"Verified database SHA-256: {verified['database_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
