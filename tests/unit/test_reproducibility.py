import hashlib
import json
from pathlib import Path

import pytest

import prepare_source as preparer
import verify_reproducibility as verifier


def make_lock(tmp_path, monkeypatch, *, revision="abc123", database_bytes=b"fixture database"):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    database = tmp_path / "cars.db"
    database.write_bytes(database_bytes)
    lockfile = tmp_path / "reproducibility.json"
    lockfile.write_text(json.dumps({
        "source_repository": "https://example.invalid/source.git",
        "source_revision": revision,
        "database_path": "cars.db",
        "database_sha256": hashlib.sha256(database_bytes).hexdigest(),
    }), encoding="utf-8")
    monkeypatch.setattr(
        verifier, "git_remote_url", lambda _path: "https://example.invalid/source.git"
    )
    monkeypatch.setattr(verifier, "git_revision", lambda _path: revision)
    return lockfile, source_dir, database


def test_verifies_source_revision_and_database_fingerprint(tmp_path, monkeypatch):
    lockfile, source_dir, database = make_lock(tmp_path, monkeypatch)

    actual = verifier.verify_reproducibility(lockfile, source_dir, database)

    assert actual["source_revision"] == "abc123"
    assert actual["source_repository"] == "https://example.invalid/source.git"
    assert actual["database_sha256"] == hashlib.sha256(database.read_bytes()).hexdigest()


def test_rejects_source_revision_mismatch(tmp_path, monkeypatch):
    lockfile, source_dir, database = make_lock(tmp_path, monkeypatch, revision="actual")
    lock = json.loads(lockfile.read_text(encoding="utf-8"))
    lock["source_revision"] = "expected"
    lockfile.write_text(json.dumps(lock), encoding="utf-8")

    with pytest.raises(ValueError, match="source revision mismatch"):
        verifier.verify_reproducibility(lockfile, source_dir, database)


def test_rejects_source_repository_mismatch(tmp_path, monkeypatch):
    lockfile, source_dir, database = make_lock(tmp_path, monkeypatch)
    monkeypatch.setattr(verifier, "git_remote_url", lambda _path: "https://wrong.invalid/repo.git")

    with pytest.raises(ValueError, match="source URL mismatch"):
        verifier.verify_reproducibility(lockfile, source_dir, database)


def test_rejects_database_fingerprint_mismatch(tmp_path, monkeypatch):
    lockfile, source_dir, database = make_lock(tmp_path, monkeypatch)
    database.write_bytes(b"changed database")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verifier.verify_reproducibility(lockfile, source_dir, database)


def test_clean_source_preparation_checks_before_promoting_checkout(tmp_path, monkeypatch):
    source_dir = tmp_path / "sources" / "upstream"
    lockfile = tmp_path / "reproducibility.json"
    lock = {
        "source_repository": "https://example.invalid/source.git",
        "source_revision": "abc123",
        "source_directory": "sources/upstream",
        "database_path": "sources/upstream/public/data/cars.db",
        "database_sha256": "expected-hash",
    }
    lockfile.write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setattr(preparer, "ROOT", tmp_path)
    calls = []

    def fake_git(args, check):
        calls.append(args)
        if args[1] == "clone":
            checkout = Path(args[-1])
            database = checkout / "public/data/cars.db"
            database.parent.mkdir(parents=True)
            database.write_bytes(b"fixture")

    monkeypatch.setattr(preparer.subprocess, "run", fake_git)
    monkeypatch.setattr(
        preparer,
        "verify_reproducibility",
        lambda _lockfile, checkout, database: (
            {"source_revision": "abc123", "database_sha256": "expected-hash"}
            if checkout.is_dir() and database.is_file()
            else pytest.fail("verification must run before the checkout is promoted")
        ),
    )

    with pytest.raises(PermissionError, match="rights"):
        preparer.prepare_source(lockfile)
    assert not calls
    result = preparer.prepare_source(lockfile, rights_confirmed=True)

    assert result["source_revision"] == "abc123"
    assert source_dir.is_dir()
    assert (source_dir / "public/data/cars.db").read_bytes() == b"fixture"
    assert len(calls) == 2
