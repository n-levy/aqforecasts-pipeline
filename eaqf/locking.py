"""Hashing and daily manifests for forecast locking (protocol draft v0, section 5).

The manifest is what gets committed publicly and timestamped by a third
party.  Creating the external timestamp is outside this module.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path

# Manifest schema.  1 (until 21 Nov 2026): no version field, cams_<day>.csv and
# observations_used_<day>.csv stored plain.  2: "schema_version", gzipped
# cams table (cams_<day>.csv.gz, hash of the .gz file as stored), the contender
# window listed as "input_files" (frozen daily observation files) plus a lock-time
# tail file, "partial" and "missing_slots".
SCHEMA_VERSION = 2
GZIP_LEVEL = 9


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_gz_bytes(df, **to_csv_kwargs) -> bytes:
    """The csv text of a table, gzipped reproducibly: header mtime 0, no file name,
    fixed compression level.  The same table always gives the same bytes (with the
    same zlib); the hash is taken over these bytes as stored."""
    text = df.to_csv(None, index=False, lineterminator="\n", **to_csv_kwargs)
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=GZIP_LEVEL, mtime=0) as g:
        g.write(text.encode("utf-8"))
    return buf.getvalue()


def write_csv_gz(df, path, **to_csv_kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(csv_gz_bytes(df, **to_csv_kwargs))
    return path


def file_entry(path) -> dict:
    p = Path(path)
    return {"file": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}


def build_manifest(issue_date: str, files: dict) -> dict:
    """files maps a role name (e.g. 'cams_mos', 'contender_30d_rbc') to a path."""
    entries = {role: file_entry(files[role]) for role in sorted(files)}
    return {"schema_version": SCHEMA_VERSION, "issue_date": issue_date, "hash": "sha256", "files": entries}


def manifest_bytes(manifest: dict) -> bytes:
    """Canonical serialisation: the bytes that are committed and timestamped."""
    return (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")


def verify_file(manifest: dict, role: str, path) -> bool:
    entry = manifest["files"].get(role)
    return entry is not None and entry["sha256"] == sha256_file(path)
