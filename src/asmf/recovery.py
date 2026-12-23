"""Versioned, checksummed export/import for portable ASMF memory archives."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .models import MemoryRecord, SCHEMA_VERSION

ARCHIVE_FORMAT = "asmf-memory-archive"


def _canonical_json(data: Any) -> bytes:
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def export_archive(records: list[MemoryRecord]) -> dict[str, Any]:
    """Build an archive object and checksum its canonical payload."""
    ids = [record.record_id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Archive cannot contain duplicate record IDs")
    payload = {
        "format": ARCHIVE_FORMAT,
        "schema_version": SCHEMA_VERSION,
        "records": [record.to_dict() for record in records],
    }
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
    return {**payload, "sha256": digest}


def write_archive(records: list[MemoryRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    archive = export_archive(records)
    temp_path = path.with_name(path.name + ".tmp")
    try:
        temp_path.write_text(
            json.dumps(archive, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def import_archive(source: str | Path | dict[str, Any]) -> list[MemoryRecord]:
    """Validate archive structure/checksum and return typed memory records."""
    if isinstance(source, dict):
        archive = source
    else:
        try:
            archive = json.loads(Path(source).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read ASMF archive: {exc}") from exc

    if archive.get("format") != ARCHIVE_FORMAT:
        raise ValueError("Not an ASMF memory archive")
    if archive.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported archive schema: {archive.get('schema_version')!r}")
    records_data = archive.get("records")
    if not isinstance(records_data, list):
        raise ValueError("Invalid archive: records must be a list")

    payload = {
        "format": archive["format"],
        "schema_version": archive["schema_version"],
        "records": records_data,
    }
    expected = hashlib.sha256(_canonical_json(payload)).hexdigest()
    if archive.get("sha256") != expected:
        raise ValueError("Archive checksum mismatch; data may be corrupted or altered")

    records = [MemoryRecord.from_dict(row) for row in records_data]
    if len({record.record_id for record in records}) != len(records):
        raise ValueError("Archive contains duplicate record IDs")
    return records
