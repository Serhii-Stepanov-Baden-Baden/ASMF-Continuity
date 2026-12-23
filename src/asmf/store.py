"""Small JSON-backed local store for the ASMF prototype."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .models import MemoryRecord, SCHEMA_VERSION


class MemoryStore:
    """Persist user-approved records in a portable JSON file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema_version": SCHEMA_VERSION, "records": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read memory store {self.path}: {exc}") from exc
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported store schema: {data.get('schema_version')!r}")
        if not isinstance(data.get("records"), list):
            raise ValueError("Invalid memory store: records must be a list")
        return data

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temp_path = self.path.with_name(self.path.name + ".tmp")
        encoded = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        try:
            temp_path.write_text(encoded, encoding="utf-8")
            os.chmod(temp_path, 0o600)
            os.replace(temp_path, self.path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def add(self, record: MemoryRecord) -> None:
        if not record.consent:
            raise ValueError("Cannot persist memory without explicit consent")
        data = self._read()
        if any(row.get("record_id") == record.record_id for row in data["records"]):
            raise ValueError(f"Memory record already exists: {record.record_id}")
        data["records"].append(record.to_dict())
        self._write(data)

    def list_records(self) -> list[MemoryRecord]:
        return [MemoryRecord.from_dict(row) for row in self._read()["records"]]

    def get(self, record_id: str) -> MemoryRecord | None:
        for record in self.list_records():
            if record.record_id == record_id:
                return record
        return None

    def delete(self, record_id: str) -> bool:
        data = self._read()
        remaining = [row for row in data["records"] if row.get("record_id") != record_id]
        if len(remaining) == len(data["records"]):
            return False
        data["records"] = remaining
        self._write(data)
        return True
