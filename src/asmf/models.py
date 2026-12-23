"""Typed data models for the ASMF continuity prototype.

This prototype stores user-selected memory. It does not infer that the AI has
feelings, and it does not treat inferred emotion as a fact about a person.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

SCHEMA_VERSION = "0.1"
EmotionOrigin = Literal["user_reported", "system_inferred"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class EmotionalContext:
    """Optional emotional context with explicit provenance and uncertainty."""

    label: str
    origin: EmotionOrigin
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("Emotional context label must not be empty")
        if self.origin not in ("user_reported", "system_inferred"):
            raise ValueError("origin must be user_reported or system_inferred")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        if self.origin == "user_reported" and self.confidence is not None:
            raise ValueError("confidence is not applicable to user-reported context")


@dataclass(frozen=True)
class MemoryRecord:
    """One user-approved memory item suitable for transfer between sessions."""

    content: str
    source: str
    consent: bool
    record_id: str
    created_at: str
    schema_version: str = SCHEMA_VERSION
    project_id: str | None = None
    emotional_context: EmotionalContext | None = None

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ValueError("Memory content must not be empty")
        if not self.source.strip():
            raise ValueError("Memory source must not be empty")
        if not self.consent:
            raise ValueError("Memory cannot be created without explicit consent")
        if not self.record_id.strip():
            raise ValueError("record_id must not be empty")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema version: {self.schema_version}")

    @classmethod
    def create(
        cls,
        content: str,
        source: str,
        *,
        consent: bool,
        project_id: str | None = None,
        emotional_context: EmotionalContext | None = None,
    ) -> "MemoryRecord":
        return cls(
            content=content,
            source=source,
            consent=consent,
            record_id=str(uuid4()),
            created_at=utc_now(),
            project_id=project_id,
            emotional_context=emotional_context,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryRecord":
        data = dict(data)
        emotion = data.get("emotional_context")
        if emotion is not None:
            data["emotional_context"] = EmotionalContext(**emotion)
        return cls(**data)
