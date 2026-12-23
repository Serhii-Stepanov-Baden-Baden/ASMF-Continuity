"""Demonstrate user-approved memory transfer between two ASMF sessions.

Run from the repository root with:
    PYTHONPATH=src python examples/session_continuity.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from asmf import EmotionalContext, MemoryRecord, MemoryStore, import_archive, write_archive


with TemporaryDirectory() as directory:
    root = Path(directory)
    store_path = root / "memory.json"

    # Session 1: the person chooses what may be retained.
    store = MemoryStore(store_path)
    record = MemoryRecord.create(
        content=(
            "Project: vehicle design. We agreed to review the brake-system "
            "specification next; the dimensions still need confirmation."
        ),
        source="user_approved_session_note",
        consent=True,
        project_id="vehicle-design",
        emotional_context=EmotionalContext(
            label="I feel unsure about the dimensions",
            origin="user_reported",
        ),
    )
    store.add(record)
    handoff = root / "next-session.asmf.json"
    write_archive(store.list_records(), handoff)

    # Session 2: a fresh store instance imports the portable handoff.
    restored_records = import_archive(handoff)
    next_session = MemoryStore(root / "session-2.json")
    for restored_record in restored_records:
        next_session.add(restored_record)

    for memory in next_session.list_records():
        print(f"Project: {memory.project_id}")
        print(f"Context: {memory.content}")
        print(f"Emotional context ({memory.emotional_context.origin}): "
              f"{memory.emotional_context.label}")
        print(f"Source: {memory.source}")
