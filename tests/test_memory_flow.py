import tempfile
import unittest
from pathlib import Path

from asmf import (
    EmotionalContext,
    MemoryRecord,
    MemoryStore,
    import_archive,
    write_archive,
)


class MemoryFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_requires_explicit_consent(self):
        with self.assertRaisesRegex(ValueError, "explicit consent"):
            MemoryRecord.create("Keep this", "conversation", consent=False)

    def test_record_survives_new_store_instance(self):
        store_path = self.root / "memory.json"
        record = MemoryRecord.create(
            "Continue the vehicle design project from the braking discussion.",
            "user_selected_session_summary",
            consent=True,
            project_id="vehicle-project",
            emotional_context=EmotionalContext(
                label="overwhelmed", origin="user_reported"
            ),
        )
        MemoryStore(store_path).add(record)

        restored = MemoryStore(store_path).get(record.record_id)
        self.assertEqual(restored, record)
        self.assertEqual(restored.emotional_context.origin, "user_reported")

    def test_archive_round_trip_and_delete(self):
        record = MemoryRecord.create(
            "Next step: compare the two project specifications.",
            "session_note",
            consent=True,
            emotional_context=EmotionalContext(
                label="uncertain", origin="system_inferred", confidence=0.42
            ),
        )
        archive_path = self.root / "handoff.asmf.json"
        write_archive([record], archive_path)
        restored_records = import_archive(archive_path)
        self.assertEqual(restored_records, [record])

        store = MemoryStore(self.root / "recovered.json")
        store.add(restored_records[0])
        self.assertTrue(store.delete(record.record_id))
        self.assertEqual(store.list_records(), [])
        self.assertFalse(store.delete(record.record_id))

    def test_tampered_archive_is_rejected(self):
        record = MemoryRecord.create("Original content", "test", consent=True)
        archive_path = self.root / "handoff.asmf.json"
        write_archive([record], archive_path)
        archive = __import__("json").loads(archive_path.read_text(encoding="utf-8"))
        archive["records"][0]["content"] = "Modified without re-signing"
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            import_archive(archive)

    def test_emotional_context_validates_confidence(self):
        with self.assertRaisesRegex(ValueError, "between 0.0 and 1.0"):
            EmotionalContext(
                label="certain", origin="system_inferred", confidence=1.5
            )
        with self.assertRaisesRegex(ValueError, "not applicable"):
            EmotionalContext(
                label="calm", origin="user_reported", confidence=0.8
            )


if __name__ == "__main__":
    unittest.main()
