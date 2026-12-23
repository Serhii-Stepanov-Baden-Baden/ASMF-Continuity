import tempfile
import unittest
from pathlib import Path

from asmf import EmotionalContext, MemoryRecord, MemoryStore
from asmf.assistant import MemoryAwareAssistant


class FakeClient:
    def __init__(self):
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append(messages)
        return "Понял. Продолжим с указанной спецификации."


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.temp_dir.name) / "memory.json")
        self.vehicle = MemoryRecord.create(
            "Vehicle project: brake-system specification remains to be checked.",
            "user-approved-project-note",
            consent=True,
            project_id="vehicle",
            emotional_context=EmotionalContext(
                label="I feel uncertain about the dimensions", origin="user_reported"
            ),
        )
        self.finance = MemoryRecord.create(
            "Finance project: compare monthly expenses.",
            "user-approved-project-note",
            consent=True,
            project_id="finance",
        )
        self.store.add(self.vehicle)
        self.store.add(self.finance)
        self.client = FakeClient()
        self.assistant = MemoryAwareAssistant(self.client, self.store)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_retrieves_relevant_memory_only_for_selected_project(self):
        answer, used = self.assistant.reply("Continue reviewing the brake system", project_id="vehicle")
        self.assertTrue(answer)
        self.assertEqual([record.record_id for record in used], [self.vehicle.record_id])
        system = self.client.calls[0][0]["content"]
        self.assertIn("brake-system specification", system)
        self.assertNotIn("monthly expenses", system)
        self.assertIn("user_reported", system)

    def test_explicit_emotion_is_not_inferred_or_persisted_automatically(self):
        mood = EmotionalContext(label="I feel overwhelmed", origin="user_reported")
        self.assistant.reply("Can you help me sort the next steps?", reported_emotion=mood)
        system = self.client.calls[0][0]["content"]
        self.assertIn("Current self-report from the user", system)
        self.assertIn("I feel overwhelmed", system)
        self.assertEqual(len(self.store.list_records()), 2)

    def test_selected_project_falls_back_to_recent_memory_across_languages(self):
        _, used = self.assistant.reply(
            "Что дальше?", project_id="vehicle"
        )
        self.assertEqual([record.record_id for record in used], [self.vehicle.record_id])

    def test_rejects_model_inferred_emotion_in_live_chat(self):
        inferred = EmotionalContext(label="possibly worried", origin="system_inferred", confidence=0.4)
        with self.assertRaisesRegex(ValueError, "self-reported emotion only"):
            self.assistant.reply("Help", reported_emotion=inferred)

    def test_switching_project_clears_in_session_history(self):
        self.assistant.reply("Continue brake review", project_id="vehicle")
        self.assistant.reply("Compare monthly expenses again", project_id="finance")
        second_call = self.client.calls[1]
        self.assertFalse(any(m["role"] == "assistant" for m in second_call[1:]))
        self.assertIn("monthly expenses", second_call[0]["content"])
        self.assertNotIn("brake-system specification", second_call[0]["content"])


if __name__ == "__main__":
    unittest.main()
