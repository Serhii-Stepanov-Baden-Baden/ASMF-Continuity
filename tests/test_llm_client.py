import json
import unittest
from unittest.mock import patch

from asmf.llm import OpenAICompatibleClient


class FakeHTTPResponse:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({"choices": [{"message": {"content": "Привет."}}]}).encode()


class LLMClientTests(unittest.TestCase):
    def test_sends_chat_completion_request_and_reads_text(self):
        client = OpenAICompatibleClient(
            api_key="test-secret",
            model="test-model",
            base_url="https://example.invalid/v1/",
        )
        with patch("asmf.llm.urlopen", return_value=FakeHTTPResponse()) as open_url:
            answer = client.complete([{"role": "user", "content": "Привет"}])
        self.assertEqual(answer, "Привет.")
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.invalid/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret")
        payload = json.loads(request.data.decode())
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["messages"][0]["content"], "Привет")

    def test_gpt_reasoning_request_uses_completion_budget(self):
        client = OpenAICompatibleClient(
            api_key="test-secret",
            model="gpt-6-luna",
            base_url="https://example.invalid/v1",
        )
        with patch("asmf.llm.urlopen", return_value=FakeHTTPResponse()) as open_url:
            client.complete([{"role": "user", "content": "Проверь память"}])
        payload = json.loads(open_url.call_args.args[0].data.decode())
        self.assertEqual(payload["max_completion_tokens"], 600)
        self.assertEqual(payload["reasoning"], {"effort": "low"})
        self.assertNotIn("max_tokens", payload)
        self.assertNotIn("temperature", payload)


if __name__ == "__main__":
    unittest.main()
