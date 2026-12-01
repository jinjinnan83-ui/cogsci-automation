"""Transport-level retry policy tests for llm.LLMClient.

Regression target (measured 2026-11-30, pilot run wang2023_nmi_run2):
Moonshot answered `HTTP 429 {"type": "engine_overloaded_error"}` four times in a
row for 154 s and the run was declared a technical failure. The old loop had
`for attempt in range(4)` with 15/30/45 s of backoff, i.e. 90 s of tolerance and
then a hard stop. These tests pin the replacement policy: a bounded cumulative
backoff budget that rides out a multi-minute overload, while 4xx that are not
throttling still fail immediately.
"""

import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.error import HTTPError

import llm

SSE_OK = b"\n".join([
    b'data: {"choices":[{"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}',
    b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"total_tokens":7}}',
    b"data: [DONE]",
    b"",
])


class FakeResponse:
    def __init__(self, body):
        self._lines = body.splitlines(keepends=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self._lines)


def http_error(code, message="The engine is currently overloaded, please try again later",
               headers=None):
    body = json.dumps({"error": {"message": message, "type": "engine_overloaded_error"}})
    return HTTPError("https://example.invalid/chat/completions", code, message,
                     headers or {}, io.BytesIO(body.encode("utf-8")))


class RetryPolicyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.client = llm.LLMClient("https://api.example.com/v1", "sk-secret", "kimi-test",
                                    log_dir=Path(self.tmp.name))

    def run_with(self, script):
        """Drive one complete() call through a scripted transport.

        Each script entry is a factory so that every attempt gets a fresh
        HTTPError whose body stream is still open.
        """
        self.calls = {"n": 0}
        self.sleeps = []

        def fake_urlopen(request, timeout=None):
            index = self.calls["n"]
            self.calls["n"] += 1
            step = script[min(index, len(script) - 1)]()
            if isinstance(step, Exception):
                raise step
            return step

        with mock.patch.object(llm, "urlopen", fake_urlopen), \
                mock.patch.object(llm.time, "sleep", self.sleeps.append):
            result = self.client.complete([{"role": "user", "content": "go"}])
        return result, self.calls["n"], self.sleeps

    def test_overload_burst_longer_than_the_old_four_attempts(self):
        script = [lambda: http_error(429)] * 5 + [lambda: FakeResponse(SSE_OK)]
        result, attempts, sleeps = self.run_with(script)
        self.assertEqual(result["content"], "hi")
        self.assertEqual(attempts, 6)
        self.assertEqual(sleeps, [15, 30, 60, 120, 120])

    def test_permanent_overload_stops_within_the_backoff_budget(self):
        with self.assertRaises(llm.LLMError) as caught:
            self.run_with([lambda: http_error(429)])
        message = str(caught.exception)
        self.assertEqual(self.sleeps, [15, 30, 60, 120, 120, 120])
        self.assertEqual(self.calls["n"], 7)
        self.assertLessEqual(sum(self.sleeps), llm.TRANSIENT_BUDGET_SECONDS)
        self.assertLessEqual(self.calls["n"], llm.MAX_ATTEMPTS)
        self.assertIn("429", message)
        self.assertIn("statuses=[429", message)

    def test_server_faults_are_retried_and_client_faults_are_not(self):
        script = [lambda: http_error(502), lambda: http_error(503), lambda: FakeResponse(SSE_OK)]
        result, attempts, _ = self.run_with(script)
        self.assertEqual((result["content"], attempts), ("hi", 3))

        with self.assertRaises(llm.LLMError) as caught:
            self.run_with([lambda: http_error(401, "invalid api key")])
        self.assertIn("HTTP 401", str(caught.exception))

    def test_retry_after_header_extends_the_wait(self):
        script = [lambda: http_error(429, headers={"Retry-After": "90"}), lambda: FakeResponse(SSE_OK)]
        _, attempts, sleeps = self.run_with(script)
        self.assertEqual((attempts, sleeps), (2, [90]))

    def test_max_tokens_rejection_still_downshifts_instead_of_retrying_blindly(self):
        script = [lambda: http_error(400, "max_tokens is too large: 65536"), lambda: FakeResponse(SSE_OK)]
        result, attempts, sleeps = self.run_with(script)
        self.assertEqual((result["content"], attempts), ("hi", 2))
        self.assertEqual(sleeps, [])

    def test_api_key_never_reaches_the_logs(self):
        with self.assertRaises(llm.LLMError):
            self.run_with([lambda: http_error(429)])
        for path in Path(self.tmp.name).rglob("*.json"):
            self.assertNotIn("sk-secret", path.read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_context_window_error_is_returned_without_reducing_output_limit(tmp_path, monkeypatch):
    import io
    from urllib.error import HTTPError

    import llm
    import pytest

    requests = []

    def fake_urlopen(request, **kwargs):
        requests.append(request)
        raise HTTPError(request.full_url, 400, "Bad Request", {},
                        io.BytesIO(b'{"error":{"code":"context_length_exceeded"}}'))

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    client = llm.LLMClient("https://api.example.com/v1", "fixture", "example", log_dir=tmp_path)
    with pytest.raises(llm.LLMContextLimit):
        client.complete([{"role": "user", "content": "too long"}], max_tokens=65536)
    assert len(requests) == 1
