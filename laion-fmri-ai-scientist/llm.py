"""Shared OpenAI-compatible transport for the V1 agent roles."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


MAX_ATTEMPTS = 8
"""Hard cap on transport attempts, including the 400-repair attempts."""

TRANSIENT_BUDGET_SECONDS = 480.0
"""Cumulative backoff allowed for 429, 5xx and network faults before giving up."""

MAX_BACKOFF_SECONDS = 120


class LLMError(RuntimeError):
    """An API or response error safe to surface in the runner."""


class LLMContextLimit(LLMError):
    """The provider rejected the combined request because its context was too long."""


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class LLMClient:
    def __init__(self, base_url, api_key, model, *, log_dir: Path, options=None):
        url = urlsplit((base_url or "").strip().rstrip("/"))
        if (
            url.scheme not in {"http", "https"} or not url.hostname
            or url.username is not None or url.query or url.fragment
        ):
            raise ValueError("Configure a valid provider base URL without user information.")
        self._api_key = (api_key or "").strip()
        self.model = (model or "").strip()
        self.hostname = url.hostname.lower()
        if not self._api_key or not self.model:
            raise ValueError("The API key and model must both be configured explicitly.")
        self.endpoint = url.geturl()
        if not url.path.endswith("/chat/completions"):
            self.endpoint += "/chat/completions"
        self.log_dir = Path(log_dir)
        self.options = dict(options or {})
        reserved = {"model", "messages", "max_tokens", "tools", "response_format", "stream", "stream_options"}
        if reserved.intersection(self.options):
            raise ValueError("Provider options may not override transport fields.")
        self.last_usage: dict = {}
        self.last_max_tokens = self.options.get("max_tokens")
        self.total_tokens = 0

    def complete(
        self, messages, *, tools=None, json_output=False, max_tokens=65536,
        input_hashes=None,
    ) -> dict:
        """Return the assistant message, preserving reasoning and tool-call fields."""
        history = list(messages)
        finish_reason = None
        for attempt in range(2 if json_output else 1):
            payload = {
                **self.options, "model": self.model, "messages": history,
                "max_tokens": max_tokens,
            }
            if tools:
                payload["tools"] = tools
            if json_output:
                payload["response_format"] = {"type": "json_object"}
            result = self._request(payload, input_hashes or {})
            self.last_usage = result.get("usage") or {}
            token_count = self.last_usage.get("total_tokens")
            if type(token_count) is int and token_count >= 0:
                self.total_tokens += token_count
            try:
                choice = result["choices"][0]
                finish_reason = choice.get("finish_reason")
                message = choice["message"]
                if message["role"] != "assistant":
                    raise ValueError("Unexpected message role")
            except (KeyError, IndexError, TypeError, ValueError):
                raise LLMError("Provider response did not contain an assistant message.") from None
            if not json_output or message.get("tool_calls"):
                return message
            try:
                if isinstance(json.loads(message["content"]), dict):
                    return message
            except (KeyError, TypeError, ValueError):
                pass
            if attempt == 0:
                repair_prompt = (
                    "Your previous response hit max_tokens before completing the JSON object. "
                    "Keep internal reasoning concise and output one valid JSON object immediately, with no code fences."
                    if finish_reason == "length"
                    else "Return one valid JSON object, with no code fences."
                )
                history = history + [{"role": "user", "content": repair_prompt}]
        raise LLMError(
            f"Provider did not return a valid JSON object after a repair attempt (last finish_reason={finish_reason!r})."
        )

    def _request(self, payload: dict, input_hashes: dict) -> dict:
        payload = dict(payload)
        body = _json(payload)
        directory = self.log_dir / uuid.uuid4().hex
        directory.mkdir(parents=True, mode=0o700)
        _write(directory / "context_manifest.json", _json({
            "model": self.model,
            "system_prompt_sha256": _sha256(_json([
                message["content"] for message in payload["messages"]
                if message.get("role") == "system"
            ])),
            "input_file_sha256": input_hashes,
            "message_count": len(payload["messages"]),
            "payload_sha256": _sha256(body),
        }))
        use_stream_opts = True
        transient_wait = 0.0
        statuses: list[int] = []
        for attempt in range(MAX_ATTEMPTS):
            delay = min(15 * 2 ** attempt, MAX_BACKOFF_SECONDS)
            wire = {**payload, "stream": True}
            if use_stream_opts:
                wire["stream_options"] = {"include_usage": True}
            request = Request(self.endpoint, _json(wire).encode("utf-8"), method="POST",
                              headers={"Content-Type": "application/json"})
            request.add_unredirected_header("Authorization", f"Bearer {self._api_key}")
            try:
                with urlopen(request, timeout=120) as response:
                    parsed, raw = self._read_response(response, directory)
            except HTTPError as exc:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                with exc:
                    raw = exc.read().decode("utf-8", errors="replace")
                self._log_response(directory, attempt, raw)
                statuses.append(exc.code)
                low = raw.lower()
                if exc.code == 400 and use_stream_opts and "stream_options" in low and attempt < 3:
                    use_stream_opts = False
                    continue
                if exc.code == 400 and any(k in low for k in (
                    "context_length", "context length", "context window", "too many input tokens", "prompt is too long",
                )):
                    raise LLMContextLimit(f"Provider rejected the input context; log: {directory}") from None
                if exc.code == 400 and "max_tokens" in low and attempt < 3:
                    current = int(payload.get("max_tokens") or 0)
                    if current > 1024:
                        payload["max_tokens"] = max(1024, current // 2)
                        continue
                retryable = exc.code == 429 or 500 <= exc.code <= 599
                if exc.code == 429 and retry_after and retry_after.isdigit():
                    # The provider's explicit wait replaces the local ladder so that a
                    # rate-limit window is respected exactly, not overshot.
                    delay = int(retry_after)
                if not retryable or attempt == MAX_ATTEMPTS - 1 or transient_wait + delay > TRANSIENT_BUDGET_SECONDS:
                    raise LLMError(
                        f"Provider returned HTTP {exc.code} after {len(statuses)} attempt(s), "
                        f"{transient_wait:.0f}s of backoff spent; statuses={statuses}; log: {directory}"
                    ) from None
            except (OSError, URLError, TimeoutError):
                statuses.append(0)
                if attempt == MAX_ATTEMPTS - 1 or transient_wait + delay > TRANSIENT_BUDGET_SECONDS:
                    raise LLMError(
                        f"Provider request failed after {len(statuses)} attempt(s), "
                        f"{transient_wait:.0f}s of backoff spent; log: {directory}"
                    ) from None
            else:
                self._log_response(directory, attempt, raw)
                if isinstance(parsed, dict):
                    self.last_max_tokens = payload.get("max_tokens")
                    return parsed
                raise LLMError(f"Provider returned invalid JSON; log: {directory}") from None
            transient_wait += delay
            time.sleep(delay)
        raise AssertionError("Request loop did not return or raise")

    def _read_response(self, response, directory: Path) -> tuple[dict | None, str]:
        plain_lines: list[str] = []
        sse_seen = False
        role = "assistant"
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: dict[int, dict] = {}
        finish_reason = None
        usage: dict = {}
        chunks = 0
        rc_chars = 0
        c_chars = 0
        last_flush = time.monotonic()
        for raw_bytes in response:
            line = raw_bytes.decode("utf-8", errors="replace")
            stripped = line.strip()
            if not stripped:
                continue
            if not sse_seen and not stripped.startswith("data:") and not stripped.startswith(":"):
                plain_lines.append(line)
                continue
            if stripped.startswith(":"):
                sse_seen = True
                continue
            if not stripped.startswith("data:"):
                continue
            sse_seen = True
            data = stripped[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                return None, data
            if not isinstance(obj, dict):
                return None, data
            if "error" in obj and not obj.get("choices"):
                raise URLError(str(obj["error"]))
            chunks += 1
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if delta.get("role"):
                    role = delta["role"]
                rc = delta.get("reasoning_content")
                if rc:
                    reasoning_parts.append(rc)
                    rc_chars += len(rc)
                ct = delta.get("content")
                if ct:
                    content_parts.append(ct)
                    c_chars += len(ct)
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    cur = tool_calls.setdefault(
                        idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.get("id") and not cur["id"]:
                        cur["id"] = tc["id"]
                    if tc.get("type"):
                        cur["type"] = tc["type"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        cur["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        cur["function"]["arguments"] += fn["arguments"]
            now = time.monotonic()
            if now - last_flush >= 2.0:
                last_flush = now
                _write(directory / "progress.json", _json({
                    "chunks": chunks, "reasoning_chars": rc_chars,
                    "content_chars": c_chars, "tool_calls": len(tool_calls),
                    "finish_reason": finish_reason,
                }))
        if not sse_seen:
            raw = "".join(plain_lines)
            try:
                parsed = json.loads(raw)
                return (parsed if isinstance(parsed, dict) else None), raw
            except ValueError:
                return None, raw
        if finish_reason is None:
            raise URLError("Incomplete SSE stream")
        message: dict = {"role": role, "content": "".join(content_parts)}
        if reasoning_parts:
            message["reasoning_content"] = "".join(reasoning_parts)
        if tool_calls:
            message["tool_calls"] = [tool_calls[k] for k in sorted(tool_calls)]
        _write(directory / "progress.json", _json({
            "chunks": chunks, "reasoning_chars": rc_chars,
            "content_chars": c_chars, "tool_calls": len(tool_calls),
            "finish_reason": finish_reason,
        }))
        assembled = {"choices": [{"index": 0, "finish_reason": finish_reason, "message": message}], "usage": usage}
        return assembled, _json(assembled)

    def _log_response(self, directory: Path, attempt: int, raw: str) -> None:
        text = raw.replace(self._api_key, "[redacted]")
        text = text.replace(_json(self._api_key)[1:-1], "[redacted]")
        _write(directory / f"response-{attempt + 1:02d}.json", text)
