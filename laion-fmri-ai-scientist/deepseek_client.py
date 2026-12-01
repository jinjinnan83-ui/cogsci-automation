"""DeepSeek API transport for the LAION reproduction runner."""

import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class DeepSeekError(RuntimeError):
    """A configuration or request error safe to report in experiment logs."""


class DeepSeekClient:
    def __init__(self, model: str | None = None, timeout: float = 60):
        self.model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
        self.timeout = timeout

    def complete(self, messages: list[dict], *, tools: list[dict] | None = None,
                 max_tokens: int = 2048) -> dict:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise DeepSeekError("DEEPSEEK_API_KEY is missing from the process environment.")

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "thinking": {"type": "disabled"},
        }
        if tools:
            payload["tools"] = tools

        request = Request(
            "https://api.deepseek.com/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
            return result["choices"][0]["message"]
        except HTTPError as exc:
            raise DeepSeekError(f"DeepSeek returned HTTP {exc.code}.") from None
        except (URLError, TimeoutError):
            raise DeepSeekError("Could not reach the DeepSeek endpoint.") from None
        except (ValueError, KeyError, IndexError, TypeError):
            raise DeepSeekError("DeepSeek returned an unexpected response.") from None


if __name__ == "__main__":
    try:
        client = DeepSeekClient()
        reply = client.complete(
            [{"role": "user", "content": "Reply with the word OK."}],
            max_tokens=16,
        )
        if not reply.get("content"):
            raise DeepSeekError("DeepSeek returned an empty message.")
        print(f"DeepSeek connection verified ({client.model}).")
    except DeepSeekError as exc:
        sys.exit(str(exc))
