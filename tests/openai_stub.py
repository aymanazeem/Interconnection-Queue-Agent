"""A local stand-in for the OpenAI API, so a test can read the exact requests a model sends."""

import json

import httpx


class StubOpenAI:
    """Answers every request with one fixed chat completion and keeps each request's path and body.

    Pass http_client to ChatOpenAI and its requests go here instead of over the network. Each reply
    reports 50 input tokens, 10 of them read from the prompt cache and 30 written to it, and 5
    output tokens.
    """

    def __init__(self, content: str) -> None:
        self.content = content
        self.paths: list[str] = []
        self.bodies: list[dict] = []
        self.http_client = httpx.Client(transport=httpx.MockTransport(self._answer))

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        self.bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "created": 0,
                "model": self.bodies[-1]["model"],
                "service_tier": "default",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": self.content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 5,
                    "total_tokens": 55,
                    "prompt_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 30},
                },
            },
        )
