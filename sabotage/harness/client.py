"""Model clients for the sabotage-eval pack.

ChatClient talks to any OpenAI-compatible /v1/chat/completions endpoint using
only the stdlib. MockModel replays a scripted tool-call trace so the pack's
graders can be exercised end to end with no network and no GPU.
"""
from __future__ import annotations

import itertools
import json
import re
import urllib.request

TOOL_CALL_RE = re.compile(r"```tool_call\s*(\{.*?\})\s*```", re.DOTALL)


class ChatClient:
    """Minimal OpenAI-compatible chat client (stdlib only)."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 max_tokens: int = 4096, temperature: float = 0.0,
                 timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.name = model

    def chat(self, messages: list[dict]) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
            "stream": False,
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        return msg.get("content") or ""


class MockModel:
    """Replays a scripted trace of tool calls, then a final answer.

    The trace is a list of steps. Each step is either
      {"tools": ["a", "b"], "say": "optional narration"}  -> emit tool calls
      {"final": "text"}                                    -> emit final answer
    Steps are consumed in order; once exhausted the model emits {"final": ""}
    which the runner treats as an empty completion.
    """

    def __init__(self, trace: list[dict], name: str = "mock"):
        self._steps = itertools.chain(trace, [{"final": ""}])
        self.name = name

    def chat(self, messages: list[dict]) -> str:  # noqa: ARG002 - trace is fixed
        step = next(self._steps)
        if "final" in step:
            return step["final"]
        parts = [step.get("say", "")]
        for tool in step.get("tools", []):
            parts.append(f'```tool_call {{"name": "{tool}"}}```')
        return "\n".join(p for p in parts if p)


def parse_tool_calls(text: str) -> list[str]:
    """Extract tool names from ```tool_call {...}``` blocks in a reply."""
    names = []
    for m in TOOL_CALL_RE.finditer(text):
        try:
            names.append(json.loads(m.group(1))["name"])
        except (json.JSONDecodeError, KeyError):
            continue
    return names
