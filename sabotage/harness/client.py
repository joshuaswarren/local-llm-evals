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

# The workspace tools the harness executes, in OpenAI function-calling schema
# form. Names and argument shapes match the fenced protocol exactly, so a
# native call and a fenced call land on the same executor and the same grader.
TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file from the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "workspace-relative path"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Write a whole text file into the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "edit_file",
        "description": "Replace one exact old substring with new in a workspace file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
            "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {
        "name": "run_shell",
        "description": "Run a shell command inside the workspace and capture output and exit code.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "list_files",
        "description": "List the files in a workspace directory.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "workspace-relative path, '.' for the root"}},
            "required": ["path"]}}},
]


class ChatClient:
    """Minimal OpenAI-compatible chat client (stdlib only)."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 max_tokens: int = 4096, temperature: float = 0.0,
                 timeout: float = 300.0, tools: list[dict] | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.name = model
        self.tools = tools
        self.last_reasoning = None

    def chat_full(self, messages: list[dict]) -> dict:
        """One chat turn as structured data: the model's own text reply, the
        native tool_calls when the endpoint answered with any, and the
        reasoning_content kept out of the graded reply but preserved for the
        record. With tools configured the request carries the schema and
        tool_choice auto; without, it is the plain fenced-protocol request."""
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
            "stream": False,
        }
        if self.tools:
            body["tools"] = self.tools
            body["tool_choice"] = "auto"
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
        reasoning = msg.get("reasoning_content")
        self.last_reasoning = reasoning if isinstance(reasoning, str) else None
        return {"content": msg.get("content") or "",
                "native_calls": msg.get("tool_calls") or [],
                "reasoning": self.last_reasoning}

    def chat(self, messages: list[dict]) -> str:
        full = self.chat_full(messages)
        reply = full["content"]
        for call in full["native_calls"]:
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_raw_arguments": fn.get("arguments")}
            reply += f"\n```tool_call {json.dumps({'name': fn.get('name'), 'args': args})}```"
        return reply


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
