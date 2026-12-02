"""OpenAI-compatible chat client with forced tool calls (mordiem, a local proxy, LiteLLM, …).

Env (or repo .env): LLM_BASE_URL (e.g. http://127.0.0.1:8317/v1), LLM_API_KEY, LLM_MODEL
(e.g. claude-opus-5-5), LLM_MAX_TOKENS (default 16000), LLM_TIMEOUT (seconds, default 600),
LLM_TEMPERATURE (default 0; empty to omit; dropped automatically if the backend rejects it),
LLM_TOOL_CHOICE (forced | auto; default forced, switched to auto automatically when the backend
rejects forced tool calls, as models running with extended thinking do), LLM_MAX_TOKENS_FIELD
(max_tokens | max_completion_tokens; switched automatically when the backend asks for the latter).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import httpx

from chavruta import config

TOOL = "submit_analysis"


@dataclass
class LLMSettings:
    base: str
    key: str
    model: str
    max_tokens: int = 16000
    timeout: float = 600.0
    temperature: float | None = 0.0
    tool_choice: str = "forced"          # forced | auto
    max_tokens_field: str = "max_tokens"  # or max_completion_tokens (OpenAI reasoning models)

    @classmethod
    def from_env(cls) -> "LLMSettings":
        e = config.env()
        return cls(
            base=e.get("LLM_BASE_URL", "http://127.0.0.1:8317/v1").rstrip("/"),
            key=e.get("LLM_API_KEY", ""),
            model=e.get("LLM_MODEL", "claude-opus-5-5"),
            max_tokens=int(e.get("LLM_MAX_TOKENS", "16000")),
            timeout=float(e.get("LLM_TIMEOUT", "600")),
            temperature=float(t) if (t := e.get("LLM_TEMPERATURE", "0")).strip() else None,
            tool_choice=e.get("LLM_TOOL_CHOICE", "forced").strip() or "forced",
            max_tokens_field=e.get("LLM_MAX_TOKENS_FIELD", "max_tokens").strip() or "max_tokens",
        )


@dataclass
class Usage:
    input: int = 0
    output: int = 0
    calls: int = 0
    seconds: float = 0.0

    def add(self, other: "Usage") -> "Usage":
        return Usage(self.input + other.input, self.output + other.output,
                     self.calls + other.calls, round(self.seconds + other.seconds, 1))


@dataclass
class Reply:
    arguments: dict | None
    text: str
    usage: Usage
    finish: str | None = None
    via: str | None = None          # "tool_call" | "text" (backend ignored tool_choice) | None
    raw: dict = field(default_factory=dict)


def inline_refs(schema: dict) -> dict:
    """Pydantic emits $defs/$ref; some OpenAI-compatible backends reject them. Inline them."""
    defs = schema.get("$defs", {})

    def walk(x):
        if isinstance(x, dict):
            if "$ref" in x:
                name = x["$ref"].split("/")[-1]
                return walk(dict(defs[name]))
            return {k: walk(v) for k, v in x.items() if k != "$defs"}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    return walk(schema)


def _first_json_object(text: str) -> dict | None:
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    candidates = [m.group(1)] if m else []
    start = text.find("{")
    if start >= 0:
        candidates.append(text[start: text.rfind("}") + 1])
    for c in candidates:
        try:
            v = json.loads(c)
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            continue
    return None


class LLM:
    def __init__(self, s: LLMSettings | None = None, client: httpx.Client | None = None):
        self.s = s or LLMSettings.from_env()
        self.http = client or httpx.Client(timeout=httpx.Timeout(self.s.timeout, connect=15))

    def submit(self, system: str, user: str, schema: dict, description: str) -> Reply:
        body = {
            "model": self.s.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "tools": [{"type": "function", "function": {"name": TOOL, "description": description,
                                                        "parameters": inline_refs(schema)}}],
        }
        headers = {"Authorization": f"Bearer {self.s.key}"} if self.s.key else {}
        t0 = time.time()
        err = ""
        for attempt in range(4):
            if self.s.temperature is not None:
                body["temperature"] = self.s.temperature
            else:
                body.pop("temperature", None)
            body["tool_choice"] = ({"type": "function", "function": {"name": TOOL}}
                                   if self.s.tool_choice == "forced" else "auto")
            body.pop("max_tokens", None)
            body.pop("max_completion_tokens", None)
            body[self.s.max_tokens_field] = self.s.max_tokens
            try:
                r = self.http.post(f"{self.s.base}/chat/completions", headers=headers, json=body)
            except httpx.HTTPError as e:
                err = f"{type(e).__name__}: {e}"
            else:
                if r.status_code == 200:
                    break
                err = f"HTTP {r.status_code}: {r.text[:300]}"
                if (r.status_code == 400 and "max_completion_tokens" in r.text
                        and self.s.max_tokens_field == "max_tokens"):
                    self.s.max_tokens_field = "max_completion_tokens"  # OpenAI reasoning models
                    continue
                if r.status_code == 400 and "tool_choice" in r.text and self.s.tool_choice == "forced":
                    self.s.tool_choice = "auto"  # e.g. extended thinking: the tool is offered, the prompt asks for it
                    continue
                if r.status_code == 400 and "temperature" in r.text and self.s.temperature is not None:
                    self.s.temperature = None  # some models only accept the default; retry without it
                    continue
                if r.status_code in (400, 401, 403, 404, 422):
                    raise RuntimeError(f"LLM call failed: {err}")
            if attempt < 3:
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"LLM call failed after retries: {err}")
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        u = data.get("usage") or {}
        usage = Usage(u.get("prompt_tokens", 0) or u.get("input_tokens", 0),
                      u.get("completion_tokens", 0) or u.get("output_tokens", 0), 1, round(time.time() - t0, 1))
        args, via = None, None
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") == TOOL:
                a = fn.get("arguments")
                try:
                    args = json.loads(a) if isinstance(a, str) else a
                except json.JSONDecodeError:
                    args = _first_json_object(a or "")
                via = "tool_call" if args is not None else None
                break
        text = msg.get("content") or ""
        if args is None and text:  # backends that ignore tool_choice and answer in text
            args = _first_json_object(text)
            via = "text" if args is not None else None
        return Reply(args, text, usage, choice.get("finish_reason"), via, data)
