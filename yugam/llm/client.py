"""LLM clients.

NebiusClient talks to any OpenAI compatible endpoint. By default that is
Nebius Token Factory (https://api.tokenfactory.nebius.com/v1/).

Some models do native tool calling, some do not. If a reply has no tool
calls, we try to read a JSON tool call from the text, so the agent still
works with models that only write text.
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..config import Settings


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:12])


@dataclass
class AssistantTurn:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)

    def to_message(self) -> dict:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                                 for c in self.tool_calls]
        return msg


class LLMClient:
    name = "base"

    def chat(self, messages: list[dict], tools: Optional[list[dict]] = None) -> AssistantTurn:
        raise NotImplementedError


def image_to_data_url(rgb: np.ndarray, fmt="JPEG", quality=85) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format=fmt, quality=quality)
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def parse_text_tool_call(text: str, tool_names: set[str]) -> list[ToolCall]:
    """Find {"tool": "...", "args": {...}} (or {"name":..,"arguments":..}) in plain text."""
    if not text:
        return []
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    cands = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S) or _JSON_BLOCK.findall(text)
    out = []
    for c in cands:
        try:
            obj = json.loads(c)
        except Exception:
            continue
        items = obj if isinstance(obj, list) else [obj]
        for it in items:
            if not isinstance(it, dict):
                continue
            name = it.get("tool") or it.get("name") or it.get("function")
            args = it.get("args") or it.get("arguments") or it.get("parameters") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if name in tool_names:
                out.append(ToolCall(name, args))
    return out[:1]  # one action at a time is safer


class NebiusClient(LLMClient):
    """OpenAI compatible chat client (Nebius Token Factory by default)."""

    def __init__(self, settings: Settings, model: Optional[str] = None, native_tools: bool = True):
        from openai import OpenAI
        if not settings.api_key:
            raise RuntimeError("No API key. Put NEBIUS_API_KEY in your .env file, or use --llm mock.")
        self.s = settings
        self.model = model or settings.planner_model
        self.name = f"nebius:{self.model}"
        self.native_tools = native_tools
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.api_key,
                             timeout=settings.request_timeout, max_retries=2)

    def list_models(self) -> list[str]:
        return sorted(m.id for m in self.client.models.list().data)

    def chat(self, messages, tools=None, *, model=None, temperature=None, max_tokens=None,
             json_mode: bool = False) -> AssistantTurn:
        kwargs: dict[str, Any] = dict(model=model or self.model, messages=messages,
                                      temperature=self.s.temperature if temperature is None else temperature,
                                      max_tokens=max_tokens or self.s.max_tokens)
        if tools and self.native_tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        last_err = None
        for attempt in range(3):
            try:
                r = self.client.chat.completions.create(**kwargs)
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                msg = str(e).lower()
                # model does not support tools or json mode: retry without them
                if "tool" in msg and "tools" in kwargs:
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    self.native_tools = False
                    continue
                if "response_format" in msg and "response_format" in kwargs:
                    kwargs.pop("response_format")
                    continue
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"LLM call failed: {last_err}")
        ch = r.choices[0].message
        calls = []
        for tc in ch.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}
            calls.append(ToolCall(tc.function.name, args, tc.id or ToolCall("x", {}).id))
        content = ch.content or ""
        if not calls and tools:
            calls = parse_text_tool_call(content, {t["function"]["name"] for t in tools})
        usage = {}
        if getattr(r, "usage", None):
            usage = {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens}
        return AssistantTurn(content=content, tool_calls=calls, usage=usage)

    def ask_image(self, rgb: np.ndarray, prompt: str, *, model=None, json_mode=False, max_tokens=800) -> str:
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_to_data_url(rgb)}},
        ]}]
        return self.chat(msgs, model=model or self.s.vlm_model, temperature=0.0,
                         max_tokens=max_tokens, json_mode=json_mode).content


def extract_json(text: str) -> Optional[dict]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    for c in re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S) + _JSON_BLOCK.findall(text):
        try:
            return json.loads(c)
        except Exception:
            continue
    return None
