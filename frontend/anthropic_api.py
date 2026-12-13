"""Anthropic Messages: `POST /v1/messages` and `/v1/messages/count_tokens`, streamed and not, with tools and
thinking.

Content blocks map onto the template's messages: `thinking` becomes the assistant's `reasoning_content`,
`tool_use` its tool calls, and each `tool_result` a `tool` message. `thinking: {"type": "disabled"}` turns the
template's thinking off; without it, the template's default (on) holds.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any, cast

import protocol
from frontend.body import array, boolean, obj, settings
from frontend.generate import BadRequest, End, Finish, Request, Result
from frontend.images import ImageError, from_base64
from frontend.openai_api import EFFORTS as OPENAI_EFFORTS
from frontend.openai_api import THINKING_OFF
from frontend.output import Content, Piece, Reasoning, ToolCall, ToolCallStart
from frontend.template import Conversation, Efforts, TextParts

type JSONObject = dict[str, Any]

_OUTPUT_EFFORTS = ("low", "medium", "high", "xhigh", "max")

_STOP_REASON = {
    Finish.STOP: "end_turn",
    Finish.STOP_STRING: "stop_sequence",
    Finish.LENGTH: "max_tokens",
    Finish.TOOL_CALLS: "tool_use",
    Finish.CANCEL: "end_turn",
    Finish.ERROR: "end_turn",
}


def _blocks(content: object, what: str) -> list[JSONObject]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [obj(b, what) for b in array(content, what)]


def _block_text(content: object, what: str) -> str:
    parts: list[str] = []
    for b in _blocks(content, what):
        if b.get("type") != "text":
            raise BadRequest(f"{what}: only text blocks are supported here, not {b.get('type')!r}")
        parts.append(str(b.get("text", "")))
    return TextParts(parts)


def _media(block: JSONObject, what: str, kind: str = "image") -> bytes:
    """An image or video block's bytes: a base64 source of that kind. URL sources are refused: this engine does not
    fetch. A `video` block is this engine's own, shaped as an image block."""
    source = obj(block.get("source"), f"{what}.source")
    if source.get("type") != "base64" or not str(source.get("media_type", "")).startswith(f"{kind}/"):
        raise BadRequest(f"{what}: a {kind}'s source must be base64 {kind} data")
    try:
        return from_base64(str(source.get("data", "")))
    except ImageError as exc:
        raise BadRequest(f"{what}: {exc}") from None


def _tool_id(block: JSONObject, key: str, what: str) -> str:
    value = block.get(key)
    if not isinstance(value, str) or not value:
        raise BadRequest(f"{what}.{key} must be a non-empty string")
    return value


def _ordered_user_blocks(blocks: list[JSONObject], calls: dict[str, JSONObject], what: str) -> list[JSONObject]:
    results: dict[str, JSONObject] = {}
    for i, block in enumerate(blocks):
        if block.get("type") != "tool_result":
            continue
        if i != len(results):
            raise BadRequest(f"{what}: tool_result blocks must come before other content")
        call_id = _tool_id(block, "tool_use_id", f"{what}.tool_result")
        if call_id not in calls:
            raise BadRequest(f"{what}: no tool_use for tool_result {call_id!r}")
        if call_id in results:
            raise BadRequest(f"{what}: duplicate tool_result for {call_id!r}")
        results[call_id] = block
    for call_id in calls:
        if call_id not in results:
            raise BadRequest(f"{what}: missing tool_result for {call_id!r}")
    # Some templates omit IDs from the prompt and pair results by position.
    return [*(results[call_id] for call_id in calls), *blocks[len(results) :]]


class _ClientTools:
    """The prompt starts with the eager tools. A search result adds its tool's schema at the point of discovery."""

    def __init__(self, raw: object) -> None:
        self.eager: list[JSONObject] = []
        self.schemas: dict[str, Any] = {}
        self.definitions: dict[str, JSONObject] = {}
        for entry in array(raw or [], "tools"):
            tool = obj(entry, "tools[]")
            kind = tool.get("type")
            if isinstance(kind, str) and kind.startswith("tool_search_tool_"):
                raise BadRequest("server-side tool search is not supported; use a client tool")
            name = _tool_id(tool, "name", "tools[]")
            deferred = tool.get("defer_loading", False)
            if not isinstance(deferred, bool):
                raise BadRequest("tools[].defer_loading must be a boolean")
            if deferred and tool.get("cache_control") is not None:
                raise BadRequest("a deferred tool cannot have cache_control")
            schema = obj(tool.get("input_schema") or {}, "input_schema")
            function = {"name": name, "description": tool.get("description", ""), "parameters": schema}
            definition = {"type": "function", "function": function}
            self.definitions[name] = definition
            if not deferred:
                self.eager.append(definition)
                self.schemas[name] = schema
        if self.definitions and not self.eager:
            raise BadRequest("at least one tool must have defer_loading false or omitted")

    def expand(self, content: object, what: str) -> object:
        if not isinstance(content, list):
            return content
        parts: list[JSONObject] = []
        for part in cast(list[Any], content):
            block = obj(part, what)
            if block.get("type") == "tool_reference":
                name = _tool_id(block, "tool_name", f"{what}.tool_reference")
                if name not in self.definitions:
                    raise BadRequest(f"{what}: tool_reference names an unknown tool: {name!r}")
                definition = self.definitions[name]
                self.schemas[name] = definition["function"]["parameters"]
                block = {"type": "text", "text": "\n" + json.dumps(definition, ensure_ascii=False) + "\n"}
            parts.append(block)
        return parts


def _tool_result(block: JSONObject, what: str, images: list[bytes], tools: _ClientTools) -> str | list[JSONObject]:
    content = tools.expand(block.get("content") or "", what)
    prefix = "Error: " if block.get("is_error") else ""
    if isinstance(content, str):
        return prefix + content
    items: list[JSONObject] = [{"type": "text", "text": prefix}] if prefix else []
    has_image = False
    for part in _blocks(content, what):
        match part.get("type"):
            case "text":
                items.append({"type": "text", "text": str(part.get("text", ""))})
            case "image":
                images.append(_media(part, what))
                items.append({"type": "image"})
                has_image = True
            case kind:
                raise BadRequest(f"{what}: unsupported tool result block {kind!r}")
    return items if has_image else TextParts(item["text"] for item in items)


def _messages(
    system: object, raw: list[Any], images: list[bytes], videos: list[bytes], tools: _ClientTools
) -> list[JSONObject]:
    out: list[JSONObject] = []
    pending: dict[str, JSONObject] = {}
    if system:
        out.append({"role": "system", "content": _block_text(system, "system")})
    for i, m in enumerate(raw):
        m = obj(m, f"messages[{i}]")
        what = f"messages[{i}]"
        role = m.get("role")
        blocks = _blocks(m.get("content"), what)
        if role == "user":
            text: list[str] = []
            items: list[JSONObject] = []
            for b in _ordered_user_blocks(blocks, pending, what):
                match b.get("type"):
                    case "text":
                        text.append(str(b.get("text", "")))
                        items.append({"type": "text", "text": text[-1]})
                    case "image":
                        images.append(_media(b, what))
                        items.append({"type": "image"})
                    case "video":
                        videos.append(_media(b, what, "video"))
                        items.append({"type": "video"})
                    case "tool_result":
                        body = _tool_result(b, f"{what}.tool_result", images, tools)
                        out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": body})
                    case kind:
                        raise BadRequest(f"{what}: unsupported block {kind!r}")
            pending.clear()
            if len(items) > len(text):
                out.append({"role": "user", "content": items})
            elif text:
                out.append({"role": "user", "content": TextParts(text)})
        elif role == "assistant":
            if pending:
                raise BadRequest(f"{what}: expected a user message with tool results")
            msg: JSONObject = {"role": "assistant", "content": ""}
            text = []
            for b in blocks:
                match b.get("type"):
                    case "text":
                        text.append(str(b.get("text", "")))
                    case "thinking":
                        msg["reasoning_content"] = msg.get("reasoning_content", "") + str(b.get("thinking", ""))
                    case "redacted_thinking":
                        pass
                    case "tool_use":
                        call_id = _tool_id(b, "id", f"{what}.tool_use")
                        if call_id in pending:
                            raise BadRequest(f"{what}: duplicate tool_use id {call_id!r}")
                        function = {"name": str(b.get("name")), "arguments": obj(b.get("input", {}), "input")}
                        pending[call_id] = {"id": call_id, "function": function}
                    case kind:
                        raise BadRequest(f"{what}: unsupported block {kind!r}")
            msg["content"] = TextParts(text)
            if pending:
                msg["tool_calls"] = list(pending.values())
            out.append(msg)
        elif role == "system":
            # Claude Code matches this error to retry with the reminder in user content.
            raise BadRequest(f"messages.{i}.role: Input should be 'user' or 'assistant'")
        else:
            raise BadRequest(f"{what}: unknown role {role!r}")
    if pending:
        raise BadRequest("expected a user message with tool results after the last tool_use")
    return out


def settings_from(body: JSONObject, defaults: protocol.Settings) -> protocol.Settings:
    values: dict[str, int | float] = {}
    for key, kind in (("temperature", float), ("top_p", float), ("top_k", int)):
        value = body.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BadRequest(f"{key} must be a number")
        values[key] = kind(value)
    return settings(defaults, values)


def conversation(
    body: JSONObject, efforts: Efforts, images: list[bytes] | None = None, videos: list[bytes] | None = None
) -> tuple[Conversation, dict[str, Any] | None]:
    """The conversation and the tools' schemas; the images' bytes go to `images`, the videos' to `videos`. `efforts`:
    the reasoning efforts the model's template accepts."""
    catalog = _ClientTools(body.get("tools"))
    messages = _messages(
        body.get("system"),
        array(body.get("messages"), "messages"),
        [] if images is None else images,
        [] if videos is None else videos,
        catalog,
    )
    if not messages:
        raise BadRequest("messages is empty")
    tools, schemas = catalog.eager, catalog.schemas
    choice = body.get("tool_choice")
    if isinstance(choice, dict) and cast(JSONObject, choice).get("type") == "none":
        tools, schemas = [], {}
    thinking = body.get("thinking")
    enable: bool | None = None
    if isinstance(thinking, dict):
        kind = cast(JSONObject, thinking).get("type")
        enable = False if kind == "disabled" else True if kind in ("enabled", "adaptive") else None
    effort = body.get("reasoning_effort")
    if effort is not None and str(effort) not in OPENAI_EFFORTS:
        raise BadRequest(f"reasoning_effort {effort!r} is not one of {sorted(OPENAI_EFFORTS)}")
    output_effort = obj(body.get("output_config", {}), "output_config").get("effort")
    if output_effort is not None:
        if output_effort not in _OUTPUT_EFFORTS:
            raise BadRequest(f"output_config.effort {output_effort!r} is not one of {list(_OUTPUT_EFFORTS)}")
        effort = output_effort
    kwargs = obj(body.get("chat_template_kwargs") or {}, "chat_template_kwargs")
    level = efforts.nearest(effort) if isinstance(effort, str) and effort not in THINKING_OFF else None
    if "reasoning_effort" in kwargs:
        level = kwargs["reasoning_effort"]
        if isinstance(level, str) and level in THINKING_OFF:
            level = None
            if enable is None:
                enable = False
    elif enable is None and level is None and effort in THINKING_OFF:
        enable = False
    return (
        Conversation(
            messages,
            tools or None,
            enable_thinking=boolean(kwargs.get("enable_thinking", enable)),
            reasoning_effort=efforts.given(level),
            preserve_thinking=boolean(kwargs.get("preserve_thinking")),
        ),
        schemas or None,
    )


def parse(body: JSONObject, defaults: protocol.Settings, efforts: Efforts) -> tuple[Request, bool]:
    images: list[bytes] = []
    videos: list[bytes] = []
    conv, schemas = conversation(body, efforts, images, videos)
    max_tokens = body.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
        raise BadRequest("max_tokens is required, and must be an integer")
    stops = tuple(str(s) for s in array(body.get("stop_sequences") or [], "stop_sequences"))
    request = Request(conv, settings_from(body, defaults), max_tokens, stops, schemas, tuple(images), tuple(videos))
    return request, bool(body.get("stream"))


def _content(result: Result) -> list[JSONObject]:
    blocks: list[JSONObject] = []
    if result.reasoning:
        blocks.append({"type": "thinking", "thinking": "".join(result.reasoning), "signature": ""})
    if result.content:
        blocks.append({"type": "text", "text": "".join(result.content)})
    for call in result.calls:
        blocks.append(
            {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:24]}", "name": call.name, "input": call.arguments}
        )
    return blocks


def _usage(end: End) -> JSONObject:
    return {
        "input_tokens": end.prompt_tokens - end.cached_tokens,
        "cache_read_input_tokens": end.cached_tokens,
        "cache_creation_input_tokens": 0,
        "output_tokens": end.completion_tokens,
        **end.speeds(),
    }


def response(result: Result, model: str) -> JSONObject:
    end = result.end
    assert end is not None
    return {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": _content(result),
        "stop_reason": _STOP_REASON[end.finish],
        "stop_sequence": end.stop_string,
        "usage": _usage(end),
    }


type SSE = tuple[str, JSONObject]


class _Blocks:
    """The content blocks of a streamed message: one open at a time, numbered in order."""

    def __init__(self) -> None:
        self.index = -1
        self.open: str | None = None

    def start(self, kind: str, block: JSONObject) -> list[SSE]:
        out = self.close()
        self.index += 1
        self.open = kind
        return [
            *out,
            ("content_block_start", {"type": "content_block_start", "index": self.index, "content_block": block}),
        ]

    def close(self) -> list[SSE]:
        if self.open is None:
            return []
        out: list[SSE] = []
        if self.open == "thinking":
            out.append(self.delta({"type": "signature_delta", "signature": ""}))
        self.open = None
        out.append(("content_block_stop", {"type": "content_block_stop", "index": self.index}))
        return out

    def delta(self, delta: JSONObject) -> SSE:
        return "content_block_delta", {"type": "content_block_delta", "index": self.index, "delta": delta}


async def stream_events(pieces: AsyncIterator[Piece | End], model: str, prompt_tokens: int) -> AsyncIterator[SSE]:
    """(event name, data) pairs for server-sent events."""
    message: JSONObject = {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": prompt_tokens, "output_tokens": 0},
    }
    yield "message_start", {"type": "message_start", "message": message}
    blocks = _Blocks()
    async for piece in pieces:
        out: list[SSE] = []
        match piece:
            case Reasoning(text=t):
                if blocks.open != "thinking":
                    out += blocks.start("thinking", {"type": "thinking", "thinking": ""})
                out.append(blocks.delta({"type": "thinking_delta", "thinking": t}))
            case Content(text=t):
                if blocks.open != "text":
                    out += blocks.start("text", {"type": "text", "text": ""})
                out.append(blocks.delta({"type": "text_delta", "text": t}))
            case ToolCallStart(name=name):
                block: JSONObject = {
                    "type": "tool_use",
                    "id": f"toolu_{uuid.uuid4().hex[:24]}",
                    "name": name,
                    "input": {},
                }
                out += blocks.start("tool_use", block)
            case ToolCall():
                arguments = json.dumps(piece.arguments, ensure_ascii=False)
                out.append(blocks.delta({"type": "input_json_delta", "partial_json": arguments}))
                out += blocks.close()
            case End():
                out += blocks.close()
                if piece.error is not None:
                    out.append(("error", {"type": "error", "error": {"type": "api_error", "message": piece.error}}))
                else:
                    stop = {"stop_reason": _STOP_REASON[piece.finish], "stop_sequence": piece.stop_string}
                    usage = {"output_tokens": piece.completion_tokens, **piece.speeds()}
                    out.append(("message_delta", {"type": "message_delta", "delta": stop, "usage": usage}))
                    out.append(("message_stop", {"type": "message_stop"}))
        for event in out:
            yield event
