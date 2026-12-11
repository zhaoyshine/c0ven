"""OpenAI Responses: `POST /v1/responses` and `/v1/responses/input_tokens`, streamed and not.

The server keeps no responses, so `store` must be false and stateful fields are refused. Input items become the
template's messages; output items carry the model's reasoning, text and function calls in generation order.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

import protocol
from frontend.body import array, boolean, number, obj
from frontend.generate import BadRequest, End, Finish, Request, Result
from frontend.images import ImageError, from_data_url
from frontend.openai_api import EFFORTS as OPENAI_EFFORTS
from frontend.openai_api import THINKING_OFF, check_json_output, settings_from, tool_arguments, with_json_instruction
from frontend.output import Content, Piece, Reasoning, ToolCall, ToolCallStart
from frontend.template import Conversation, Efforts, TextParts

type JSONObject = dict[str, Any]
type SSE = tuple[str, JSONObject]

_TEXT_PARTS = ("input_text", "output_text", "text")
_SUMMARIES = ("auto", "concise", "detailed")
_STATEFUL = ("previous_response_id", "conversation", "background", "background_options", "prompt", "context_management")
_UNSUPPORTED = ("max_tool_calls", "moderation")
_ENCRYPTED = "reasoning.encrypted_content"
"""Clients that keep reasoning themselves ask for this; c0ven returns the reasoning as text instead."""


@dataclass(frozen=True, slots=True)
class Meta:
    """The static request fields a response echoes, whether non-streaming output is checked as JSON, and whether
    reasoning items also carry their text as a summary, which the request asks for with `reasoning.summary`."""

    echo: JSONObject
    check_json: bool
    summary: bool


def _req_str(d: JSONObject, key: str, what: str) -> str:
    value = d.get(key)
    if not isinstance(value, str) or not value:
        raise BadRequest(f"{what}: {key} must be a non-empty string")
    return value


def _join_text(first: str, second: str, sep: str = "") -> str:
    if not isinstance(first, TextParts) and not isinstance(second, TextParts):
        return (f"{first}{sep}{second}" if first and second else first + second) if sep else first + second
    left = first.parts if isinstance(first, TextParts) else ((first,) if first else ())
    right = second.parts if isinstance(second, TextParts) else ((second,) if second else ())
    mid = (sep,) if sep and left and right else ()
    return TextParts((*left, *mid, *right))


def _parts_text(content: object, what: str) -> str:
    """A message's content as text: a string, or text parts kept as TextParts for segment encoding."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in array(content, what):
        p = obj(part, what)
        if p.get("type") not in _TEXT_PARTS:
            raise BadRequest(f"{what}: only text parts are supported here, not {p.get('type')!r}")
        parts.append(str(p.get("text", "")))
    return TextParts(parts)


def _user_content(content: object, what: str, images: list[bytes]) -> str | list[JSONObject]:
    """A user message's content: text, or template items with each image's bytes added to `images`."""
    if content is None or isinstance(content, str):
        return _parts_text(content, what)
    parts = [obj(part, what) for part in array(content, what)]
    if all(p.get("type") in _TEXT_PARTS for p in parts):
        return TextParts(str(p.get("text", "")) for p in parts)
    items: list[JSONObject] = []
    for p in parts:
        match p.get("type"):
            case "input_text" | "output_text" | "text":
                items.append({"type": "text", "text": str(p.get("text", ""))})
            case "input_image":
                url = p.get("image_url")
                if not isinstance(url, str):
                    raise BadRequest(f"{what}: an input_image needs image_url; file ids are not supported")
                try:
                    images.append(from_data_url(url))
                except ImageError as exc:
                    raise BadRequest(f"{what}: {exc}") from None
                items.append({"type": "image"})
            case kind:
                raise BadRequest(f"{what}: only text and input_image parts are supported, not {kind!r}")
    return items


def _reasoning_text(item: JSONObject, what: str) -> str:
    """A replayed reasoning item's text: its content, or its summary when the content is empty."""
    for key in ("content", "summary"):
        text = [
            str(p["text"])
            for part in array(item.get(key) or [], f"{what}.{key}")
            if isinstance((p := obj(part, f"{what}.{key}")).get("text"), str)
        ]
        if text:
            return "".join(text)
    return ""


def _append_system(out: list[JSONObject], text: str) -> None:
    if not out:
        out.append({"role": "system", "content": text})
    elif out[0]["role"] == "system":
        out[0]["content"] = _join_text(out[0]["content"], text, "\n\n")
    else:
        out.insert(0, {"role": "system", "content": text})


def _messages(raw: object, instructions: str | None, images: list[bytes]) -> list[JSONObject]:
    if raw is None:
        raise BadRequest("input is required")
    out: list[JSONObject] = [{"role": "system", "content": instructions}] if instructions else []
    if isinstance(raw, str):
        out.append({"role": "user", "content": raw})
        return out
    items = array(raw, "input")
    if not items:
        raise BadRequest("input is empty")

    pending_reasoning: list[str] = []
    pending_calls: list[str] = []
    pending_outputs: dict[str, JSONObject] = {}

    def assistant() -> JSONObject:
        msg = out[-1] if out and out[-1]["role"] == "assistant" else None
        if msg is None:
            msg = {"role": "assistant", "content": ""}
            out.append(msg)
        if pending_reasoning:
            msg["reasoning_content"] = str(msg.get("reasoning_content", "")) + "".join(pending_reasoning)
            pending_reasoning.clear()
        return msg

    def flush(all_calls: bool = False) -> None:
        if pending_reasoning:
            assistant()
        if not pending_calls or (not all_calls and not pending_outputs):
            return
        for cid in pending_calls:
            if cid not in pending_outputs:
                raise BadRequest(f"missing function_call_output for {cid!r}")
        out.extend(pending_outputs[cid] for cid in pending_calls)
        pending_calls.clear()
        pending_outputs.clear()

    for i, raw_item in enumerate(items):
        what = f"input[{i}]"
        item = obj(raw_item, what)
        kind = item.get("type")
        if kind in (None, "message"):
            match item.get("role"):
                case "system" | "developer":
                    flush(all_calls=True)
                    _append_system(out, _parts_text(item.get("content"), what))
                case "user":
                    flush(all_calls=True)
                    out.append({"role": "user", "content": _user_content(item.get("content"), what, images)})
                case "assistant":
                    flush()
                    msg = assistant()
                    msg["content"] = _join_text(msg["content"], _parts_text(item.get("content"), what))
                case role:
                    raise BadRequest(f"{what}: unknown role {role!r}")
        elif kind == "reasoning":
            flush()
            if text := _reasoning_text(item, what):
                pending_reasoning.append(text)
        elif kind == "function_call":
            flush()
            name = _req_str(item, "name", what)
            call_id = _req_str(item, "call_id", what)
            if call_id in pending_calls:
                raise BadRequest(f"{what}: duplicate call_id {call_id!r}")
            call: JSONObject = {
                "id": call_id,
                "function": {"name": name, "arguments": tool_arguments(item.get("arguments"), what)},
            }
            assistant().setdefault("tool_calls", []).append(call)
            pending_calls.append(call_id)
        elif kind == "function_call_output":
            if pending_reasoning:
                assistant()
            call_id = _req_str(item, "call_id", what)
            if call_id not in pending_calls:
                raise BadRequest(f"{what}: no function_call for call_id {call_id!r}")
            if call_id in pending_outputs:
                raise BadRequest(f"{what}: duplicate function_call_output for call_id {call_id!r}")
            output = item.get("output")
            if not isinstance(output, str):
                output = _user_content(output, f"{what}.output", images)
            pending_outputs[call_id] = {"role": "tool", "content": output, "tool_call_id": call_id}
        else:
            raise BadRequest(f"{what}: item type {kind!r} is not supported")

    flush(all_calls=True)
    if not out or (len(out) == 1 and out[0]["role"] == "system"):
        raise BadRequest("input is empty")
    return out


def _tools(raw: object) -> tuple[list[JSONObject], list[JSONObject]]:
    """The template's tools, and the flat ones a response echoes."""
    nested: list[JSONObject] = []
    flat: list[JSONObject] = []
    for i, raw_tool in enumerate(array(raw or [], "tools")):
        what = f"tools[{i}]"
        tool = obj(raw_tool, what)
        if tool.get("type") != "function":
            raise BadRequest(
                f"{what}: tool type {tool.get('type')!r} is not supported; only 'function' tools are supported"
            )
        name = _req_str(tool, "name", what)
        parameters = obj(tool.get("parameters") or {}, f"{what}.parameters")
        function: JSONObject = {"name": name, "description": tool.get("description", ""), "parameters": parameters}
        echoed: JSONObject = {"type": "function", "name": name, "parameters": parameters}
        if "description" in tool:
            echoed["description"] = tool["description"]
        if "strict" in tool:
            function["strict"] = tool["strict"]
            echoed["strict"] = tool["strict"]
        nested.append({"type": "function", "function": function})
        flat.append(echoed)
    return nested, flat


def _text_format(text: JSONObject) -> tuple[JSONObject, bool]:
    fmt = obj(text.get("format") or {"type": "text"}, "text.format")
    kind = fmt.get("type")
    if kind == "text":
        return {"type": "text"}, False
    if kind == "json_object":
        return {"type": "json_object"}, True
    if kind == "json_schema":
        if not isinstance(fmt.get("name"), str) or not isinstance(fmt.get("schema"), dict):
            raise BadRequest("text.format needs a name and a schema")
        return fmt, True
    raise BadRequest(f"text.format type {kind!r} is not supported")


def _reasoning(body: JSONObject) -> tuple[str | None, str | None]:
    reasoning = obj(body.get("reasoning") or {}, "reasoning")
    effort = reasoning.get("effort")
    if effort is not None and (not isinstance(effort, str) or effort not in OPENAI_EFFORTS):
        raise BadRequest(f"reasoning.effort {effort!r} is not one of {list(OPENAI_EFFORTS)}")
    summary = reasoning.get("summary")
    if summary is not None and (not isinstance(summary, str) or summary not in _SUMMARIES):
        raise BadRequest(f"reasoning.summary {summary!r} is not one of {list(_SUMMARIES)}")
    return effort, summary


def parse(body: JSONObject, defaults: protocol.Settings, efforts: Efforts) -> tuple[Request, bool, Meta]:
    """The request, whether it streams, and the fields a response echoes."""
    if body.get("store") not in (None, False):
        raise BadRequest("this server stores no responses; send store false or leave it out")
    for key in _STATEFUL:
        if body.get(key) not in (None, False, [], {}):
            raise BadRequest(f"{key} is not supported: this server stores no responses")
    for key in _UNSUPPORTED:
        if body.get(key) not in (None, False, [], {}):
            raise BadRequest(f"{key} is not supported")
    for i, item in enumerate(array(body.get("include") or [], "include")):
        if item != _ENCRYPTED:
            raise BadRequest(f"include[{i}]: only {_ENCRYPTED!r} is accepted")
    truncation = body.get("truncation")
    if truncation not in (None, "auto", "disabled"):
        raise BadRequest("truncation must be 'auto' or 'disabled'")
    if truncation == "auto":
        raise BadRequest("truncation 'auto' is not supported: a prompt that fills the context is refused")

    images: list[bytes] = []
    instructions = body.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise BadRequest("instructions must be a string")
    messages = _messages(body.get("input"), instructions, images)

    nested, flat = _tools(body.get("tools"))
    choice = body.get("tool_choice")
    if choice not in (None, "auto", "none"):
        raise BadRequest("tool_choice must be 'auto' or 'none': the engine cannot force a call")
    active_tools = [] if choice == "none" else nested

    effort, summary = _reasoning(body)
    fmt, check_json = _text_format(obj(body.get("text") or {}, "text"))
    if check_json:
        messages = with_json_instruction(messages, fmt.get("schema") if fmt.get("type") == "json_schema" else None)

    conversation = Conversation(
        messages,
        active_tools or None,
        enable_thinking=False if effort in THINKING_OFF else None,
        reasoning_effort=efforts.nearest(effort) if effort is not None and effort not in THINKING_OFF else None,
    )
    max_tokens = number(body, "max_output_tokens", int)
    max_out = int(max_tokens) if max_tokens is not None else None
    user = body.get("user")
    if user is not None and not isinstance(user, str):
        raise BadRequest("user must be a string")
    metadata = body.get("metadata")
    echo: JSONObject = {
        "background": False,
        "instructions": instructions,
        "max_output_tokens": max_out,
        "parallel_tool_calls": boolean(body.get("parallel_tool_calls")) is not False,
        "previous_response_id": None,
        "reasoning": {"effort": effort, "summary": summary},
        "store": False,
        "temperature": number(body, "temperature", float),
        "text": {"format": fmt},
        "tool_choice": str(choice) if choice is not None else "auto",
        "tools": flat,
        "top_p": number(body, "top_p", float),
        "truncation": "disabled",
        "user": user,
        "metadata": obj(metadata, "metadata") if metadata is not None else None,
    }
    schemas = {str(t["name"]): obj(t["parameters"], "parameters") for t in flat} if active_tools else None
    request = Request(conversation, settings_from(body, defaults), max_out, (), schemas, tuple(images))
    return request, boolean(body.get("stream")) is True, Meta(echo, check_json, summary is not None)


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _text_part(text: str) -> JSONObject:
    return {"type": "output_text", "text": text, "annotations": [], "logprobs": []}


def _reasoning_item(item_id: str, status: str, text: str = "", summary: bool = False) -> JSONObject:
    # The summary is the full reasoning: the server does not shorten it.
    return {
        "id": item_id,
        "type": "reasoning",
        "status": status,
        "summary": [_summary_part(text)] if summary and text else [],
        "content": [{"type": "reasoning_text", "text": text}] if text else [],
    }


def _summary_part(text: str) -> JSONObject:
    return {"type": "summary_text", "text": text}


def _message_item(item_id: str, status: str, content: list[JSONObject]) -> JSONObject:
    return {"id": item_id, "type": "message", "status": status, "role": "assistant", "content": content}


def _call_item(item_id: str, call_id: str, name: str, status: str, arguments: str = "") -> JSONObject:
    return {
        "id": item_id,
        "type": "function_call",
        "status": status,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


def _usage(end: End) -> JSONObject:
    return {
        "input_tokens": end.prompt_tokens,
        "input_tokens_details": {"cached_tokens": end.cached_tokens, "cache_write_tokens": 0},
        "output_tokens": end.completion_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": end.prompt_tokens + end.completion_tokens,
        **end.speeds(),
    }


def _status(end: End) -> str:
    if end.error is not None or end.finish is Finish.ERROR:
        return "failed"
    if end.finish is Finish.LENGTH:
        return "incomplete"
    if end.finish is Finish.CANCEL:
        return "cancelled"
    return "completed"


def _document(
    rid: str, created: int, status: str, output: list[JSONObject], *, meta: Meta, model: str, end: End | None = None
) -> JSONObject:
    incomplete = {"reason": "max_output_tokens"} if end is not None and end.finish is Finish.LENGTH else None
    err = None if end is None or end.error is None else {"code": "server_error", "message": end.error}
    return {
        "id": rid,
        "object": "response",
        "created_at": created,
        "completed_at": None if status == "in_progress" else int(time.time()),
        "status": status,
        "error": err,
        "incomplete_details": incomplete,
        "model": model,
        "output": output,
        "usage": _usage(end) if end is not None else None,
        **meta.echo,
    }


def _items(pieces: list[Piece], final_status: str, summary: bool) -> list[JSONObject]:
    """Build output items in generation order, coalescing consecutive reasoning and text pieces."""
    out: list[JSONObject] = []
    kind: Literal["reasoning", "message"] | None = None
    chunks: list[str] = []

    def flush(status: str) -> None:
        nonlocal kind
        if kind == "reasoning":
            out.append(_reasoning_item(_id("rs"), status, "".join(chunks), summary))
        elif kind == "message":
            out.append(_message_item(_id("msg"), status, [_text_part("".join(chunks))]))
        kind = None
        chunks.clear()

    for piece in pieces:
        match piece:
            case Reasoning(text=t):
                if kind != "reasoning":
                    flush("completed")
                    kind = "reasoning"
                chunks.append(t)
            case Content(text=t):
                if kind != "message":
                    flush("completed")
                    kind = "message"
                chunks.append(t)
            case ToolCallStart():
                pass
            case ToolCall(name=name, arguments=arguments):
                flush("completed")
                args = json.dumps(arguments, ensure_ascii=False)
                out.append(_call_item(_id("fc"), _id("call"), name, "completed", args))
    flush(final_status)
    return out


def response(result: Result, model: str, meta: Meta) -> JSONObject:
    """The JSON response, built in the model's item order with the same item shapes the stream emits."""
    end = result.end
    assert end is not None
    if meta.check_json:
        check_json_output("".join(result.content), end)
    status = _status(end)
    item_status = "completed" if status == "completed" else "incomplete"
    output = _items(result.items, item_status, meta.summary)
    return _document(_id("resp"), int(time.time()), status, output, meta=meta, model=model, end=end)


async def stream_events(pieces: AsyncIterator[Piece | End], model: str, meta: Meta) -> AsyncIterator[SSE]:
    """(event type, data) pairs for server-sent events."""
    rid, created, seq = _id("resp"), int(time.time()), 0
    output: list[JSONObject] = []
    open_kind: Literal["reasoning", "message"] | None = None
    open_id, open_idx = "", 0
    chunks: list[str] = []

    def ev(kind: str, **fields: object) -> SSE:
        nonlocal seq
        data: JSONObject = {"type": kind, "sequence_number": seq, **fields}
        seq += 1
        return kind, data

    def part_ev(kind: str, **fields: object) -> SSE:
        return ev(kind, item_id=open_id, output_index=open_idx, content_index=0, **fields)

    def summary_ev(kind: str, **fields: object) -> SSE:
        return ev(kind, item_id=open_id, output_index=open_idx, summary_index=0, **fields)

    def close(status: str) -> list[SSE]:
        nonlocal open_kind
        if open_kind is None:
            return []
        text = "".join(chunks)
        chunks.clear()
        was, open_kind = open_kind, None
        if was == "reasoning":
            item = _reasoning_item(open_id, status, text, meta.summary)
            output.append(item)
            out = [part_ev("response.reasoning_text.done", text=text)]
            if meta.summary:
                out.append(summary_ev("response.reasoning_summary_text.done", text=text))
                out.append(summary_ev("response.reasoning_summary_part.done", part=_summary_part(text)))
            out.append(ev("response.output_item.done", output_index=open_idx, item=item))
            return out
        part = _text_part(text)
        item = _message_item(open_id, status, [part])
        output.append(item)
        return [
            part_ev("response.output_text.done", text=text, logprobs=[]),
            part_ev("response.content_part.done", part=part),
            ev("response.output_item.done", output_index=open_idx, item=item),
        ]

    def ensure(kind: Literal["reasoning", "message"]) -> list[SSE]:
        nonlocal open_kind, open_id, open_idx
        if open_kind == kind:
            return []
        out = close("completed")
        open_kind, open_idx = kind, len(output)
        if kind == "reasoning":
            open_id = _id("rs")
            out.append(
                ev("response.output_item.added", output_index=open_idx, item=_reasoning_item(open_id, "in_progress"))
            )
            if meta.summary:
                out.append(summary_ev("response.reasoning_summary_part.added", part=_summary_part("")))
        else:
            open_id = _id("msg")
            out.append(
                ev("response.output_item.added", output_index=open_idx, item=_message_item(open_id, "in_progress", []))
            )
            out.append(part_ev("response.content_part.added", part=_text_part("")))
        return out

    def finish(end: End) -> list[SSE]:
        status = _status(end)
        out = close("completed" if status == "completed" else "incomplete")
        doc = _document(rid, created, status, output, meta=meta, model=model, end=end)
        if status == "failed":
            out.append(ev("error", code="server_error", message=end.error or "generation failed", param=None))
            out.append(ev("response.failed", response=doc))
            return out
        kind = "response.incomplete" if status in ("incomplete", "cancelled") else "response.completed"
        out.append(ev(kind, response=doc))
        return out

    yield ev("response.created", response=_document(rid, created, "in_progress", output, meta=meta, model=model))
    yield ev("response.in_progress", response=_document(rid, created, "in_progress", output, meta=meta, model=model))
    async for piece in pieces:
        match piece:
            case Reasoning(text=t):
                for event in ensure("reasoning"):
                    yield event
                chunks.append(t)
                yield part_ev("response.reasoning_text.delta", delta=t)
                if meta.summary:
                    yield summary_ev("response.reasoning_summary_text.delta", delta=t)
            case Content(text=t):
                for event in ensure("message"):
                    yield event
                chunks.append(t)
                yield part_ev("response.output_text.delta", delta=t, logprobs=[])
            case ToolCallStart():
                pass
            case ToolCall(name=name, arguments=arguments):
                for event in close("completed"):
                    yield event
                idx, item_id, call_id = len(output), _id("fc"), _id("call")
                args = json.dumps(arguments, ensure_ascii=False)
                done_item = _call_item(item_id, call_id, name, "completed", args)
                output.append(done_item)
                yield ev(
                    "response.output_item.added",
                    output_index=idx,
                    item=_call_item(item_id, call_id, name, "in_progress"),
                )
                yield ev("response.function_call_arguments.delta", item_id=item_id, output_index=idx, delta=args)
                yield ev("response.function_call_arguments.done", item_id=item_id, output_index=idx, arguments=args)
                yield ev("response.output_item.done", output_index=idx, item=done_item)
            case End():
                for event in finish(piece):
                    yield event
                return
    for event in finish(End(Finish.ERROR, 0, 0, 0, error="the stream ended without an end")):
        yield event
