"""The HTTP APIs, with a fake engine behind them."""

from __future__ import annotations

import asyncio
import io
import json
import time
from collections.abc import AsyncGenerator, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, TextIO, cast

import pytest
from starlette.testclient import TestClient
from starlette.types import Message, Scope
from tokenizers import Tokenizer

import protocol
from engine.api.mock import MockEngine
from engine.process import SwapWatch, serve
from engine.scheduler import SchedulerOptions, every_16k
from frontend import responses_api
from frontend.app import KEEPALIVE, _kept_alive, create_app  # pyright: ignore[reportPrivateUsage]
from frontend.generate import End, Finish
from frontend.model import Model
from frontend.output import THINK_END, Content, Piece
from frontend.responses_api import _Stream  # pyright: ignore[reportPrivateUsage]
from frontend.template import ChatTemplate
from tests.helpers import BUDGET_TEMPLATE, LEVEL_TEMPLATE, TINY_TEMPLATE, FakeEngine, open_config

CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
TOOL = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
}
RESPONSES_TOOL = {
    "type": "function",
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}


@pytest.fixture
def engine(tokenizer: Tokenizer) -> FakeEngine:
    return FakeEngine(tokenizer)


@pytest.fixture
def client(model: Model, engine: FakeEngine) -> Iterator[TestClient]:
    with TestClient(create_app(model, engine)) as c:
        yield c


def sse(text: str) -> list[tuple[str | None, Any]]:
    out: list[tuple[str | None, Any]] = []
    for block in text.strip().split("\n\n"):
        event = None
        data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
        assert data is not None
        out.append((event, None if data == "[DONE]" else json.loads(data)))
    return out


def chat(client: TestClient, **body: object) -> Any:
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], **body})
    assert r.status_code == 200, r.text
    return r.json()


def responses(client: TestClient, **body: object) -> Any:
    r = client.post("/v1/responses", json={"input": "hi", **body})
    assert r.status_code == 200, r.text
    return r.json()


def responses_stream(client: TestClient, **body: object) -> list[tuple[str | None, Any]]:
    r = client.post("/v1/responses", json={"input": "hi", "stream": True, **body})
    assert r.status_code == 200, r.text
    return sse(r.text)


def test_openai_reasoning_and_content(client: TestClient, engine: FakeEngine):
    engine.output = "Let me think.\n</think>\n\nHello there."
    body = chat(client)
    choice = body["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": "Hello there.", "reasoning_content": "Let me think."}
    assert choice["finish_reason"] == "stop"
    usage = body["usage"]
    assert usage["prompt_tokens"] == len(engine.prompts[0])
    # The fake engine reports a prompt of 1 ms and a decode of 2 ms.
    assert usage["prompt_tokens_per_sec"] == len(engine.prompts[0]) * 1000
    assert usage["completion_tokens_per_sec"] == (usage["completion_tokens"] - 1) * 500
    assert usage["total_time"] == 0.003


def test_openai_thinking_off_sends_the_closed_block(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    engine.output = "Hello."
    body = chat(client, chat_template_kwargs={"enable_thinking": False})
    assert body["choices"][0]["message"]["content"] == "Hello."
    assert tokenizer.decode(engine.prompts[0], skip_special_tokens=False).endswith("<think>\n\n</think>\n\n")


def test_openai_reasoning_effort_none_turns_thinking_off(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    engine.output = "Hello."
    body = chat(client, reasoning_effort="none")
    assert body["choices"][0]["message"]["content"] == "Hello."
    assert tokenizer.decode(engine.prompts[0], skip_special_tokens=False).endswith("<think>\n\n</think>\n\n")


def prompt_with(
    model: Model, engine: FakeEngine, tokenizer: Tokenizer, *, template: str, path: str, body: dict[str, object]
) -> str:
    """The prompt the engine got for one request, with the model's template replaced."""
    messages = [{"role": "user", "content": "hi"}]
    if path == "/v1/messages":
        body = {"max_tokens": 50, **body}
    with TestClient(create_app(replace(model, template=ChatTemplate(template)), engine)) as c:
        r = c.post(path, json={"messages": messages, **body})
    assert r.status_code == 200, r.text
    return tokenizer.decode(engine.prompts[-1], skip_special_tokens=False)


@pytest.mark.parametrize(
    ("template", "path", "body", "effort"),
    [
        (LEVEL_TEMPLATE, "/v1/chat/completions", {}, "xhigh"),
        (LEVEL_TEMPLATE, "/v1/chat/completions", {"reasoning_effort": "minimal"}, "low"),
        (LEVEL_TEMPLATE, "/v1/chat/completions", {"reasoning_effort": "high"}, "xhigh"),
        (LEVEL_TEMPLATE, "/v1/chat/completions", {"chat_template_kwargs": {"reasoning_effort": 30}}, "xhigh"),
        (LEVEL_TEMPLATE, "/v1/messages", {"reasoning_effort": "high"}, "xhigh"),
        (LEVEL_TEMPLATE, "/v1/messages", {"chat_template_kwargs": {"reasoning_effort": 30}}, "xhigh"),
        (BUDGET_TEMPLATE, "/v1/chat/completions", {"reasoning_effort": "high"}, "75"),
        (BUDGET_TEMPLATE, "/v1/chat/completions", {"reasoning_effort": "xhigh"}, "100"),
        (BUDGET_TEMPLATE, "/v1/chat/completions", {"reasoning_effort": "minimal"}, "50"),
        (BUDGET_TEMPLATE, "/v1/chat/completions", {"chat_template_kwargs": {"reasoning_effort": 30}}, "30"),
        (BUDGET_TEMPLATE, "/v1/messages", {"reasoning_effort": "xhigh"}, "100"),
        (BUDGET_TEMPLATE, "/v1/messages", {"output_config": {"effort": "max"}}, "100"),
        (BUDGET_TEMPLATE, "/v1/messages", {"chat_template_kwargs": {"reasoning_effort": 30}}, "30"),
    ],
)
def test_reasoning_effort_becomes_a_level_the_template_accepts(
    model: Model,
    engine: FakeEngine,
    tokenizer: Tokenizer,
    *,
    template: str,
    path: str,
    body: dict[str, object],
    effort: str,
):
    engine.output = "Hello."
    prompt = prompt_with(model, engine, tokenizer, template=template, path=path, body=body)
    assert prompt.startswith(f"effort {effort}\n")


@pytest.mark.parametrize(
    ("config", "extra", "expected"),
    [
        ({"effort": "low"}, {"reasoning_effort": "none"}, "low"),
        ({"effort": "medium"}, {}, "medium"),
        ({"effort": "high"}, {}, "xhigh"),
        ({"effort": "xhigh"}, {}, "xhigh"),
        ({"effort": "max"}, {}, "xhigh"),
        ({"effort": "max"}, {"chat_template_kwargs": {"reasoning_effort": "medium"}}, "medium"),
        ({"effort": None}, {"reasoning_effort": "low"}, "low"),
    ],
)
def test_anthropic_output_effort_in_the_rendered_prompt(
    model: Model,
    engine: FakeEngine,
    tokenizer: Tokenizer,
    *,
    config: dict[str, object],
    extra: dict[str, object],
    expected: str,
):
    body = {"messages": [{"role": "user", "content": "hi"}], "output_config": config, **extra}
    with TestClient(create_app(replace(model, template=ChatTemplate(LEVEL_TEMPLATE)), engine)) as c:
        count = c.post("/v1/messages/count_tokens", json=body)
        message = c.post("/v1/messages", json={**body, "max_tokens": 50})
    assert message.status_code == count.status_code == 200
    (prompt,) = engine.prompts
    assert tokenizer.decode(prompt, skip_special_tokens=False).startswith(f"effort {expected}\n")
    assert count.json() == {"input_tokens": len(prompt)}


@pytest.mark.parametrize(
    ("config", "field"),
    [([], "output_config"), ({"effort": "none"}, "output_config.effort"), ({"effort": 1}, "output_config.effort")],
)
def test_anthropic_rejects_invalid_output_effort(client: TestClient, config: object, field: str):
    body = {"messages": [{"role": "user", "content": "hi"}], "output_config": config}
    for path in ("/v1/messages", "/v1/messages/count_tokens"):
        r = client.post(path, json={**body, "max_tokens": 50})
        assert r.status_code == 400
        assert field in r.json()["error"]["message"]


def test_a_bare_think_starts_the_reasoning(model: Model, engine: FakeEngine, tokenizer: Tokenizer):
    engine.output = "Let me think.</think>Hello."
    with TestClient(create_app(replace(model, template=ChatTemplate(BUDGET_TEMPLATE)), engine)) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    message = r.json()["choices"][0]["message"]
    assert message == {"role": "assistant", "content": "Hello.", "reasoning_content": "Let me think."}
    assert tokenizer.decode(engine.prompts[0], skip_special_tokens=False).endswith("assistant\n<think>")


def test_a_closed_think_after_a_bare_one_is_all_content(model: Model, engine: FakeEngine, tokenizer: Tokenizer):
    engine.output = "Hello."
    body = {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": False}}
    with TestClient(create_app(replace(model, template=ChatTemplate(BUDGET_TEMPLATE)), engine)) as c:
        r = c.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"] == {"role": "assistant", "content": "Hello."}
    assert tokenizer.decode(engine.prompts[0], skip_special_tokens=False).endswith("assistant\n</think>")


def test_openai_tool_calls(client: TestClient, engine: FakeEngine):
    engine.output = CALL
    body = chat(client, tools=[TOOL], chat_template_kwargs={"enable_thinking": False})
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    (call,) = choice["message"]["tool_calls"]
    assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Paris"}'}


def test_a_tool_call_cut_by_max_tokens_finishes_on_length(client: TestClient, engine: FakeEngine):
    engine.output = "Let me look.\n" + CALL[:40]
    engine.finish = protocol.Finish.LENGTH
    body = chat(client, tools=[TOOL], chat_template_kwargs={"enable_thinking": False})
    choice = body["choices"][0]
    assert choice["finish_reason"] == "length"
    assert choice["message"]["content"] == "Let me look."
    assert not choice["message"].get("tool_calls")
    r = client.post(
        "/v1/messages",
        json={
            "max_tokens": 400,
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            "thinking": {"type": "disabled"},
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["stop_reason"] == "max_tokens"


def test_openai_assistant_tool_call_history_renders(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    messages = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "id": "c1", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "rain"},
    ]
    r = client.post("/v1/chat/completions", json={"messages": messages, "tools": [TOOL]})
    assert r.status_code == 200, r.text
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert "<function=get_weather>\n<parameter=city>\nParis\n</parameter>" in prompt


def test_openai_stream(client: TestClient, engine: FakeEngine):
    engine.output = "Hmm.\n</think>\n\nHi!"
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert r.status_code == 200
    events = sse(r.text)
    assert events[-1] == (None, None)
    chunks = [d for _, d in events[:-1]]
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "Hmm."
    assert "".join(d.get("content", "") for d in deltas) == "Hi!"
    assert [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]][-1] == "stop"
    assert chunks[-1]["usage"]["completion_tokens"] > 0
    assert chunks[-1]["usage"]["total_time"] == 0.003


def test_openai_stream_names_a_tool_call_before_its_arguments(client: TestClient, engine: FakeEngine):
    engine.output = CALL
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "tools": [TOOL],
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    deltas = [d["choices"][0]["delta"] for _, d in sse(r.text)[:-1]]
    first, second = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
    assert first["function"] == {"name": "get_weather", "arguments": ""}
    assert first["id"].startswith("call_")
    assert second == {"index": 0, "function": {"arguments": '{"city": "Paris"}'}}


def test_openai_streams_the_calls_of_a_dsml_template(model: Model, engine: FakeEngine):
    """A template that writes DSML calls makes the parser read DSML: two calls in one block come out as two."""
    dsml = "\uff5cDSML\uff5c"
    template = ChatTemplate(TINY_TEMPLATE + "{#- <" + dsml + " calls> #}")
    invoke = (
        '<{0} invoke name="get_weather">\n<{0} parameter name="city" string="true">{1}</{0} parameter>\n'
        '<{0} parameter name="days" string="false">3</{0} parameter>\n</{0} invoke>'
    )
    engine.output = (
        f"Two cities.\n\n<{dsml} calls>\n{invoke.format(dsml, 'Paris')}\n{invoke.format(dsml, 'Oslo')}\n</{dsml} calls>"
    )
    with TestClient(create_app(replace(model, template=template), engine)) as client:
        r = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "tools": [TOOL],
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
    chunks = [d["choices"][0] for _, d in sse(r.text)[:-1]]
    assert "".join(c["delta"].get("content", "") for c in chunks) == "Two cities."
    calls = [c["delta"]["tool_calls"][0] for c in chunks if "tool_calls" in c["delta"]]
    assert [(x["index"], x["function"]) for x in calls] == [
        (0, {"name": "get_weather", "arguments": ""}),
        (0, {"arguments": '{"city": "Paris", "days": 3}'}),
        (1, {"name": "get_weather", "arguments": ""}),
        (1, {"arguments": '{"city": "Oslo", "days": 3}'}),
    ]
    assert chunks[-1]["finish_reason"] == "tool_calls"


def test_openai_stop_string_stops_the_engine(client: TestClient, engine: FakeEngine):
    engine.output = "one two STOP three"
    body = chat(client, stop=["STOP"], chat_template_kwargs={"enable_thinking": False})
    assert body["choices"][0]["message"]["content"] == "one two "
    assert engine.stopped_early == 1


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {}),
        ("/v1/messages", {"max_tokens": 64}),
        ("/v1/chat/completions", {"stream": True}),
        ("/v1/messages", {"max_tokens": 64, "stream": True}),
        ("/v1/responses", {"input": "hi"}),
        ("/v1/responses", {"input": "hi", "stream": True}),
    ],
)
def test_a_client_gone_stops_its_request(model: Model, engine: FakeEngine, path: str, body: dict[str, object]):
    engine.hang = True
    app = create_app(model, engine)
    messages: list[Message] = [
        {"type": "http.request", "body": json.dumps({"messages": [{"role": "user", "content": "hi"}], **body}).encode()}
    ]
    gone = asyncio.Event()
    statuses: list[int] = []

    async def receive() -> Message:
        if messages:
            return messages.pop()
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        if message["type"] == "http.response.start":
            statuses.append(message["status"])

    async def main() -> None:
        scope: Scope = {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [(b"content-type", b"application/json")],
        }
        call = asyncio.create_task(app(scope, receive, send))
        while not engine.prompts:
            await asyncio.sleep(0)
        gone.set()
        await asyncio.wait_for(call, 5)

    asyncio.run(main())
    assert engine.stopped_early == 1
    assert statuses == [200 if body.get("stream") else 499]


def test_a_quiet_stream_is_kept_alive():
    async def slow() -> AsyncGenerator[bytes]:
        yield b"a"
        await asyncio.sleep(0.05)
        yield b"b"

    async def main() -> list[bytes]:
        return [x async for x in _kept_alive(slow(), 0.01)]

    out = asyncio.run(main())
    assert (out[0], out[-1]) == (b"a", b"b")
    assert set(out[1:-1]) == {KEEPALIVE}


@pytest.mark.parametrize("waiting", [False, True], ids=["after-an-event", "while-waiting"])
def test_closing_a_kept_alive_stream_closes_its_source(waiting: bool):
    closed: list[bool] = []

    async def source() -> AsyncGenerator[bytes]:
        try:
            yield b"a"
            await asyncio.Event().wait()
        finally:
            closed.append(True)

    async def main() -> None:
        stream = _kept_alive(source(), 0.01)
        assert await anext(stream) == b"a"
        if waiting:
            assert await anext(stream) == KEEPALIVE
        await stream.aclose()
        for _ in range(5):
            await asyncio.sleep(0)

    asyncio.run(main())
    assert closed == [True]


def test_openai_cuts_max_tokens_to_the_context(client: TestClient, engine: FakeEngine):
    engine.max_context = 80
    r = client.post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": "x" * 30}], "max_tokens": 80}
    )
    assert r.status_code == 200
    assert len(engine.prompts) == 1
    assert engine.max_news == [80 - len(engine.prompts[0])], "the rest of the context"


def test_openai_refuses_a_prompt_that_fills_the_context(client: TestClient, engine: FakeEngine):
    engine.max_context = 20
    r = client.post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": "x" * 30}], "max_tokens": 20}
    )
    assert r.status_code == 400
    assert "fills the context" in r.json()["error"]["message"]
    assert engine.prompts == [], "refused, never truncated"


@pytest.mark.parametrize(
    "body",
    [
        {"messages": []},
        {"messages": [{"role": "wizard", "content": "x"}]},
        {"messages": [{"role": "user", "content": "x"}], "top_k": 0},
        {"messages": [{"role": "user", "content": "x"}], "temperature": "hot"},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
    ],
)
def test_openai_bad_requests(client: TestClient, body: dict[str, object]):
    assert client.post("/v1/chat/completions", json=body).status_code == 400


def test_anthropic_reasoning_effort_none_turns_thinking_off(
    client: TestClient, engine: FakeEngine, tokenizer: Tokenizer
):
    engine.output = "Hello."
    r = client.post(
        "/v1/messages",
        json={"max_tokens": 50, "reasoning_effort": "none", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200, r.text
    assert r.json()["content"] == [{"type": "text", "text": "Hello."}]
    assert tokenizer.decode(engine.prompts[0], skip_special_tokens=False).endswith("<think>\n\n</think>\n\n")


def test_openai_json_output_is_checked(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    engine.output = '{"a": 1}'
    fmt = {"response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}}
    assert chat(client, **fmt)["choices"][0]["message"]["content"] == '{"a": 1}'
    assert "single JSON value" in tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    engine.output = "not json"
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], **fmt})
    assert r.status_code == 400


def test_anthropic_message(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    engine.output = "Considering.\n</think>\n\nBonjour."
    engine.reused = 3
    r = client.post(
        "/v1/messages",
        json={"model": "x", "max_tokens": 50, "system": "Be French.", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["content"] == [
        {"type": "thinking", "thinking": "Considering.", "signature": ""},
        {"type": "text", "text": "Bonjour."},
    ]
    assert body["stop_reason"] == "end_turn"
    assert body["usage"]["cache_read_input_tokens"] == 3
    assert body["usage"]["prompt_tokens_per_sec"] == body["usage"]["input_tokens"] * 1000
    assert tokenizer.decode(engine.prompts[0], skip_special_tokens=False).startswith("<|im_start|>system\nBe French.")


def test_anthropic_tools_both_ways(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    engine.output = CALL
    messages = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "Oslo"}}],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "snow"}]},
    ]
    tools = [{"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]
    r = client.post(
        "/v1/messages",
        json={"max_tokens": 400, "messages": messages, "tools": tools, "thinking": {"type": "disabled"}},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["stop_reason"] == "tool_use"
    assert [(b["type"], b.get("input")) for b in body["content"]] == [("tool_use", {"city": "Paris"})]
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert "<parameter=city>\nOslo\n</parameter>" in prompt
    assert "<|im_start|>tool\nsnow" in prompt


def test_anthropic_pairs_parallel_tool_results_by_id(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    calls = [{"type": "tool_use", "id": key, "name": "read", "input": {"path": key + ".txt"}} for key in ("a", "b")]
    results = [
        {"type": "tool_result", "tool_use_id": "b", "content": "not found", "is_error": True},
        {"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": "first result"}]},
        {"type": "text", "text": "compare them"},
    ]
    body = {
        "messages": [
            {"role": "user", "content": "read both"},
            {"role": "assistant", "content": calls},
            {"role": "user", "content": results},
        ]
    }
    count = client.post("/v1/messages/count_tokens", json=body)
    assert count.status_code == 200, count.text
    r = client.post("/v1/messages", json={**body, "max_tokens": 10})
    assert r.status_code == 200, r.text
    (ids,) = engine.prompts
    assert count.json() == {"input_tokens": len(ids)}
    prompt = tokenizer.decode(ids, skip_special_tokens=False)
    assert prompt.index("a.txt") < prompt.index("b.txt") < prompt.index("first result")
    assert prompt.index("first result") < prompt.index("Error: not found") < prompt.index("compare them")


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
@pytest.mark.parametrize(
    ("call_ids", "result_ids", "error"),
    [
        (["a"], ["b"], "no tool_use"),
        (["a", "a"], ["a"], "duplicate tool_use"),
        (["a"], ["a", "a"], "duplicate tool_result"),
        (["a", "b"], ["a"], "missing tool_result"),
        (["a"], [], "missing tool_result"),
        (["a"], None, "expected a user message"),
        ([""], ["a"], "tool_use.id must be"),
        (["a"], [""], "tool_result.tool_use_id must be"),
        (["a"], [None, "a"], "must come before other content"),
    ],
)
def test_anthropic_rejects_unmatched_tool_results(
    client: TestClient,
    path: str,
    call_ids: list[str],
    result_ids: list[str | None] | None,
    error: str,
    *,
    engine: FakeEngine,
):
    messages: list[dict[str, object]] = [
        {"role": "user", "content": "read"},
        {"role": "assistant", "content": [{"type": "tool_use", "name": "read", "id": key} for key in call_ids]},
    ]
    if result_ids is not None:
        blocks = [
            {"type": "text", "text": "continue"} if key is None else {"type": "tool_result", "tool_use_id": key}
            for key in result_ids
        ]
        messages.append({"role": "user", "content": blocks})
    r = client.post(path, json={"max_tokens": 10, "messages": messages})
    assert r.status_code == 400, r.text
    assert error in r.json()["error"]["message"]
    assert not engine.prompts


def _search_turn(tool_name: object) -> list[dict[str, Any]]:
    call = {"type": "tool_use", "name": "lookup_tools", "id": "s1", "input": {"query": "weather"}}
    parts = [{"type": "text", "text": "Match:"}, {"type": "tool_reference", "tool_name": tool_name}]
    result = {"type": "tool_result", "tool_use_id": "s1", "content": parts}
    return [{"role": "assistant", "content": [call]}, {"role": "user", "content": [result]}]


def test_anthropic_client_tool_search(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    tools = [
        {"name": "lookup_tools", "input_schema": {"type": "object"}},
        {"name": "get_weather", "input_schema": {"properties": {"city": {"type": "string"}}}, "defer_loading": True},
        {"name": "get_time", "input_schema": {"type": "object"}, "defer_loading": True},
    ]
    messages: list[dict[str, Any]] = [{"role": "user", "content": "weather?"}]
    body = {"max_tokens": 400, "messages": messages, "tools": tools, "thinking": {"type": "disabled"}}

    def request() -> tuple[str, dict[str, Any]]:
        count = client.post("/v1/messages/count_tokens", json=body)
        response = client.post("/v1/messages", json=body)
        assert count.status_code == response.status_code == 200
        assert count.json()["input_tokens"] == len(engine.prompts[-1])
        return tokenizer.decode(engine.prompts[-1], skip_special_tokens=False), response.json()

    initial, _ = request()
    assert "lookup_tools" in initial
    assert "get_weather" not in initial
    assert "get_time" not in initial
    messages += _search_turn("get_weather")
    # A numeric-looking string stays a string only when the discovered schema reaches the output parser.
    engine.output = CALL.replace("Paris", "123")
    replay, reply = request()
    assert '"name": "lookup_tools"' in replay
    assert '"name": "get_weather"' in replay
    assert "get_time" not in replay
    assert "Match:" in replay
    prefix = initial.split("<|im_start|>assistant\n")[0]
    assert replay.startswith(prefix)
    assert '"name": "get_weather"' in replay.split("<|im_start|>tool\n")[1]
    assert reply["content"][0]["input"] == {"city": "123"}
    del messages[1:]
    assert request()[0] == initial


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
@pytest.mark.parametrize(("name", "error"), [("absent", "absent"), (None, "tool_name"), ("", "tool_name")])
def test_anthropic_rejects_invalid_tool_reference(client: TestClient, path: str, name: object, error: str):
    tools = [{"name": "lookup_tools", "input_schema": {"type": "object"}}]
    response = client.post(path, json={"max_tokens": 10, "messages": _search_turn(name), "tools": tools})
    assert response.status_code == 400
    assert error in response.json()["error"]["message"]


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"defer_loading": True}, "defer_loading"),
        ({"defer_loading": "false"}, "boolean"),
        ({"defer_loading": True, "cache_control": {"type": "ephemeral"}}, "cache_control"),
        ({"type": "tool_search_tool_regex_20251119"}, "client"),
    ],
)
def test_anthropic_rejects_unusable_search_tools(client: TestClient, fields: dict[str, Any], error: str):
    tool = {"name": "find", "input_schema": {"type": "object"}, **fields}
    body = {"max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], "tools": [tool]}
    response = client.post("/v1/messages", json=body)
    assert response.status_code == 400
    assert error in response.json()["error"]["message"]


def test_anthropic_stream(client: TestClient, engine: FakeEngine):
    engine.output = "Plan.\n</think>\n\nDone." + CALL
    r = client.post(
        "/v1/messages",
        json={
            "max_tokens": 400,
            "stream": True,
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        },
    )
    assert r.status_code == 200
    events = sse(r.text)
    names = [e for e, _ in events]
    assert names[0] == "message_start"
    assert names[-1] == "message_stop"
    starts = [d["content_block"] for e, d in events if e == "content_block_start"]
    assert [b["type"] for b in starts] == ["thinking", "text", "tool_use"]
    assert starts[-1]["name"] == "get_weather"
    (call,) = [d["delta"] for e, d in events if e == "content_block_delta" and d["delta"]["type"] == "input_json_delta"]
    assert json.loads(call["partial_json"]) == {"city": "Paris"}
    assert names.count("content_block_start") == names.count("content_block_stop")
    (delta,) = [d for e, d in events if e == "message_delta"]
    assert delta["delta"]["stop_reason"] == "tool_use"
    assert delta["usage"]["total_time"] == 0.003


def test_the_engines_swap_counter_reaches_metrics(client: TestClient, engine: FakeEngine, tmp_path: Path):
    """The STATS line a real engine loop writes, through the front end. A missing file ends the watch's thread at once
    and leaves `pages` as set here."""
    watch = SwapWatch(tmp_path / "none")
    watch.pages = 5
    out = io.StringIO()
    stdin = iter([protocol.Stats().encode() + "\n", protocol.Quit().encode() + "\n"])
    serve(
        MockEngine(),
        open_config(),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=cast("TextIO", stdin),
        stdout=out,
        swap_watch=watch,
    )
    line = next(line for line in out.getvalue().splitlines() if line.startswith("STATS"))
    report = protocol.parse_event(line)
    assert isinstance(report, protocol.StatsReport)
    engine.counts = report.counts
    assert client.get("/metrics").json()["core"]["swapped_out_pages"] == 5


def test_the_new_counters_reach_metrics_as_numbers_and_ratios(client: TestClient, engine: FakeEngine, tmp_path: Path):
    """The STATS line a real engine loop writes carries the engine's miss wait, draft pass and draft depth fields and
    the scheduler's checkpoint and page fields; /metrics reads its ratios from them."""
    out = io.StringIO()
    stdin = iter([protocol.Stats().encode() + "\n", protocol.Quit().encode() + "\n"])
    serve(
        MockEngine(),
        open_config(),
        rule=every_16k,
        options=SchedulerOptions(),
        stdin=cast("TextIO", stdin),
        stdout=out,
        swap_watch=SwapWatch(tmp_path / "none"),
    )
    line = next(line for line in out.getvalue().splitlines() if line.startswith("STATS"))
    report = protocol.parse_event(line)
    assert isinstance(report, protocol.StatsReport)
    for key in (
        "draft_ns",
        "layer_drafts_7",
        "layer_stop_p",
        "layer_stop_choice",
        "checkpoints_evicted_pages",
        "cold_admits",
        "kv_pages_checkpoints",
    ):
        assert report.counts[key] == "0", key
    engine.counts = {
        "rounds": "10",
        "round_ns": "400000000",
        "draft_passes": "10",
        "draft_ns": "50000000",
        "layer_runs": "10",
        "layer_drafts_1": "10",
        "layer_accepted_1": "9",
        "layer_stop_share": "4",
        "checkpoints_evicted_pages": "2",
    }
    metrics = client.get("/metrics").json()
    assert metrics["core"]["checkpoints_evicted_pages"] == 2
    derived = metrics["derived"]
    assert derived["draft_pass_ms"] == 5.0
    assert (derived["layer_accepted_at_1"], derived["layer_stopped_at_share"]) == (0.9, 0.4)


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
@pytest.mark.parametrize("index", [1, 2])
def test_anthropic_system_role_error_for_claude_code(client: TestClient, path: str, index: int):
    history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    reminder = {"role": "system", "content": [{"type": "text", "text": "reminder"}]}
    r = client.post(path, json={"max_tokens": 32, "messages": [*history[:index], reminder]})
    assert r.status_code == 400
    assert r.json()["error"] == {
        "type": "invalid_request_error",
        "message": f"messages.{index}.role: Input should be 'user' or 'assistant'",
    }


def test_anthropic_needs_max_tokens(client: TestClient):
    assert client.post("/v1/messages", json={"messages": [{"role": "user", "content": "x"}]}).status_code == 400


def test_count_tokens(client: TestClient, tokenizer: Tokenizer):
    r = client.post("/v1/messages/count_tokens", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    expected = len(tokenizer.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n").ids)
    assert r.json() == {"input_tokens": expected}


def test_status_endpoints(client: TestClient):
    assert client.get("/v1/models").json()["data"][0]["id"] == "tiny"
    assert client.get("/v1/models").json()["data"][0]["meta"]["n_ctx"] == 4096
    assert client.get("/health").json()["context"] == 4096
    assert "chat_template" in client.get("/props").json()
    assert client.get("/slots").json()["slots"] == 1
    chat(client)
    metrics = client.get("/metrics").json()
    assert metrics["totals"]["requests"] == 1
    assert metrics["engine"] == {"backend": "fake"}


def test_models_report_the_modalities(client: TestClient, engine: FakeEngine):
    assert client.get("/v1/models").json()["data"][0]["architecture"]["input_modalities"] == ["text"]
    engine.image_tokens_max = 512
    assert client.get("/v1/models").json()["data"][0]["architecture"]["input_modalities"] == ["text", "image", "video"]


def test_metrics_carry_the_engines_counters_and_each_requests(client: TestClient, engine: FakeEngine):
    body = chat(client)
    metrics = client.get("/metrics").json()
    generated = body["usage"]["completion_tokens"]
    assert metrics["totals"]["steps"] == generated, "the fake engine's DONE line counts a step per token"
    assert (metrics["totals"]["drafts"], metrics["totals"]["accepted"]) == (2, 1)
    assert metrics["totals"]["queue_seconds"] == 0.001
    (recent,) = metrics["recent"]
    assert (recent["queue_ms"], recent["steps"], recent["drafts"], recent["accepted"]) == (0.5, generated, 2, 1)
    assert metrics["core"] == {"plans": 4, "steps": 3, "step_ns": 30_000_000}, "the STATS line's values, as numbers"
    assert metrics["derived"] == {
        "step_ms": 10.0,
        "step_tokens_per_s": 0.0,
        "layers_missed_per_step": 0.0,
        "undrafted_share": 0.0,
    }
    engine.counts = {}
    assert client.get("/metrics").json()["core"] == {}, "an engine not running has no counters"


def test_without_max_tokens_a_request_may_fill_the_context(client: TestClient, engine: FakeEngine):
    chat(client)
    assert engine.max_news == [engine.max_context - len(engine.prompts[0])]


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_the_default_limit_holds_only_without_max_tokens(model: Model, engine: FakeEngine, path: str):
    """The Anthropic API requires max_tokens, so only the OpenAI one takes the default."""
    with TestClient(create_app(model, engine, default_max_tokens=100)) as c:
        body: dict[str, object] = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 300}
        assert c.post(path, json=body).status_code == 200
        if path == "/v1/chat/completions":
            del body["max_tokens"]
            assert c.post(path, json=body).status_code == 200
            assert c.get("/props").json()["generation_settings"]["max_tokens"] == 100
    assert engine.max_news == ([300, 100] if path == "/v1/chat/completions" else [300])


def test_the_default_limit_gives_way_to_the_context(model: Model, engine: FakeEngine):
    """A prompt that leaves less room than the default writes to the end of the context, and is not refused."""
    engine.max_context = 80
    with TestClient(create_app(model, engine, default_max_tokens=100)) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x" * 20}]})
        assert r.status_code == 200, r.text
    assert 0 < engine.max_news[0] == 80 - len(engine.prompts[0]) < 100


def test_metrics_log_each_request_and_the_counters_until_shutdown(
    model: Model, engine: FakeEngine, caplog: pytest.LogCaptureFixture
):
    caplog.set_level("INFO", logger="frontend.metrics")

    def logged() -> list[dict[str, Any]]:
        return [json.loads(r.getMessage()) for r in caplog.records if r.name == "frontend.metrics"]

    with TestClient(create_app(model, engine, metrics_log_s=0.05)) as c:
        body = chat(c)
        (request,) = logged()
        assert request["event"] == "request"
        assert (request["completion_tokens"], request["drafts"], request["accepted"]) == (
            body["usage"]["completion_tokens"],
            2,
            1,
        )
        deadline = time.monotonic() + 5
        while len(logged()) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        snapshot = logged()[1]
        assert snapshot["event"] == "snapshot"
        assert snapshot["totals"]["requests"] == 1
        assert snapshot["core"] == {"plans": 4, "steps": 3, "step_ns": 30_000_000}
        assert snapshot["derived"]["step_ms"] == 10.0
        time.sleep(0.2)
        assert len(logged()) == 2, "an interval without a finished request logs no snapshot"
        chat(c)
    events = [e["event"] for e in logged()]
    assert events == ["request", "snapshot", "request", "snapshot"], "shutdown logs the counters a last time"
    assert logged()[-1]["totals"]["requests"] == 2


def test_no_metrics_are_logged_by_default(client: TestClient, caplog: pytest.LogCaptureFixture):
    caplog.set_level("INFO", logger="frontend.metrics")
    chat(client)
    assert not [r for r in caplog.records if r.name == "frontend.metrics"]


def test_responses_message(client: TestClient, engine: FakeEngine):
    engine.output = f"Hmm.\n{THINK_END}\n\nHello."
    body = responses(client)
    assert body["object"] == "response"
    assert body["status"] == "completed"
    assert body["store"] is False
    assert body["truncation"] == "disabled"
    assert isinstance(body["completed_at"], int)
    assert [item["type"] for item in body["output"]] == ["reasoning", "message"]
    assert body["output"][1]["content"] == [
        {"type": "output_text", "text": "Hello.", "annotations": [], "logprobs": []}
    ]


def test_responses_merges_a_later_system_message_into_the_first(
    client: TestClient, engine: FakeEngine, tokenizer: Tokenizer
):
    r = client.post(
        "/v1/responses",
        json={
            "instructions": "Be kind.",
            "input": [
                {"role": "user", "content": "Hi"},
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": "Again"},
            ],
        },
    )
    assert r.status_code == 200, r.text
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert prompt.startswith("<|im_start|>system\nBe kind.\n\nBe brief.<|im_end|>\n<|im_start|>user\nHi")


def test_responses_hoists_a_system_message_without_instructions(
    client: TestClient, engine: FakeEngine, tokenizer: Tokenizer
):
    r = client.post(
        "/v1/responses",
        json={
            "input": [
                {"role": "user", "content": "Hi"},
                {"role": "system", "content": "Later."},
            ]
        },
    )
    assert r.status_code == 200, r.text
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert prompt.startswith("<|im_start|>system\nLater.<|im_end|>\n<|im_start|>user\nHi")


def test_responses_reasoning_item(client: TestClient, engine: FakeEngine):
    engine.output = f"Hmm.\n{THINK_END}\n\nHello."
    item = responses(client)["output"][0]
    assert item["summary"] == []
    assert item["content"] == [{"type": "reasoning_text", "text": "Hmm."}]
    assert item["status"] == "completed"


def test_responses_usage(client: TestClient, engine: FakeEngine):
    engine.output = "Hello."
    engine.reused = 3
    usage = responses(client, reasoning={"effort": "none"})["usage"]
    assert usage["input_tokens"] == len(engine.prompts[0])
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
    assert usage["input_tokens_details"] == {"cached_tokens": 3, "cache_write_tokens": 0}
    assert usage["output_tokens_details"] == {"reasoning_tokens": 0}
    assert usage["total_time"] == 0.003


def test_responses_function_call_item(client: TestClient, engine: FakeEngine):
    engine.output = CALL
    tool = {**RESPONSES_TOOL, "strict": True}
    body = responses(client, tools=[tool], reasoning={"effort": "none"})
    (call,) = body["output"]
    assert call["type"] == "function_call"
    assert call["name"] == "get_weather"
    assert json.loads(call["arguments"]) == {"city": "Paris"}
    assert call["call_id"].startswith("call_")
    assert call["id"].startswith("fc_")
    assert call["status"] == "completed"
    assert body["tool_choice"] == "auto"
    assert body["tools"] == [tool]


def test_responses_json_schema_output(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    engine.output = '{"a": 1}'
    fmt = {"type": "json_schema", "name": "answer", "schema": {"type": "object"}}
    body = responses(client, text={"format": fmt}, reasoning={"effort": "none"})
    assert body["text"] == {"format": fmt}
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert "single JSON value" in prompt
    assert '"type": "object"' in prompt


def test_responses_invalid_json_is_400(client: TestClient, engine: FakeEngine):
    engine.output = "not json"
    r = client.post(
        "/v1/responses",
        json={"input": "hi", "text": {"format": {"type": "json_object"}}, "reasoning": {"effort": "none"}},
    )
    assert r.status_code == 400


def test_responses_length_is_incomplete(client: TestClient, engine: FakeEngine):
    engine.output = "Hello."
    engine.finish = protocol.Finish.LENGTH
    body = responses(client)
    assert body["status"] == "incomplete"
    assert body["incomplete_details"] == {"reason": "max_output_tokens"}
    assert body["output"][0]["status"] == "incomplete"


@pytest.mark.parametrize(
    "body",
    [
        {"store": True},
        {"previous_response_id": "resp_x"},
        {"conversation": "conv_x"},
        {"background": True},
    ],
)
def test_responses_refuses_stateful_fields(client: TestClient, body: dict[str, object]):
    assert client.post("/v1/responses", json={"input": "hi", **body}).status_code == 400


@pytest.mark.parametrize("value", ["auto", "historic"])
def test_responses_refuses_bad_truncation(client: TestClient, value: str):
    assert client.post("/v1/responses", json={"input": "hi", "truncation": value}).status_code == 400


@pytest.mark.parametrize(
    "body",
    [
        {"tools": [RESPONSES_TOOL], "tool_choice": "required"},
        {"reasoning": {"effort": "bogus"}},
        {"input": [{"type": "web_search_call"}]},
    ],
)
def test_responses_refuses_unsupported_fields(client: TestClient, body: dict[str, object]):
    assert client.post("/v1/responses", json={"input": "hi", **body}).status_code == 400


def test_responses_skips_non_function_tools(client: TestClient):
    body = responses(client, tools=[{"type": "web_search", "name": "web_search"}, RESPONSES_TOOL])
    assert body["tools"] == [RESPONSES_TOOL]


def test_responses_refuses_empty_input(client: TestClient):
    assert client.post("/v1/responses", json={"input": []}).status_code == 400


def test_responses_accepts_store_false(client: TestClient):
    assert client.post("/v1/responses", json={"input": "hi", "store": False}).status_code == 200


def test_responses_accepts_encrypted_reasoning_include(client: TestClient, engine: FakeEngine):
    engine.output = f"Hmm.\n{THINK_END}\n\nHi."
    body = responses(client, include=["reasoning.encrypted_content"])
    assert "encrypted_content" not in body["output"][0]
    assert client.post("/v1/responses", json={"input": "hi", "include": []}).status_code == 200


def test_responses_refuses_other_include(client: TestClient):
    r = client.post("/v1/responses", json={"input": "hi", "include": ["message.output_text.logprobs"]})
    assert r.status_code == 400


def test_responses_accepts_effort_max(client: TestClient, engine: FakeEngine):
    engine.output = "Hello."
    assert client.post("/v1/responses", json={"input": "hi", "reasoning": {"effort": "max"}}).status_code == 200
    assert (
        client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "max"}
        ).status_code
        == 200
    )


def test_responses_input_tokens(client: TestClient):
    r = client.post("/v1/responses/input_tokens", json={"input": "hi"})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "response.input_tokens"
    assert body["input_tokens"] == responses(client)["usage"]["input_tokens"]


def test_responses_stream_event_order(client: TestClient, engine: FakeEngine):
    engine.output = f"Hmm.\n{THINK_END}\n\nHi!"
    events = responses_stream(client)
    names = [name for name, _ in events]
    structural = [name for name in names if name not in ("response.reasoning_text.delta", "response.output_text.delta")]
    assert structural == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.reasoning_text.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert not any(name and name.startswith("response.reasoning_summary_") for name in names)


def test_responses_stream_sequence_numbers(client: TestClient, engine: FakeEngine):
    events = responses_stream(client)
    assert [data["sequence_number"] for _, data in events] == list(range(len(events)))


def test_responses_stream_reasoning(client: TestClient, engine: FakeEngine):
    engine.output = f"Hmm.\n{THINK_END}\n\nHi!"
    events = responses_stream(client)
    deltas = [data["delta"] for name, data in events if name == "response.reasoning_text.delta"]
    assert "".join(deltas) == "Hmm."


def test_responses_stream_function_call_events(client: TestClient, engine: FakeEngine):
    engine.output = CALL
    events = responses_stream(client, tools=[RESPONSES_TOOL], reasoning={"effort": "none"})
    added = next(data["item"] for name, data in events if name == "response.output_item.added")
    delta = next(data for name, data in events if name == "response.function_call_arguments.delta")
    done = next(data for name, data in events if name == "response.function_call_arguments.done")
    final = next(data["response"] for name, data in events if name == "response.completed")
    assert delta["item_id"] == done["item_id"] == added["id"]
    assert added["call_id"] == final["output"][0]["call_id"]
    assert json.loads(delta["delta"]) == {"city": "Paris"}


def test_responses_stream_incomplete(client: TestClient, engine: FakeEngine):
    engine.output = "Hello."
    engine.finish = protocol.Finish.LENGTH
    events = responses_stream(client)
    assert events[-1][0] == "response.incomplete"
    assert events[-1][1]["response"]["status"] == "incomplete"


def test_responses_stream_error(model: Model):
    meta = responses_api.parse({"input": "hi"}, model.defaults, model.template.efforts)[2]

    async def pieces() -> AsyncGenerator[Content | End]:
        yield Content("hi")
        yield End(Finish.ERROR, 1, 1, 0, error="boom")

    async def collect() -> list[tuple[str, Any]]:
        return [event async for event in responses_api.stream_events(pieces(), "m", meta)]

    events = asyncio.run(collect())
    assert [name for name, _ in events][-2:] == ["error", "response.failed"]
    items = [item for _, data in events for item in data.get("response", {}).get("output", [])]
    assert all(item.get("status") != "failed" for item in items)


def test_responses_stream_ignores_an_unknown_piece(model: Model):
    meta = responses_api.parse({"input": "hi"}, model.defaults, model.template.efforts)[2]
    stream = _Stream("m", meta)
    assert stream.piece(cast(Piece, object())) == []


def test_responses_renders_instructions_and_history(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    items = [
        {"role": "user", "content": "weather?"},
        {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "rain"},
        {"role": "user", "content": "and tomorrow?"},
    ]
    responses(client, input=items, instructions="Be brief.", tools=[RESPONSES_TOOL], reasoning={"effort": "none"})
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert "<|im_start|>system\nBe brief." in prompt
    assert "<function=get_weather>" in prompt
    assert "<|im_start|>tool\nrain" in prompt


def test_responses_reasoning_is_kept(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    items = [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Earlier thought."}]},
        {"role": "user", "content": "hi"},
    ]
    responses(client, input=items)
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert "<think>\nEarlier thought.\n</think>" in prompt


def test_responses_effort_maps_to_template_level(model: Model, engine: FakeEngine, tokenizer: Tokenizer):
    with TestClient(create_app(replace(model, template=ChatTemplate(LEVEL_TEMPLATE)), engine)) as client:
        responses(client, reasoning={"effort": "high"})
    assert tokenizer.decode(engine.prompts[0], skip_special_tokens=False).startswith("effort xhigh\n")


def test_responses_is_recorded_as_responses_api(client: TestClient):
    responses(client)
    metrics = client.get("/metrics").json()
    assert metrics["recent"][-1]["api"] == "responses"
    assert metrics["totals"]["requests"] == 1


def test_responses_is_stateless(client: TestClient):
    first = responses(client)
    second = responses(client)
    assert first["id"] != second["id"]
    assert first["previous_response_id"] is None
    assert second["previous_response_id"] is None


def test_responses_input_tokens_is_not_recorded(client: TestClient):
    before = client.get("/metrics").json()["totals"]["requests"]
    r = client.post("/v1/responses/input_tokens", json={"input": "hi"})
    assert r.status_code == 200
    assert client.get("/metrics").json()["totals"]["requests"] == before


def test_responses_effort_none_turns_thinking_off(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    engine.output = "Hello."
    responses(client, reasoning={"effort": "none"})
    assert tokenizer.decode(engine.prompts[0], skip_special_tokens=False).endswith("<think>\n\n</think>\n\n")


def test_responses_stream_completed_at(client: TestClient):
    events = responses_stream(client)
    created = next(data["response"] for name, data in events if name == "response.created")
    completed = next(data["response"] for name, data in events if name == "response.completed")
    assert created["completed_at"] is None
    assert isinstance(completed["completed_at"], int)


@pytest.mark.parametrize("tier", ["auto", "default"])
def test_responses_accepts_service_tier(client: TestClient, tier: str):
    assert client.post("/v1/responses", json={"input": "hi", "service_tier": tier}).status_code == 200


def test_responses_uses_default_max_tokens(model: Model, engine: FakeEngine):
    with TestClient(create_app(model, engine, default_max_tokens=100)) as client:
        assert client.post("/v1/responses", json={"input": "hi"}).status_code == 200
    assert engine.max_news == [100]
