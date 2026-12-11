"""Stateless OpenAI Responses API tests, with a fake engine behind the HTTP server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Iterator
from dataclasses import replace
from typing import Any

import pytest
from starlette.testclient import TestClient
from tokenizers import Tokenizer

import protocol
from frontend import responses_api
from frontend.app import create_app
from frontend.generate import End, Finish
from frontend.model import Model
from frontend.output import THINK_END, Content, ToolCallStart
from frontend.template import ChatTemplate, TextParts
from tests.helpers import LEVEL_TEMPLATE, FakeEngine
from tests.host.test_frontend_api import CALL, sse

TOOL = {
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


def responses(client: TestClient, **body: object) -> Any:
    r = client.post("/v1/responses", json={"input": "hi", **body})
    assert r.status_code == 200, r.text
    return r.json()


def responses_stream(client: TestClient, **body: object) -> list[tuple[str | None, Any]]:
    r = client.post("/v1/responses", json={"input": "hi", "stream": True, **body})
    assert r.status_code == 200, r.text
    return sse(r.text)


def test_responses_message_and_usage(client: TestClient, engine: FakeEngine):
    engine.output = f"Hmm.\n{THINK_END}\n\nHello."
    engine.reused = 3
    body = responses(client)
    assert body["object"] == "response"
    assert body["status"] == "completed"
    assert body["store"] is False
    assert body["truncation"] == "disabled"
    assert body["previous_response_id"] is None
    assert isinstance(body["completed_at"], int)
    assert [item["type"] for item in body["output"]] == ["reasoning", "message"]
    reasoning, message = body["output"]
    assert reasoning["summary"] == []
    assert reasoning["content"] == [{"type": "reasoning_text", "text": "Hmm."}]
    assert reasoning["status"] == "completed"
    assert message["content"] == [{"type": "output_text", "text": "Hello.", "annotations": [], "logprobs": []}]
    usage = body["usage"]
    assert usage["input_tokens"] == len(engine.prompts[0])
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
    assert usage["input_tokens_details"] == {"cached_tokens": 3, "cache_write_tokens": 0}
    assert usage["output_tokens_details"] == {"reasoning_tokens": 0}
    assert usage["total_time"] == 0.003


def test_responses_is_stateless(client: TestClient):
    first = responses(client)
    second = responses(client)
    assert first["id"] != second["id"]
    assert first["previous_response_id"] is None
    assert second["previous_response_id"] is None


def test_responses_merges_and_hoists_system_messages(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    responses(
        client,
        instructions="Be kind.",
        input=[
            {"role": "user", "content": "Hi"},
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": "Again"},
        ],
    )
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert prompt.startswith("<|im_start|>system\nBe kind.\n\nBe brief.<|im_end|>\n<|im_start|>user\nHi")

    responses(client, input=[{"role": "user", "content": "Hi"}, {"role": "system", "content": "Later."}])
    prompt = tokenizer.decode(engine.prompts[1], skip_special_tokens=False)
    assert prompt.startswith("<|im_start|>system\nLater.<|im_end|>\n<|im_start|>user\nHi")


def test_responses_system_merge_keeps_text_blocks(model: Model):
    def developer(*texts: str) -> dict[str, object]:
        return {"role": "developer", "content": [{"type": "input_text", "text": t} for t in texts]}

    body = {
        "instructions": "INSTR",
        "input": [developer("D1a", "D1b"), developer("D2"), {"role": "user", "content": "Hi"}],
    }
    request = responses_api.parse(body, model.defaults, model.template.efforts)[0]
    system = request.conversation.messages[0]["content"]
    assert isinstance(system, TextParts)
    assert system.parts == ("INSTR", "\n\n", "D1a", "D1b", "\n\n", "D2")


@pytest.mark.parametrize(
    "item",
    [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Earlier thought."}]},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Earlier thought."}]},
    ],
    ids=["content", "summary"],
)
def test_responses_replayed_reasoning_is_kept(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer, item: Any):
    responses(client, input=[item, {"role": "user", "content": "hi"}])
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert "<think>\nEarlier thought.\n</think>" in prompt


def test_responses_replayed_reasoning_with_content_and_summary_is_not_doubled(
    client: TestClient, engine: FakeEngine, tokenizer: Tokenizer
):
    item = {
        "type": "reasoning",
        "content": [{"type": "reasoning_text", "text": "Earlier thought."}],
        "summary": [{"type": "summary_text", "text": "Earlier thought."}],
    }
    responses(client, input=[item, {"role": "user", "content": "hi"}])
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert "<think>\nEarlier thought.\n</think>" in prompt
    assert prompt.count("Earlier thought.") == 1


@pytest.mark.parametrize("summary", ["auto", "concise", "detailed"])
def test_responses_reasoning_summary_when_asked(client: TestClient, engine: FakeEngine, summary: str):
    engine.output = f"Hmm.\n{THINK_END}\n\nHello."
    body = responses(client, reasoning={"summary": summary})
    assert body["reasoning"]["summary"] == summary
    reasoning = body["output"][0]
    assert reasoning["content"] == [{"type": "reasoning_text", "text": "Hmm."}]
    assert reasoning["summary"] == [{"type": "summary_text", "text": "Hmm."}]


def test_responses_no_reasoning_summary_unless_asked(client: TestClient, engine: FakeEngine):
    engine.output = f"Hmm.\n{THINK_END}\n\nHello."
    body = responses(client, reasoning={"effort": "high"})
    assert body["reasoning"]["summary"] is None
    assert body["output"][0]["summary"] == []
    assert body["output"][0]["content"] == [{"type": "reasoning_text", "text": "Hmm."}]


@pytest.mark.parametrize("effort", ["none", "off"])
def test_responses_effort_turns_thinking_off(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer, effort: str):
    engine.output = "Hello."
    responses(client, reasoning={"effort": effort})
    assert tokenizer.decode(engine.prompts[0], skip_special_tokens=False).endswith("<think>\n\n</think>\n\n")


def test_responses_effort_maps_to_template_level(model: Model, engine: FakeEngine, tokenizer: Tokenizer):
    with TestClient(create_app(replace(model, template=ChatTemplate(LEVEL_TEMPLATE)), engine)) as c:
        responses(c, reasoning={"effort": "high"})
    assert tokenizer.decode(engine.prompts[0], skip_special_tokens=False).startswith("effort xhigh\n")


def test_responses_function_call_item_and_tool_choice_none(
    client: TestClient, engine: FakeEngine, tokenizer: Tokenizer
):
    engine.output = CALL
    tool = {**TOOL, "strict": True}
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

    engine.output = "No tools."
    body = responses(client, tools=[tool], tool_choice="none", reasoning={"effort": "none"})
    assert body["tool_choice"] == "none"
    assert body["tools"] == [tool]
    assert "TOOLS" not in tokenizer.decode(engine.prompts[-1], skip_special_tokens=False)


def test_responses_keeps_text_after_a_function_call_in_order(client: TestClient, engine: FakeEngine):
    engine.output = CALL + "After."
    body = responses(client, tools=[TOOL], reasoning={"effort": "none"})
    assert [item["type"] for item in body["output"]] == ["function_call", "message"]

    events = responses_stream(client, tools=[TOOL], reasoning={"effort": "none"})
    done = [data["item"] for name, data in events if name == "response.output_item.done"]
    completed = next(data["response"] for name, data in events if name == "response.completed")
    assert [item["type"] for item in done] == ["function_call", "message"]
    assert done == completed["output"]


def test_responses_parallel_tool_outputs_match_call_order(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    items = [
        {"role": "user", "content": "weather in Paris and Oslo?"},
        {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
        {"type": "function_call", "call_id": "c2", "name": "get_weather", "arguments": '{"city": "Oslo"}'},
        {"type": "function_call_output", "call_id": "c2", "output": "snow"},
        {"type": "function_call_output", "call_id": "c1", "output": "rain"},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Checking Tokyo."}]},
        {"type": "function_call", "call_id": "c3", "name": "get_weather", "arguments": '{"city": "Tokyo"}'},
        {"type": "function_call_output", "call_id": "c3", "output": "sun"},
        {"role": "user", "content": "summarize"},
    ]
    responses(client, input=items, instructions="Be brief.", tools=[TOOL], reasoning={"effort": "none"})
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert prompt.index("<|im_start|>tool\nrain") < prompt.index("<|im_start|>tool\nsnow")
    assert prompt.index("<|im_start|>tool\nsnow") < prompt.index("<think>\nChecking Tokyo.\n</think>")
    assert prompt.index("<think>\nChecking Tokyo.\n</think>") < prompt.index("<|im_start|>tool\nsun")


@pytest.mark.parametrize(
    "items",
    [
        [
            {"role": "user", "content": "hi"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"role": "user", "content": "next"},
        ],
        [
            {"role": "user", "content": "hi"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ],
        [
            {"role": "user", "content": "hi"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "a"},
            {"type": "function_call_output", "call_id": "c1", "output": "b"},
        ],
        [
            {"role": "user", "content": "hi"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
        ],
    ],
    ids=["missing-output", "orphan-output", "duplicate-output", "duplicate-call-id"],
)
def test_responses_rejects_bad_tool_replay(client: TestClient, items: list[dict[str, object]]):
    assert client.post("/v1/responses", json={"input": items}).status_code == 400


def test_responses_cutoff_tool_call_is_not_emitted(client: TestClient, engine: FakeEngine):
    engine.output = "Before.<tool_call>\n<function=get_weather>\n<parameter=city>\nPar"
    engine.finish = protocol.Finish.LENGTH
    body = responses(client, tools=[TOOL], reasoning={"effort": "none"})
    assert [item["type"] for item in body["output"]] == ["message"]
    assert body["status"] == "incomplete"

    events = responses_stream(client, tools=[TOOL], reasoning={"effort": "none"})
    assert not any(
        data.get("item", {}).get("type") == "function_call" or name == "response.function_call_arguments.delta"
        for name, data in events
    )
    final = next(data["response"] for name, data in events if name == "response.incomplete")
    assert [item["type"] for item in final["output"]] == ["message"]


def test_responses_cutoff_after_tool_call_start_emits_no_call(model: Model):
    meta = responses_api.parse({"input": "hi", "tools": [TOOL]}, model.defaults, model.template.efforts)[2]

    async def pieces() -> AsyncGenerator[Content | ToolCallStart | End]:
        yield Content("Hi.")
        yield ToolCallStart("get_weather")
        yield End(Finish.LENGTH, 1, 2, 0)

    async def collect() -> list[tuple[str, Any]]:
        return [event async for event in responses_api.stream_events(pieces(), "m", meta)]

    events = asyncio.run(collect())
    assert events[-1][0] == "response.incomplete"
    final_output = events[-1][1]["response"]["output"]
    assert [item["type"] for item in final_output] == ["message"]
    assert final_output[0]["status"] == "incomplete"


def test_responses_json_schema_and_validation(client: TestClient, engine: FakeEngine, tokenizer: Tokenizer):
    engine.output = '{"a": 1}'
    fmt = {"type": "json_schema", "name": "answer", "schema": {"type": "object"}}
    body = responses(client, text={"format": fmt}, reasoning={"effort": "none"})
    assert body["text"] == {"format": fmt}
    prompt = tokenizer.decode(engine.prompts[0], skip_special_tokens=False)
    assert "single JSON value" in prompt
    assert '"type": "object"' in prompt

    engine.output = "not json"
    r = client.post(
        "/v1/responses",
        json={"input": "hi", "text": {"format": {"type": "json_object"}}, "reasoning": {"effort": "none"}},
    )
    assert r.status_code == 400


def test_responses_stream_events_and_parity(client: TestClient, engine: FakeEngine):
    engine.output = f"Hmm.\n{THINK_END}\n\nHi!"
    events = responses_stream(client)
    names = [name for name, _ in events]
    assert [data["sequence_number"] for _, data in events] == list(range(len(events)))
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

    created = next(data["response"] for name, data in events if name == "response.created")
    completed = next(data["response"] for name, data in events if name == "response.completed")
    assert created["completed_at"] is None
    assert isinstance(completed["completed_at"], int)
    assert "".join(data["delta"] for name, data in events if name == "response.reasoning_text.delta") == "Hmm."
    assert "".join(data["delta"] for name, data in events if name == "response.output_text.delta") == "Hi!"

    json_body = responses(client)
    assert [item["type"] for item in completed["output"]] == [item["type"] for item in json_body["output"]]
    assert completed["output"][0]["content"] == json_body["output"][0]["content"]
    assert completed["output"][1]["content"] == json_body["output"][1]["content"]


def test_responses_stream_reasoning_summary_events(client: TestClient, engine: FakeEngine):
    engine.output = f"Hmm.\n{THINK_END}\n\nHi!"
    events = responses_stream(client, reasoning={"summary": "auto"})
    names = [name for name, _ in events]
    assert [data["sequence_number"] for _, data in events] == list(range(len(events)))
    deltas = ("response.reasoning_text.delta", "response.reasoning_summary_text.delta", "response.output_text.delta")
    structural = [name for name in names if name not in deltas]
    assert structural == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.reasoning_summary_part.added",
        "response.reasoning_text.done",
        "response.reasoning_summary_text.done",
        "response.reasoning_summary_part.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    # Each reasoning piece is followed by its summary delta, in the same reasoning item.
    first = names.index("response.reasoning_summary_part.added")
    last = names.index("response.reasoning_text.done")
    pairs = names[first + 1 : last]
    pair = ["response.reasoning_text.delta", "response.reasoning_summary_text.delta"]
    assert pairs
    assert pairs == pair * (len(pairs) // 2)

    item = next(data["item"] for name, data in events if name == "response.output_item.added")
    assert item["summary"] == []
    by_name = {name: data for name, data in events if name and name.startswith("response.reasoning_summary_")}
    for name, data in by_name.items():
        assert data["item_id"] == item["id"], name
        assert data["output_index"] == 0, name
        assert data["summary_index"] == 0, name
    assert by_name["response.reasoning_summary_part.added"]["part"] == {"type": "summary_text", "text": ""}
    summary_deltas = [data for name, data in events if name == "response.reasoning_summary_text.delta"]
    assert set(summary_deltas[0]) == {"type", "sequence_number", "item_id", "output_index", "summary_index", "delta"}
    assert "".join(data["delta"] for data in summary_deltas) == "Hmm."
    assert by_name["response.reasoning_summary_text.done"]["text"] == "Hmm."
    assert by_name["response.reasoning_summary_part.done"]["part"] == {"type": "summary_text", "text": "Hmm."}

    done = next(data["item"] for name, data in events if name == "response.output_item.done")
    assert done["summary"] == [{"type": "summary_text", "text": "Hmm."}]
    assert done["content"] == [{"type": "reasoning_text", "text": "Hmm."}]
    completed = next(data["response"] for name, data in events if name == "response.completed")
    assert completed["output"][0] == done


def test_responses_stream_function_call_events(client: TestClient, engine: FakeEngine):
    engine.output = CALL
    events = responses_stream(client, tools=[TOOL], reasoning={"effort": "none"})
    added = next(data["item"] for name, data in events if name == "response.output_item.added")
    delta = next(data for name, data in events if name == "response.function_call_arguments.delta")
    done = next(data for name, data in events if name == "response.function_call_arguments.done")
    final = next(data["response"] for name, data in events if name == "response.completed")
    assert delta["item_id"] == done["item_id"] == added["id"]
    assert added["call_id"] == final["output"][0]["call_id"]
    assert json.loads(delta["delta"]) == {"city": "Paris"}


def test_responses_length_is_incomplete(client: TestClient, engine: FakeEngine):
    engine.output = "Hello."
    engine.finish = protocol.Finish.LENGTH
    body = responses(client)
    assert body["status"] == "incomplete"
    assert body["incomplete_details"] == {"reason": "max_output_tokens"}
    assert body["output"][0]["status"] == "incomplete"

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


_BAD_REQUESTS: list[dict[str, object]] = [
    {"input": "hi", "store": True},
    {"input": "hi", "previous_response_id": "resp_x"},
    {"input": "hi", "conversation": "conv_x"},
    {"input": "hi", "background": True},
    {"input": "hi", "prompt": {"id": "p_x"}},
    {"input": "hi", "max_tool_calls": 2},
    {"input": "hi", "moderation": "auto"},
    {"input": "hi", "truncation": "auto"},
    {"input": "hi", "truncation": "historic"},
    {"input": "hi", "include": ["message.output_text.logprobs"]},
    {"input": "hi", "tools": [TOOL], "tool_choice": "required"},
    {"input": "hi", "tools": [{"type": "web_search", "name": "web_search"}]},
    {"input": "hi", "tools": [{"type": "namespace", "name": "agent", "tools": []}]},
    {"input": "hi", "reasoning": {"effort": "bogus"}},
    {"input": []},
    {"input": [{"type": "web_search_call"}]},
]


@pytest.mark.parametrize("body", _BAD_REQUESTS)
def test_responses_bad_requests(client: TestClient, body: dict[str, object]):
    assert client.post("/v1/responses", json=body).status_code == 400


_HARMLESS_OPTIONS: list[dict[str, object]] = [
    {"store": False},
    {"include": []},
    {"include": ["reasoning.encrypted_content"]},
    {"service_tier": "auto"},
    {"service_tier": "default"},
]


@pytest.mark.parametrize("body", _HARMLESS_OPTIONS)
def test_responses_accepts_stateless_and_harmless_options(
    client: TestClient, engine: FakeEngine, body: dict[str, object]
):
    engine.output = f"Hmm.\n{THINK_END}\n\nHi."
    res = responses(client, **body)
    assert "encrypted_content" not in res["output"][0]


def test_responses_input_tokens_and_metrics(client: TestClient):
    before = client.get("/metrics").json()["totals"]["requests"]
    r = client.post("/v1/responses/input_tokens", json={"input": "hi"})
    assert r.status_code == 200
    assert client.get("/metrics").json()["totals"]["requests"] == before
    body = r.json()
    assert body["object"] == "response.input_tokens"
    assert body["input_tokens"] == responses(client)["usage"]["input_tokens"]

    metrics = client.get("/metrics").json()
    assert metrics["recent"][-1]["api"] == "responses"
    assert metrics["totals"]["requests"] == before + 1


def test_responses_uses_default_max_tokens(model: Model, engine: FakeEngine):
    with TestClient(create_app(model, engine, default_max_tokens=100)) as c:
        assert c.post("/v1/responses", json={"input": "hi"}).status_code == 200
    assert engine.max_news == [100]
