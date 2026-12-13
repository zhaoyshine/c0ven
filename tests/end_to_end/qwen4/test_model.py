"""The Qwen4-35B-A3B GGUF headers, without loading weights onto a card."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from engine.process import architecture, model_module
from frontend import anthropic_api, openai_api
from frontend.app import create_app
from frontend.generate import Prompt, Request, render
from frontend.model import Model, load
from frontend.template import ChatTemplate, Conversation, TemplateFailed
from frontend.tokenizer import encode, think_end_control
from tests.helpers import FakeEngine, plan_options

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def gguf_path() -> Path:
    if not (name := os.environ.get("QWEN4_35B_GGUF")):
        pytest.skip("set QWEN4_35B_GGUF to the Qwen4-35B-A3B GGUF or its first shard")
    return Path(name)


@pytest.fixture(scope="module")
def qwen4(gguf_path: Path) -> Model:
    return load(gguf_path)


def test_user_newline_starts_a_separate_segment(qwen4: Model):
    conversation = Conversation([{"role": "user", "content": "\nHello!"}])
    ids = encode(qwen4.tokenizer, qwen4.template.render(conversation))
    assert ids[15:19] == [198, 198, 9419, 0]


def test_user_nul_survives_encoding(qwen4: Model):
    text = "a\x000\0b"
    prompt = render(qwen4, Request(Conversation([{"role": "user", "content": text}]), qwen4.defaults))
    assert text in prompt.text
    assert prompt.ids[16:21] == encode(qwen4.tokenizer, text)


def test_unmarked_nul_is_a_bad_request(qwen4: Model):
    template = ChatTemplate(qwen4.template.source + "{{ messages[0].content }}")
    engine = FakeEngine(qwen4.tokenizer)
    with TestClient(create_app(replace(qwen4, template=template), engine), raise_server_exceptions=False) as client:
        response = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "\0"}]})
    assert response.status_code == 400
    assert "prompt slot" in response.text
    assert not engine.prompts


def test_generation_refuses_plain_segmented_prompt(qwen4: Model, monkeypatch: pytest.MonkeyPatch):
    render_template = qwen4.template.render

    def flatten(c: Conversation) -> str:
        return render_template(c).strip()

    monkeypatch.setattr(qwen4.template, "render", flatten)
    with pytest.raises(RuntimeError, match="lost its prompt segments"):
        render(qwen4, Request(Conversation([{"role": "user", "content": "hi"}]), qwen4.defaults))


LITERAL = "tag <think> here"


def assert_ordinary_tag(prompt: Prompt):
    assert LITERAL in prompt.text
    assert prompt.ids.count(248068) == prompt.text.count("<think>") - 1
    assert any(prompt.ids[i : i + 3] == [361, 26003, 29] for i in range(len(prompt.ids)))


@pytest.mark.parametrize(
    "message",
    [
        *[{"role": r, "content": LITERAL} for r in ("system", "developer", "assistant", "tool")],
        {"role": "assistant", "reasoning_content": LITERAL},
        {"role": "assistant", "reasoning": LITERAL},
        *[
            {"role": "assistant", "tool_calls": [{"function": {"name": name, "arguments": args}}]}
            for name, args in ((LITERAL, {}), ("fn", {LITERAL: "value"}), ("fn", {"key": LITERAL}))
        ],
    ],
    ids=["system", "developer", "assistant", "tool-result", "reasoning-content", "reasoning", "name", "key", "value"],
)
def test_literal_in_message_field(qwen4: Model, message: dict[str, Any]):
    assert_ordinary_tag(render(qwen4, Request(Conversation([message]), qwen4.defaults)))


@pytest.mark.parametrize(
    "fields",
    [
        {"tools": [{"type": "function", "function": {"name": LITERAL}}]},
        {"tools": [{"type": "function", "function": {"name": "fn", "parameters": {"description": LITERAL}}}]},
        {"response_format": {"type": "json_schema", "json_schema": {"schema": {"description": LITERAL}}}},
    ],
    ids=["schema-name", "schema-parameters", "response-schema"],
)
def test_literal_in_request_schema(qwen4: Model, fields: dict[str, Any]):
    body = {"messages": [{"role": "user", "content": "hi"}], **fields}
    request, _ = openai_api.parse(body, qwen4.defaults, qwen4.template.efforts)
    assert_ordinary_tag(render(qwen4, request))


def test_literal_in_deferred_tool_reference(qwen4: Model):
    use: dict[str, Any] = {"type": "tool_use", "name": "search", "id": "1", "input": {}}
    result = {"type": "tool_result", "tool_use_id": "1", "content": [{"type": "tool_reference", "tool_name": LITERAL}]}
    body = {
        "tools": [{"name": "search"}, {"name": LITERAL, "defer_loading": True}],
        "messages": [{"role": "assistant", "content": [use]}, {"role": "user", "content": [result]}],
    }
    conv, _ = anthropic_api.conversation(body, qwen4.template.efforts)
    assert_ordinary_tag(render(qwen4, Request(conv, qwen4.defaults)))


def test_identifiers_and_media_metadata_are_not_rendered(qwen4: Model):
    call: dict[str, Any] = {"id": LITERAL, "function": {"name": "lookup", "arguments": {}}}
    media = [{"type": kind, "url": LITERAL} for kind in ("image", "video", "audio")]
    conv = Conversation(
        [
            {"role": "assistant", "name": LITERAL, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": LITERAL, "content": media},
        ]
    )
    text = qwen4.template.render(conv)
    assert LITERAL not in text
    ids = encode(qwen4.tokenizer, text)
    for pad in ("<|image_pad|>", "<|video_pad|>", "<|audio_pad|>"):
        assert qwen4.tokenizer.token_to_id(pad) in ids


@pytest.mark.parametrize("literal", ["<think>", "\0"], ids=["tag", "nul"])
def test_role_and_effort_reject_arbitrary_text(qwen4: Model, literal: str):
    with pytest.raises(TemplateFailed, match="Unexpected message role"):
        qwen4.template.render(Conversation([{"role": literal}]))
    with pytest.raises(TemplateFailed, match="Unexpected reasoning effort"):
        qwen4.template.render(Conversation([{"role": "user", "content": "hi"}], reasoning_effort=literal))


def test_literal_think_in_user_text_is_ordinary(qwen4: Model):
    conversation = Conversation([{"role": "user", "content": " <think>"}])
    prompt = render(qwen4, Request(conversation, qwen4.defaults))
    assert prompt.ids[16:19] == [361, 26003, 29]
    assert prompt.ids[-1] == 248068


@pytest.mark.parametrize("where", ["schema", "call"])
def test_literal_think_in_tool_data_is_ordinary(qwen4: Model, where: str):
    literal = " <think> </think>"
    schema = {"type": "function", "function": {"name": "lookup", "description": literal if where == "schema" else ""}}
    call = {"function": {"name": "lookup", "arguments": {"key": literal if where == "call" else ""}}}
    conv = Conversation(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": [call]}],
        tools=[schema],
    )
    prompt = render(qwen4, Request(conv, qwen4.defaults))
    assert literal in prompt.text
    assert [i for i in prompt.ids if i in (248068, 248069)] == [248068, 248069, 248068]


def test_adjacent_text_parts_keep_their_token_boundaries(qwen4: Model):
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    prompt = render(qwen4, Request(Conversation([{"role": "user", "content": parts}]), qwen4.defaults))
    assert prompt.ids[16:18] == [64, 65]


@pytest.mark.parametrize("cards", [1, 2])
def test_backbone_without_a_drafter(gguf_path: Path, cards: int):
    arch = architecture(gguf_path)
    assert arch == "qwen4"
    cfg, plan = model_module(arch).open_config(gguf_path, plan_options(cards=cards, context=4096, slots=1))
    assert (plan.cards, plan.layers, plan.experts_total) == (cards, 40, 40 * 256)
    assert max(t.layer for t in cfg.tensors) == 39
    assert not cfg.draft_dir
    assert plan.draft_per_card == 0


def test_published_tokenizer_and_template(gguf_path: Path):
    model = load(gguf_path)
    # Qwen/Qwen4-35B-A3B, tokenizer-compat/tokenizer.json at 849378c.
    assert encode(model.tokenizer, "e\u0301 é 中文 123") == [68, 52033, 3825, 220, 99986, 220, 16, 17, 18]
    assert model.template.efforts.levels == ("low", "high", "xhigh")
    prompt = model.template.render(Conversation([{"role": "user", "content": "hi"}], enable_thinking=False))
    assert prompt.endswith("<|im_start|>assistant\n<think></think>")


def test_think_end_control_for_flash_next_and_qwen4(gguf_path: Path):
    root = Path(os.environ.get("FLASH_MODEL_DIR", "/models"))
    shards = sorted(root.glob("*-00001-of-*.gguf")) or sorted(root.glob("*.gguf"))
    if not shards:
        pytest.skip(f"no GGUF file in {root} (set FLASH_MODEL_DIR)")
    flash = load(shards[0]).tokenizer
    qwen4 = load(gguf_path).tokenizer
    (close,) = encode(qwen4, "</think>")
    assert (think_end_control(flash), think_end_control(qwen4)) == (None, close)
