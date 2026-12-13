"""Data and delimiter boundaries in Qwen4's compatibility template."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, cast

from jinja2 import TemplateError, nodes

type Segment = tuple[str, bool]  # Text and whether it may contain control tokens.
type Macro = Callable[[Any], str]


class SegmentedPrompt(str):
    """Rendered text and its ordered segments. String operations drop the segments."""

    segments: tuple[Segment, ...]

    def __new__(cls, segments: Iterable[Segment]) -> SegmentedPrompt:
        parts = tuple(segments)
        result = super().__new__(cls, "".join(text for text, _ in parts))
        result.segments = parts
        return result


def _method(name: str) -> nodes.Getattr:
    return nodes.Getattr(nodes.Name("prompt_segments", "load"), name, "load")


def mark_qwen4_data(template: nodes.Template) -> bool:
    """Mark the Qwen4 compatibility template's data-producing macros. Return false for other templates."""
    macros = {m.name: m for m in template.find_all(nodes.Macro)}
    if not {"render_content", "render_reasoning", "render_tool_calls", "render_tools"} <= macros.keys():
        return False
    trimmed = {f.node for f in template.find_all(nodes.Filter) if f.name == "trim"}
    for call in template.find_all(nodes.Call):
        if not isinstance(call.node, nodes.Name):
            continue
        method = {"render_content": "content", "render_reasoning": "reasoning", "render_tool_calls": "calls"}.get(
            call.node.name
        )
        if method:
            call.args.insert(0, call.node)
            call.node = _method(method)
            if method == "content":
                call.args.append(nodes.Const(call in trimmed))
    for output in macros["render_tools"].find_all(nodes.Output):
        for i, expr in enumerate(output.nodes):
            if isinstance(expr, nodes.Filter) and expr.name == "tojson":
                output.nodes[i] = nodes.Call(_method("data"), [expr], [], None, None)
    return True


class PromptSegments:
    """One render's data slots. Jinja concatenates slot references; their contents never enter that string."""

    def __init__(self) -> None:
        self._data: list[str] = []

    def data(self, text: str) -> str:
        """A slot for ordinary text, or the empty string for empty text."""
        if not text:
            return ""
        self._data.append(text)
        return f"\0{len(self._data) - 1}\0"

    def reasoning(self, render: Macro, value: object) -> str:
        """One data segment for the trimmed reasoning, even when it was given as several parts."""
        return self.data(render(value).strip())

    def content(self, render: Macro, value: object, trim: bool) -> str:
        """Render each content part separately. Only media placeholders come from the template itself."""
        if not isinstance(value, list):
            text = render(value)
            return self.data(text.strip() if trim else text)
        parts: list[Segment] = []
        for item in cast("list[Any]", value):
            media = isinstance(item, dict) and cast("dict[str, Any]", item).get("type") != "text"
            parts.append((render([item]), media))
        if trim:
            for indices, strip in ((range(len(parts)), str.lstrip), (reversed(range(len(parts))), str.rstrip)):
                for i in indices:
                    text, media = parts[i]
                    if media:
                        break
                    parts[i] = (strip(text), False)
                    if parts[i][0]:
                        break
        return "".join(text if media else self.data(text) for text, media in parts)

    def calls(self, render: Macro, calls: list[Any]) -> str:
        """Keep each call's complete XML body in one data segment, including its dynamic names and arguments."""
        start, end = "<tool_call>\n", "</tool_call>"
        result: list[str] = []
        for call in calls:
            text = render([call])
            if not text.startswith(start) or not text.endswith(end):
                raise TemplateError("expected Qwen4 tool-call delimiters")
            result.extend((start, self.data(text[len(start) : -len(end)]), end))
        return "".join(result)

    def finish(self, marked: str) -> SegmentedPrompt:
        """Resolve the slots into the rendered text and its tokenization boundaries."""
        parts = marked.split("\0")
        if len(parts) != 2 * len(self._data) + 1 or any(ref != str(i) for i, ref in enumerate(parts[1::2])):
            raise TemplateError("invalid prompt slot sequence")
        return SegmentedPrompt(
            (self._data[i // 2], False) if i % 2 else (part, True) for i, part in enumerate(parts) if part
        )
