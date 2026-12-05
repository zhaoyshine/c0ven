"""The HTTP server (ADR-0004: Starlette on uvicorn). Endpoints follow Strata's server
(spec/STRATA_DECODE.md, section 10), with several requests in flight at once (ADR-0010, item 6).

| Endpoint | What |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/responses` | OpenAI Responses, stateless |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages |
| `GET /v1/models`, `/models` | the loaded model, its context and modalities |
| `GET /health`, `/api/health` | the engine's status and context: 200 once it is READY, 503 while it loads or sleeps |
| `GET /props` | chat template, context, generation defaults, model path |
| `GET /slots` | the engine's slots and how many are busy |
| `GET /metrics` | the engine's facts (INFO) and counters (STATS), the front end's counters, and their ratios |

With an `Admin`, the routes of `frontend/admin.py` too. While the engine sleeps, every request is refused with 503
before it reaches the engine, so none wakes it (ADR-0032).

With `metrics_log_s`, the `frontend.metrics` logger writes each request's record, and the `/metrics` counters at that
interval and at shutdown, as one JSON object a line, so a log store keeps them past a restart.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from frontend import admin as admin_routes
from frontend import anthropic_api, generate, openai_api, responses_api
from frontend.admin import Admin
from frontend.body import obj
from frontend.engine_client import EngineUnavailable
from frontend.generate import BadRequest, Engine
from frontend.metrics import derive, numbers
from frontend.model import Model
from frontend.output import Piece

log = logging.getLogger("frontend")
metrics_log = logging.getLogger("frontend.metrics")

type JSONObject = dict[str, Any]
type Handler = Callable[[Request], Coroutine[Any, Any, Response]]


class ServedEngine(Engine, Protocol):
    """The engine as the app needs it: the generation interface, plus its facts for the status endpoints."""

    @property
    def info(self) -> dict[str, str]: ...

    @property
    def slots(self) -> int: ...

    @property
    def busy(self) -> int: ...

    async def stats(self) -> dict[str, str]:
        """The engine's STATS line; empty when it is not running."""
        ...

    @property
    def status(self) -> str: ...

    @property
    def asleep(self) -> bool: ...

    async def start(self) -> None: ...

    async def wake(self) -> dict[str, str]: ...

    async def sleep(self, drain_ms: int) -> float: ...

    async def close(self) -> None: ...


@dataclass(slots=True)
class Counters:
    requests: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    steps: int = 0
    """Decode steps and draft rounds the requests' tokens came out of; `drafts` verified and `accepted` for them."""
    drafts: int = 0
    accepted: int = 0
    queue_seconds: float = 0.0
    recent: list[JSONObject] = field(default_factory=lambda: [])

    def record(self, end: generate.End, api: str, seconds: float) -> JSONObject:
        """Adds end to the totals and keeps its record among the recent ones; returns the record."""
        self.requests += 1
        self.prompt_tokens += end.prompt_tokens
        self.completion_tokens += end.completion_tokens
        self.cached_tokens += end.cached_tokens
        self.steps += end.steps
        self.drafts += end.drafts
        self.accepted += end.accepted
        self.queue_seconds += end.queue_ms / 1e3
        if end.error is not None:
            self.errors += 1
        entry: JSONObject = {
            "api": api,
            "finish": str(end.finish),
            "prompt_tokens": end.prompt_tokens,
            "completion_tokens": end.completion_tokens,
            "cached_tokens": end.cached_tokens,
            "seconds": round(seconds, 3),
            "queue_ms": round(end.queue_ms, 3),
            "prompt_ms": round(end.prompt_ms, 3),
            "decode_ms": round(end.decode_ms, 3),
            "steps": end.steps,
            "drafts": end.drafts,
            "accepted": end.accepted,
            "lookup_drafts": end.lookup_drafts,
            "lookup_accepted": end.lookup_accepted,
        }
        self.recent.append(entry)
        del self.recent[:-12]
        return entry

    def totals(self) -> JSONObject:
        return {
            "requests": self.requests,
            "errors": self.errors,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "steps": self.steps,
            "drafts": self.drafts,
            "accepted": self.accepted,
            "queue_seconds": round(self.queue_seconds, 3),
        }


def error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"type": "error", "error": {"type": kind, "message": message}}, status_code=status)


async def _body(request: Request) -> JSONObject:
    try:
        body = await request.json()
    except json.JSONDecodeError:
        raise BadRequest("the body is not JSON") from None
    if not isinstance(body, dict):
        raise BadRequest("the body must be a JSON object")
    return body  # pyright: ignore[reportUnknownVariableType]


async def _unless_gone[T](request: Request, work: Coroutine[Any, Any, T]) -> T | None:
    """work's result, or None if the client goes first. Then work is cancelled, which closes the request's events
    and so sends the engine STOP (frontend/engine_client.py)."""
    task = asyncio.create_task(work)

    async def gone() -> None:
        # The body is read, so the next message is the disconnect.
        while (await request.receive())["type"] != "http.disconnect":
            pass

    watch = asyncio.create_task(gone())
    try:
        await asyncio.wait((task, watch), return_when=asyncio.FIRST_COMPLETED)
    finally:
        watch.cancel()
        if not task.done():
            task.cancel()
            await asyncio.wait((task,))
    return None if task.cancelled() else task.result()


KEEPALIVE_S = 10.0
"""The longest a stream goes without a byte. A long prompt, or a tool call held back until it closes, would otherwise
leave the connection silent for a proxy's or a client's idle timeout to cut."""
KEEPALIVE = b": keepalive\n\n"
"""An SSE comment, which clients ignore."""


_closing: set[asyncio.Task[None]] = set()
"""Streams being closed, kept so the loop does not drop the tasks."""


async def _kept_alive(events: AsyncGenerator[bytes], interval: float = KEEPALIVE_S) -> AsyncGenerator[bytes]:
    """events, with KEEPALIVE between any two that are more than interval seconds apart."""

    async def step() -> bytes:
        return await anext(events)

    async def close() -> None:
        await events.aclose()

    def close_later(_: asyncio.Task[bytes]) -> None:
        closing = asyncio.get_running_loop().create_task(close())
        _closing.add(closing)
        closing.add_done_callback(_closing.discard)

    pending = asyncio.create_task(step())
    try:
        while True:
            done, _ = await asyncio.wait((pending,), timeout=interval)
            if not done:
                yield KEEPALIVE
                continue
            try:
                event = pending.result()
            except StopAsyncIteration:
                return
            yield event
            pending = asyncio.create_task(step())
    finally:
        # Closing events stops the request (as in _unless_gone), whether the step was waiting or done.
        pending.cancel()
        pending.add_done_callback(close_later)


def _sse(data: JSONObject | None, event: str | None = None) -> bytes:
    payload = "[DONE]" if data is None else json.dumps(data, ensure_ascii=False)
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {payload}\n\n".encode()


def _log_metrics(event: str, data: JSONObject) -> None:
    metrics_log.info("%s", json.dumps({"event": event, **data}, separators=(",", ":")))


def create_app(
    model: Model,
    engine: ServedEngine,
    admin: Admin | None = None,
    default_max_tokens: int = 0,
    metrics_log_s: float = 0.0,
) -> Starlette:
    """default_max_tokens: what a request without max_tokens may write; 0 for the rest of the context.
    metrics_log_s: seconds between the logged snapshots of the counters; 0 logs no metrics."""
    counters = Counters()

    def admitting() -> None:
        if engine.asleep:
            raise EngineUnavailable(f"the engine is {engine.status}")

    def guarded(handler: Handler) -> Handler:
        async def wrapped(request: Request) -> Response:
            try:
                return await handler(request)
            except BadRequest as exc:
                return error(400, str(exc))
            except EngineUnavailable as exc:
                return error(503, str(exc), "overloaded_error")

        return wrapped

    async def recorded(pieces: AsyncIterator[Piece | generate.End], api: str) -> AsyncIterator[Piece | generate.End]:
        t0 = time.monotonic()
        async for piece in pieces:
            if isinstance(piece, generate.End):
                entry = counters.record(piece, api, time.monotonic() - t0)
                if metrics_log_s > 0:
                    _log_metrics("request", entry)
            yield piece

    async def render(req: generate.Request) -> generate.Prompt:
        """The prompt; images and videos are decoded and resized on a thread of their own, to the running engine's
        limit."""
        if not req.images and not req.videos:
            return generate.render(model, req)
        await engine.start()
        return await asyncio.to_thread(generate.render, model, req, engine.image_tokens_max)

    async def chat_completions(request: Request) -> Response:
        admitting()
        body = await _body(request)
        req, streaming = openai_api.parse(body, model.defaults, model.template.efforts)
        prompt = await render(req)
        req = replace(req, max_tokens=generate.budget(engine, prompt, req.max_tokens, default_max_tokens))
        pieces = recorded(generate.stream(model, engine, req, prompt), "openai")
        if not streaming:
            result = await _unless_gone(request, generate.collect(pieces))
            if result is None:
                return Response(status_code=499)  # nginx's "client closed request", for the access log
            assert result.end is not None
            if result.end.error is not None:
                return error(500, result.end.error, "server_error")
            return JSONResponse(openai_api.response(result, model.name, openai_api.wants_json(body)))
        usage = bool(obj(body.get("stream_options") or {}, "stream_options").get("include_usage"))

        async def events() -> AsyncGenerator[bytes]:
            async for chunk in openai_api.stream_events(pieces, model.name, usage):
                yield _sse(chunk)

        return StreamingResponse(_kept_alive(events()), media_type="text/event-stream")

    async def responses(request: Request) -> Response:
        admitting()
        body = await _body(request)
        req, streaming, meta = responses_api.parse(body, model.defaults, model.template.efforts)
        prompt = await render(req)
        req = replace(req, max_tokens=generate.budget(engine, prompt, req.max_tokens, default_max_tokens))
        pieces = recorded(generate.stream(model, engine, req, prompt), "responses")
        if not streaming:
            result = await _unless_gone(request, generate.collect(pieces))
            if result is None:
                return Response(status_code=499)  # nginx's "client closed request", for the access log
            assert result.end is not None
            if result.end.error is not None:
                return error(500, result.end.error, "server_error")
            return JSONResponse(responses_api.response(result, model.name, meta))

        async def events() -> AsyncGenerator[bytes]:
            async for name, data in responses_api.stream_events(pieces, model.name, meta):
                yield _sse(data, name)

        return StreamingResponse(_kept_alive(events()), media_type="text/event-stream")

    async def responses_input_tokens(request: Request) -> Response:
        body = await _body(request)
        req, _, _ = responses_api.parse(body, model.defaults, model.template.efforts)
        return JSONResponse({"object": "response.input_tokens", "input_tokens": len((await render(req)).ids)})

    async def messages(request: Request) -> Response:
        admitting()
        body = await _body(request)
        req, streaming = anthropic_api.parse(body, model.defaults, model.template.efforts)
        prompt = await render(req)
        req = replace(req, max_tokens=generate.budget(engine, prompt, req.max_tokens, default_max_tokens))
        pieces = recorded(generate.stream(model, engine, req, prompt), "anthropic")
        if not streaming:
            result = await _unless_gone(request, generate.collect(pieces))
            if result is None:
                return Response(status_code=499)  # nginx's "client closed request", for the access log
            assert result.end is not None
            if result.end.error is not None:
                return error(500, result.end.error, "api_error")
            return JSONResponse(anthropic_api.response(result, model.name))

        async def events() -> AsyncGenerator[bytes]:
            async for name, data in anthropic_api.stream_events(pieces, model.name, len(prompt.ids)):
                yield _sse(data, name)

        return StreamingResponse(_kept_alive(events()), media_type="text/event-stream")

    async def count_tokens(request: Request) -> Response:
        body = await _body(request)
        images: list[bytes] = []
        videos: list[bytes] = []
        conv, _ = anthropic_api.conversation(body, model.template.efforts, images, videos)
        req = generate.Request(conv, model.defaults, images=tuple(images), videos=tuple(videos))
        return JSONResponse({"input_tokens": len((await render(req)).ids)})

    async def models(_: Request) -> Response:
        modalities = ["text", "image", "video"] if engine.image_tokens_max else ["text"]
        model_info = {
            "id": model.name,
            "object": "model",
            "owned_by": "local",
            "created": 0,
            "meta": {"n_ctx": engine.max_context},
            "architecture": {"input_modalities": modalities, "output_modalities": ["text"]},
        }
        return JSONResponse({"object": "list", "data": [model_info]})

    async def health(_: Request) -> Response:
        status = engine.status
        ready = status == "ready"
        return JSONResponse(
            {
                "status": "ok" if ready else status,
                "context": engine.max_context,
                "images": engine.image_tokens_max > 0,
                "loaded": ready,
            },
            status_code=200 if ready else 503,
        )

    async def props(_: Request) -> Response:
        d = model.defaults
        return JSONResponse(
            {
                "chat_template": model.template.source,
                "context": engine.max_context,
                "model_path": model.path,
                "generation_settings": {
                    "temperature": d.temperature,
                    "top_k": d.top_k,
                    "top_p": d.top_p,
                    "max_tokens": default_max_tokens or None,
                },
                "engine": engine.info,
            }
        )

    async def slots(_: Request) -> Response:
        return JSONResponse({"slots": engine.slots, "busy": engine.busy, "n_ctx": engine.max_context})

    async def counts() -> JSONObject:
        report = await engine.stats()
        return {"busy": engine.busy, "totals": counters.totals(), "core": numbers(report), "derived": derive(report)}

    async def metrics(_: Request) -> Response:
        return JSONResponse({"engine": engine.info, **await counts(), "recent": counters.recent})

    logged = -1  # the request count at the last snapshot: an interval without a finished request logs none

    async def log_snapshot() -> None:
        nonlocal logged
        if counters.requests != logged:
            logged = counters.requests
            _log_metrics("snapshot", await counts())

    async def log_snapshots() -> None:
        while True:
            await asyncio.sleep(metrics_log_s)
            try:
                await log_snapshot()
            except Exception:
                log.exception("the metrics snapshot failed")

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncGenerator[None]:
        await engine.start()
        snapshots = asyncio.create_task(log_snapshots()) if metrics_log_s > 0 else None
        yield
        if snapshots is not None:
            snapshots.cancel()
            await asyncio.wait((snapshots,))
            await log_snapshot()  # the counters die with the process
        await engine.close()

    routes = [
        Route("/v1/chat/completions", guarded(chat_completions), methods=["POST"]),
        Route("/v1/responses", guarded(responses), methods=["POST"]),
        Route("/v1/responses/input_tokens", guarded(responses_input_tokens), methods=["POST"]),
        Route("/v1/messages", guarded(messages), methods=["POST"]),
        Route("/v1/messages/count_tokens", guarded(count_tokens), methods=["POST"]),
        Route("/v1/models", models),
        Route("/models", models),
        Route("/health", health),
        Route("/api/health", health),
        Route("/props", props),
        Route("/slots", slots),
        Route("/metrics", metrics),
    ]
    if admin is not None:
        routes += admin_routes.routes(engine, admin)[0]
    return Starlette(routes=routes, lifespan=lifespan)
