# API

The server speaks the OpenAI and Anthropic APIs, with streaming, on the address and port in its
[options](OPTIONS.md).

| Endpoint | What it is |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/responses`, `/v1/responses/input_tokens` | OpenAI Responses, stateless |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages |
| `GET /v1/models` | The loaded model, its context and modalities |
| `GET /health` | 200 and the engine's context when it is ready; 503 while it loads or sleeps |
| `GET /props` | Chat template, context, generation defaults |
| `GET /slots` | Slots and how many are busy |
| `GET /metrics` | Engine and front end counters, as JSON: requests, the core's steps, misses, drafts and swaps, and the ratios read from them |
| `POST /admin/wake`, `/admin/sleep`, `/admin/lease` | On `--admin-port` only: load the model, give the cards back, and hold it awake ([Share the cards](guides/share-the-cards.md)) |

The Anthropic endpoints take system instructions in the top-level `system` field. A `system` entry in `messages`
gets a 400 response that lets Claude Code retry with the reminder in user content.

After an assistant message with `tool_use` blocks, the next user message must start with one `tool_result` per call.
Each result names the call's `id` in `tool_use_id`. Results may arrive in any order; the prompt places them in call
order. Both Anthropic endpoints return 400 for unmatched or duplicate IDs.

## Responses

The Responses endpoints take a string in `input`, or a list of `message`, `reasoning`, `function_call` and
`function_call_output` items. Message roles are `user`, `assistant`, `system` and `developer`. The `instructions`
field and any system or developer text become the template's system message; later ones are appended to the first.

Replayed `function_call` and `function_call_output` items match by `call_id` and are rendered in call order. Unmatched,
duplicate or missing outputs return 400.

The server stores no responses. `store` must be false or absent; `previous_response_id`, `conversation`, `background`,
`background_options`, `prompt` and `context_management` return 400. `truncation: "auto"` also returns 400: a prompt
that fills the context is refused, never truncated.

Only `function` tools are supported; other tool types return 400. `tool_choice` accepts `auto` and `none`.
`reasoning.effort` accepts the OpenAI levels (`none` and `off` turn thinking off) and maps to the nearest level the
template accepts. `include` accepts `reasoning.encrypted_content`; the server returns reasoning as text instead.
With `reasoning.summary` set, each reasoning item also returns its full text as its summary, and streaming adds the
reasoning summary events.
`text.format` accepts `text`, `json_object` and `json_schema`; JSON output is prompted and checked.

The response's `output` holds `reasoning`, `message` and `function_call` items in the order the model wrote them.
Streaming emits typed Responses events with a monotonic `sequence_number`. A token limit ends with `response.incomplete`,
and an engine error with `error` and `response.failed`. Cut-off tool calls are not emitted as `function_call` items.

### Codex CLI

By default, Codex CLI 0.174.0 sends a `namespace` tool for its sub-agents and a `web_search` tool, so every request
gets a 400 response. Two settings in `~/.codex/config.toml` turn both off. The first must come before any table:

```toml
model_provider = "c0ven"
web_search = "disabled"

[agents]
enabled = false

[model_providers.c0ven]
name = "c0ven"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
```

`[features] multi_agent = false` also turns off the sub-agent tools, but Codex warns that it is deprecated.

## Reasoning effort

On both APIs, a top-level `reasoning_effort` of `off` or `none` disables thinking.

On both Messages endpoints, `output_config.effort` accepts `low`, `medium`, `high`, `xhigh` and `max`. The
server uses the nearest level the loaded model's chat template accepts. It picks the higher level on a tie.
If no effort is set, the template keeps its default. When more than one field sets the effort,
`chat_template_kwargs.reasoning_effort` takes precedence over `output_config.effort`, which takes precedence over
the top-level `reasoning_effort` extension.

## Images and video

Images and videos are read from `data:` URLs or base64 only, never fetched from a URL: `image_url` and `video_url`
parts in Chat Completions, `input_image` parts in Responses, and `image` and `video` blocks in the Anthropic API. An
Anthropic `tool_result` or a Responses `function_call_output` can contain images alongside text. They stay in the tool
result, in the order supplied. The designs,
[ADR-0031](adr/0031-images-through-the-prompt-path.md) for images and
[ADR-0034](adr/0034-video-as-pairs-of-frames.md) for video, are drafts, not yet accepted. The server needs the
[image encoder file](MODEL_FILES.md#the-image-encoder) for them.

## Client-side tool search

In Anthropic Messages, a tool with `defer_loading: true` stays out of the prompt until a user
`tool_result` names it in a `{"type": "tool_reference", "tool_name": "..."}` content block. The tool
reply includes the tool definition at that block. Earlier messages and the initial tools list stay unchanged.
Send the catalog and the search result again on later turns to keep the tool available. Token counting uses the same rules.

A reference must name a tool in the request's `tools` array. At least one tool must be available
without a reference. A deferred tool cannot carry `cache_control`. The client runs the search; the server does not run Anthropic's hosted tool
search. See [custom tool search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool#custom-tool-search-implementation)
for the request format.
