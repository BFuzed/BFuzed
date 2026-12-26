# API reference

The endpoints compatible with OpenAI and Anthropic, and the calls that manage the server. How to connect a program to BFuzed is in [Connect a client](connect.md).

## Basics

| | |
|---|---|
| Base URL, OpenAI | `http://127.0.0.1:8816/v1`; every path also answers without `/v1` |
| Base URL, Anthropic | `http://127.0.0.1:8816` |
| Key | not needed on this computer; for other devices `Authorization: Bearer <key>` or `x-api-key: <key>`, see [Network and keys](network.md) |
| Form | JSON in UTF-8, HTTP/1.1, streams as server-sent events |

```sh
curl http://127.0.0.1:8816/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4-35b","messages":[{"role":"user","content":"Name three primes."}],"stream":true}'
```

### The model name

| `model` | Who answers |
|---|---|
| `qwen4-35b`, `muse1.5-30b` | this model, at the level used last; `:latest` behind it means the same |
| `qwen4-35b:6.59`, `muse1.5-30b:4.46` | exactly this level; `:16` is the lossless one |
| `qwen4-35b:Coding`, `qwen4-35b:6.59:Coding` | the same with a [preset](presets.md#two-programs-two-presets) |
| `fast` | the level that has this [nickname](models.md#names-in-the-api) |
| none, or a name that nobody knows, such as `gpt-4o` | the loaded model |

Capital letters, spaces, `-`, `_` and `/` do not matter. The names in the interface work, too: `Qwen 4 35B BFuzed6.59`. The field `model` of every reply names the level that has answered.

A level that is not here is never replaced by another one. The request gets `404` and reads what there is: `qwen4-35b:7.89 is not downloaded. Here: qwen4-35b:16, qwen4-35b:6.59.`

When another model or none is loaded, the request waits until its model is there: [Requests that load a model](loading.md#requests-that-load-a-model).

### What a request cannot change

Context length, KV cache and everything else that needs a reload belong to the server. `keep_alive`, `ttl`, `num_ctx` and other fields that are not known are ignored without an error.

### Several requests at once

Requests run together up to [Parallel requests](settings.md#parallel-requests); the others wait in the order they came. Every request gets exactly the tokens it would get alone. When VRAM is full, a part of a conversation moves to RAM, or the newest request is set aside and goes on later: memory never ends a reply. A long prompt is computed in pieces, so that running replies go on meanwhile. When the client closes the connection, its request ends.

### The same reply again

With `temperature` 0 a reply is the same every time. With sampling the same `seed` gives the same reply; without one the server draws a new seed and names it in the header `X-Seed`. Neither speculative decoding, nor other requests, nor the prompt cache change a reply.

## Endpoints

| Path | |
|---|---|
| `POST /v1/chat/completions` | [Chat completions](#chat-completions) |
| `POST /v1/responses` | [Responses](#responses) |
| `POST /v1/messages`, `/v1/messages/count_tokens` | [Messages](#messages), the Anthropic API |
| `POST /v1/completions` | [Completions](#completions) of a raw text |
| `POST /v1/embeddings` | [Embeddings](#embeddings) |
| `GET /v1/models`, `/v1/models/<name>` | [Models](#models) |
| `POST /tokenize`, `/detokenize` | [Tokens](#tokens) |
| `POST /v1/answer_now` | [Answer now](#answer-now) |
| `GET /health` | `200 {"status":"ok"}` when the server is there; needs no key |
| `GET /v1/status`, `/metrics`, `/slots`, `/props` | [State and metrics](#state-and-metrics) |
| `POST /v1/load`, `/v1/unload`, `/v1/pause`, `/v1/resume` and others | [Manage the server](#manage-the-server) |

Another path gets `404`, a known path with the wrong method `405`.

## Chat completions

`POST /v1/chat/completions`

| Field | |
|---|---|
| `messages` | Needed. `role`: `system`, `developer`, `user`, `assistant` or `tool`. `content`: a text, or a list of parts: `text`, `image_url`, `video_url`, `file` ([Images, video, documents](#images-video-documents)). An assistant message may carry `tool_calls` and `reasoning_content` |
| `stream`, `stream_options` | `true` for a stream; `{"include_usage": true}` adds the counts at its end |
| `max_tokens`, `max_completion_tokens` | The longest reply, reasoning included. Without it: until the model ends or the context is full |
| `stop` | Up to 4 texts of up to 256 bytes. The reply ends before the first of them. They do not count inside the reasoning |
| `n` | Several replies to one prompt, at most [Parallel requests](settings.md#parallel-requests) |
| `tools`, `tool_choice`, `parallel_tool_calls` | [Tools](#tools) |
| `response_format`, `grammar` | [Structured output](#structured-output) |
| `reasoning_effort`, `reasoning_budget_tokens` | [Reasoning](#reasoning) |
| `logprobs`, `top_logprobs` | [Log probabilities](#log-probabilities) |
| sampling | [Sampling](#sampling) |

`user`, `metadata`, `store`, `service_tier` and other fields that are not known are ignored.

The reply:

```json
{
  "id": "chatcmpl-...", "object": "chat.completion", "created": 1700000000, "model": "qwen4-35b:6.59",
  "choices": [{ "index": 0,
    "message": { "role": "assistant", "content": "2, 3 and 5.", "reasoning_content": "..." },
    "finish_reason": "stop" }],
  "usage": { "prompt_tokens": 12, "completion_tokens": 40, "total_tokens": 52,
    "prompt_tokens_details": { "cached_tokens": 0 }, "completion_tokens_details": { "reasoning_tokens": 25 } },
  "timings": { "prompt_n": 12, "prompt_per_second": 4100.0, "predicted_n": 40, "predicted_per_second": 391.0 }
}
```

- `finish_reason`: `stop` (the model ended its turn, or a stop text came), `length` (the limit or the end of the context), `tool_calls`.
- `cached_tokens` came from the [prompt cache](settings.md#prompt-cache) and did not have to be computed again.
- The headers `X-Request-Id` and `X-Seed` name the request and its seed.

### Streams

Each event is `data: <json>`. The first one has the role, then come pieces of `reasoning_content`, `content` and `tool_calls` in `delta`, then an empty `delta` with the `finish_reason`, with `include_usage` one more with the counts, and `data: [DONE]`. While nothing can be sent yet, a comment line `: keep-alive` comes every 10 seconds.

If something fails in the middle, the stream ends with `data: {"error": {...}}` and without `[DONE]`, so that a client never takes a part of an answer for the whole.

## Responses

`POST /v1/responses`, the OpenAI Responses API. The server keeps nothing between requests: send the whole conversation in `input`.

| Field | |
|---|---|
| `input` | A text, or a list of items: `message` (parts `input_text`, `output_text`, `input_image`, `input_video`, `input_file`), `function_call`, `function_call_output`, `custom_tool_call`, `custom_tool_call_output`, `reasoning` |
| `instructions` | The system message |
| `tools`, `tool_choice`, `parallel_tool_calls` | `function`, `custom` and `namespace` tools. Tools that run at OpenAI (web search, file search and others) are left out |
| `text.format` | `text`, `json_object` or `json_schema` |
| `reasoning.effort` | [Reasoning](#reasoning) |
| `max_output_tokens`, sampling, `seed`, `stop` | as in chat |
| `include` | `reasoning.encrypted_content` returns the reasoning in a form that can be sent back; `message.output_text.logprobs` |
| `stream` | typed events, `response.created` to `response.completed` |

The reply has `output` with items of type `reasoning`, `message`, `function_call` and `custom_tool_call`, and `status` `completed` or `incomplete`. A stream that fails ends with `response.failed`.

`previous_response_id`, `conversation`, `background`, stored prompts and `item_reference` get `400`, because they need a server that keeps conversations.

## Messages

`POST /v1/messages`, the Anthropic Messages API, for the Anthropic packages and Claude Code.

| Field | |
|---|---|
| `max_tokens` | Needed |
| `system` | A text or text blocks |
| `messages` | Blocks `text`, `image`, `document`, `tool_use`, `tool_result`, `thinking`; `redacted_thinking` is left out. A `system` message may stand between the others |
| `tools`, `tool_choice` | `auto`, `any`, `{"type":"tool","name":...}`, `none`; `disable_parallel_tool_use`. Tools that run at Anthropic (web search, web fetch, code execution) are left out; a request that has only such a tool gets `400` |
| `stop_sequences` | Up to 4 |
| `thinking`, `output_config.effort` | [Reasoning](#reasoning) |
| `output_config.format` | `{"type":"json_schema","schema":{...}}` |
| `temperature`, `top_p`, `top_k`, `stream` | as in chat; `min_p`, the penalties and `seed` as an addition |

`stop_reason` is `end_turn`, `max_tokens`, `stop_sequence` or `tool_use`. `usage` has `input_tokens` without the cached part, `cache_read_input_tokens` and `output_tokens`. A stream has the events of Anthropic, with `ping` while nothing can be sent.

`POST /v1/messages/count_tokens` takes the same request and returns `{"input_tokens": N}`. Errors have Anthropic's form, `{"type":"error","error":{"type","message"}}`.

## Completions

`POST /v1/completions` continues a raw text: no chat template, no reasoning, no tools.

| Field | |
|---|---|
| `prompt` | A text or a list of token ids; one prompt for each request |
| `suffix` | Fills in what is missing between `prompt` and `suffix`, for completion in editors. Qwen 4 35B only |
| `max_tokens` | Without it 16 tokens, as in the OpenAI API |
| `logprobs` | 0 to 20 |
| `stop`, `seed`, `stream`, `n`, `logit_bias`, `grammar`, sampling | as in chat |

## Embeddings

`POST /v1/embeddings` makes one vector of a text, with both models: 2,048 numbers with Qwen 4 35B, 6,656 with Muse Glimmer 1.5 30B.

`input` is a text, a list of texts, or lists of token ids, at most 2048 at once. `encoding_format` is `float` or `base64`. A vector has length 1; `dimensions` is not supported. The same text gives the same vector, alone or among others. A vector is the mean of all tokens of its text; [Embedding pooling](settings.md#embedding-pooling) can take the last token instead.

Compare only vectors that the same model, the same level and the same pooling have made. When one of them changes, a collection has to be made anew. Both models were made to write, not to search: for a large collection a model made for embeddings is the better choice.

An embeddings request waits until no reply is running.

## Reasoning

The model thinks before it answers. The reasoning comes apart from the answer: `reasoning_content` in chat, `reasoning` items in Responses, `thinking` blocks in Messages.

| Field | Where |
|---|---|
| `reasoning_effort`, or `reasoning.effort` | Chat, Responses |
| `output_config.effort`, `thinking: {"type": "disabled"}` | Messages |
| `enable_thinking`, also inside `chat_template_kwargs` | Chat |
| `reasoning_budget_tokens` (also `thinking_budget_tokens`, `thinking.budget_tokens`) | all |

The words are the same everywhere: `none`, `minimal` and `off` turn reasoning off, then `low`, `medium`, `high`, `xhigh` and `max`. Each model takes the nearest effort it has: [Qwen 4 35B](qwen-4-35b.md#reasoning), [Muse Glimmer 1.5 30B](muse-glimmer.md#reasoning).

**Budget.** After so many tokens the server closes the reasoning with one sentence, and the model answers. `0` sets no limit. Without a budget [Answer reserve](settings.md#answer-reserve) still keeps room for the answer, when the reply has a limit.

**Earlier turns.** Send the reasoning back with the conversation if your client keeps it. `"preserve_thinking": false` leaves out the reasoning of earlier turns.

### Answer now

`POST /v1/answer_now` with `{"request_id": "chatcmpl-..."}` ends the reasoning of a running request; its answer follows in the same reply. The id is the one of the reply, or a word of your own that you sent as the header `x-client-request-id`.

`200`: the end of the reasoning is on its way. `409`: it is answering already. `404`: no such request.

## Tools

Give functions in `tools`; the model calls them, your program runs them and sends the results back as `tool` messages.

- `tool_choice`: `auto` leaves the choice to the model, `none` forbids calls, `required` forces at least one, and naming a function forces exactly this one. Forced calls always fit the schema of the function.
- `parallel_tool_calls: false` allows one call in a reply.
- In a stream the arguments come while the model writes them.

## Structured output

`response_format` with `{"type":"json_object"}` or `{"type":"json_schema","json_schema":{"name":"...","schema":{...}}}`: the answer is valid JSON and fits the schema. Every token is checked while it is chosen, so there is nothing to repair afterwards. The reasoning before it is free. A reply that reaches its limit is cut off in the middle of the JSON.

Supported in a schema: types, `enum`, `const`, `properties`, `required`, `additionalProperties`, `items`, lengths and bounds, `pattern`, `format`, `anyOf`, `oneOf`, `allOf`, `$ref` inside the schema.

`grammar` takes a grammar of your own in GBNF, with the rule `root`. One constraint for each request: a grammar together with `response_format`, `tools` or a forced `tool_choice` gets `400`.

## Images, video, documents

[Vision](settings.md#vision) has to be on for images and video. Documents work without it.

| API | Image | Video | Document |
|---|---|---|---|
| Chat | `{"type":"image_url","image_url":{"url":...}}` | `{"type":"video_url","video_url":{"url":...}}` | `{"type":"file","file":{"filename":...,"file_data":...}}` |
| Responses | `input_image` | `input_video` | `input_file` with `file_data` or `file_url` |
| Messages | `image` with `source` | | `document` with `source` |

- The source is a `data:` address inside the request, a web address, or a path. Programs on this computer may name any address and file, other devices only [allowed hosts](settings.md#images-by-address) and [folders](settings.md#images-from-folders).
- An image has at most 32 MB and 64 megapixels, a video 1 GB. `fps` and `max_frames` beside a video change how it is read.
- Documents: PDF, Word, PowerPoint, Excel and text, at most 64 MB and 600 pages. `"pages": "1-5,8"` reads only these pages of a PDF; it stands beside `file_data` in Chat and Responses, beside `source` in Messages. A scanned page is read as an image and needs Vision.
- A question about the same image or document again does not read it anew.

## Sampling

What a request does not name comes from [Settings, Generation](settings.md#generation).

| Field | |
|---|---|
| `temperature`, `top_p`, `top_k`, `min_p` | as the settings of these names |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `penalty_last_n` | as the settings of these names |
| `seed` | a whole number |
| `logit_bias` | `{"<token id>": -100 to 100}`, at most 300; `-100` bans the token |
| `top_a`, `tfs`, `typical`, `xtc_probability`, `xtc_threshold`, `dynatemp_min`, `dynatemp_max`, `dynatemp_exponent`, `smoothing_factor`, `smoothing_curve` | the samplers under [More samplers](settings.md#more-samplers) |

For each token the steps are: logit bias, repetition penalty, presence and frequency penalty, temperature, Min-p, Top-k, Top-p, draw. With one of these: Top-k, Top-a, TFS, Typical-p, Top-p, Min-p, temperature, XTC, draw.

`mirostat` other than 0 gets `400`.

## Log probabilities

`logprobs: true` with `top_logprobs` 0 to 20 gives for every token its log probability and the likeliest other ones, as the model computed them, before temperature and all samplers. The tokens of the reasoning stand under `logprobs.reasoning_content`, those of the answer under `logprobs.content`, those of tool calls under `logprobs.tool_calls`. Responses has them with `include`, Messages with the same two fields as in chat.

## Models

`GET /v1/models` lists every name that a request can use: models, levels, nicknames. Each has a `title`, as the interface shows it, `context_length` and `max_model_len`. Levels without the tick **Available on request** are not in it. Asking for the list loads nothing.

## Tokens

`POST /tokenize` with `{"content": "text"}` returns `{"tokens": [...]}`; `"with_pieces": true` adds the text of each token. `POST /detokenize` with `{"tokens": [...]}` returns `{"content": "..."}`. They work with the loaded model.

## State and metrics

| Path | |
|---|---|
| `GET /health` | the server is there |
| `GET /v1/status` | state, model, queue, speeds, sums since the start, prompt cache |
| `GET /metrics` | the same as counters for Prometheus, when [Metrics](settings.md#metrics) is on |
| `GET /slots`, `/props` | the places for requests; context length, default sampling, chat template |

None of them loads a model or keeps it loaded.

## Manage the server

These calls need nothing from programs on this computer. From another device they need the admin token, sent like a key, and [Manage from other devices](network.md#manage-from-other-devices). Send `Content-Type: application/json`, also with an empty body `{}`.

| Call | Body | |
|---|---|---|
| `POST /v1/load` | `{"model": "qwen4-35b:6.59", "preset": "Quick answers"}` | answers when the model is loaded; without a model the last one |
| `POST /v1/reload` | `{"wait": true}` | loads the model again, with the settings that need it; without `wait` it answers at once |
| `POST /v1/unload` | `{}` | the next request loads it again |
| `POST /v1/pause` | `{"for": 3600}` | seconds; without it until `resume` |
| `POST /v1/resume` | `{}` | `{"load": false}` ends the pause and loads nothing |
| `POST /v1/keep` | `{"on": true}` | this model stays until it is unloaded by hand |
| `POST /v1/requests/cancel` | `{"id": "..."}` or `{"all": true}` | ends running requests |
| `POST /v1/vram` | `{"reserve_mib": 4096}` | gives VRAM back while the model works on; `0` takes it again. Qwen 4 35B only, with [Dynamic VRAM](settings.md#dynamic-vram) |
| `POST /v1/prompt_cache/clear` | `{"ram": true, "drive": true}` | forgets the conversations that were kept |
| `POST /v1/downloads/add` | `{"model": "qwen4-35b:6.59"}` | downloads a level and what it needs; `/v1/downloads/plan` with the same body only says how much that is |
| `GET /v1/settings`, `POST /v1/settings` | `{"set": {"temp": 0.7}, "reset": ["top-p"]}` | reads and changes settings, by the names of the options without the dashes; where a setting has another name in the API, it stands beside the option in [Settings](settings.md). They are those of the loaded model; `"model": "muse1.5-30b"` names another one (when reading: `?model=muse1.5-30b`). What holds only after a reload is named in `reload` |

While requests run, `load`, `reload`, `unload` and `pause` answer `409` with the code `busy` and change nothing, until you say what should happen: `"when": "idle"` waits for the running requests, `"when": "now"` cancels them. `"wait": false` answers as soon as it is decided.

```sh
curl -X POST http://127.0.0.1:8816/v1/pause -H "Content-Type: application/json" -d '{"for": 3600, "when": "idle"}'
```

### Follow what happens

`GET /v1/events?topics=engine,work` is a stream of server-sent events: each topic comes whole, first at once and then whenever it has changed. `GET /v1/monitor?topics=engine,work` is the same once. Useful topics: `engine` (state, model, why, what next), `work` (running and queued requests, speeds), `memory`, `readings` (load, temperature, power), `downloads`, `library`.

```json
{ "run": "8f2c", "now": 1798171680.1,
  "topics": { "engine": { "state": "ready", "running": 0, "why": "Loaded by you at 14:02 in 8.1 s.", "then": "Unloads at 15:48 if no request comes." } } }
```

## Errors

```json
{ "error": { "message": "Paused on this computer.", "type": "server_error", "param": null, "code": "paused" } }
```

`message` is a sentence that can be shown as it is.

| Status | Codes | |
|---|---|---|
| 400 | `invalid_value`, `context_length_exceeded`, `unsupported_parameter`, `vision_off` | something in the request; `param` names the field |
| 401 | `invalid_api_key`, `admin_token_needed` | the key is missing or wrong |
| 403 | `website_not_allowed`, `unknown_host`, `forbidden` | a web page that is [not allowed](network.md#websites), a [name](network.md#another-name-for-this-computer) the server does not know, or no right to manage |
| 404 | `model_not_found`, `not_here` | a level that is not here, or an unknown name when [Unknown model names](settings.md#unknown-model-names) is `refuse`; no such path |
| 405 | `wrong_method` | the path takes another method |
| 409 | `busy`, `replaced`, `model_incomplete`, `port_taken` | requests are running; something else was wanted meanwhile; a file is missing |
| 413 | `request_too_large` | larger than [Max request size](settings.md#max-request-size) |
| 429 | `too_many_tries` | wrong keys, too often; `Retry-After` says how long to wait |
| 501 | `not_implemented` | `/v1/vram` with a model that cannot do it, or while [Dynamic VRAM](settings.md#dynamic-vram) is off |
| 502 | `engine_ended` | the engine stopped in the middle; the next request loads the model again |
| 503 | `paused`, `not_loaded`, `model_load_failed`, `queue_full`, `waited_too_long` | not now; `Retry-After` says when to try again, if waiting helps |

## Limits

- At most 128 connections; the head of a request up to 64 KB, its body up to [Max request size](settings.md#max-request-size).
- No `https`: put a reverse proxy in front of it if you need it, and see [Tunnels and proxies](network.md#tunnels-and-proxies).
- No audio, no stored conversations, no citations.
