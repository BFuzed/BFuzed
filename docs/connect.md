# Connect a client

How to use the model from Claude Code, Codex, Open WebUI and other programs. The interface has the same recipes under **API**, with your address, your key and your model name filled in, ready to copy.

## The three fields

Every program that can use a model from another server asks for these:

| Field | What to write |
|---|---|
| Base URL, for programs that speak the OpenAI API | `http://127.0.0.1:8816/v1` |
| Base URL, for programs that speak the Anthropic API | `http://127.0.0.1:8816` |
| API key | not needed on this computer; if the program insists, write anything |
| Model name | `qwen4-35b` or `muse1.5-30b`. For one certain level `qwen4-35b:6.59`. A name that BFuzed does not know gets the loaded model. All names are under **Models**, **In the API** |

Context length, KV cache and unloading are set in BFuzed, not by the client. A program that asks for the size of the context gets the right one if you give it the [Context length](settings.md#context-length) of BFuzed.

**Coding agents need room.** They send long instructions and the files they read with every request: 5,000 to 20,000 tokens before your first word. Give them a [Context length](settings.md#context-length) of 128K or more: Auto does that where the memory is there, and the Dashboard shows what it is.

## Programs

The recipes below use a context length of 128K (131072). Write the one that you have set.

### Custom

Any other program: look in its settings for "OpenAI compatible", "custom provider" or "base URL":

| | |
|---|---|
| Base URL (OpenAI) | `http://127.0.0.1:8816/v1` |
| Base URL (Anthropic) | `http://127.0.0.1:8816` |
| API key | `bfuzed` |
| Model name | `qwen4-35b` |

A name BFuzed does not know, such as gpt-4o, gets the loaded model.

### Claude Code

In a terminal, in the folder of your project:

PowerShell:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8816"
$env:ANTHROPIC_AUTH_TOKEN = "bfuzed"
$env:ANTHROPIC_MODEL = "qwen4-35b"
$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = "131072"
claude
```

Command Prompt:

```bat
set ANTHROPIC_BASE_URL=http://127.0.0.1:8816
set ANTHROPIC_AUTH_TOKEN=bfuzed
set ANTHROPIC_MODEL=qwen4-35b
set CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072
claude
```

Linux:

```sh
export ANTHROPIC_BASE_URL="http://127.0.0.1:8816"
export ANTHROPIC_AUTH_TOKEN="bfuzed"
export ANTHROPIC_MODEL="qwen4-35b"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072
claude
```

It needs a [Context length](settings.md#context-length) of 128K or more. It holds for this terminal only; your account stays as it is.

Its web search is a service of its makers and does not work with another model.

### Codex

Make this file. Your usual settings stay as they are:

`~/.codex/bfuzed.config.toml`

```toml
model = "qwen4-35b"
model_provider = "bfuzed"
model_context_window = 131072

[model_providers.bfuzed]
name = "BFuzed"
base_url = "http://127.0.0.1:8816/v1"
experimental_bearer_token = "bfuzed"
```

Start it with this profile:

```sh
codex --profile bfuzed
```

It needs a [Context length](settings.md#context-length) of 128K or more. On Windows the folder is `%USERPROFILE%\.codex`. Codex says that it does not know the model; that does no harm.

### Open WebUI

As an administrator, open **Settings**, **Connections** (in some versions below **Admin Panel**) and press **+** beside the OpenAI connections.

| | |
|---|---|
| URL | `http://127.0.0.1:8816/v1` |
| API Key | `bfuzed` |
| Headers | `{"X-Title": "Open WebUI"}` |

Press **Save**. The models show up in the list by themselves. The header tells BFuzed the name of the program; without it the requests are listed as Python.

Open WebUI in Docker on Windows: use `http://host.docker.internal:8816/v1`.

### Continue

Add the model to the configuration file:

`~/.continue/config.yaml`

```yaml
name: My Config
version: 1.0.0
schema: v1
models:
  - name: BFuzed
    provider: openai
    model: qwen4-35b
    apiBase: http://127.0.0.1:8816/v1
    apiKey: bfuzed
    capabilities:
      - tool_use
    requestOptions:
      headers:
        X-Title: Continue
    defaultCompletionOptions:
      contextLength: 131072
```

It needs a [Context length](settings.md#context-length) of 64K or more. If the file is there already, add only the entry below `models:`. On Windows the folder is `%USERPROFILE%\.continue`.

### Cline

Open the settings of Cline and choose the API provider **OpenAI Compatible**.

| | |
|---|---|
| Base URL | `http://127.0.0.1:8816/v1` |
| API Key | `bfuzed` |
| Model ID | `qwen4-35b` |
| Context Window Size | `131072` |

It needs a [Context length](settings.md#context-length) of 64K or more.

### OpenCode

Add this to the configuration file:

`~/.config/opencode/opencode.json`

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "bfuzed": {
      "name": "BFuzed",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8816/v1", "apiKey": "bfuzed" },
      "models": {
        "qwen4-35b": { "limit": { "context": 131072, "output": 8192 } }
      }
    }
  }
}
```

Start `opencode`, type `/models` and choose the model below BFuzed.

It needs a [Context length](settings.md#context-length) of 128K or more. If the file is there already, add only the entry below `providers`.

### Python

With the package of OpenAI (`pip install openai`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8816/v1", api_key="bfuzed")

stream = client.chat.completions.create(
    model="qwen4-35b",
    messages=[{"role": "user", "content": "Name three primes."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

The model reasons before it answers, so the first words may take some seconds. `reasoning_effort="low"` makes it quicker.

### curl

PowerShell:

```powershell
$body = @{ model = "qwen4-35b"; messages = @(@{ role = "user"; content = "Name three primes." }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8816/v1/chat/completions -Method Post -ContentType application/json -Headers @{ Authorization = "Bearer bfuzed" } -Body $body).choices[0].message.content
```

Command Prompt:

```bat
curl http://127.0.0.1:8816/v1/chat/completions -H "Content-Type: application/json" -H "Authorization: Bearer bfuzed" -d "{\"model\":\"qwen4-35b\",\"messages\":[{\"role\":\"user\",\"content\":\"Name three primes.\"}]}"
```

Linux:

```sh
curl http://127.0.0.1:8816/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer bfuzed" \
  -d '{"model":"qwen4-35b","messages":[{"role":"user","content":"Name three primes."}]}'
```

Add `"stream": true` to get the reply while it is written.

## From another device

Open the network first: [Network and keys](network.md#let-other-devices-in). Then write the address of this computer instead of `127.0.0.1`, and the API key.

| The program runs | Address |
|---|---|
| on another computer in your network | `http://192.168.1.20:8816/v1`, with the address that the interface shows |
| in Docker on this Windows computer | `http://host.docker.internal:8816/v1`. If it finds nobody there, turn on network access |
| in Docker on this Linux computer | the same address, with network access on and the container started with `--add-host=host.docker.internal:host-gateway` |
| in WSL on this Windows computer | with network access on, the address that the interface shows for WSL; or `http://127.0.0.1:8816/v1` when WSL runs in its mirrored network mode |
| on a server you reach by ssh | `http://127.0.0.1:8816/v1`, through [a tunnel](linux.md#use-it-from-your-own-computer) |

## Has it arrived?

**API**, **Seen in the last hour** lists every program that has asked, also the ones that were refused, with the reason and the key that solves it.

| It says | What to do |
|---|---|
| Nothing at all | The program does not reach the server. Compare the base URL, look whether the program wants `/v1` at the end, and see [the port](network.md#the-port) |
| Sends no API key, or a wrong one | Copy the key into the program |
| 40,112 tokens, but the context length is 32,768 | Set a larger [Context length](settings.md#context-length) |
| The website may not use this server | [Allow it](network.md#websites) |
| The request holds an image, but Vision is off | Turn on [Vision](settings.md#vision) |
| 64 requests were queued already | Raise [Parallel requests](settings.md#parallel-requests) or the queue |
| Something speaks https here | The address begins with `http`, not `https` |

What a program can ask for in detail: [API reference](api.md).
