# Models and providers

A model is written `provider:model`. The provider says where requests go; the model name is passed
through unchanged.

```yaml
models:
  default: anthropic:claude-sonnet-5-5   # agent steps without a model use this
  fast: anthropic:claude-haiku-5-5       # steps can say  model: fast
  reviewer: openai:gpt-6-luna            # review checks use this alias when it exists
```

A step can also name a model directly: `model: lmstudio:qwen/qwen4-35b-a3b`.

## Built-in providers

| provider | endpoint | key |
|-|-|-|
| `anthropic` | Anthropic API | `ANTHROPIC_API_KEY` |
| `openai` | OpenAI API | `OPENAI_API_KEY` |
| `lmstudio` | `http://localhost:1234/v1` (`LMSTUDIO_BASE_URL`) | none |
| `ollama` | `http://localhost:11434/v1` (`OLLAMA_BASE_URL`) | none |
| `vllm` | `http://localhost:8000/v1` (`VLLM_BASE_URL`) | `VLLM_API_KEY` (optional) |
| `hf` | Hugging Face inference router | `HF_TOKEN` |

`openai:` uses the OpenAI Responses API; the other OpenAI-compatible providers use Chat Completions.

## How answers are constrained

Every agent answer is requested under the step's output type, compiled to a strict JSON schema:

- Anthropic and OpenAI accept tools and an output schema in the same request.
- OpenAI-compatible servers such as LM Studio, Ollama, vLLM and the Hugging Face router usually
  cannot do both at once. For them the agent first works with its tools, then gives its final answer
  in a separate request that has the schema and no tools.

In every case the answer is then parsed and validated. A mismatch goes back to the model, with each
problem listed, up to the step's `retries`.

## Choosing models in a pipeline

- Give bulk work (many parallel items, simple extraction) a small, fast model, and reasoning-heavy
  steps a larger one.
- Give reviewers a different model from the authors they review where you can, so a reviewer doesn't
  share its author's blind spots.
- To try a whole pipeline on a free local model, add `-m lmstudio:<model>` on the command line. It
  overrides every alias.
- LM Studio loads a model with a small context window unless told otherwise (8,192 tokens in
  current versions), and its parallel requests share that window. Agent steps with tools, an output
  schema and some reasoning need more. Load the model with a larger window, for example
  `lms load qwen/qwen4-35b-a3b -c 65536`, and check it with `lms ps`.

## Your own servers

Add OpenAI-compatible servers in `~/.config/orchestrator/providers.yaml`, or in the file named by the
`ORCHESTRATOR_PROVIDERS` environment variable. This file belongs to you, not to any pipeline, so
servers that only you or your lab can reach are listed there and never in a repository.

```yaml
gpu-server:
  base_url: http://gpu-server.example.edu:8000/v1
  api_key_env: GPU_SERVER_KEY     # optional: environment variable holding the key
  tools_with_schema: false        # the default for new servers (see above)
  headers: {X-Team: my-lab}       # optional: sent with every request
```

A pipeline can then use `gpu-server:<model name>`.

An entry named like a built-in provider changes only the settings it gives. For example, this bills
Hugging Face inference to an organization you belong to (your token needs inference permission for
that organization):

```yaml
hf:
  headers:
    X-HF-Bill-To: my-org
```

The settings are `kind` (`openai`, the default, or `anthropic`), `base_url`, `api_key_env`, `api_key`
(a fixed key for local servers that ignore it), `tools_with_schema`, `headers` and `images`. Any other
setting is reported as an error.

## Images

The `view_image` tool shows an image to the step's model, which must accept images. Without a
setting, Anthropic and OpenAI models do, LM Studio models do when LM Studio lists them as type `vlm`, and other
OpenAI-compatible models are assumed not to; a step whose model does not gets an error from the
tool. The `images` setting names models whose answer differs:

```yaml
gpu-server:
  base_url: http://gpu-server.example.edu:8000/v1
  images: {my-vision-model: true}
```

## Keys

Keys are read from the environment variables above when a provider is first used. On macOS you can
keep them in the keychain and export them from your shell profile, for example:

```bash
export HF_TOKEN=$(security find-generic-password -s huggingface-token -w 2>/dev/null)
```
