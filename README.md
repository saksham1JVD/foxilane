# Foxilane

A stdlib-only multi-model Python coding-agent harness for local **GGUF** models (such as
**Qwen4-35B-A3B**) running on a tuned local **llama.cpp** Vulkan server — with a clean
ANSI terminal UI, a built-in local browser chat (`foxilane web`), interactive model
switching, and `llama.cpp`-style owned process lifecycle so loaded models never linger
in RAM.

**Website:** https://saksham1jvd.github.io/foxilane/

> Previously named `qwen4-harness`. The `qwen4` command launcher is kept as a
> compatibility alias alongside `foxilane`.

It is tuned for the machine it was developed on — an Intel Core Ultra 5 125H with an
Intel Arc iGPU and 24 GB of shared RAM — where the model is the TableFree
`wolle-one-checkpoint-Q3_K_XL` GGUF (about 15.5 GB) served by llama.cpp build `b13722`.
Every backend flag is still configurable, and Foxilane itself only uses the Python
3.11+ standard library.

## What it does

- **Two-mode `llama.cpp`-style backend** — by default (`foxilane`, `foxilane run`,
  `foxilane web`), `llama-server` runs as an **owned** child bound with Linux
  `PR_SET_PDEATHSIG=SIGTERM` so even a crash, closed terminal, or `kill -9` frees all
  ~15.5 GB of RAM immediately. Or run `foxilane server` (foreground) / `foxilane backend start`
  (detached) and clients attach to it automatically without stopping it on exit.
- **Built-in local browser chat (`foxilane web`)** — stdlib-only web UI on
  `http://127.0.0.1:4173` with streaming responses, collapsible thinking, tool cards,
  interactive `ask` approvals, Stop cancellation, collapsible sidebar, model switcher,
  session history, and CSRF/Origin guards.
- **Multi-model discovery & picker (`foxilane models`)** — finds local `.gguf` checkpoints
  across Hugging Face cache, `~/models`, `~/ai-models`, and `~/.lmstudio/models`, sums
  split shards, detects MTP support, and prompts on first launch.
- **Styled stdlib terminal UI** — rounded status banner, live prefill spinner, dimmed
  italic thinking block, streaming markdown, aligned tool cards, and word-wrapped
  tables (respects `NO_COLOR` and non-TTY piping).
- **Streaming agent loop** — OpenAI-compatible SSE client that assembles reasoning,
  answer content and streamed tool calls, with instant `Ctrl+C` turn cancellation.
- **Seven local tools** — `run_shell`, `read_file`, `write_file`, `edit_file`,
  `find_files`, `grep`, and `web_fetch`, with bounded outputs and approval policies.
- **Persistent sessions** — resume by ID or `latest`; atomic JSON writes with private
  permissions; deterministic, atom-aware context compaction.
- **Qwen4-specific sampling** — `"auto"` follows the model's recommended thinking and
  non-thinking settings, and template kwargs always satisfy the Qwen4 chat template.
- **Diagnostics and measurement** — `doctor`, `status`, and live chat-endpoint
  `bench` commands, plus a 135-test stdlib `unittest` suite.

## Quick start

```bash
# interactive REPL in the current directory (owned child; unloads on exit/crash/kill -9)
foxilane

# local browser chat UI on http://127.0.0.1:4173 (loads model on demand)
foxilane web

# one-shot prompt (auto-unloads unless attached to a running foxilane server)
foxilane run "Summarize the repository layout and how tests are run"

# pick reasoning effort or approval mode for one invocation
foxilane run --effort off "Count from 1 to 20"
foxilane run --approval ask "Add a README section and run the tests"

# resume the most recent session for this directory
foxilane run -c "Now run the new tests and fix any failures"

# explicit server mode (clients attach automatically and leave it running)
foxilane server              # foreground (Ctrl+C stops & frees RAM)
foxilane backend start       # detached background server
foxilane backend status
foxilane backend logs -n 80
foxilane backend stop
```

The launcher is installed at `~/.local/bin/foxilane` (with `~/.local/bin/qwen4` kept as
a compatibility alias). `python3 -m foxilane` works from the repository too.

The first backend start takes roughly a minute on this machine while the 15.5 GB model
loads. Pressing `Ctrl+C` once during a turn cancels the generation; at the prompt,
pressing `Ctrl+C` twice within 3 seconds (or typing `/exit`) exits and frees system RAM.

## Commands

### Agent

```
foxilane [run] [options] [prompt...]  run one prompt (or read stdin); streams answer to stdout
foxilane chat [options]               interactive REPL (default with no arguments on a TTY)
```

Options:

| Option | Meaning |
| --- | --- |
| `-C`, `--cwd PATH` | Working directory for tools (default: cwd, or the resumed session's cwd) |
| `-s`, `--session ID` | Resume by full ID, unique ID prefix, or `latest` |
| `-c`, `--continue` | Resume the latest session for the chosen working directory |
| `--effort {off,low,high,xhigh}` | Reasoning effort override for this run |
| `--approval {auto,ask,never}` | Approval policy override for this run |
| `--max-tokens N` | Maximum tokens generated per model call |
| `--show-reasoning` / `--no-show-reasoning` | Show/hide thinking on stderr when interactive |
| `--keep-backend` | Keep `llama-server` loaded in RAM after exiting |
| `-v`, `--verbose` | Show more tool output |
| `-q`, `--quiet` | Hide info notices and per-step stats |

REPL slash commands: `/help`, `/new [title]`, `/resume <id|latest>`, `/sessions`,
`/compact [target_tokens]`, `/status`, `/tools`, `/effort [level]`,
`/approval [mode]`, `/verbose [on|off]`, `/title [text]`, `/exit` (`/quit`).

### Backend

```
foxilane backend start        start if needed and wait for /health
foxilane backend stop         stop the managed server (restores optional power profile)
foxilane backend restart      stop + start (reloads the model)
foxilane backend status [--json]
foxilane backend logs [-n N] [-f]
```

The server listens on `127.0.0.1:18080` by default and requires the generated key from
`~/.local/state/foxilane/api_key`. `foxilane backend status` never prints the key.

### Config, sessions, diagnostics, benchmarks

```
foxilane config path | init [--force] | show | edit | summary
foxilane sessions path | list [--json] | show ID [--json] [--full] | rm ID [--yes]
foxilane status [--json]
foxilane doctor [--json]
foxilane bench [--runs N] [--workloads prefill,decode,code,toolcall,reasoning]
               [--output PATH] [--no-save] [--json] [-q]
foxilane --version
```

`bench` drives the real `/v1/chat/completions` endpoint with `cache_prompt=false` and
`temperature=0`, so it includes the Qwen4 chat template, tool schemas, and MTP
speculative decoding. Results are saved as JSON under
`~/.local/share/foxilane/benchmarks/` unless `--no-save` is passed.

## Configuration

`foxilane config init` writes a commented `~/.config/foxilane/config.toml`; partial files
are merged over built-in defaults. `foxilane config edit` opens it in `$VISUAL`/`$EDITOR` and
validates it afterwards.

### `[backend]` defaults

| Key | Default | Notes |
| --- | --- | --- |
| `binary` | `~/opt/llama.cpp-b13722/llama-b13722/llama-server` | Override with `FOXILANE_LLAMA_SERVER` (or `QWEN4_LLAMA_SERVER`) |
| `model` | discovered TableFree `wolle-one-checkpoint-Q3_K_XL.gguf` | Override with `FOXILANE_MODEL` (or `QWEN4_MODEL`) |
| `alias` | `"qwen4"` | Model name sent to `llama-server` |
| `host`, `port` | `"127.0.0.1"`, `18080` | Server is protected by an API key file |
| `gpu_layers` | `99` | Full Vulkan offload |
| `ctx_size` | `32768` | q8_0 KV cache; 16384 is a lighter fallback |
| `parallel` | `1` | One slot; one agent session at a time |
| `threads` | `4` | Leaves CPU headroom for the iGPU and desktop |
| `batch_size`, `ubatch_size` | `1024`, `512` | Balanced with `GGML_VK_SERIALIZE_SUBMISSIONS=1`; see `PERFORMANCE.md` |
| `flash_attn` | `"on"` | |
| `cache_type_k`, `cache_type_v` | `"q8_0"`, `"q8_0"` | Quantized KV cache |
| `load_mode` | `"mmap"` | |
| `spec_type` | `"draft-mtp"` | Built-in MTP speculative decoding; `"none"` disables it |
| `spec_draft_n_max` | `2` | Try `1` or `3`; `2` is the default |
| `spec_draft_p_min`, `spec_draft_sampling` | `0.0`, `"greedy"` | |
| `mmproj` | `""` | Optional multimodal projector; not needed for text tasks |
| `extra_args` | `[]` | Appended verbatim to the server command |
| `env` | `{"GGML_VK_SERIALIZE_SUBMISSIONS": "1"}` | Prevents i915 20s-watchdog hangs; setting `[backend].env` replaces this table completely |
| `startup_timeout` | `180` | Seconds to wait for `/health` |
| `manage_power_profile`, `power_profile` | `false`, `"performance"` | Optional opt-in; restores the previous profile on stop |

### `[chat]` defaults

| Key | Default | Notes |
| --- | --- | --- |
| `effort` | `"low"` | `off`, `low`, `high`, `xhigh` |
| `max_tokens` | `4096` | Clamped to leave room in the context window |
| `request_timeout` | `900` | Seconds for the first streamed token (slow iGPU prefills) |
| `auto_compact` | `true` | Compact before a request when over the soft target |
| `compact_at` | `0.72` | Fraction of `ctx_size` that triggers compaction |
| `compact_keep_atoms` | `6` | Recent atoms preserved while trimming inside the current turn |
| `show_reasoning` | `true` | Shown dimmed on stderr in interactive mode |
| `max_tool_steps` | `40` | Model calls per user prompt before stopping |
| `system_prompt` | `""` | Additional instructions appended to the built-in system prompt |
| `temperature`, `top_p`, `presence_penalty` | `"auto"` | Qwen4 recommended values selected by effort |
| `top_k`, `min_p` | `20`, `0.0` | |

`"auto"` sampling resolves per effort:

- Thinking (`low`/`high`/`xhigh`): `temperature=1.0`, `top_p=0.95`, `presence_penalty=0.0`
- Non-thinking (`off`): `temperature=0.7`, `top_p=0.80`, `presence_penalty=1.5`

`preserve_thinking` is always sent as `false`; reasoning from old turns is not resent,
while thinking for the current turn remains visible in the `reasoning_content` stream.

### `[tools]` defaults

| Key | Default | Notes |
| --- | --- | --- |
| `approval` | `"auto"` | `auto`: run freely; `ask`: confirm mutations; `never`: block mutations |
| `shell_timeout` | `120` | Default seconds for `run_shell` (capped at 600) |
| `max_output_chars` | `8000` | Per-tool-result cap sent to the model (middle-truncated) |

Mutating tools are `run_shell`, `write_file`, and `edit_file`. Read-only tools are always
allowed. `ask` prompts on stderr and denies non-interactive stdin; `never` blocks mutations
and tells the model to continue read-only.

## Sessions and compaction

Sessions are saved under `~/.local/share/foxilane/sessions/<id>.json` with mode `0600`
and atomic replacement. They record the working directory, title, messages, compaction
summary, compaction count, and cumulative stats.

When a prompt approaches the soft target (`compact_at * ctx_size`), compaction runs
deterministically: it drops complete oldest conversation atoms, keeping a tool-calling
assistant message together with all of its tool responses, and folds short summaries of
dropped user requests, tool actions, and tool errors into the system prompt. The current
user request and minimum recent context are never dropped. If llama-server still reports
a context-length error, the agent compacts more aggressively and retries (up to two times).

## Files and state

| Path | Purpose |
| --- | --- |
| `~/.config/foxilane/config.toml` | Configuration |
| `~/.local/state/foxilane/backend.json` | Managed server state (contains key; mode 0600) |
| `~/.local/state/foxilane/api_key` | llama-server API key file (mode 0600) |
| `~/.local/state/foxilane/logs/llama-server.log` | Server log |
| `~/.local/share/foxilane/sessions/` | Saved sessions |
| `~/.local/share/foxilane/benchmarks/` | Benchmark JSON results |

Source layout:

```
bin/foxilane                  primary launcher (repo-checkout aware)
bin/qwen4                     compatibility alias -> foxilane
docs/                         static Foxilane website (GitHub Pages ready)
foxilane/
  cli.py                      commands, REPL, server/owned lifecycle, doctor, status, bench CLI
  web.py                      stdlib local browser chat server (SSE, CSRF, owner thread)
  web_assets/                 browser chat UI (index.html, web.css, web.js)
  agent.py                    tool-calling loop, sampling, payloads, compaction integration
  client.py                   SSE parser/accumulator, cancellation, chat client, token counting
  backend.py                  PR_SET_PDEATHSIG owned & detached llama-server lifecycle
  tools.py                    tool schemas and stdlib implementations
  compaction.py               deterministic atom-aware compaction
  models.py                   local GGUF discovery, split-shard sizing & MTP detection
  config.py                   defaults, TOML rendering/loading/validation
  session.py                  JSON session store
  ui.py                       ANSI theme, rounded boxes, spinner, streaming markdown
  bench.py                    live benchmark workloads and report
tests/                        unittest suite (135 tests)
```

## Development and tests

```bash
python3 -m unittest discover -s tests -v
```

The suite is offline: it uses stdlib fake HTTP/SSE servers and scripted model clients.
Live checks are done with `foxilane doctor`, `foxilane backend start`, `foxilane run ...`, and
`foxilane bench ...`.

## Performance and hardware caveats

See [PERFORMANCE.md](PERFORMANCE.md) for measured throughput, startup time, memory use,
MTP acceptance, benchmark methodology, and the stability caveats on this shared iGPU.
Two practical notes:

- The desktop (Hyprland, browser) shares this GPU and RAM; run-to-run speed varies a lot.
  Close heavy apps for serious measurements, but expect some noise regardless.
- Default async Vulkan queueing on the Linux `i915` driver can hit the kernel's 20 s
  request watchdog (`Fence expiration time out` -> `context reset due to GPU hang` ->
  `ggml_vulkan: device lost on Vulkan0`; upstream `ggml-org/llama.cpp#32370`). The default
  configuration sets `GGML_VK_SERIALIZE_SUBMISSIONS = "1"` under `[backend].env`, which
  eliminated fence expirations and hangs in live testing while keeping `batch=1024/ubatch=512`.
  Because `/health` continues returning `ok` after a GPU context reset, `backend status`,
  `doctor`, and `ensure_ready` also scan the current run's server log for device loss and
  flag or replace the dead process; HTTP 500 compute errors print a restart hint.
