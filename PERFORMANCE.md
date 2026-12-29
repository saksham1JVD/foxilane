# Performance and Stability Notes

All numbers below were measured on the development laptop under real desktop load
(Hyprland, browser tabs, background services sharing the Intel Arc iGPU and RAM).
Treat them as realistic working ranges with caveats, not isolated peak benchmarks.

## Hardware and Software

- **Laptop:** HP Laptop 15-hr1xxx
- **CPU:** Intel Core Ultra 5 125H (18 logical CPUs)
- **GPU:** Intel(R) Graphics (MTL) iGPU, Mesa `26.3.1-arch1.3` (ANV), Vulkan `1.4.363`, `i915` driver
- **Memory:** `22.9 GiB` usable RAM (`23436 MiB`), `8 GiB` zram swap
- **OS / Kernel:** Linux `7.3.10-6-omarchy` (x86_64)
- **Model:** TableFree `wolle-one-checkpoint-Q3_K_XL.gguf` (`14.46 GiB` / ~15.52 GB, `qwen4exp 35B.A3B Q3_K - Medium`, 35.88 B params, built-in MTP head)
- **Backend:** llama.cpp nightly `b13722` (`1.2.0-dev`, commit `358311e5f`), Vulkan build at `~/opt/llama.cpp-b13722/llama-b13722/llama-server`

## Practical Expectations

With the default config (`ctx=32768`, `parallel=1`, `threads=4`, `batch=1024`, `ubatch=512`,
`q8_0/q8_0` KV, `flash_attn=on`, `spec_type=draft-mtp`, `spec_draft_n_max=2`,
`GGML_VK_SERIALIZE_SUBMISSIONS=1`):

| Metric | Observed range | Notes |
| --- | --- | --- |
| Cold backend startup | `55–95 s` | Measured `60.1 s`, `62.3 s`, `77.2 s`, `86.8 s` across `foxilane backend start` runs |
| Available RAM after load | `1.3–3.3 GiB` | With desktop apps open; zram swap used `~1.0–1.2 GiB` |
| Live prompt prefill (`SERIALIZE_SUBMISSIONS=1`) | `~24–28 tok/s` | 1375-tok fresh prompt: `28.4 tok/s`; 702-tok follow-up: `23.6 tok/s` |
| Live decode (`MTP n=2`, `effort=off`) | `~4.4–5.2 tok/s` | Up to `~6–10 tok/s` on favorable short bursts in A/B runs |
| Live decode (`MTP n=2`, `effort=low`) | `~3.3–6.3 tok/s` | Lower MTP acceptance on free-form reasoning (`42%–67%`) |
| Short cached follow-up prompt | `~4.6–8.0 tok/s` | Small prompt batches (15–87 new tokens) are dominated by fixed overhead |
| Typical 4-step coding task | `~4 min` | `read_file` x2 -> `edit_file` -> `run_shell` tests -> summary (687 out tok, 6434/8629 prompt tok cached) |

Prompt caching works well in multi-step tool loops: in the live coding task below, only
the initial prompt (1375 tokens) paid the full prefill cost (~48 s); subsequent tool
rounds reused 1444–2532 cached KV tokens.

## Stability Root Cause: i915 20 s Request Watchdog

Without submission serialization, the `i915` kernel driver's default 20 s request watchdog
(`request_timeout_ms=20000`, upstream `ggml-org/llama.cpp#32370`) cancels queued Vulkan
submissions whenever total queued GPU work exceeds 20 seconds:

1. Kernel logs `Fence expiration time out i915-0000:00:02.0:llama-server[PID]:...!`.
2. Repeated expirations escalate to `i915 ... context reset due to GPU hang`.
3. `llama-server` logs `ggml_vulkan: device lost on Vulkan0` and returns HTTP 500
   (`Compute error.` / `failed to process speculative batch`) on all subsequent requests.
4. `/health` continues returning `{"status": "ok"}`, masking the failure from simple health checks.

Observed stability runs:

| Backend config | Result | Kernel journal (`i915` watchdog) |
| --- | --- | --- |
| `b=2048, ub=1024`, async default (PID `175506`) | Hung during live `prefill` benchmark | Fence expirations + context reset at `01:31:38` |
| `ub=2048` (`llama-bench`, PID `143741`) | Hung before `tg64` | Fence expirations + context reset at `01:03:43` |
| `b=1024, ub=512`, async default (PID `189389`) | Survived `bench-20261227-014027.json`, then hung on a 1356-tok `qwen4 run` prompt | 7 expirations at `01:38:08`; 6 expirations + context reset at `01:42:00` |
| `b=512, ub=256`, `GGML_VK_DISABLE_ASYNC=1` (PID `206502`) | Passed `qwen4 run` (`17*23` via `run_shell` -> `391` in `2m04s`), but prefill dropped to `12.3 tok/s` | `0` expirations, `0` context resets |
| **`b=1024, ub=512`, `GGML_VK_SERIALIZE_SUBMISSIONS=1` (PID `216449`)** | **Default.** Passed 4-step coding task in `4m06s` (prefill `28.4 tok/s`, decode `4.35–5.23 tok/s`) over 12 min uptime | **`0` expirations, `0` context resets** |

`GGML_VK_SERIALIZE_SUBMISSIONS=1` is therefore set by default in `[backend].env`.
`load_config()` treats a user-supplied `[backend].env` table as a full replacement, so you
can override or clear it (`env = {}`) if you switch to the `xe` driver or disable the
kernel watchdog.

The harness also compensates if a hang ever happens anyway:
- `BackendManager._log_device_lost()` scans the current server run's log slice so
  `foxilane backend status`, `foxilane doctor`, and `ensure_ready()` detect lost Vulkan contexts
  and restart automatically.
- `LlamaClient` recognizes HTTP 500 `Compute error.` / `device lost` /
  `failed to process speculative batch` and prints a `foxilane backend restart` hint.

## Live Autonomous Coding Task (Default Config)

Session `20261227-015155-8b9a` (`b=1024/ub=512`, `GGML_VK_SERIALIZE_SUBMISSIONS=1`,
`effort=off`, `approval=auto`, `ctx=32768`, `draft-mtp/n=2`).

Prompt: read `inventory.py` and `test_inventory.py`, fix `inventory.py` so all tests pass,
run `python3 -m unittest -v`, and summarize the change.

| Step | New prompt tok | Cached tok | Prompt tok/s | Out tok | Decode tok/s | MTP accept | Step wall | Tool(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1375 | 0 | 28.4 | 69 | 5.23 | 94% (45/48) | 1m01s | `read_file` x2 |
| 2 | 702 | 1444 | 23.6 | 313 | 4.35 | 86% (197/230) | 1m41s | `edit_file` |
| 3 | 31 | 2458 | 7.8 | 44 | 4.73 | 93% (28/30) | 13.1s | `run_shell` (`unittest`) |
| 4 | 87 | 2532 | 7.6 | 261 | 4.46 | 75% (156/208) | 1m09s | (final answer) |

Outcome: exit code `0`, wall `4m06s`, 3/3 unit tests passed. The model fixed both the
quantity-weighted average price in `add_item` and replaced the arbitrary `+ 0.004` offset
in `total_value` with `+ 1e-9`.

## `foxilane bench` Live Run (Pre-Serialization Baseline)

Saved under `benchmarks/bench-20261227-014027.json` (from the pre-rename `qwen4-harness` run)
(`ctx=32768`, `b=1024/ub=512`, `draft-mtp/n=2`, `power=performance`, `runs=1`,
`cache_prompt=false`, `temperature=0`, **without** `GGML_VK_SERIALIZE_SUBMISSIONS=1`;
7 fence expirations were logged during this run):

| Workload | Prompt tok | Prefill tok/s | Out tok | Decode tok/s | MTP accept | Wall s | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `prefill` | 1543 | 23.8 | 1 | - | - | 64.78 | `finish=length` |
| `decode` | 42 | 6.8 | 80 | 5.09 | 100% (52/52) | 22.45 | `finish=length` |
| `code` | 53 | 8.6 | 139 | 4.97 | 89% (89/100) | 35.00 | `finish=stop` |
| `toolcall` | 243 | 13.1 | 48 | 5.15 | 100% (32/32) | 28.09 | `write_file` called |
| `reasoning` | 55 | 7.4 | 145 | 3.34 | 42% (66/156) | 50.85 | `reasoning_field=1/1` |

Because this run pre-dates `GGML_VK_SERIALIZE_SUBMISSIONS=1` and ran on a single pass, a
multi-run `qwen4 bench --runs 2` should be re-recorded on AC power when convenient.

## Earlier `llama-bench` & MTP A/B Data

All `llama-bench` runs used `b13722`, `ngl=99`, `fa=1`, and `q8_0/q8_0` KV unless noted.
These ran without `GGML_VK_SERIALIZE_SUBMISSIONS=1`, so absolute numbers reflect raw
kernel speed plus desktop/thermal noise.

### `llama-bench` micro-batch / thread / KV sweeps

| Config | `pp512` (tok/s) | `pp2048` (tok/s) | `tg64` (tok/s) |
| --- | ---: | ---: | ---: |
| `ub=1024, t=8, q8_0` | 87.50 ± 7.38 | 70.65 ± 2.27 | 7.98 ± 0.05 |
| `ub=2048, q8_0` | 94.67 ± 2.32 | 176.06 ± 108.35 | hung/reset |
| `ub=1024, t=1, q8_0` | 72.86 ± 18.42 | - | 8.71 ± 0.51 |
| `ub=1024, t=2, q8_0` | 60.51 ± 0.62 | - | 8.08 ± 0.25 |
| `ub=1024, t=3, q8_0` | 55.44 ± 3.51 | - | 7.72 ± 0.56 |
| `ub=1024, t=4, q8_0` | 57.11 ± 1.00 | - | 8.31 ± 0.01 |
| `ub=1024, t=6, q8_0` | 57.86 ± 0.11 | - | 8.99 ± 0.02 |
| `t=4, q8_0` (default ub) | 71.89 ± 14.85 | - | 9.06 ± 0.19 |
| `t=8, q8_0` (default ub) | 60.92 ± 0.06 | - | 8.08 ± 0.04 |
| `t=14, q8_0` (default ub) | 62.19 ± 0.01 | - | 8.17 ± 0.15 |
| `ub=1024, f16 KV` | 69.02 ± 2.57 | 74.66 ± 3.07 | 8.67 ± 0.20 |

`q8_0/q8_0` KV is kept because it reduces shared-RAM pressure on this 24 GB machine with
little speed difference vs `f16`. `threads=4` leaves CPU headroom for the iGPU and desktop.

### MTP speculative decoding A/B (live server, pre-serialization)

Decode throughput (tok/s) and draft acceptance rate:

| Run | Mode | `count` (110 tok) | `code` (80/160 tok) | `explain` (80/160 tok) | `toolcall` (27 tok) |
| --- | --- | ---: | ---: | ---: | ---: |
| Long | `none` | 2.98 | 5.51 | 2.87 | 2.65 |
| Long | `draft-mtp / n=2` | 9.92 (100%) | 6.42 (79%) | 6.29 (52%) | 6.37 (80%) |
| Quick | `none` | 3.64 | 6.86 | 5.38 | 3.37 |
| Quick | `draft-mtp / n=2` | 5.62 (100%) | 8.26 (75%) | 7.23 (67%) | 4.53 (80%) |
| Quick | `draft-mtp / n=1` | 9.00 (100%) | 6.95 (77%) | 4.45 (70%) | 8.77 (93%) |
| Quick | `draft-mtp / n=3` | 5.94 (100%) | 8.85 (61%) | 5.42 (51%) | 5.13 (75%) |

`draft-mtp` with `n=2` consistently outperformed `none` across all four workloads and
maintained high acceptance on structured output (`75%–100%` on code, tool calls, and
counting) without the lower acceptance / extra verification cost seen with `n=3` on prose.

## Thermal, Power, and Memory Caveats

- **PL4 power & thermal throttling:** RAPL limits reported `PL1=35 W` (max `28 W` spec) and
  `PL2=64 W`. Under sustained iGPU load, `throttle_reason_pl4=1` triggered frequently at
  package temperatures of `71–86 °C` (spikes to `98–100 °C`), causing GPU clocks to
  bounce between `800 MHz` and `2200 MHz`. Expect large variance even across back-to-back runs.
- **Desktop contention:** Hyprland, browsers, and other GPU processes share the iGPU and
  unified memory. Close heavy apps before loading the 15.5 GB model. Do not run a second
  `llama-server` concurrently (e.g. Hermes) — available RAM drops sharply and contention
  can trigger preemption timeouts.
- **Battery / power profile:** `powerprofilesctl` was `performance` during the `01:30–02:02`
  runs while ACPI `platform_profile` still read `balanced`, and the laptop was discharging.
  On `power-saver` / low battery, speeds drop further. `manage_power_profile` defaults to
  `false` so the harness does not silently alter laptop power policy.

## Pending Follow-Up Measurements (On AC Power)

These live checks were deferred because the laptop was discharging at `10%` battery with
only `3.1 GiB` RAM available (another `llama-server` from Hermes was running):

- Re-run `foxilane bench --runs 2` under `GGML_VK_SERIALIZE_SUBMISSIONS=1` on AC power to
  capture serialized multi-run ranges.
- Longer (10+ min) mixed-workload stability soak with `GGML_VK_SERIALIZE_SUBMISSIONS=1`
  to confirm zero fence expirations under heavier prefill bursts (`>=1500` tokens).
- Live CLI spot checks for `-c` session resume, `--effort low --show-reasoning`,
  `--approval never`, and interactive `/compact` (all already covered offline by the
  124-test unit suite).
