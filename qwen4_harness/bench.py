"""Repeatable micro-benchmarks against a running llama-server.

Unlike llama-bench, these numbers come from the real OpenAI-compatible chat
endpoint the agent uses, including the Qwen4 chat template, tool schemas and
MTP speculative decoding. They are meant for A/B comparisons on one machine,
not as universal speed claims.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .agent import effort_kwargs, resolve_sampling
from .client import LlamaClient
from .errors import ClientError
from .tools import TOOL_SPECS

WORKLOAD_NAMES = ("prefill", "decode", "code", "toolcall", "reasoning")

_PREFILL_PARAGRAPH = (
    "In a distributed system, reliable message passing requires careful handling of retries, "
    "ordering, idempotency, backpressure, and partial failure. A queue consumer should record "
    "progress only after side effects are committed, and producers should attach stable keys so "
    "duplicate deliveries can be detected. Observability matters too: metrics, structured logs, "
    "and traces turn vague latency complaints into measurable bottlenecks. "
)

_EXPLAIN_PROMPT = (
    "Explain in two short paragraphs why an HTTP PUT request is expected to be idempotent "
    "while POST is usually not. Keep it under 120 words."
)
_CODE_PROMPT = (
    "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals, "
    "uses type hints, and includes a brief docstring. Output only code."
)
_COUNT_PROMPT = "Count from 1 to 80, separated by single spaces. Output only the numbers."
_TOOL_PROMPT = (
    "Use the write_file tool to write the exact text 'benchmark ok' to "
    "/tmp/opencode/qwen4-bench-out.txt. Do not explain."
)

_WRITE_FILE_TOOL = next(t for t in TOOL_SPECS if t["function"]["name"] == "write_file")


def _base_payload(
    cfg: dict[str, Any], effort: str, messages: list[dict[str, Any]], max_tokens: int
) -> dict[str, Any]:
    sampling = resolve_sampling(cfg["chat"], effort)
    # Deterministic benchmarking: keep recommended top_k/min_p but remove
    # temperature and presence-penalty randomness.
    payload: dict[str, Any] = {
        "model": str(cfg["backend"].get("alias") or "qwen4"),
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
        "cache_prompt": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": int(sampling.get("top_k", 20)),
        "min_p": float(sampling.get("min_p", 0.0)),
        "presence_penalty": 0.0,
        "chat_template_kwargs": effort_kwargs(effort),
    }
    return payload


def workload_payloads(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    prefill_text = (_PREFILL_PARAGRAPH * 20).strip()
    payloads = {
        "prefill": _base_payload(
            cfg,
            "off",
            [{"role": "user", "content": prefill_text}],
            1,
        ),
        "decode": _base_payload(
            cfg,
            "off",
            [{"role": "user", "content": _COUNT_PROMPT}],
            80,
        ),
        "code": _base_payload(
            cfg,
            "off",
            [{"role": "user", "content": _CODE_PROMPT}],
            220,
        ),
        "toolcall": _base_payload(
            cfg,
            "off",
            [{"role": "user", "content": _TOOL_PROMPT}],
            160,
        ),
        "reasoning": _base_payload(
            cfg,
            "low",
            [{"role": "user", "content": _EXPLAIN_PROMPT}],
            320,
        ),
    }
    payloads["toolcall"]["tools"] = [_WRITE_FILE_TOOL]
    payloads["toolcall"]["tool_choice"] = "auto"
    return payloads


def _power_profile() -> str:
    tool = shutil.which("powerprofilesctl")
    if not tool:
        return ""
    try:
        out = subprocess.run([tool, "get"], capture_output=True, text=True, timeout=3)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _workload_record(resp: dict[str, Any], elapsed: float, cfg: dict[str, Any]) -> dict[str, Any]:
    timings = resp.get("timings") if isinstance(resp.get("timings"), dict) else {}
    usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
    choices = resp.get("choices") if isinstance(resp.get("choices"), list) else []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    content = message.get("content") if isinstance(message.get("content"), str) else ""
    reasoning = (
        message.get("reasoning_content")
        if isinstance(message.get("reasoning_content"), str)
        else ""
    )
    return {
        "elapsed_s": round(elapsed, 3),
        "prompt_n": timings.get("prompt_n"),
        "cache_n": timings.get("cache_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
        "usage_prompt_tokens": usage.get("prompt_tokens"),
        "usage_completion_tokens": usage.get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
        "tool_calls": len(tool_calls),
        "tool_names": [
            str((tc.get("function") or {}).get("name") or "")
            for tc in tool_calls
            if isinstance(tc, dict)
        ],
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
    }


def run_benchmark(
    cfg: dict[str, Any],
    client: LlamaClient,
    state: dict[str, Any] | None = None,
    runs: int = 1,
    workloads: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    names = list(workloads or WORKLOAD_NAMES)
    unknown = [n for n in names if n not in WORKLOAD_NAMES]
    if unknown:
        raise ClientError(f"Unknown benchmark workload(s): {', '.join(unknown)}")
    runs = max(1, int(runs))
    payloads = workload_payloads(cfg)
    results: dict[str, list[dict[str, Any]]] = {n: [] for n in names}
    errors: list[dict[str, str]] = []
    for run_idx in range(1, runs + 1):
        for name in names:
            if progress:
                progress(f"benchmark {name} run {run_idx}/{runs} ...")
            payload = dict(payloads[name])
            t0 = time.monotonic()
            try:
                resp = client.complete(payload)
            except Exception as exc:  # keep other workloads running
                errors.append({"workload": name, "run": str(run_idx), "error": str(exc)})
                if progress:
                    progress(f"  failed: {exc}")
                continue
            elapsed = time.monotonic() - t0
            results[name].append(_workload_record(resp, elapsed, cfg))

    safe_state = {}
    if isinstance(state, dict):
        for key in (
            "pid",
            "alias",
            "model",
            "ctx_size",
            "parallel",
            "spec_type",
            "spec_draft_n_max",
            "config_summary",
        ):
            if key in state:
                safe_state[key] = state[key]
    meta = {
        "created_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "harness": "qwen4-harness",
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "power_profile": _power_profile(),
        "backend": safe_state,
        "chat": {
            "effort_default": cfg["chat"].get("effort"),
            "max_tokens": cfg["chat"].get("max_tokens"),
            "compact_at": cfg["chat"].get("compact_at"),
            "temperature": cfg["chat"].get("temperature"),
            "top_p": cfg["chat"].get("top_p"),
            "top_k": cfg["chat"].get("top_k"),
            "min_p": cfg["chat"].get("min_p"),
            "presence_penalty": cfg["chat"].get("presence_penalty"),
        },
        "runs": runs,
        "workloads_requested": names,
        "note": (
            "Measured through /v1/chat/completions with cache_prompt=false, temperature=0 "
            "and the Qwen4 chat template; desktop GPU load causes run-to-run variance."
        ),
    }
    return {"metadata": meta, "results": results, "errors": errors}


def _mean(values: list[float]) -> float | None:
    vals = [float(v) for v in values if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def _fmt_range(values: list[float], digits: int = 1) -> str:
    vals = [float(v) for v in values if isinstance(v, (int, float))]
    if not vals:
        return "-"
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ({min(vals):.{digits}f}-{max(vals):.{digits}f})"


def render_bench_report(result: dict[str, Any]) -> str:
    meta = result.get("metadata", {})
    backend = meta.get("backend", {})
    lines: list[str] = []
    lines.append("qwen4-harness benchmark")
    lines.append(
        f"model={backend.get('model', '?')}  ctx={backend.get('ctx_size', '?')}  "
        f"spec={backend.get('spec_type', '?')}/n={backend.get('spec_draft_n_max', '?')}  "
        f"power={meta.get('power_profile') or '?'}  runs={meta.get('runs', 1)}"
    )
    header = (
        f"{'workload':<10} {'runs':>4}  {'prompt':>7}  {'prefill t/s':>14}  "
        f"{'decode t/s':>16}  {'out tok':>7}  {'MTP accept':>11}  {'wall s':>7}  notes"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for name, rows in result.get("results", {}).items():
        if not rows:
            lines.append(f"{name:<10} {'0':>4}  (no successful runs)")
            continue
        prompt_n = _mean([r.get("prompt_n") for r in rows]) or 0
        prefill_vals = [r.get("prompt_per_second") for r in rows if isinstance(r.get("prompt_per_second"), (int, float))]
        decode_vals = [r.get("predicted_per_second") for r in rows if isinstance(r.get("predicted_per_second"), (int, float))]
        out_tok = _mean([r.get("predicted_n") for r in rows]) or 0
        wall = _mean([r.get("elapsed_s") for r in rows]) or 0
        draft_total = sum(int(r.get("draft_n") or 0) for r in rows)
        accepted_total = sum(int(r.get("draft_n_accepted") or 0) for r in rows)
        mtp = f"{accepted_total / draft_total * 100:.0f}% ({accepted_total}/{draft_total})" if draft_total else "-"
        notes: list[str] = []
        finishes = sorted({str(r.get("finish_reason")) for r in rows if r.get("finish_reason")})
        if finishes:
            notes.append("finish=" + ",".join(finishes))
        if name == "toolcall":
            got = sum(1 for r in rows if int(r.get("tool_calls") or 0) >= 1)
            names = sorted({n for r in rows for n in (r.get("tool_names") or []) if n})
            notes.append(f"tool_calls={got}/{len(rows)}" + (f" ({','.join(names)})" if names else ""))
        if name == "reasoning":
            with_reasoning = sum(1 for r in rows if int(r.get("reasoning_chars") or 0) > 0)
            notes.append(f"reasoning_field={with_reasoning}/{len(rows)}")
        lines.append(
            f"{name:<10} {len(rows):>4}  {prompt_n:>7.0f}  {_fmt_range(prefill_vals, 1):>14}  "
            f"{_fmt_range(decode_vals, 2):>16}  {out_tok:>7.0f}  {mtp:>11}  {wall:>7.2f}  {'; '.join(notes)}"
        )
    if result.get("errors"):
        lines.append("")
        lines.append("errors:")
        for err in result["errors"]:
            lines.append(f"  - {err.get('workload')} run {err.get('run')}: {err.get('error')}")
    lines.append("")
    lines.append(meta.get("note", ""))
    return "\n".join(lines).rstrip() + "\n"


def save_bench_result(result: dict[str, Any], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
