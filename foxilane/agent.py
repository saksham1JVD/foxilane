"""The autonomous tool-calling loop for foxilane."""

from __future__ import annotations

import copy
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .compaction import (
    compact_messages,
    estimate_messages_tokens,
    estimate_tokens_text,
)
from .errors import ClientError, ContextLengthError, HarnessError, SessionError
from .client import LlamaClient, StreamResult
from .session import SessionStore
from .tools import TOOL_SPECS, ToolOutcome, ToolRegistry
from .ui import ConsoleUI, NullUI

EFFORTS = ("off", "low", "high", "xhigh")
APPROVAL_MODES = ("auto", "ask", "never")


@dataclass
class PreparedContext:
    messages: list[dict[str, Any]]
    kwargs: dict[str, Any]
    prompt_tokens: int
    exact_tokens: bool
    target_tokens: int
    hard_limit_tokens: int
    max_tokens: int


@dataclass
class TurnResult:
    text: str = ""
    steps: int = 0
    tool_calls: int = 0
    stop_reason: str = "stop"
    completion_tokens: int = 0
    prompt_tokens: int = 0
    elapsed: float = 0.0
    max_tokens_effective: int = 0


def effort_kwargs(effort: str) -> dict[str, Any]:
    if effort not in EFFORTS:
        raise HarnessError(f"Unknown reasoning effort {effort!r}; choose from {', '.join(EFFORTS)}")
    thinking = effort != "off"
    return {
        "enable_thinking": thinking,
        "reasoning_effort": effort,
        "preserve_thinking": False,
    }


def resolve_sampling(chat_cfg: dict[str, Any], effort: str) -> dict[str, Any]:
    """Fill 'auto' sampling values with Qwen4's recommended settings."""
    thinking = effort != "off"
    defaults = {
        "temperature": 1.0 if thinking else 0.7,
        "top_p": 0.95 if thinking else 0.80,
        "presence_penalty": 0.0 if thinking else 1.5,
    }
    out: dict[str, Any] = {}
    for key, auto_value in defaults.items():
        val = chat_cfg.get(key, "auto")
        out[key] = float(auto_value if val == "auto" else val)
    out["top_k"] = int(chat_cfg.get("top_k", 20))
    out["min_p"] = float(chat_cfg.get("min_p", 0.0))
    return out


def parse_tool_arguments(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Parse tool arguments into a dict. Returns (args, error_message)."""
    if raw is None:
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    if not isinstance(raw, str):
        return None, "arguments must be a JSON object string"
    text = raw.strip()
    if not text:
        return {}, None
    # Tolerate markdown-fenced JSON just in case a model emits it.
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_-]*\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as first_exc:
        # Last-ditch: slice the outermost object braces.
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None, f"invalid JSON ({first_exc.msg}); arguments must be a JSON object"
        else:
            return None, f"invalid JSON ({first_exc.msg}); arguments must be a JSON object"
    if not isinstance(data, dict):
        return None, "arguments must be a JSON object (got " + type(data).__name__ + ")"
    return data, None


def build_system_prompt(cfg: dict[str, Any], cwd: str, compaction_note: str = "") -> str:
    cwd_display = os.path.abspath(os.path.expanduser(cwd))
    prompt = (
        "You are Foxilane, an autonomous coding agent powered by Qwen4 running on the user's machine through "
        "foxilane.\n\n"
        f"Working directory: {cwd_display}\n"
        "Environment: Linux with bash and standard developer tools. Relative paths are resolved "
        "against the working directory.\n\n"
        "How to work:\n"
        "- Inspect before changing: use find_files, grep, and read_file to understand the existing "
        "code and conventions.\n"
        "- Make focused changes that solve the user's request and match the surrounding style.\n"
        "- Use write_file for new files and edit_file for exact replacements. Read a file before "
        "editing it, and include enough context in old_string for a unique match.\n"
        "- Use run_shell for builds, tests, package commands, git, and anything without a dedicated "
        "tool. Prefer non-interactive commands. Avoid destructive commands and unnecessary network "
        "writes.\n"
        "- After changing code, verify your work with the most relevant tests or commands before "
        "claiming it works. Never invent command output or test results.\n"
        "- If a tool returns an error, read it carefully, adjust, and try a different approach.\n"
        "- If the request is ambiguous or blocked, make a reasonable assumption when safe and state "
        "it; otherwise explain the blocker briefly.\n\n"
        "Response style:\n"
        "- When tools are needed, call them directly instead of asking for permission in prose.\n"
        "- Keep the final answer concise and concrete: what changed, what was verified, and any "
        "remaining caveats. Mention relevant file paths.\n"
    )
    extra = str(cfg.get("chat", {}).get("system_prompt") or "").strip()
    if extra:
        prompt += "\nAdditional instructions:\n" + extra + "\n"
    if compaction_note:
        prompt += "\n" + compaction_note.strip() + "\n"
    return prompt


def _title_from_prompt(text: str, limit: int = 64) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) > limit:
        flat = flat[: limit - 1].rstrip() + "…"
    return flat


class Agent:
    def __init__(
        self,
        cfg: dict[str, Any],
        client: LlamaClient,
        store: SessionStore,
        session: dict[str, Any],
        ui: ConsoleUI | None = None,
        approval: str | None = None,
        effort: str | None = None,
        max_tokens: int | None = None,
        cwd_override: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.chat_cfg = cfg["chat"]
        self.backend_cfg = cfg["backend"]
        self.client = client
        self.store = store
        self.ui: ConsoleUI = ui or NullUI()
        mode = approval or cfg["tools"].get("approval", "auto")
        if mode not in APPROVAL_MODES:
            raise HarnessError(f"Unknown approval mode {mode!r}")
        self.effort_mode = effort or str(self.chat_cfg.get("effort", "low"))
        if self.effort_mode not in EFFORTS:
            raise HarnessError(f"Unknown reasoning effort {self.effort_mode!r}")
        self.max_tokens_override = int(max_tokens) if max_tokens is not None else None
        self.session = session
        self.cwd = os.path.abspath(
            os.path.expanduser(cwd_override if cwd_override is not None else session.get("cwd") or os.getcwd())
        )
        if cwd_override is not None:
            self.session["cwd"] = self.cwd
        self.approval_mode = mode
        self.registry = ToolRegistry(self.cfg, self.cwd, approval_override=self.approval_mode)

    # -------------------------------------------------------------- settings
    def set_effort(self, effort: str) -> None:
        if effort not in EFFORTS:
            raise HarnessError(f"effort must be one of: {', '.join(EFFORTS)}")
        self.effort_mode = effort

    def set_approval(self, mode: str) -> None:
        if mode not in APPROVAL_MODES:
            raise HarnessError(f"approval must be one of: {', '.join(APPROVAL_MODES)}")
        self.approval_mode = mode
        self.registry.approval = mode

    def set_max_tokens(self, value: int | None) -> None:
        self.max_tokens_override = int(value) if value is not None else None

    def switch_session(
        self, session: dict[str, Any], cwd_override: str | None = None
    ) -> None:
        self.session = session
        self.cwd = os.path.abspath(
            os.path.expanduser(
                cwd_override if cwd_override is not None else session.get("cwd") or os.getcwd()
            )
        )
        if cwd_override is not None:
            session["cwd"] = self.cwd
        self.registry = ToolRegistry(self.cfg, self.cwd, approval_override=self.approval_mode)

    # ------------------------------------------------------------ token plan
    def _limits(self) -> tuple[int, int, int, int]:
        """Return (max_tokens, soft_target, ctx_size, compact_at_tokens)."""
        ctx = int(self.backend_cfg["ctx_size"])
        compact_at = float(self.chat_cfg.get("compact_at", 0.72))
        compact_target = max(128, int(ctx * compact_at))
        requested = (
            self.max_tokens_override
            if self.max_tokens_override is not None
            else int(self.chat_cfg.get("max_tokens", 4096))
        )
        requested = max(16, requested)
        room = max(64, ctx - compact_target - 32)
        max_tokens = max(16, min(requested, room))
        target = min(compact_target, ctx - max_tokens - 32)
        return max_tokens, max(64, target), ctx, compact_target

    def _messages_for(self, history: list[dict[str, Any]], note: str) -> list[dict[str, Any]]:
        system = build_system_prompt(self.cfg, self.cwd, note)
        return [{"role": "system", "content": system}] + history

    def _estimate_prompt(self, messages: list[dict[str, Any]]) -> int:
        tools_json = json.dumps(TOOL_SPECS, separators=(",", ":"), ensure_ascii=False)
        return estimate_messages_tokens(messages) + estimate_tokens_text(tools_json) + 64

    def _count_messages(
        self, messages: list[dict[str, Any]], kwargs: dict[str, Any]
    ) -> tuple[int, bool]:
        exact = self.client.count_prompt_tokens(messages, TOOL_SPECS, kwargs)
        if isinstance(exact, int) and exact >= 0:
            return exact, True
        return self._estimate_prompt(messages), False

    def _count_history(
        self, history: list[dict[str, Any]], note: str, kwargs: dict[str, Any]
    ) -> tuple[int, bool]:
        return self._count_messages(self._messages_for(history, note), kwargs)

    # ------------------------------------------------------------ compaction
    def _compact_to_target(self, target: int, kwargs: dict[str, Any]) -> tuple[int, bool]:
        """Compact session history until the rendered prompt fits target.

        Mutates and saves the session when messages are dropped. Returns the
        resulting (prompt_tokens, exact) count.
        """
        history = self.session["messages"]
        note = str(self.session.get("compaction_note") or "")
        original_len = len(history)
        original_tokens, exact = self._count_history(history, note, kwargs)
        before_est = estimate_messages_tokens(history)
        keep_recent = int(self.chat_cfg.get("compact_keep_atoms", 6) or 6)

        total, exact = original_tokens, exact
        for _ in range(9):
            if total <= target:
                break
            messages = self._messages_for(history, note)
            total, exact = self._count_messages(messages, kwargs)
            if total <= target:
                break
            hist_est = estimate_messages_tokens(history)
            note_est = estimate_tokens_text(note)
            fixed_est = max(0, total - hist_est - note_est)
            budget = max(128, target - fixed_est - 32)
            res = compact_messages(
                history,
                budget,
                previous_note=note,
                keep_recent_atoms=keep_recent,
            )
            if not res.changed:
                break
            history = res.kept
            note = res.note
            total, exact = self._count_history(history, note, kwargs)

        if len(history) < original_len:
            dropped = original_len - len(history)
            self.session["messages"] = history
            self.session["compaction_note"] = note
            self.session["compaction_count"] = int(self.session.get("compaction_count", 0)) + 1
            self.store.save(self.session)
            after_est = estimate_messages_tokens(history) + estimate_tokens_text(note)
            self.ui.notice(
                f"compacted context: dropped {dropped} old message(s); "
                f"estimated {before_est} -> {after_est} tokens (prompt now {total})"
            )
        return total, exact

    def prepare_context(self, extra_trim: int = 0) -> PreparedContext:
        kwargs = effort_kwargs(self.effort_mode)
        max_tokens, target, ctx, _compact_target = self._limits()
        target = max(128, target - max(0, int(extra_trim)))
        hard_limit = ctx - max_tokens - 16
        note = str(self.session.get("compaction_note") or "")
        messages = self._messages_for(self.session["messages"], note)
        total, exact = self._count_messages(messages, kwargs)

        auto_compact = bool(self.chat_cfg.get("auto_compact", True))
        if total > target and auto_compact:
            total, exact = self._compact_to_target(target, kwargs)
            note = str(self.session.get("compaction_note") or "")
            messages = self._messages_for(self.session["messages"], note)
            total, exact = self._count_messages(messages, kwargs)
        if total > hard_limit:
            raise ContextLengthError(
                f"The conversation needs {total} prompt tokens, but only {hard_limit} fit "
                f"with max_tokens={max_tokens} in ctx_size={ctx}. Start a new session or "
                f"shorten the latest message."
            )
        return PreparedContext(
            messages=messages,
            kwargs=kwargs,
            prompt_tokens=total,
            exact_tokens=exact,
            target_tokens=target,
            hard_limit_tokens=hard_limit,
            max_tokens=max_tokens,
        )

    def compact_now(self, target_tokens: int | None = None) -> dict[str, Any]:
        """Force a compaction step (used by the /compact command)."""
        kwargs = effort_kwargs(self.effort_mode)
        max_tokens, _target, ctx, _compact_at = self._limits()
        note = str(self.session.get("compaction_note") or "")
        before_len = len(self.session["messages"])
        before_tokens, exact = self._count_history(
            list(self.session["messages"]), note, kwargs
        )
        if target_tokens is None:
            target = max(256, before_tokens // 2)
        else:
            target = int(target_tokens)
        target = max(128, target)
        after_tokens, after_exact = self._compact_to_target(target, kwargs)
        after_len = len(self.session["messages"])
        return {
            "changed": after_len < before_len,
            "dropped": max(0, before_len - after_len),
            "before_tokens": before_tokens,
            "after_tokens": after_tokens,
            "target": target,
            "target_met": after_tokens <= target,
            "messages": after_len,
            "ctx_size": ctx,
            "max_tokens": max_tokens,
            "exact": after_exact,
        }

    def describe_context(self) -> dict[str, Any]:
        kwargs = effort_kwargs(self.effort_mode)
        note = str(self.session.get("compaction_note") or "")
        messages = self._messages_for(self.session["messages"], note)
        est = self._estimate_prompt(messages)
        max_tokens, target, ctx, _ = self._limits()
        return {
            "estimated_prompt_tokens": est,
            "soft_target_tokens": target,
            "ctx_size": ctx,
            "max_tokens": max_tokens,
            "messages": len(self.session["messages"]),
            "compaction_count": int(self.session.get("compaction_count", 0)),
            "compaction_note_chars": len(note),
        }

    # --------------------------------------------------------------- payload
    def build_payload(self, prep: PreparedContext) -> dict[str, Any]:
        sampling = resolve_sampling(self.chat_cfg, self.effort_mode)
        payload: dict[str, Any] = {
            "model": str(self.backend_cfg.get("alias") or "qwen4"),
            "messages": prep.messages,
            "tools": TOOL_SPECS,
            "tool_choice": "auto",
            "max_tokens": prep.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_prompt": True,
            "chat_template_kwargs": prep.kwargs,
        }
        payload.update(sampling)
        return payload

    # ------------------------------------------------------------- streaming
    def _stream_once(self, payload: dict[str, Any]) -> StreamResult:
        timeout = float(self.chat_cfg.get("request_timeout", 900))
        self.ui.begin_step()
        try:
            result = self.client.stream_chat(
                payload,
                on_content=self.ui.content_delta,
                on_reasoning=self.ui.reasoning_delta,
                timeout=timeout,
            )
        except BaseException:
            self.ui.end_step(None)
            raise
        return result

    def _record_usage(self, result: StreamResult) -> tuple[int, int]:
        usage = result.usage or {}
        timings = result.timings or {}
        prompt_tokens = int(
            usage.get("prompt_tokens")
            if isinstance(usage.get("prompt_tokens"), (int, float))
            else (timings.get("prompt_n") or 0)
        )
        completion_tokens = int(
            usage.get("completion_tokens")
            if isinstance(usage.get("completion_tokens"), (int, float))
            else (timings.get("predicted_n") or 0)
        )
        cached = 0
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), (int, float)):
            cached = int(details["cached_tokens"])
        elif isinstance(timings.get("cache_n"), (int, float)):
            cached = int(timings["cache_n"])
        stats = self.session.setdefault("stats", {})
        stats["model_calls"] = int(stats.get("model_calls", 0)) + 1
        stats["prompt_tokens"] = int(stats.get("prompt_tokens", 0)) + prompt_tokens
        stats["completion_tokens"] = int(stats.get("completion_tokens", 0)) + completion_tokens
        stats["cached_tokens"] = int(stats.get("cached_tokens", 0)) + cached
        draft_n = timings.get("draft_n")
        accepted = timings.get("draft_n_accepted")
        if isinstance(draft_n, (int, float)):
            stats["draft_tokens"] = int(stats.get("draft_tokens", 0)) + int(draft_n)
        if isinstance(accepted, (int, float)):
            stats["accepted_draft_tokens"] = int(stats.get("accepted_draft_tokens", 0)) + int(accepted)
        return prompt_tokens, completion_tokens

    # ------------------------------------------------------------ tool calls
    def _execute_tool_call(self, tc: dict[str, Any]) -> ToolOutcome:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments", "")
        args, err = parse_tool_arguments(raw_args)
        if err is not None or args is None:
            raw_preview = str(raw_args)
            if len(raw_preview) > 120:
                raw_preview = raw_preview[:117] + "…"
            self.ui.tool_start(name or "(missing name)", raw_preview)
            outcome = ToolOutcome(
                False, f"Error: invalid arguments for {name or 'tool'}: {err}"
            )
            self.ui.tool_result(name or "tool", outcome)
            return outcome

        preview = self.registry.preview(name, args)
        self.ui.tool_start(name, preview)
        policy = self.registry.approval_policy(name)
        if policy == "deny":
            outcome = ToolOutcome(
                False,
                f"Error: tool '{name}' is blocked by approval policy 'never' (read-only mode). "
                "Mutating tools are disabled; inspect only or explain what needs to be changed.",
            )
        elif policy == "ask":
            if not self.ui.confirm_tool(name, preview):
                outcome = ToolOutcome(
                    False,
                    f"Error: user denied approval to run {name} ({preview}). "
                    "Do not retry the same call; ask the user how to proceed or try a read-only approach.",
                )
            else:
                outcome = self.registry.execute(name, args)
        else:
            outcome = self.registry.execute(name, args)
        self.ui.tool_result(name, outcome)
        return outcome

    @staticmethod
    def _normalize_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for n, tc in enumerate(tool_calls):
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            args = fn.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            name = str(fn.get("name") or "")
            tc_id = str(tc.get("id") or f"call_{n + 1}")
            out.append(
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                }
            )
        return out

    # -------------------------------------------------------------- run turn
    def run_turn(self, user_text: str) -> TurnResult:
        text = str(user_text)
        if not text.strip():
            raise HarnessError("Prompt is empty.")
        started = time.monotonic()
        self.session["messages"].append({"role": "user", "content": text})
        if not str(self.session.get("title") or "").strip():
            self.session["title"] = _title_from_prompt(text)
        self.store.save(self.session)

        max_steps = int(self.chat_cfg.get("max_tool_steps", 40))
        auto_compact = bool(self.chat_cfg.get("auto_compact", True))
        steps = 0
        tool_calls_total = 0
        completion_total = 0
        prompt_total = 0
        last_content = ""
        ctx_retries = 0
        max_tokens_effective = self._limits()[0]

        while True:
            if steps >= max_steps:
                self.ui.notice(
                    f"Reached max_tool_steps={max_steps}; stopping this turn. "
                    "Send another message to continue.",
                    "warn",
                )
                return TurnResult(
                    text=last_content,
                    steps=steps,
                    tool_calls=tool_calls_total,
                    stop_reason="max_tool_steps",
                    completion_tokens=completion_total,
                    prompt_tokens=prompt_total,
                    elapsed=time.monotonic() - started,
                    max_tokens_effective=max_tokens_effective,
                )

            # Prepare context and stream; retry after emergency compaction if
            # the server still says the prompt is too long.
            while True:
                prep = self.prepare_context(extra_trim=ctx_retries * 1536)
                max_tokens_effective = prep.max_tokens
                payload = self.build_payload(prep)
                try:
                    result = self._stream_once(payload)
                    break
                except ContextLengthError:
                    if not auto_compact or ctx_retries >= 2:
                        raise
                    ctx_retries += 1
                    self.ui.notice(
                        "server rejected the prompt as too long; compacting more aggressively",
                        "warn",
                    )
            ctx_retries = 0
            steps += 1
            prompt_n, completion_n = self._record_usage(result)
            prompt_total += prompt_n
            completion_total += completion_n
            self.ui.end_step(result, step=steps)
            last_content = result.content

            tool_calls = self._normalize_tool_calls(result.tool_calls)
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": result.content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls

            if not tool_calls:
                self.session["messages"].append(assistant_msg)
                self.store.save(self.session)
                finish = result.finish_reason or "stop"
                if finish == "length":
                    self.ui.notice(
                        f"response hit max_tokens={prep.max_tokens} and may be truncated",
                        "warn",
                    )
                return TurnResult(
                    text=result.content,
                    steps=steps,
                    tool_calls=tool_calls_total,
                    stop_reason=finish,
                    completion_tokens=completion_total,
                    prompt_tokens=prompt_total,
                    elapsed=time.monotonic() - started,
                    max_tokens_effective=prep.max_tokens,
                )

            # Execute tool calls, then commit the assistant + tool messages
            # atomically so an interrupt never leaves dangling tool_calls.
            tool_messages: list[dict[str, Any]] = []
            try:
                for tc in tool_calls:
                    if getattr(self.ui, "is_cancelled", lambda: False)():
                        raise KeyboardInterrupt("Turn cancelled")
                    fn = tc["function"]
                    outcome = self._execute_tool_call(tc)
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": fn["name"],
                            "content": outcome.output,
                        }
                    )
            except BaseException:
                while len(tool_messages) < len(tool_calls):
                    tc = tool_calls[len(tool_messages)]
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["function"]["name"],
                            "content": "Error: interrupted before this tool completed.",
                        }
                    )
                raise
            finally:
                if len(tool_messages) == len(tool_calls):
                    self.session["messages"].append(assistant_msg)
                    self.session["messages"].extend(tool_messages)
                    stats = self.session.setdefault("stats", {})
                    stats["tool_calls"] = int(stats.get("tool_calls", 0)) + len(tool_calls)
                    tool_calls_total += len(tool_calls)
                    self.store.save(self.session)
