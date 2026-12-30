"""Command line interface for foxilane (command: foxilane)."""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as _dt
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from . import __version__
from .agent import APPROVAL_MODES, EFFORTS, Agent
from .backend import BackendManager
from .bench import render_bench_report, run_benchmark, save_bench_result
from .client import LlamaClient
from .config import (
    BENCH_DIR,
    CONFIG_DIR,
    CONFIG_FILE,
    DATA_DIR,
    SESSIONS_DIR,
    STATE_DIR,
    config_summary,
    dump_toml,
    ensure_dirs,
    load_config,
    render_default_toml,
    save_config,
    write_default_config,
)
from .errors import BackendError, ConfigError, HarnessError, SessionError
from .models import (
    discover_models,
    format_model_list,
    model_total_bytes,
    resolve_model_choice,
    resolve_spec_type,
)
from .session import SessionStore
from .tools import TOOL_SPECS
from .ui import (
    ConsoleUI,
    Style,
    progress_bar,
    render_box,
    short_path,
    should_color,
    term_width,
    truncate_visible,
    wrap_plain,
)


def eprint(*args: Any, **kwargs: Any) -> None:
    print(*args, file=sys.stderr, **kwargs)


# --------------------------------------------------------------------- shared
def client_from_state(cfg: dict[str, Any], state: dict[str, Any]) -> LlamaClient:
    host = state.get("client_host") or state.get("host") or "127.0.0.1"
    if host in ("0.0.0.0", "::", "*"):
        host = "127.0.0.1"
    return LlamaClient(
        host=str(host),
        port=int(state.get("port") or cfg["backend"]["port"]),
        api_key=str(state.get("api_key") or ""),
        timeout=float(cfg["chat"].get("request_timeout", 900)),
    )


def _system_ram_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) / (1024**2)
    except OSError:
        pass
    return 0.0


def _model_size_note(model_path: str) -> str:
    total, shards = model_total_bytes(os.path.abspath(os.path.expanduser(model_path)))
    if total <= 0:
        return ""
    gib = total / (1024**3)
    part_str = f", {shards} parts" if shards > 1 else ""
    return f"~{gib:.1f} GiB{part_str}"


def _apply_model_selection(
    cfg: dict[str, Any],
    model_ref: str,
    spec_type: str | None = None,
    persist: bool = False,
) -> dict[str, Any]:
    models = discover_models(str(cfg["backend"].get("model") or ""))
    chosen = resolve_model_choice(model_ref, models)
    cfg["backend"]["model"] = chosen["path"]
    cfg["backend"]["alias"] = chosen["alias"]
    if spec_type is not None:
        cfg["backend"]["spec_type"] = resolve_spec_type(spec_type, chosen)
    else:
        cfg["backend"]["spec_type"] = resolve_spec_type("auto", chosen)
    if persist:
        save_config(cfg)
    return chosen


def _prompt_model_choice(cfg: dict[str, Any], style: Style, save_default: bool = True) -> dict[str, Any] | None:
    """Interactive terminal model picker shown on first launch or --pick-model."""
    models = discover_models(str(cfg["backend"].get("model") or ""))
    if not models:
        return None
    total_ram = _system_ram_gib()
    width = term_width(default=80, minimum=48, maximum=96)
    eprint("")
    eprint(style.bold_cyan("◆ Choose a model for Foxilane") if style.enabled else "Choose a model for Foxilane:")
    for idx, m in enumerate(models, 1):
        size_str = f"{m['size_gib']:.2f} GiB"
        extras = []
        if m["shards"] > 1:
            extras.append(f"{m['shards']} parts")
        if m["supports_mtp"]:
            extras.append("MTP")
        tight = bool(total_ram and m["size_gib"] > total_ram * 0.78)
        if tight:
            extras.append("tight RAM")
        meta = f"[{size_str}" + (f" · {' · '.join(extras)}" if extras else "") + "]"
        mark = "*" if m["active"] else " "
        num = f"{idx:>2}."
        lbl = truncate_visible(m["label"], max(20, width - len(meta) - 10))
        if style.enabled:
            meta_styled = style.yellow(meta) if tight else style.dim(meta)
            num_styled = style.bold_cyan(num)
            mark_styled = style.green(mark) if m["active"] else mark
            eprint(f"  {mark_styled} {num_styled} {lbl}  {meta_styled}")
        else:
            eprint(f"  {mark} {num} {lbl}  {meta}")
    eprint("")
    prompt = f"Select model [1-{len(models)}, path, or Enter for 1]: "
    try:
        raw = input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        eprint("")
        raise KeyboardInterrupt
    choice = raw or "1"
    chosen = resolve_model_choice(choice, models)
    cfg["backend"]["model"] = chosen["path"]
    cfg["backend"]["alias"] = chosen["alias"]
    cfg["backend"]["spec_type"] = resolve_spec_type("auto", chosen)
    if save_default:
        save_config(cfg)
        eprint(
            style.dim(f"  › Saved default model to {CONFIG_FILE}")
            if style.enabled
            else f"Saved default model to {CONFIG_FILE}"
        )
    return chosen


def _maybe_pick_or_apply_model(
    args: argparse.Namespace, cfg: dict[str, Any], style: Style, interactive_ok: bool, first_launch: bool
) -> None:
    explicit_model = getattr(args, "model", None)
    explicit_spec = getattr(args, "spec_type", None)
    pick_flag = bool(getattr(args, "pick_model", False))
    env_model = os.environ.get("FOXILANE_MODEL") or os.environ.get("QWEN4_MODEL")
    if explicit_model:
        chosen = _apply_model_selection(cfg, str(explicit_model), spec_type=explicit_spec, persist=False)
        eprint(
            style.dim(f"  › Using model: {chosen['label']} ({chosen['size_gib']:.2f} GiB)")
            if style.enabled
            else f"Using model: {chosen['label']} ({chosen['size_gib']:.2f} GiB)"
        )
        return
    if explicit_spec:
        models = discover_models(str(cfg["backend"].get("model") or ""))
        cur = next((m for m in models if m["active"]), None) or {"recommended_spec_type": "none"}
        cfg["backend"]["spec_type"] = resolve_spec_type(explicit_spec, cur)
    if interactive_ok and (pick_flag or (first_launch and not env_model)):
        chosen = _prompt_model_choice(cfg, style, save_default=True)
        if chosen and explicit_spec:
            cfg["backend"]["spec_type"] = resolve_spec_type(explicit_spec, chosen)
            save_config(cfg)


def ensure_backend_interactive(
    cfg: dict[str, Any], mgr: BackendManager, owned: bool = False
) -> dict[str, Any]:
    info = mgr.status_info()
    if info["running"] and info["healthy"] and info.get("state"):
        return mgr.read_state() or info["state"]
    if info["running"]:
        eprint("Waiting for llama-server to finish loading (first load is slow on this iGPU)...")
    elif not info["port_in_use"]:
        model_name = os.path.basename(str(cfg["backend"]["model"]))
        size_note = _model_size_note(str(cfg["backend"]["model"]))
        size_part = f", {size_note}" if size_note else ""
        mode = "owned" if owned else "detached server"
        eprint(
            f"Starting llama-server ({model_name}{size_part}, {mode}) on {mgr.base_url}; "
            "first load usually takes 30-90s on this iGPU..."
        )
    try:
        state = mgr.ensure_ready(owned=owned)
    except BackendError:
        raise
    if not (info["running"] and info["healthy"]):
        eprint(f"llama-server ready (PID {state.get('pid')}).")
    return state


def make_ui(cfg: dict[str, Any], args: argparse.Namespace) -> ConsoleUI:
    show = bool(cfg["chat"].get("show_reasoning", True)) and sys.stderr.isatty()
    override = getattr(args, "show_reasoning", None)
    if override is True:
        show = True
    elif override is False:
        show = False
    return ConsoleUI(
        show_reasoning=show,
        verbose=bool(getattr(args, "verbose", False)),
        quiet=bool(getattr(args, "quiet", False)),
    )


def _public_backend_info(info: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(info)
    state = out.get("state")
    if isinstance(state, dict):
        state.pop("api_key", None)
    return out


def prepare_agent(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    mgr: BackendManager,
    ui: ConsoleUI,
    owned: bool = False,
) -> tuple[Agent, SessionStore, dict[str, Any]]:
    store = SessionStore()
    explicit_cwd = (
        os.path.abspath(os.path.expanduser(args.cwd)) if getattr(args, "cwd", None) else None
    )
    if explicit_cwd and not os.path.isdir(explicit_cwd):
        raise HarnessError(f"Working directory does not exist: {explicit_cwd}")

    session: dict[str, Any] | None = None
    session_ref = getattr(args, "session", None)
    if session_ref:
        if session_ref.strip().lower() in ("latest", "last") and explicit_cwd:
            session = store.resolve(session_ref, cwd=explicit_cwd)
        else:
            session = store.resolve(session_ref)
    elif getattr(args, "continue_", False):
        target_cwd = explicit_cwd or os.getcwd()
        session = store.latest(cwd=target_cwd)
        if session is None:
            raise SessionError(
                f"No previous session found for {target_cwd}. Start a new session without -c, "
                "or pass --session ID."
            )

    state = ensure_backend_interactive(cfg, mgr, owned=owned)
    client = client_from_state(cfg, state)
    if session is None:
        cwd = explicit_cwd or os.getcwd()
        session = store.create(cwd)
        agent = Agent(
            cfg,
            client,
            store,
            session,
            ui=ui,
            approval=getattr(args, "approval", None),
            effort=getattr(args, "effort", None),
            max_tokens=getattr(args, "max_tokens", None),
        )
        return agent, store, session

    previous_cwd = os.path.abspath(str(session.get("cwd") or os.getcwd()))
    if explicit_cwd and explicit_cwd != previous_cwd:
        ui.notice(f"using working directory {explicit_cwd} for resumed session (was {previous_cwd})")
    agent = Agent(
        cfg,
        client,
        store,
        session,
        ui=ui,
        approval=getattr(args, "approval", None),
        effort=getattr(args, "effort", None),
        max_tokens=getattr(args, "max_tokens", None),
        cwd_override=explicit_cwd,
    )
    if explicit_cwd and explicit_cwd != previous_cwd:
        store.save(session)
    return agent, store, session


def _stop_backend_safely(mgr: BackendManager, style: Style, quiet: bool = False) -> tuple[bool, str]:
    """Stop the managed backend while shielding shutdown from repeated Ctrl+C."""
    if mgr.read_state() is None:
        return False, ""
    if not quiet:
        msg = "Unloading model from RAM..."
        eprint(style.dim(f"  › {msg}") if style.enabled else msg, flush=True)
    is_main = threading.current_thread() is threading.main_thread()
    prev_int = None
    if is_main:
        prev_int = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        return mgr.stop()
    except HarnessError as exc:
        return False, f"Could not stop backend: {exc}"
    finally:
        if is_main and prev_int is not None:
            signal.signal(signal.SIGINT, prev_int)


# ------------------------------------------------------------------------ run
def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(create=False)
    if args.prompt:
        text = " ".join(args.prompt)
    else:
        if sys.stdin.isatty():
            eprint('error: no prompt given. Use: foxilane run "your request" (or pipe text on stdin).')
            return 2
        text = sys.stdin.read()
    if not text.strip():
        eprint("error: prompt is empty.")
        return 2
    ui = make_ui(cfg, args)
    style = Style(should_color(sys.stderr))
    try:
        _maybe_pick_or_apply_model(args, cfg, style, interactive_ok=False, first_launch=False)
    except HarnessError as exc:
        eprint(f"error: {exc}")
        return 1
    mgr = BackendManager(cfg)
    keep_backend = bool(getattr(args, "keep_backend", False))
    try:
        was_running = bool(mgr.status_info().get("running"))
        existing = mgr.read_state()
        attached_server = bool(was_running and existing and not existing.get("owned", False))
    except Exception:
        was_running = False
        attached_server = False
    should_stop = False
    try:
        agent, _store, _session = prepare_agent(
            args, cfg, mgr, ui, owned=(not keep_backend and not attached_server)
        )
        should_stop = (not attached_server) and (not was_running) and (not keep_backend)
        try:
            result = agent.run_turn(text)
        except KeyboardInterrupt:
            ui.close()
            eprint("\n[cancelled]")
            return 130
        finally:
            ui.close()
        if result.stop_reason not in ("stop", "length"):
            if result.stop_reason == "max_tool_steps":
                eprint("warning: stopped early because max_tool_steps was reached.")
        return 0
    except KeyboardInterrupt:
        ui.close()
        should_stop = (not attached_server) and (not was_running) and (not keep_backend)
        eprint("\n[cancelled]")
        return 130
    except HarnessError as exc:
        ui.close()
        should_stop = (not attached_server) and (not was_running) and (not keep_backend)
        eprint(f"error: {exc}")
        return 1
    finally:
        if should_stop:
            stopped, msg = _stop_backend_safely(mgr, style, quiet=bool(getattr(args, "quiet", False)))
            if stopped and not getattr(args, "quiet", False):
                eprint(style.dim(f"  ✓ {msg}") if style.enabled else msg)


# ----------------------------------------------------------------------- chat
_HELP_GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "Session",
        [
            ("/new [title]", "Start a new session in the current directory"),
            ("/resume <id|latest>", "Switch to another saved session"),
            ("/sessions", "List recent sessions"),
            ("/title <text>", "Rename this session"),
            ("/compact [tokens]", "Compact history to target tokens (default: half)"),
        ],
    ),
    (
        "Runtime",
        [
            ("/effort [level]", "Show or set reasoning (off|low|high|xhigh)"),
            ("/approval [mode]", "Show or set approvals (auto|ask|never)"),
            ("/models", "List discovered local GGUF models"),
            ("/model [choice]", "Show or switch the active model"),
            ("/verbose [on|off]", "Toggle full tool output"),
            ("/tools", "List tools and approval policies"),
            ("/status", "Show session, context and backend status"),
        ],
    ),
    (
        "Control",
        [
            ("/help", "Show this help"),
            ("/exit, /quit", "Leave the REPL and unload the model"),
        ],
    ),
]


def _render_help(style: Style) -> str:
    width = term_width(default=80, minimum=44, maximum=92)
    cmd_col = 21
    desc_w = max(18, width - cmd_col - 4)
    lines: list[str] = [style.bold("Commands:") if style.enabled else "Commands:"]
    for group_name, entries in _HELP_GROUPS:
        lines.append("")
        lines.append(f"  {style.dim(group_name)}" if style.enabled else f"  {group_name}")
        for cmd_text, desc in entries:
            cmd_padded = f"{cmd_text:<{cmd_col}}"
            cmd_disp = style.bold_cyan(cmd_padded) if style.enabled else cmd_padded
            wrapped = wrap_plain(desc, desc_w)
            lines.append(f"    {cmd_disp}{wrapped[0]}")
            for extra in wrapped[1:]:
                lines.append(" " * (4 + cmd_col) + extra)
    lines.append("")
    tip = "Anything else is sent to the agent as a prompt."
    for chunk in wrap_plain(tip, max(24, width - 2)):
        lines.append("  " + (style.dim(chunk) if style.enabled else chunk))
    return "\n".join(lines) + "\n"


def _print_welcome_banner(agent: Agent, mgr: BackendManager, cfg: dict[str, Any], style: Style) -> None:
    width = term_width(default=80, minimum=44, maximum=88)
    try:
        binfo = mgr.status_info()
    except Exception:
        binfo = {}
    if binfo.get("healthy"):
        right_tag = style.green("● ready")
    elif binfo.get("running") and binfo.get("device_lost"):
        right_tag = style.red("▲ device lost")
    elif binfo.get("running"):
        right_tag = style.yellow("○ loading")
    else:
        right_tag = style.dim("○ offline")

    ctx_size = int(cfg["backend"].get("ctx_size", 32768))
    ctx_label = f"{ctx_size // 1024}k" if ctx_size % 1024 == 0 else str(ctx_size)
    alias = str(cfg["backend"].get("alias") or "qwen4")
    model_file = os.path.basename(str(cfg["backend"].get("model") or ""))
    model_label = f"{alias} · {truncate_visible(model_file, 36)}" if model_file else alias

    effort_color = {
        "off": style.dim,
        "low": style.cyan,
        "high": style.yellow,
        "xhigh": style.magenta,
    }.get(agent.effort_mode, style.cyan)
    approval_color = {
        "auto": style.green,
        "ask": style.yellow,
        "never": style.red,
    }.get(agent.approval_mode, style.cyan)

    sess_title = str(agent.session.get("title") or "").strip()
    sess_val = str(agent.session["id"])
    if sess_title:
        sess_val += f"  \"{truncate_visible(sess_title, 28)}\""

    rows: list[tuple[str, str]] = [
        (style.dim("model"), model_label),
        (style.dim("session"), sess_val),
        (style.dim("cwd"), short_path(agent.cwd, max_width=max(24, width - 16))),
        (
            style.dim("runtime"),
            f"effort={effort_color(agent.effort_mode)}  "
            f"approval={approval_color(agent.approval_mode)}  "
            f"ctx={style.cyan(ctx_label)}",
        ),
    ]
    title = f"{style.bold_cyan('◆ foxilane')} {style.dim('v' + __version__)}"
    eprint("")
    eprint(render_box(title, rows, width=width, style=style, right_tag=right_tag))
    tip = "Type /help for commands · /exit or Ctrl+C×2 to quit & unload"
    for chunk in wrap_plain(tip, max(24, width - 2)):
        eprint("  " + style.dim(chunk))
    eprint("")


def _print_session_status(agent: Agent, store: SessionStore, mgr: BackendManager) -> None:
    style = Style(should_color(sys.stdout))
    s = agent.session
    ctx = agent.describe_context()
    stats = s.get("stats") or {}
    try:
        binfo = mgr.status_info()
        if binfo["healthy"]:
            backend_plain = f"running & healthy at {binfo['base_url']} (PID {binfo['pid']})"
            backend_disp = f"{style.green('●')} {backend_plain}" if style.enabled else backend_plain
        elif binfo["running"] and binfo.get("device_lost"):
            backend_plain = f"Vulkan device lost (PID {binfo['pid']}); restart with: foxilane backend restart"
            backend_disp = f"{style.red('▲')} {backend_plain}" if style.enabled else backend_plain
        elif binfo["running"]:
            backend_plain = f"running but not healthy yet at {binfo['base_url']} (PID {binfo['pid']})"
            backend_disp = f"{style.yellow('○')} {backend_plain}" if style.enabled else backend_plain
        else:
            backend_plain = f"not running (would use {mgr.base_url})"
            backend_disp = f"{style.dim('○')} {backend_plain}" if style.enabled else backend_plain
    except Exception as exc:
        backend_disp = f"status error: {exc}"

    est = int(ctx["estimated_prompt_tokens"])
    ctx_size = int(ctx["ctx_size"])
    pct = 0 if ctx_size <= 0 else min(100, int(round(est / ctx_size * 100)))
    title_str = f"\"{s.get('title') or '(untitled)'}\""

    if not style.enabled:
        print(f"Session:    {s['id']}  {title_str}")
        print(f"Working dir:{' ' + str(agent.cwd)}")
        print(
            f"Context:    ~{est} / {ctx_size} tokens "
            f"(soft target {ctx['soft_target_tokens']}, max_tokens {ctx['max_tokens']})"
        )
        print(
            f"Messages:   {ctx['messages']}  compactions={ctx['compaction_count']}  "
            f"note_chars={ctx['compaction_note_chars']}"
        )
        print(
            f"Stats:      calls={stats.get('model_calls', 0)} tools={stats.get('tool_calls', 0)} "
            f"prompt_tok={stats.get('prompt_tokens', 0)} "
            f"completion_tok={stats.get('completion_tokens', 0)} "
            f"cached_tok={stats.get('cached_tokens', 0)}"
        )
        print(f"Runtime:    effort={agent.effort_mode} approval={agent.approval_mode} verbose={agent.ui.verbose}")
        print(f"Backend:    {backend_disp}")
        print(f"Store:      {store.dir}")
        return

    width = term_width(default=80, minimum=44, maximum=88)
    bar = progress_bar(est, ctx_size, width=14, style=style)
    rows: list[tuple[str, str]] = [
        (style.dim("Session:"), f"{s['id']}  {title_str}"),
        (style.dim("Working dir:"), short_path(str(agent.cwd), max_width=max(24, width - 20))),
        (
            style.dim("Context:"),
            f"{bar} {pct}%  ~{est:,} / {ctx_size:,} (max {ctx['max_tokens']:,})",
        ),
        (
            style.dim("Messages:"),
            f"{ctx['messages']}  compactions={ctx['compaction_count']}  note_chars={ctx['compaction_note_chars']}",
        ),
        (
            style.dim("Stats:"),
            f"calls={stats.get('model_calls', 0)}  tools={stats.get('tool_calls', 0)}  "
            f"in={stats.get('prompt_tokens', 0):,}  out={stats.get('completion_tokens', 0):,}  "
            f"cached={stats.get('cached_tokens', 0):,}",
        ),
        (
            style.dim("Runtime:"),
            f"effort={agent.effort_mode} approval={agent.approval_mode} verbose={agent.ui.verbose}",
        ),
        (style.dim("Backend:"), backend_disp),
        (style.dim("Store:"), short_path(str(store.dir), max_width=max(24, width - 20))),
    ]
    print(render_box(style.bold_cyan("◆ Status"), rows, width=width, style=style))


def _handle_slash(agent: Agent, store: SessionStore, mgr: BackendManager, line: str) -> bool:
    """Handle a REPL slash command. Returns False to exit, True to continue."""
    style = Style(should_color(sys.stdout))
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/help":
        print(_render_help(style), end="")
        return True
    if cmd == "/new":
        session = store.create(agent.cwd, title=arg)
        agent.switch_session(session)
        lead = style.green("✓") + " " if style.enabled else ""
        print(f"{lead}New session {session['id']} in {short_path(agent.cwd) if style.enabled else agent.cwd}")
        return True
    if cmd == "/resume":
        if not arg:
            print("usage: /resume <id|latest>")
            return True
        try:
            session = store.resolve(arg, cwd=agent.cwd)
        except SessionError as exc:
            print(f"{style.red('error:')} {exc}" if style.enabled else f"error: {exc}")
            return True
        previous_cwd = agent.cwd
        agent.switch_session(session)
        lead = style.green("✓") + " " if style.enabled else ""
        cwd_disp = short_path(agent.cwd) if style.enabled else agent.cwd
        print(
            f"{lead}Resumed {session['id']} \"{session.get('title') or '(untitled)'}\" "
            f"in {cwd_disp} (messages={len(session.get('messages') or [])})"
        )
        if agent.cwd != previous_cwd:
            print(f"Working directory changed to {cwd_disp}")
        return True
    if cmd == "/sessions":
        summaries = store.summaries()[:15]
        if not summaries:
            print(style.dim("(no sessions yet)") if style.enabled else "(no sessions yet)")
            return True
        width = term_width(default=80, minimum=48, maximum=104)
        for item in summaries:
            active = item["id"] == agent.session["id"]
            mark = style.bold_green("*") if (active and style.enabled) else ("*" if active else " ")
            sid = str(item["id"])
            ts = str(item.get("updated_at") or "")[:16].replace("T", " ")
            meta = f"{item['messages']}m/{item['model_calls']}c"
            title = str(item.get("title") or "(untitled)")
            cwd_s = short_path(str(item.get("cwd") or ""), max_width=28) if style.enabled else str(item.get("cwd") or "")
            if style.enabled:
                sid_disp = style.bold(sid) if active else sid
                room = max(12, width - len(sid) - len(ts) - len(meta) - 10)
                print(
                    f"  {mark} {sid_disp}  {style.dim(ts)}  {style.cyan(f'{meta:<7}')} "
                    f"{truncate_visible(title, room)}"
                )
                print(f"      {style.dim(cwd_s)}")
            else:
                print(
                    f"{mark} {sid}  {str(item.get('updated_at') or '')[:19]}  "
                    f"msgs={item['messages']:<3} calls={item['model_calls']:<3} "
                    f"{title}  [{cwd_s}]"
                )
        return True
    if cmd == "/compact":
        target = None
        if arg:
            try:
                target = int(arg.replace("k", "000").replace("K", "000"))
                if target < 128:
                    raise ValueError
            except ValueError:
                print("usage: /compact [target_tokens]  (target must be an integer >= 128)")
                return True
        try:
            res = agent.compact_now(target)
        except HarnessError as exc:
            print(f"{style.red('error:')} {exc}" if style.enabled else f"error: {exc}")
            return True
        if res["changed"]:
            note = "" if res.get("target_met", True) else "; target unreachable (fixed prompt/tools + minimum recent context)"
            lead = style.green("✓") + " " if style.enabled else ""
            print(
                f"{lead}Compacted: dropped {res['dropped']} message(s), "
                f"~{res['before_tokens']} -> ~{res['after_tokens']} prompt tokens "
                f"(target {res['target']}, kept {res['messages']} messages{note})"
            )
        else:
            lead = style.dim("›") + " " if style.enabled else ""
            print(
                f"{lead}Nothing to compact: ~{res['before_tokens']} prompt tokens, "
                f"target {res['target']} (kept {res['messages']} messages)."
            )
        return True
    if cmd == "/status":
        _print_session_status(agent, store, mgr)
        return True
    if cmd == "/tools":
        width = term_width(default=80, minimum=44, maximum=96)
        name_w = max(len(spec["function"]["name"]) for spec in TOOL_SPECS) + 2
        pol_w = 7
        desc_w = max(18, width - name_w - pol_w - 4)
        for spec in TOOL_SPECS:
            name = spec["function"]["name"]
            policy = agent.registry.approval_policy(name)
            desc = spec["function"].get("description", "").split(".")[0]
            name_cell = f"{name:<{name_w}}"
            pol_cell = f"{policy:<{pol_w}}"
            if style.enabled:
                name_disp = style.bold_cyan(name_cell)
                pol_color = {"allow": style.green, "ask": style.yellow, "deny": style.red}.get(policy, style.dim)
                pol_disp = pol_color(pol_cell)
            else:
                name_disp = name_cell
                pol_disp = pol_cell
            wrapped = wrap_plain(desc, desc_w)
            print(f"  {name_disp}{pol_disp}{wrapped[0]}")
            for extra in wrapped[1:]:
                print(" " * (2 + name_w + pol_w) + extra)
        return True
    if cmd == "/effort":
        if not arg:
            print(f"effort: {agent.effort_mode} (choices: {', '.join(EFFORTS)})")
            return True
        try:
            agent.set_effort(arg.lower())
            lead = style.green("✓") + " " if style.enabled else ""
            print(f"{lead}effort set to {agent.effort_mode} for this session")
        except HarnessError as exc:
            print(f"{style.red('error:')} {exc}" if style.enabled else f"error: {exc}")
        return True
    if cmd == "/approval":
        if not arg:
            print(f"approval: {agent.approval_mode} (choices: {', '.join(APPROVAL_MODES)})")
            return True
        try:
            agent.set_approval(arg.lower())
            lead = style.green("✓") + " " if style.enabled else ""
            print(f"{lead}approval set to {agent.approval_mode} for this session")
        except HarnessError as exc:
            print(f"{style.red('error:')} {exc}" if style.enabled else f"error: {exc}")
        return True
    if cmd == "/verbose":
        if not arg:
            agent.ui.verbose = not agent.ui.verbose
        elif arg.lower() in ("on", "true", "1", "yes"):
            agent.ui.verbose = True
        elif arg.lower() in ("off", "false", "0", "no"):
            agent.ui.verbose = False
        else:
            print("usage: /verbose [on|off]")
            return True
        lead = style.green("✓") + " " if style.enabled else ""
        print(f"{lead}verbose tool output: {'on' if agent.ui.verbose else 'off'}")
        return True
    if cmd == "/models":
        models = discover_models(str(agent.backend_cfg.get("model") or ""))
        print(format_model_list(models))
        return True
    if cmd == "/model":
        if not arg:
            cur = os.path.basename(str(agent.backend_cfg.get("model") or ""))
            print(f"model: {cur} (alias={agent.backend_cfg.get('alias')}, spec={agent.backend_cfg.get('spec_type')})")
            print("usage: /model <number|name|path>  (see /models)")
            return True
        try:
            chosen = _apply_model_selection(agent.cfg, arg, persist=True)
        except HarnessError as exc:
            print(f"{style.red('error:')} {exc}" if style.enabled else f"error: {exc}")
            return True
        mgr.b = agent.cfg["backend"]
        cur_state = mgr.read_state()
        if cur_state and not cur_state.get("owned", False):
            print(
                f"Saved default model: {chosen['label']} ({chosen['size_gib']:.2f} GiB). "
                "Restart the detached `foxilane server` to load it."
            )
            return True
        print(f"Switching model to {chosen['label']} ({chosen['size_gib']:.2f} GiB)...")
        try:
            mgr.stop()
            new_state = mgr.ensure_ready(owned=True)
            agent.client = client_from_state(agent.cfg, new_state)
            print(
                f"{style.green('✓') + ' ' if style.enabled else ''}Model ready: "
                f"{chosen['label']} (PID {new_state.get('pid')})"
            )
        except HarnessError as exc:
            print(f"{style.red('error:')} {exc}" if style.enabled else f"error: {exc}")
        return True
    if cmd == "/title":
        if not arg:
            print(f"title: {agent.session.get('title') or '(untitled)'}")
            return True
        agent.session["title"] = arg
        store.save(agent.session)
        lead = style.green("✓") + " " if style.enabled else ""
        print(f"{lead}title updated")
        return True
    msg = f"Unknown command {cmd}. Type /help for commands."
    print(style.yellow(msg) if style.enabled else msg)
    return True


def cmd_chat(args: argparse.Namespace) -> int:
    first_launch = not CONFIG_FILE.exists()
    cfg = load_config(create=False)
    ui = make_ui(cfg, args)
    style = Style(should_color(sys.stderr))
    keep_backend = bool(getattr(args, "keep_backend", False))
    try:
        interactive_ok = sys.stdin.isatty() and sys.stderr.isatty()
        _maybe_pick_or_apply_model(
            args, cfg, style, interactive_ok=interactive_ok, first_launch=first_launch
        )
    except HarnessError as exc:
        eprint(f"error: {exc}")
        return 1
    except KeyboardInterrupt:
        eprint("\n" + (style.yellow("  ▲ cancelled") if style.enabled else "[cancelled]"))
        return 130
    mgr = BackendManager(cfg)

    is_main = threading.current_thread() is threading.main_thread()
    prev_term = None
    prev_hup = None

    def _exit_signal(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    if is_main:
        prev_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _exit_signal)
        if hasattr(signal, "SIGHUP"):
            prev_hup = signal.getsignal(signal.SIGHUP)
            signal.signal(signal.SIGHUP, _exit_signal)

    agent: Agent | None = None
    readline: Any = None
    histfile = STATE_DIR / "repl_history"
    try:
        try:
            was_running = bool(mgr.status_info().get("running"))
            existing = mgr.read_state()
            attached_server = bool(was_running and existing and not existing.get("owned", False))
        except Exception:
            was_running = False
            attached_server = False
        try:
            agent, store, session = prepare_agent(
                args, cfg, mgr, ui, owned=(not keep_backend and not attached_server)
            )
        except HarnessError as exc:
            eprint(f"error: {exc}")
            return 1
        except KeyboardInterrupt:
            eprint("\n" + (style.yellow("  ▲ cancelled") if style.enabled else "[cancelled]"))
            return 130

        # Optional readline history/editing; harmless when unavailable.
        try:
            import readline as _readline  # type: ignore

            readline = _readline
            with contextlib.suppress(Exception):
                readline.read_history_file(histfile)
            readline.set_history_length(600)
        except Exception:
            readline = None

        if style.enabled:
            _print_welcome_banner(agent, mgr, cfg, style)
            prompt = f"{style.rl_wrap('1;36', 'foxilane')}{style.rl_wrap('2', ' › ')}"
        else:
            eprint(
                f"foxilane · session {session['id']} · {agent.cwd} · effort={agent.effort_mode} "
                f"· approval={agent.approval_mode}"
            )
            eprint(
                "Type /help for commands, /exit (or Ctrl+C twice) to quit and unload the model."
            )
            prompt = "foxilane> "

        last_prompt_sigint: float | None = None
        while True:
            try:
                line = input(prompt)
                last_prompt_sigint = None
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                now = time.monotonic()
                if last_prompt_sigint is not None and (now - last_prompt_sigint) <= 3.0:
                    print()
                    break
                last_prompt_sigint = now
                print()
                hint = "Press Ctrl+C again within 3s (or type /exit) to quit and unload the model."
                eprint(style.dim(f"  › {hint}") if style.enabled else hint)
                continue
            text = line.strip()
            if not text:
                continue
            if text.startswith("/"):
                if not _handle_slash(agent, store, mgr, text):
                    break
                if style.enabled:
                    eprint("")
                continue
            try:
                agent.run_turn(text)
            except KeyboardInterrupt:
                last_prompt_sigint = None
                ui.close()
                eprint("\n" + (style.yellow("  ▲ cancelled") if style.enabled else "[cancelled]"))
            except HarnessError as exc:
                ui.close()
                eprint(f"{style.red('  ✗ error:')} {exc}" if style.enabled else f"error: {exc}")
            except Exception as exc:  # keep the REPL alive on unexpected errors
                ui.close()
                eprint(
                    f"{style.red('  ✗ error:')} unexpected {type(exc).__name__}: {exc}"
                    if style.enabled
                    else f"error: unexpected {type(exc).__name__}: {exc}"
                )
        return 0
    finally:
        ui.close()
        if readline is not None:
            with contextlib.suppress(Exception):
                histfile.parent.mkdir(parents=True, exist_ok=True)
                readline.write_history_file(histfile)
        unloaded = False
        if not keep_backend and not attached_server and (agent is not None or not was_running):
            unloaded, _msg = _stop_backend_safely(mgr, style, quiet=bool(getattr(args, "quiet", False)))
        if is_main:
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
            if prev_hup is not None and hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, prev_hup)
        if agent is not None:
            tail = (
                "attached server left running"
                if attached_server
                else ("model unloaded" if unloaded else ("backend kept running" if keep_backend else "backend stopped"))
            )
            if style.enabled:
                eprint(style.dim(f"  › Session {agent.session['id']} saved · {tail}"))
            else:
                eprint(f"Session {agent.session['id']} saved. ({tail})")


# -------------------------------------------------------------------- backend
def cmd_backend(args: argparse.Namespace) -> int:
    first_launch = not CONFIG_FILE.exists()
    cfg = load_config(create=False)
    style = Style(should_color(sys.stderr))
    action = args.backend_action
    if action == "start":
        try:
            interactive_ok = sys.stdin.isatty() and sys.stderr.isatty()
            _maybe_pick_or_apply_model(
                args, cfg, style, interactive_ok=interactive_ok, first_launch=first_launch
            )
        except HarnessError as exc:
            eprint(f"error: {exc}")
            return 1
        except KeyboardInterrupt:
            eprint("\n[cancelled]")
            return 130
    mgr = BackendManager(cfg)
    if action == "start":
        info = mgr.status_info()
        if info["running"] and info["healthy"]:
            print(f"llama-server is already running (PID {info['pid']}) at {info['base_url']}.")
            return 0
        if info.get("device_lost"):
            print("Vulkan device was lost; restarting llama-server...")
        elif info["running"]:
            print("llama-server is still loading; waiting for it to become ready...")
        else:
            size_note = _model_size_note(str(cfg["backend"]["model"]))
            size_part = f" ({size_note})" if size_note else ""
            print(
                f"Starting llama-server on {mgr.base_url} with {cfg['backend']['model']}{size_part} "
                "(usually 30-90s on this iGPU)...",
                flush=True,
            )
        t0 = time.monotonic()
        try:
            state = mgr.ensure_ready()
        except HarnessError as exc:
            eprint(f"error: {exc}")
            return 1
        print(
            f"Backend ready (PID {state.get('pid')}) in {time.monotonic() - t0:.1f}s at {mgr.base_url}."
        )
        return 0
    if action == "stop":
        stopped, msg = mgr.stop()
        print(msg)
        return 0
    if action == "restart":
        print("Restarting llama-server...")
        stopped, msg = mgr.stop()
        if stopped:
            print(msg)
        print(
            f"Starting llama-server on {mgr.base_url} (model load usually 50-90s on this iGPU)...",
            flush=True,
        )
        t0 = time.monotonic()
        try:
            state = mgr.ensure_ready()
        except HarnessError as exc:
            eprint(f"error: {exc}")
            return 1
        print(
            f"Backend ready (PID {state.get('pid')}) in {time.monotonic() - t0:.1f}s at {mgr.base_url}."
        )
        return 0
    if action == "status":
        info = _public_backend_info(mgr.status_info())
        if args.json:
            print(json.dumps(info, indent=2, ensure_ascii=False))
            return 0
        if info["healthy"]:
            stateword = "running and healthy"
        elif info["running"] and info.get("device_lost"):
            stateword = "running but Vulkan device lost (run: foxilane backend restart)"
        elif info["running"]:
            stateword = "running (not ready/health check failed)"
        elif info["port_in_use"]:
            stateword = f"not managed; port {info['port']} is in use by another process"
        else:
            stateword = "not running"
        print(f"backend: {stateword}")
        mode_str = (
            f"owned (owner PID {info.get('owner_pid')})"
            if info.get("owned")
            else ("server (detached)" if info.get("running") else "on-demand")
        )
        print(f"mode:    {mode_str}")
        print(f"url:     {info['base_url']} (API key protected)")
        if info["pid"]:
            up = info.get("uptime_seconds") or 0
            print(f"pid:     {info['pid']}  uptime {up // 60}m{up % 60:02d}s")
        print(f"model:   {info.get('model')}  (alias {info.get('alias')})")
        print(
            f"context: ctx={info.get('ctx_size')} parallel={info.get('parallel')} "
            f"spec={info.get('spec_type')}/n={info.get('spec_draft_n_max')}"
        )
        print(f"log:     {info['log']}")
        if info.get("health") not in (None, "ok"):
            print(f"health:  {json.dumps(info.get('health'), ensure_ascii=False)[:300]}")
        return 0
    if action == "logs":
        path = Path(mgr.log_file)
        if not path.exists():
            eprint(f"No log file yet at {path}.")
            return 1
        lines = max(1, int(args.lines))
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            content = fh.readlines()
        print("".join(content[-lines:]), end="")
        if not args.follow:
            return 0
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            fh.seek(0, os.SEEK_END)
            try:
                while True:
                    chunk = fh.readline()
                    if chunk:
                        sys.stdout.write(chunk)
                        sys.stdout.flush()
                    else:
                        time.sleep(0.3)
            except KeyboardInterrupt:
                return 0
    eprint(f"error: unknown backend action {action}")
    return 2


# --------------------------------------------------------------------- config
def cmd_config(args: argparse.Namespace) -> int:
    action = args.config_action
    if action == "path":
        print(CONFIG_FILE)
        return 0
    if action == "init":
        existed = CONFIG_FILE.exists()
        if existed and not args.force:
            print(f"Config already exists at {CONFIG_FILE} (use --force to overwrite).")
            return 0
        cfg_path = write_default_config(force=True)
        load_config(cfg_path)  # validate the rendered template
        print(f"Wrote default config to {cfg_path}")
        return 0
    if action == "show":
        cfg = load_config()
        print(dump_toml(cfg), end="")
        return 0
    if action == "edit":
        path = write_default_config()
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
        import shlex

        cmd = shlex.split(editor) + [str(path)]
        try:
            proc = subprocess.run(cmd)
        except OSError as exc:
            eprint(f"error: could not launch editor {editor!r}: {exc}")
            return 1
        try:
            load_config(path)
            print(f"Config OK: {path}")
            return 0
        except HarnessError as exc:
            eprint(f"error: config is invalid: {exc}")
            return 1
    if action == "summary":
        print(json.dumps(config_summary(load_config()), indent=2, ensure_ascii=False))
        return 0
    eprint(f"error: unknown config action {action}")
    return 2


# ------------------------------------------------------------------- sessions
def cmd_sessions(args: argparse.Namespace) -> int:
    store = SessionStore()
    action = args.sessions_action
    if action == "path":
        print(store.dir)
        return 0
    if action == "list":
        items = store.summaries()
        if args.json:
            print(json.dumps(items, indent=2, ensure_ascii=False))
            return 0
        if not items:
            print("(no sessions yet)")
            return 0
        print(f"{'ID':<24} {'UPDATED':<19} {'MSGS':>4} {'CALLS':>5} {'TOKENS':>8}  TITLE  [CWD]")
        for s in items:
            print(
                f"{str(s['id']):<24} {str(s.get('updated_at') or '')[:19]:<19} "
                f"{s['messages']:>4} {s['model_calls']:>5} {s['completion_tokens']:>8}  "
                f"{s.get('title') or '(untitled)'}  [{s.get('cwd')}]"
            )
        return 0
    if action == "show":
        session = store.resolve(args.id)
        if args.json:
            print(json.dumps(session, indent=2, ensure_ascii=False))
            return 0
        print(f"Session:   {session['id']}")
        print(f"Title:     {session.get('title') or '(untitled)'}")
        print(f"CWD:       {session.get('cwd')}")
        print(f"Created:   {session.get('created_at')}")
        print(f"Updated:   {session.get('updated_at')}")
        stats = session.get("stats") or {}
        print(
            f"Stats:     calls={stats.get('model_calls', 0)} tools={stats.get('tool_calls', 0)} "
            f"prompt_tok={stats.get('prompt_tokens', 0)} "
            f"completion_tok={stats.get('completion_tokens', 0)}"
        )
        if session.get("compaction_note"):
            print(f"Summary:   {session['compaction_note']}")
        print("---")
        limit = None if args.full else 400
        for msg in session.get("messages") or []:
            role = msg.get("role")
            content = msg.get("content")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            content = content or ""
            if limit and len(content) > limit:
                content = content[: limit - 1] + "…"
            if role == "assistant" and msg.get("tool_calls"):
                calls = ", ".join(
                    f"{str((tc.get('function') or {}).get('name') or '?')}({str((tc.get('function') or {}).get('arguments') or '')[:80]})"
                    for tc in msg["tool_calls"]
                )
                print(f"assistant> {content}\n  tool_calls: {calls}".rstrip())
            elif role == "tool":
                name = msg.get("name") or ""
                print(f"tool({name})> {content}".rstrip())
            else:
                print(f"{role}> {content}".rstrip())
        return 0
    if action == "rm":
        session = store.resolve(args.id)
        sid = session["id"]
        if not args.yes:
            if not sys.stdin.isatty():
                eprint("error: refusing to delete without --yes in non-interactive mode.")
                return 1
            sys.stderr.write(f"Delete session {sid} \"{session.get('title') or '(untitled)'}\"? [y/N] ")
            sys.stderr.flush()
            if sys.stdin.readline().strip().lower() not in ("y", "yes"):
                print("Cancelled.")
                return 0
        ok = store.delete(sid)
        print(f"Deleted session {sid}." if ok else f"Session {sid} was already gone.")
        return 0
    eprint(f"error: unknown sessions action {action}")
    return 2


# --------------------------------------------------------------------- status
def _power_profile() -> str:
    tool = shutil.which("powerprofilesctl")
    if not tool:
        return ""
    try:
        out = subprocess.run([tool, "get"], capture_output=True, text=True, timeout=3)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config(create=False)
    mgr = BackendManager(cfg)
    info = _public_backend_info(mgr.status_info())
    store = SessionStore()
    summaries = store.summaries()
    latest = summaries[0] if summaries else None
    if args.json:
        data = {
            "backend": info,
            "config_path": str(CONFIG_FILE),
            "chat": {
                k: cfg["chat"].get(k)
                for k in (
                    "effort",
                    "max_tokens",
                    "compact_at",
                    "auto_compact",
                    "show_reasoning",
                    "max_tool_steps",
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_p",
                    "presence_penalty",
                )
            },
            "tools": cfg["tools"],
            "backend_flags": {
                k: cfg["backend"].get(k)
                for k in (
                    "ctx_size",
                    "parallel",
                    "threads",
                    "batch_size",
                    "ubatch_size",
                    "flash_attn",
                    "cache_type_k",
                    "cache_type_v",
                    "spec_type",
                    "spec_draft_n_max",
                )
            },
            "power_profile": _power_profile(),
            "sessions": {"count": len(summaries), "latest": latest},
        }
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    if info["healthy"]:
        backend = f"running & healthy at {info['base_url']} (PID {info['pid']}, ctx {info.get('ctx_size')})"
    elif info["running"]:
        backend = f"running but not healthy yet at {info['base_url']} (PID {info['pid']})"
    elif info["port_in_use"]:
        backend = f"not managed; port {info['port']} is occupied by another process"
    else:
        backend = f"not running (would use {info['base_url']}; it starts automatically on first run)"
    model = info.get("model") or cfg["backend"].get("model")
    b = cfg["backend"]
    c = cfg["chat"]
    print(f"Backend:  {backend}")
    print(f"Model:    {model}  (alias {info.get('alias') or b.get('alias')})")
    print(
        f"Flags:    ctx={b.get('ctx_size')} parallel={b.get('parallel')} threads={b.get('threads')} "
        f"batch={b.get('batch_size')}/{b.get('ubatch_size')} kv={b.get('cache_type_k')}/"
        f"{b.get('cache_type_v')} spec={b.get('spec_type')}/n={b.get('spec_draft_n_max')}"
    )
    print(
        f"Chat:     effort={c.get('effort')} max_tokens={c.get('max_tokens')} "
        f"auto_compact={c.get('auto_compact')} compact_at={c.get('compact_at')} "
        f"approval={cfg['tools'].get('approval')}"
    )
    print(f"Power:    {_power_profile() or 'unknown'}")
    print(f"Config:   {CONFIG_FILE}")
    if latest:
        print(
            f"Sessions: {len(summaries)} saved; latest {latest['id']} \"{latest.get('title') or '(untitled)'}\" "
            f"(updated {str(latest.get('updated_at') or '')[:19]}, cwd {latest.get('cwd')})"
        )
    else:
        print("Sessions: none yet")
    return 0


# --------------------------------------------------------------------- doctor
def _check(level: str, name: str, detail: str) -> dict[str, str]:
    return {"level": level, "name": name, "detail": detail}


def run_doctor(cfg: dict[str, Any] | None, cfg_error: str | None) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    if cfg_error or cfg is None:
        checks.append(_check("fail", "config", cfg_error or "could not load config"))
        return checks
    b = cfg["backend"]
    c = cfg["chat"]
    checks.append(
        _check(
            "ok",
            "config",
            f"{CONFIG_FILE} valid · effort={c.get('effort')} ctx={b.get('ctx_size')} "
            f"spec={b.get('spec_type')}/{b.get('spec_draft_n_max')}",
        )
    )

    binary = os.path.abspath(os.path.expanduser(str(b["binary"])))
    if not os.path.isfile(binary):
        checks.append(_check("fail", "server binary", f"not found: {binary}"))
    elif not os.access(binary, os.X_OK):
        checks.append(_check("fail", "server binary", f"not executable: {binary}"))
    else:
        ver = ""
        try:
            out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=6)
            ver = (out.stdout or out.stderr or "").strip().splitlines()
            ver = next((line.strip() for line in ver if line.strip()), "")
        except (OSError, subprocess.SubprocessError) as exc:
            ver = f"(version check failed: {exc})"
        checks.append(_check("ok", "server binary", f"{binary} · {ver[:120]}"))

    model = os.path.abspath(os.path.expanduser(str(b["model"])))
    model_gib = 0.0
    if not os.path.isfile(model):
        checks.append(_check("fail", "model", f"not found: {model} (run: foxilane models select)"))
    else:
        size, shards = model_total_bytes(model)
        model_gib = size / (1024**3)
        shard_note = f", {shards} parts" if shards > 1 else ""
        if size < 50_000_000:
            checks.append(_check("fail", "model", f"{model} is only {model_gib:.2f} GiB; looks too small for a GGUF model"))
        else:
            checks.append(_check("ok", "model", f"{model} ({model_gib:.2f} GiB{shard_note})"))

    mmproj = str(b.get("mmproj") or "").strip()
    if mmproj:
        mp = os.path.abspath(os.path.expanduser(mmproj))
        checks.append(
            _check("ok" if os.path.isfile(mp) else "fail", "mmproj", mp if os.path.isfile(mp) else f"not found: {mp}")
        )

    # Writable directories.
    ensure_dirs()
    for label, d in (("config dir", CONFIG_DIR), ("state dir", STATE_DIR), ("sessions dir", SESSIONS_DIR)):
        try:
            d.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=d, prefix=".doctor-", delete=True) as fh:
                fh.write(b"ok")
            checks.append(_check("ok", label, f"{d} writable"))
        except OSError as exc:
            checks.append(_check("fail", label, f"{d} not writable: {exc}"))

    # Backend process / port state.
    mgr = BackendManager(cfg)
    info = mgr.status_info()
    if info["running"] and info["healthy"]:
        checks.append(_check("ok", "backend", f"running & healthy (PID {info['pid']}) at {info['base_url']}"))
    elif info["running"] and info.get("device_lost"):
        checks.append(
            _check(
                "warn",
                "backend",
                f"Vulkan device lost in PID {info['pid']}; run: foxilane backend restart "
                "(ensured auto-restarts next start)",
            )
        )
    elif info["running"]:
        checks.append(_check("warn", "backend", f"process running (PID {info['pid']}) but health is not OK yet: {str(info.get('health'))[:120]}"))
    elif info["port_in_use"]:
        checks.append(
            _check(
                "fail",
                "backend port",
                f"{mgr.base_url} is in use by another process; stop it or change backend.port",
            )
        )
    else:
        checks.append(_check("ok", "backend", f"not running; {mgr.base_url} is free (starts on first use)"))

    state = mgr.read_state()
    api_key_path = mgr.api_key_file
    if api_key_path.exists():
        mode = api_key_path.stat().st_mode & 0o777
        if mode & 0o077:
            checks.append(_check("warn", "api key", f"{api_key_path} permissions {oct(mode)} are too open (expected 0600)"))
        else:
            checks.append(_check("ok", "api key", f"{api_key_path} (mode {oct(mode)})"))

    # Memory.
    try:
        meminfo: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts:
                meminfo[key] = int(parts[0])  # kB
        total_gib = meminfo.get("MemTotal", 0) / (1024**2)
        avail_gib = meminfo.get("MemAvailable", 0) / (1024**2)
        needed_gib = model_gib + 1.5 if model_gib else 4.0
        if total_gib and model_gib and total_gib < model_gib:
            checks.append(_check("warn", "memory", f"{total_gib:.1f} GiB total, {avail_gib:.1f} GiB available — selected model is {model_gib:.1f} GiB (may swap heavily)"))
        elif avail_gib and avail_gib < needed_gib and not info["healthy"]:
            checks.append(_check("warn", "memory", f"{total_gib:.1f} GiB total, only {avail_gib:.1f} GiB currently available (selected model ~{model_gib:.1f} GiB); close heavy apps or pick a smaller model"))
        else:
            checks.append(_check("ok", "memory", f"{total_gib:.1f} GiB total, {avail_gib:.1f} GiB currently available"))
    except OSError:
        pass

    # CPU.
    checks.append(_check("ok", "cpu", f"{os.cpu_count()} logical CPUs · backend threads={b.get('threads')}"))

    # Vulkan device.
    vk = shutil.which("vulkaninfo")
    if not vk:
        checks.append(_check("warn", "vulkan", "vulkaninfo not found; cannot verify the Vulkan device from here"))
    else:
        try:
            out = subprocess.run([vk, "--summary"], capture_output=True, text=True, timeout=10)
            text = out.stdout or ""
            names = []
            for line in text.splitlines():
                if "deviceName" in line:
                    val = line.split("=", 1)[-1].strip()
                    if val and val not in names:
                        names.append(val)
            if names:
                checks.append(_check("ok", "vulkan", "GPU: " + "; ".join(names[:2])))
            else:
                checks.append(_check("warn", "vulkan", "vulkaninfo ran but reported no deviceName"))
        except (OSError, subprocess.SubprocessError) as exc:
            checks.append(_check("warn", "vulkan", f"vulkaninfo failed: {exc}"))

    profile = _power_profile()
    if profile == "performance":
        checks.append(_check("ok", "power profile", "performance"))
    elif profile:
        checks.append(
            _check(
                "warn",
                "power profile",
                f"{profile} — performance is recommended during long runs "
                "(or enable backend.manage_power_profile = true)",
            )
        )
    else:
        checks.append(_check("warn", "power profile", "power-profiles-daemon not available"))

    if b.get("extra_args"):
        checks.append(_check("info", "extra args", " ".join(str(x) for x in b["extra_args"])))
    return checks


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg: dict[str, Any] | None = None
    cfg_error: str | None = None
    try:
        cfg = load_config(create=False)
    except HarnessError as exc:
        cfg_error = str(exc)
    checks = run_doctor(cfg, cfg_error)
    if args.json:
        print(json.dumps(checks, indent=2, ensure_ascii=False))
    else:
        for chk in checks:
            tag = {"ok": "[ok]  ", "warn": "[warn]", "fail": "[FAIL]", "info": "[info]"}.get(chk["level"], "[?]   ")
            print(f"{tag} {chk['name']}: {chk['detail']}")
    return 1 if any(c["level"] == "fail" for c in checks) else 0


# ----------------------------------------------------------------------- bench
def cmd_bench(args: argparse.Namespace) -> int:
    cfg = load_config()
    mgr = BackendManager(cfg)
    try:
        state = ensure_backend_interactive(cfg, mgr, owned=owned)
    except HarnessError as exc:
        eprint(f"error: {exc}")
        return 1
    client = client_from_state(cfg, state)
    workloads = None
    if args.workloads:
        workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
        if not workloads:
            eprint("error: --workloads is empty")
            return 2
    t0 = time.monotonic()
    result = run_benchmark(
        cfg,
        client,
        state=state,
        runs=max(1, int(args.runs)),
        workloads=workloads,
        progress=None if args.json or args.quiet else (lambda msg: eprint(f"[bench] {msg}")),
    )
    result["benchmark_seconds"] = round(time.monotonic() - t0, 1)
    saved_path: Path | None = None
    if not args.no_save:
        if args.output:
            saved_path = Path(os.path.abspath(os.path.expanduser(args.output)))
        else:
            stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            saved_path = BENCH_DIR / f"bench-{stamp}.json"
        save_bench_result(result, saved_path)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(render_bench_report(result), end="")
        if saved_path:
            eprint(f"Saved: {saved_path}")
    total_runs = sum(len(v) for v in result["results"].values())
    if total_runs == 0:
        return 1
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    cfg = load_config(create=False)
    style = Style(should_color(sys.stdout))
    action = getattr(args, "models_action", None) or "list"
    if action == "list":
        models = discover_models(str(cfg["backend"].get("model") or ""))
        if getattr(args, "json", False):
            print(json.dumps(models, indent=2, ensure_ascii=False))
            return 0
        print(format_model_list(models))
        return 0
    if action == "use":
        try:
            chosen = _apply_model_selection(
                cfg,
                str(args.model),
                spec_type=getattr(args, "spec_type", None),
                persist=True,
            )
        except HarnessError as exc:
            eprint(f"error: {exc}")
            return 1
        print(
            f"Default model set to: {chosen['label']} ({chosen['size_gib']:.2f} GiB, "
            f"spec_type={cfg['backend']['spec_type']})"
        )
        print(f"Saved: {CONFIG_FILE}")
        return 0
    if action == "select":
        if not (sys.stdin.isatty() and sys.stderr.isatty()):
            eprint("error: `foxilane models select` requires an interactive terminal.")
            return 2
        try:
            chosen = _prompt_model_choice(cfg, style, save_default=True)
        except HarnessError as exc:
            eprint(f"error: {exc}")
            return 1
        except KeyboardInterrupt:
            eprint("\n[cancelled]")
            return 130
        if chosen is None:
            eprint("error: no local .gguf models found.")
            return 1
        print(f"Selected: {chosen['label']} ({chosen['size_gib']:.2f} GiB, spec_type={cfg['backend']['spec_type']})")
        return 0
    eprint(f"error: unknown models action {action}")
    return 2


def cmd_server(args: argparse.Namespace) -> int:
    """Run llama-server in the foreground (exact llama-server lifecycle)."""
    first_launch = not CONFIG_FILE.exists()
    cfg = load_config(create=False)
    if getattr(args, "host", None):
        cfg["backend"]["host"] = str(args.host)
    if getattr(args, "port", None):
        cfg["backend"]["port"] = int(args.port)
    style = Style(should_color(sys.stderr))
    try:
        interactive_ok = sys.stdin.isatty() and sys.stderr.isatty()
        _maybe_pick_or_apply_model(
            args, cfg, style, interactive_ok=interactive_ok, first_launch=first_launch
        )
    except HarnessError as exc:
        eprint(f"error: {exc}")
        return 1
    except KeyboardInterrupt:
        eprint("\n[cancelled]")
        return 130
    mgr = BackendManager(cfg)
    info = mgr.status_info()
    if info["running"] and info["healthy"]:
        print(f"llama-server is already running (PID {info['pid']}) at {info['base_url']}.")
        return 0
    size_note = _model_size_note(str(cfg["backend"]["model"]))
    size_part = f" ({size_note})" if size_note else ""
    print(
        f"Starting foreground Foxilane server on {mgr.base_url} with "
        f"{os.path.basename(str(cfg['backend']['model']))}{size_part} "
        "(Ctrl+C stops and unloads the model immediately)...",
        flush=True,
    )
    is_main = threading.current_thread() is threading.main_thread()
    stop_ev = threading.Event()

    def _on_stop(_signum: int, _frame: Any) -> None:
        stop_ev.set()

    prev_term = None
    prev_hup = None
    if is_main:
        prev_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_stop)
        if hasattr(signal, "SIGHUP"):
            prev_hup = signal.getsignal(signal.SIGHUP)
            signal.signal(signal.SIGHUP, _on_stop)
    try:
        state = mgr.ensure_ready(owned=True)
        print(
            f"Server ready (PID {state.get('pid')}) at {mgr.base_url}. "
            "Other `foxilane` commands will attach to it automatically.",
            flush=True,
        )
        while not stop_ev.is_set() and mgr.is_managed_running():
            stop_ev.wait(0.5)
        return 0
    except KeyboardInterrupt:
        return 130
    except HarnessError as exc:
        eprint(f"error: {exc}")
        return 1
    finally:
        _stop_backend_safely(mgr, style)
        if is_main:
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
            if prev_hup is not None and hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, prev_hup)


def cmd_web(args: argparse.Namespace) -> int:
    from .web import run_web_server

    try:
        return run_web_server(
            host=args.host,
            port=args.port,
            cwd=args.cwd,
            effort=args.effort,
            approval=args.approval,
            keep_backend=bool(args.keep_backend),
            open_browser=not bool(args.no_open),
            preload=bool(args.preload),
            model=getattr(args, "model", None),
            spec_type=getattr(args, "spec_type", None),
        )
    except (OSError, HarnessError) as exc:
        eprint(f"error: could not start web server on http://{args.host}:{args.port}: {exc}")
        return 1


# ---------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="foxilane",
        description=(
            "Autonomous coding agent harness for Qwen4-35B-A3B on a local llama.cpp Vulkan backend."
        ),
    )
    parser.add_argument("--version", action="version", version=f"foxilane {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    def add_agent_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("-C", "--cwd", help="Working directory for tools (default: current directory, or the session's directory when resuming)")
        p.add_argument("-s", "--session", help="Resume a session by id, id prefix, or 'latest'")
        p.add_argument("-c", "--continue", dest="continue_", action="store_true", help="Resume the most recent session for the working directory")
        p.add_argument("--effort", choices=list(EFFORTS), help="Reasoning effort override: off, low, high, xhigh (default from config: low)")
        p.add_argument("--approval", choices=list(APPROVAL_MODES), help="Tool approval override: auto, ask, never")
        p.add_argument("--max-tokens", type=int, default=None, help="Maximum tokens generated per model call")
        p.add_argument("--show-reasoning", action=argparse.BooleanOptionalAction, default=None, help="Show or hide thinking tokens on stderr")
        p.add_argument("-v", "--verbose", action="store_true", help="Show more tool output")
        p.add_argument("-q", "--quiet", action="store_true", help="Hide per-step stats and info notices")
        p.add_argument("-m", "--model", default=None, help="Local GGUF model path, name fragment, or index from `foxilane models`")
        p.add_argument("--spec-type", choices=["auto", "draft-mtp", "none"], default=None, help="Speculative decoding mode override")
        p.add_argument("--pick-model", action="store_true", help="Prompt to choose a local GGUF model before starting")
        p.add_argument("--keep-backend", action="store_true", help="Keep llama-server running in RAM after exiting")

    p_run = sub.add_parser("run", help="Run one prompt non-interactively (streams answer to stdout)")
    add_agent_options(p_run)
    p_run.add_argument("prompt", nargs="*", help="Prompt text (reads stdin if omitted)")
    p_run.set_defaults(func=cmd_run)

    p_chat = sub.add_parser("chat", help="Interactive REPL (default when foxilane is run with no arguments)")
    add_agent_options(p_chat)
    p_chat.set_defaults(func=cmd_chat)

    p_backend = sub.add_parser("backend", help="Manage the llama-server backend")
    bsub = p_backend.add_subparsers(dest="backend_action", metavar="<action>", required=True)
    p_bstart = bsub.add_parser("start", help="Start llama-server (if not already running) and wait until ready")
    p_bstart.add_argument("-m", "--model", default=None, help="Local GGUF model path, name fragment, or index")
    p_bstart.add_argument("--spec-type", choices=["auto", "draft-mtp", "none"], default=None)
    p_bstart.add_argument("--pick-model", action="store_true")
    bsub.add_parser("stop", help="Stop the managed llama-server")
    bsub.add_parser("restart", help="Restart llama-server (reloads the model)")
    p_bstat = bsub.add_parser("status", help="Show backend process/health status")
    p_bstat.add_argument("--json", action="store_true")
    p_blog = bsub.add_parser("logs", help="Show the llama-server log")
    p_blog.add_argument("-n", "--lines", type=int, default=60)
    p_blog.add_argument("-f", "--follow", action="store_true")
    p_backend.set_defaults(func=cmd_backend)

    p_config = sub.add_parser("config", help="Inspect or edit configuration")
    csub = p_config.add_subparsers(dest="config_action", metavar="<action>", required=True)
    csub.add_parser("init", help="Write the default commented config.toml").add_argument("--force", action="store_true")
    csub.add_parser("show", help="Print the effective configuration as TOML")
    csub.add_parser("path", help="Print the config file path")
    csub.add_parser("edit", help="Open the config in $VISUAL/$EDITOR and validate it")
    csub.add_parser("summary", help="Print effective configuration as JSON")
    p_config.set_defaults(func=cmd_config)

    p_sessions = sub.add_parser("sessions", help="List, inspect or remove saved sessions")
    ssub = p_sessions.add_subparsers(dest="sessions_action", metavar="<action>", required=True)
    p_slist = ssub.add_parser("list", help="List sessions")
    p_slist.add_argument("--json", action="store_true")
    p_sshow = ssub.add_parser("show", help="Show a session transcript")
    p_sshow.add_argument("id")
    p_sshow.add_argument("--json", action="store_true")
    p_sshow.add_argument("--full", action="store_true", help="Do not truncate message previews")
    p_srm = ssub.add_parser("rm", help="Delete a session")
    p_srm.add_argument("id")
    p_srm.add_argument("--yes", action="store_true")
    ssub.add_parser("path", help="Print the sessions directory")
    p_sessions.set_defaults(func=cmd_sessions)

    p_status = sub.add_parser("status", help="One-screen status of backend, config and sessions")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_doctor = sub.add_parser("doctor", help="Check binary, model, memory, Vulkan, port and config")
    p_doctor.add_argument("--json", action="store_true")
    p_doctor.set_defaults(func=cmd_doctor)

    p_bench = sub.add_parser("bench", help="Benchmark the running backend through the chat API")
    p_bench.add_argument("--runs", type=int, default=1, help="Repetitions per workload (default 1)")
    p_bench.add_argument("--workloads", help="Comma-separated subset of: prefill,decode,code,toolcall,reasoning")
    p_bench.add_argument("--output", help="Path for the JSON result (default: under ~/.local/share/foxilane/benchmarks)")
    p_bench.add_argument("--no-save", action="store_true")
    p_bench.add_argument("--json", action="store_true")
    p_bench.add_argument("-q", "--quiet", action="store_true", help="Hide progress messages")
    p_bench.set_defaults(func=cmd_bench)

    p_web = sub.add_parser("web", help="Launch the local Foxilane browser chat UI (default: http://127.0.0.1:4173)")
    p_web.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=4173, help="Bind port (default 4173)")
    p_web.add_argument("-C", "--cwd", help="Initial working directory for tools")
    p_web.add_argument("--effort", choices=list(EFFORTS), help="Initial reasoning effort")
    p_web.add_argument("--approval", choices=list(APPROVAL_MODES), help="Initial tool approval mode")
    p_web.add_argument("-m", "--model", default=None, help="Local GGUF model path, name fragment, or index")
    p_web.add_argument("--spec-type", choices=["auto", "draft-mtp", "none"], default=None)
    p_web.add_argument("--keep-backend", action="store_true", help="Keep llama-server running in RAM when stopping the web server")
    p_web.add_argument("--preload", action="store_true", help="Start loading Qwen4 immediately on launch")
    p_web.add_argument("--no-open", action="store_true", help="Do not open a browser tab automatically")
    p_web.set_defaults(func=cmd_web)

    p_server = sub.add_parser("server", help="Run llama-server in the foreground (stops and frees RAM on Ctrl+C)")
    p_server.add_argument("--host", default=None, help="Bind host override")
    p_server.add_argument("--port", type=int, default=None, help="Bind port override")
    p_server.add_argument("-m", "--model", default=None, help="Local GGUF model path, name fragment, or index")
    p_server.add_argument("--spec-type", choices=["auto", "draft-mtp", "none"], default=None)
    p_server.add_argument("--pick-model", action="store_true")
    p_server.set_defaults(func=cmd_server)

    p_models = sub.add_parser("models", help="List, select, or switch local GGUF models")
    msub = p_models.add_subparsers(dest="models_action", metavar="<action>", required=False)
    p_mlist = msub.add_parser("list", help="List discovered local GGUF models")
    p_mlist.add_argument("--json", action="store_true")
    p_muse = msub.add_parser("use", help="Save a model as the default in config.toml")
    p_muse.add_argument("model", help="1-based index, name fragment, or full path to a .gguf file")
    p_muse.add_argument("--spec-type", choices=["auto", "draft-mtp", "none"], default=None)
    msub.add_parser("select", help="Interactively choose and save the default model")
    p_models.set_defaults(func=cmd_models)

    return parser


KNOWN_COMMANDS = {"run", "chat", "web", "server", "models", "backend", "config", "sessions", "status", "doctor", "bench"}


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    try:
        if not raw:
            if sys.stdin.isatty():
                raw = ["chat"]
            else:
                text = sys.stdin.read()
                if not text.strip():
                    parser.print_help()
                    return 0
                raw = ["run", text]
        elif raw[0] not in KNOWN_COMMANDS:
            if raw[0] in ("-h", "--help", "--version"):
                pass
            else:
                # Convenience: `foxilane "fix the tests"` or `foxilane --effort low "hi"` -> run
                raw = ["run"] + raw
        args = parser.parse_args(raw)
        if not hasattr(args, "func"):
            parser.print_help()
            return 0
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        eprint("\n[cancelled]")
        return 130
    except HarnessError as exc:
        eprint(f"error: {exc}")
        return 1
    except BrokenPipeError:
        with contextlib.suppress(Exception):
            sys.stdout.close()
        return 0
