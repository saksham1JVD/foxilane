"""Stdlib-only local web chat server for Foxilane (`foxilane web`).

Serves a browser UI on 127.0.0.1:4173 (by default) backed directly by
Foxilane's Agent, SessionStore, LlamaClient, and managed llama-server backend.
No third-party dependencies and no API keys exposed to the browser.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import secrets
import signal
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .agent import APPROVAL_MODES, EFFORTS, Agent
from .backend import BackendManager
from .client import LlamaClient, StreamResult
from .config import CONFIG_FILE, STATE_DIR, load_config, save_config
from .errors import HarnessError, SessionError
from .models import (
    DEFAULT_SEARCH_DIRS,
    discover_models,
    model_total_bytes,
    resolve_model_choice,
    resolve_spec_type,
)
from .session import SessionStore
from .tools import TOOL_SPECS, ToolOutcome
from .ui import ConsoleUI

ASSETS_DIR = Path(__file__).resolve().parent / "web_assets"
_MAX_BODY_BYTES = 1_000_000


def _client_from_state(cfg: dict[str, Any], state: dict[str, Any]) -> LlamaClient:
    host = state.get("client_host") or state.get("host") or "127.0.0.1"
    if host in ("0.0.0.0", "::", "*"):
        host = "127.0.0.1"
    return LlamaClient(
        host=str(host),
        port=int(state.get("port") or cfg["backend"]["port"]),
        api_key=str(state.get("api_key") or ""),
        timeout=float(cfg["chat"].get("request_timeout", 900)),
    )


def _format_sse(event: str, data: dict[str, Any]) -> bytes:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


class WebUI(ConsoleUI):
    """ConsoleUI implementation that streams structured events to an SSE queue."""

    def __init__(
        self,
        events: "queue.Queue[tuple[str, dict[str, Any]] | None]",
        cancel_event: threading.Event,
        request_approval: Callable[[str, str], bool],
    ) -> None:
        super().__init__(show_reasoning=True, verbose=True, quiet=False, color=False)
        self._events = events
        self._cancel = cancel_event
        self._request_approval = request_approval
        self._step_seq = 0

    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def _emit(self, event: str, data: dict[str, Any]) -> None:
        self._events.put((event, data))

    def begin_step(self) -> None:
        self._step_seq += 1
        self._emit("step_start", {"step": self._step_seq})

    def reasoning_delta(self, text: str) -> None:
        if text:
            self._emit("reasoning", {"text": text, "step": self._step_seq})

    def content_delta(self, text: str) -> None:
        if text:
            self._emit("content", {"text": text, "step": self._step_seq})

    def end_step(self, result: StreamResult | None, step: int | None = None) -> None:
        if result is None:
            return
        timings = result.timings or {}
        usage = result.usage or {}
        self._emit(
            "step_end",
            {
                "step": step or self._step_seq,
                "elapsed": round(float(result.elapsed or 0.0), 2),
                "ttft": round(float(result.ttft), 2) if result.ttft is not None else None,
                "completion_tokens": usage.get("completion_tokens") or timings.get("predicted_n"),
                "prompt_tokens": timings.get("prompt_n") or usage.get("prompt_tokens"),
                "cached_tokens": timings.get("cache_n")
                or (
                    usage.get("prompt_tokens_details", {}).get("cached_tokens")
                    if isinstance(usage.get("prompt_tokens_details"), dict)
                    else None
                ),
                "predicted_per_second": timings.get("predicted_per_second"),
                "prompt_per_second": timings.get("prompt_per_second"),
                "draft_n": timings.get("draft_n"),
                "draft_n_accepted": timings.get("draft_n_accepted"),
            },
        )

    def notice(self, text: str, kind: str = "info") -> None:
        self._emit("notice", {"text": text, "kind": kind})

    def tool_start(self, name: str, preview: str) -> None:
        self._emit("tool_start", {"name": name, "preview": preview})

    def tool_result(self, name: str, outcome: ToolOutcome, preview: str = "") -> None:
        del preview
        self._emit(
            "tool_result",
            {
                "name": name,
                "ok": bool(outcome.ok),
                "output": outcome.output,
            },
        )

    def confirm_tool(self, name: str, preview: str) -> bool:
        if self._cancel.is_set():
            return False
        return self._request_approval(name, preview)

    def close(self) -> None:
        return None


class FoxilaneWebApp:
    """Shared state and business logic for the Foxilane local web server."""

    def __init__(
        self,
        cfg: dict[str, Any],
        host: str = "127.0.0.1",
        port: int = 4173,
        cwd: str | None = None,
        effort: str | None = None,
        approval: str | None = None,
        keep_backend: bool = False,
        mgr: BackendManager | None = None,
        store: SessionStore | None = None,
        client_factory: Callable[[dict[str, Any], dict[str, Any]], LlamaClient] | None = None,
    ) -> None:
        self.cfg = cfg
        self.host = host
        self.port = int(port)
        self.default_cwd = os.path.abspath(os.path.expanduser(cwd or os.getcwd()))
        self.keep_backend = bool(keep_backend)
        self.mgr = mgr or BackendManager(cfg)
        self.store = store or SessionStore()
        self._client_factory = client_factory or _client_from_state
        self.csrf_token = secrets.token_urlsafe(32)

        self._lock = threading.Lock()
        self.effort = effort or str(cfg["chat"].get("effort", "low"))
        if self.effort not in EFFORTS:
            self.effort = "low"
        self.approval = approval or str(cfg["tools"].get("approval", "auto"))
        if self.approval not in APPROVAL_MODES:
            self.approval = "auto"

        latest = self.store.latest(cwd=self.default_cwd)
        self.current_session: dict[str, Any] = (
            latest if latest is not None else self.store.create(self.default_cwd)
        )
        self.current_cwd: str = os.path.abspath(
            os.path.expanduser(str(self.current_session.get("cwd") or self.default_cwd))
        )

        self._backend_starting = False
        self._backend_error = ""
        self._backend_started_at: float | None = None
        self._owner_thread: threading.Thread | None = None
        self._owner_stop: threading.Event | None = None
        self._owner_ready: threading.Event | None = None
        self._owner_state: dict[str, Any] | None = None

        self._turn_active = False
        self._cancel_event: threading.Event | None = None
        self._active_client: LlamaClient | None = None
        self._pending_approvals: dict[str, tuple[threading.Event, list[bool]]] = {}
        self._shutdown_done = False
        self._summaries_cache: tuple[tuple[int, int], list[dict[str, Any]]] | None = None

    def _cached_summaries(self) -> list[dict[str, Any]]:
        try:
            d = self.store.dir
            entries = [e for e in os.scandir(d) if e.name.endswith(".json")]
            newest = max((e.stat().st_mtime_ns for e in entries), default=0)
            key = (len(entries), newest)
        except OSError:
            return self.store.summaries()[:40]
        with self._lock:
            if self._summaries_cache and self._summaries_cache[0] == key:
                return self._summaries_cache[1]
        data = self.store.summaries()[:40]
        with self._lock:
            self._summaries_cache = (key, data)
        return data

    def allowed_hosts(self, actual_port: int | None = None) -> set[str]:
        p = int(actual_port or self.port)
        hosts = {
            f"127.0.0.1:{p}",
            f"localhost:{p}",
            f"[::1]:{p}",
            f"{self.host}:{p}",
        }
        if p == 80:
            hosts.update({"127.0.0.1", "localhost", "[::1]", self.host})
        return hosts

    def allowed_origins(self, actual_port: int | None = None) -> set[str]:
        return {f"http://{h}" for h in self.allowed_hosts(actual_port)}

    def _public_backend(self) -> dict[str, Any]:
        try:
            info = self.mgr.status_info()
        except Exception as exc:
            info = {
                "running": False,
                "healthy": False,
                "device_lost": False,
                "pid": None,
                "base_url": self.mgr.base_url,
                "health": {"error": str(exc)},
            }
        with self._lock:
            starting = self._backend_starting
            err = self._backend_error
            started_at = self._backend_started_at
        load_elapsed = round(time.monotonic() - started_at, 1) if (starting and started_at) else None
        state_word = "offline"
        if info.get("healthy"):
            state_word = "ready"
        elif info.get("running") and info.get("device_lost"):
            state_word = "device_lost"
        elif starting or info.get("running"):
            state_word = "loading"
        elif err:
            state_word = "error"
        return {
            "state": state_word,
            "running": bool(info.get("running")),
            "healthy": bool(info.get("healthy")),
            "device_lost": bool(info.get("device_lost")),
            "starting": starting,
            "load_elapsed": load_elapsed,
            "error": err,
            "pid": info.get("pid"),
            "base_url": info.get("base_url") or self.mgr.base_url,
            "model": os.path.basename(str(info.get("model") or self.cfg["backend"].get("model") or "")),
            "model_path": str(info.get("model") or self.cfg["backend"].get("model") or ""),
            "alias": info.get("alias") or self.cfg["backend"].get("alias") or "qwen4",
            "ctx_size": int(info.get("ctx_size") or self.cfg["backend"].get("ctx_size") or 32768),
            "spec_type": info.get("spec_type") or self.cfg["backend"].get("spec_type"),
            "spec_draft_n_max": info.get("spec_draft_n_max"),
            "uptime_seconds": info.get("uptime_seconds"),
            "config_exists": CONFIG_FILE.exists(),
        }

    @staticmethod
    def _total_ram_gib() -> float:
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / (1024**2), 1)
        except OSError:
            pass
        return 0.0

    def list_models(self) -> dict[str, Any]:
        cur_model = str(self.cfg["backend"].get("model") or "")
        return {
            "models": discover_models(cur_model),
            "current_model": cur_model,
            "current_alias": str(self.cfg["backend"].get("alias") or "qwen4"),
            "current_spec_type": str(self.cfg["backend"].get("spec_type") or "none"),
            "config_exists": CONFIG_FILE.exists(),
            "total_ram_gib": self._total_ram_gib(),
            "search_dirs": list(DEFAULT_SEARCH_DIRS),
        }

    def select_model(
        self,
        model_ref: str,
        spec_type: str | None = "auto",
        persist: bool = True,
        load: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self._turn_active:
                raise HarnessError("Cannot switch models while a response is streaming.")
        cur_model = str(self.cfg["backend"].get("model") or "")
        cur_spec = str(self.cfg["backend"].get("spec_type") or "none")
        models = discover_models(cur_model)
        chosen = resolve_model_choice(model_ref, models)
        resolved_spec = resolve_spec_type(spec_type or "auto", chosen)
        if resolved_spec not in ("draft-mtp", "none"):
            raise HarnessError("spec_type must be 'auto', 'draft-mtp', or 'none'")

        changed = (
            os.path.realpath(chosen["path"]) != (os.path.realpath(cur_model) if cur_model and os.path.isfile(cur_model) else "")
            or resolved_spec != cur_spec
        )
        self.cfg["backend"]["model"] = chosen["path"]
        self.cfg["backend"]["alias"] = chosen["alias"]
        self.cfg["backend"]["spec_type"] = resolved_spec
        self.mgr.b = self.cfg["backend"]
        if persist:
            save_config(self.cfg)
        info = self.mgr.status_info()
        if changed and info.get("running"):
            self.stop_backend()
        if load:
            self.start_backend_async()
        return {
            "selected": chosen,
            "spec_type": resolved_spec,
            "persisted": bool(persist),
            "loading": bool(load),
            "state": self.snapshot_state(),
        }

    def snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            sess = self.store.copy(self.current_session)
            effort = self.effort
            approval = self.approval
            cwd = self.current_cwd
            busy = self._turn_active
        dummy_client = LlamaClient(host="127.0.0.1", port=int(self.cfg["backend"]["port"]))
        agent = Agent(
            self.cfg,
            dummy_client,
            self.store,
            sess,
            approval=approval,
            effort=effort,
        )
        ctx = agent.describe_context()
        return {
            "version": __version__,
            "config_path": str(CONFIG_FILE),
            "state_dir": str(STATE_DIR),
            "backend": self._public_backend(),
            "runtime": {
                "cwd": cwd,
                "effort": effort,
                "approval": approval,
                "busy": busy,
                "keep_backend": self.keep_backend,
                "efforts": list(EFFORTS),
                "approval_modes": list(APPROVAL_MODES),
            },
            "context": ctx,
            "session": sess,
            "sessions": self._cached_summaries(),
            "tools": [
                {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", "").split(".")[0],
                    "policy": agent.registry.approval_policy(t["function"]["name"]),
                }
                for t in TOOL_SPECS
            ],
        }

    # ------------------------------------------------------------ backend ops
    def _ensure_owner_thread(self) -> tuple[threading.Event, threading.Thread | None]:
        """Run an owned llama-server on a dedicated long-lived thread.

        Linux ``PR_SET_PDEATHSIG`` triggers when the *spawning thread* exits,
        not only when the process exits, so the owner thread must stay alive
        for as long as llama-server should keep running.
        """
        with self._lock:
            existing = self._owner_thread
            ready = self._owner_ready
            if existing is not None and existing.is_alive() and ready is not None:
                return ready, existing
            stop_ev = threading.Event()
            ready_ev = threading.Event()
            self._owner_stop = stop_ev
            self._owner_ready = ready_ev
            self._owner_state = None
            self._backend_starting = True
            self._backend_error = ""
            self._backend_started_at = time.monotonic()

        def _owner() -> None:
            started_owned = False
            try:
                cur_state = self.mgr.read_state()
                cur_info = self.mgr.status_info()
                if cur_info.get("running") and cur_info.get("healthy") and not cur_info.get("device_lost"):
                    with self._lock:
                        self._owner_state = cur_state
                    return
                use_owned = not self.keep_backend
                st = self.mgr.ensure_ready(owned=use_owned)
                started_owned = use_owned
                with self._lock:
                    self._owner_state = st
            except Exception as exc:
                with self._lock:
                    self._backend_error = str(exc)
                return
            finally:
                with self._lock:
                    self._backend_starting = False
                    self._backend_started_at = None
                ready_ev.set()

            if started_owned:
                while not stop_ev.is_set() and self.mgr.is_managed_running():
                    stop_ev.wait(0.4)
            with self._lock:
                if self._owner_thread is threading.current_thread():
                    self._owner_thread = None
                    self._owner_stop = None
                    self._owner_ready = None
                    self._owner_state = None

        t = threading.Thread(target=_owner, daemon=True, name="foxilane-backend-owner")
        with self._lock:
            self._owner_thread = t
        t.start()
        return ready_ev, t

    def start_backend_async(self) -> dict[str, Any]:
        with self._lock:
            if self._backend_starting:
                return {"started": False, "status": "loading"}
        self._ensure_owner_thread()
        return {"started": True, "status": "loading"}

    def stop_backend(self) -> dict[str, Any]:
        self.cancel_turn()
        with self._lock:
            stop_ev = self._owner_stop
            owner_thread = self._owner_thread
        if stop_ev is not None:
            stop_ev.set()
        if owner_thread is not None and owner_thread is not threading.current_thread():
            owner_thread.join(timeout=25.0)
        is_main = threading.current_thread() is threading.main_thread()
        prev_int = None
        if is_main:
            prev_int = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            stopped, msg = self.mgr.stop()
        except HarnessError as exc:
            return {"stopped": False, "message": str(exc)}
        finally:
            if is_main and prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
        with self._lock:
            self._backend_error = ""
        return {"stopped": stopped, "message": msg}

    def ensure_backend_for_chat(
        self, emit: Callable[[str, dict[str, Any]], None], cancel_event: threading.Event
    ) -> dict[str, Any]:
        info = self.mgr.status_info()
        if info.get("running") and info.get("healthy") and not info.get("device_lost"):
            st = self.mgr.read_state()
            if st:
                return st
        model_path = str(self.cfg["backend"].get("model") or "")
        model_name = os.path.basename(model_path) or "model"
        total_bytes, shards = model_total_bytes(model_path) if model_path else (0, 1)
        size_part = (
            f" (~{total_bytes / (1024**3):.1f} GiB"
            + (f", {shards} parts" if shards > 1 else "")
            + ")"
            if total_bytes > 0
            else ""
        )
        emit(
            "notice",
            {
                "kind": "info",
                "text": f"Starting llama-server and loading {model_name}{size_part} (usually 30-90s on iGPU)...",
            },
        )
        ready_ev, _owner = self._ensure_owner_thread()
        emit("backend", self._public_backend())
        while not ready_ev.is_set():
            if cancel_event.is_set():
                self.stop_backend()
                raise KeyboardInterrupt("Cancelled while loading model")
            ready_ev.wait(timeout=0.4)
        with self._lock:
            err = self._backend_error
            st = self._owner_state
        if err:
            raise HarnessError(err)
        if not st:
            st = self.mgr.read_state()
        if not st:
            raise HarnessError("Backend failed to return state.")
        emit("backend", self._public_backend())
        return st

    # ------------------------------------------------------------ session ops
    def create_session(self, cwd: str | None = None, title: str = "") -> dict[str, Any]:
        with self._lock:
            if self._turn_active:
                raise HarnessError("Cannot switch sessions while a turn is running.")
            target = os.path.abspath(os.path.expanduser(cwd or self.current_cwd))
            if not os.path.isdir(target):
                raise HarnessError(f"Working directory does not exist: {target}")
            sess = self.store.create(target, title=title)
            self.current_session = sess
            self.current_cwd = target
        return self.snapshot_state()

    def select_session(self, sid: str) -> dict[str, Any]:
        with self._lock:
            if self._turn_active:
                raise HarnessError("Cannot switch sessions while a turn is running.")
            sess = self.store.resolve(sid)
            self.current_session = sess
            self.current_cwd = os.path.abspath(
                os.path.expanduser(str(sess.get("cwd") or self.default_cwd))
            )
        return self.snapshot_state()

    def delete_session(self, sid: str) -> dict[str, Any]:
        with self._lock:
            if self._turn_active and sid == self.current_session.get("id"):
                raise HarnessError("Cannot delete the active session while a turn is running.")
            ok = self.store.delete(sid)
            if not ok:
                raise SessionError(f"Session not found: {sid}")
            if sid == self.current_session.get("id"):
                latest = self.store.latest(cwd=self.current_cwd)
                self.current_session = latest or self.store.create(self.current_cwd)
                self.current_cwd = os.path.abspath(
                    os.path.expanduser(str(self.current_session.get("cwd") or self.default_cwd))
                )
        return self.snapshot_state()

    def update_settings(self, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "effort" in data and data["effort"] is not None:
                eff = str(data["effort"]).lower()
                if eff not in EFFORTS:
                    raise HarnessError(f"effort must be one of: {', '.join(EFFORTS)}")
                self.effort = eff
            if "approval" in data and data["approval"] is not None:
                app = str(data["approval"]).lower()
                if app not in APPROVAL_MODES:
                    raise HarnessError(f"approval must be one of: {', '.join(APPROVAL_MODES)}")
                self.approval = app
            if "cwd" in data and data["cwd"] is not None:
                new_cwd = os.path.abspath(os.path.expanduser(str(data["cwd"])))
                if not os.path.isdir(new_cwd):
                    raise HarnessError(f"Working directory does not exist: {new_cwd}")
                self.current_cwd = new_cwd
                self.current_session["cwd"] = new_cwd
                self.store.save(self.current_session)
            if "title" in data and data["title"] is not None:
                self.current_session["title"] = str(data["title"]).strip()[:120]
                self.store.save(self.current_session)
        return self.snapshot_state()

    def compact_current(self, target_tokens: int | None = None) -> dict[str, Any]:
        with self._lock:
            if self._turn_active:
                raise HarnessError("Cannot compact while a turn is running.")
            sess = self.current_session
            effort = self.effort
            approval = self.approval
        st = self.mgr.read_state() if self.mgr.status_info().get("healthy") else None
        client = (
            self._client_factory(self.cfg, st)
            if st
            else LlamaClient(host="127.0.0.1", port=int(self.cfg["backend"]["port"]))
        )
        agent = Agent(self.cfg, client, self.store, sess, approval=approval, effort=effort)
        res = agent.compact_now(target_tokens)
        return {"compaction": res, "state": self.snapshot_state()}

    # ------------------------------------------------------------ cancel / approve
    def cancel_turn(self) -> bool:
        with self._lock:
            ev = self._cancel_event
            client = self._active_client
            pending = list(self._pending_approvals.values())
            if ev is None:
                return False
            ev.set()
        for pev, decision in pending:
            decision[:] = [False]
            pev.set()
        if client is not None and hasattr(client, "cancel"):
            client.cancel()
        return True

    def resolve_approval(self, approval_id: str, allow: bool) -> bool:
        with self._lock:
            item = self._pending_approvals.pop(approval_id, None)
        if item is None:
            return False
        pev, decision = item
        decision[:] = [bool(allow)]
        pev.set()
        return True

    # ------------------------------------------------------------ streaming turn
    def begin_turn(
        self, prompt: str
    ) -> tuple["queue.Queue[tuple[str, dict[str, Any]] | None]", threading.Event]:
        text = str(prompt or "")
        if not text.strip():
            raise HarnessError("Prompt is empty.")
        with self._lock:
            if self._turn_active:
                raise HarnessError("A turn is already running. Wait or click Stop.")
            self._turn_active = True
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            session = self.current_session
            effort = self.effort
            approval = self.approval
            cwd = self.current_cwd

        events: "queue.Queue[tuple[str, dict[str, Any]] | None]" = queue.Queue()

        def request_approval(name: str, preview: str) -> bool:
            aid = secrets.token_hex(8)
            pev = threading.Event()
            decision = [False]
            with self._lock:
                self._pending_approvals[aid] = (pev, decision)
            events.put(("approval_request", {"id": aid, "name": name, "preview": preview}))
            deadline = time.monotonic() + 300.0
            while not pev.is_set():
                if cancel_event.is_set() or time.monotonic() >= deadline:
                    with self._lock:
                        self._pending_approvals.pop(aid, None)
                    return False
                pev.wait(timeout=0.2)
            return bool(decision[0])

        ui = WebUI(events, cancel_event, request_approval)

        def _run() -> None:
            try:
                state = self.ensure_backend_for_chat(lambda e, d: events.put((e, d)), cancel_event)
                client = self._client_factory(self.cfg, state)
                if hasattr(client, "reset_cancel"):
                    client.reset_cancel()
                with self._lock:
                    self._active_client = client
                agent = Agent(
                    self.cfg,
                    client,
                    self.store,
                    session,
                    ui=ui,
                    approval=approval,
                    effort=effort,
                    cwd_override=cwd,
                )
                result = agent.run_turn(text)
                events.put(
                    (
                        "done",
                        {
                            "stop_reason": result.stop_reason,
                            "steps": result.steps,
                            "tool_calls": result.tool_calls,
                            "elapsed": round(float(result.elapsed), 2),
                            "state": self.snapshot_state(),
                        },
                    )
                )
            except KeyboardInterrupt:
                events.put(("cancelled", {"state": self.snapshot_state()}))
            except HarnessError as exc:
                events.put(("error", {"message": str(exc), "state": self.snapshot_state()}))
            except Exception as exc:
                events.put(
                    (
                        "error",
                        {
                            "message": f"Unexpected {type(exc).__name__}: {exc}",
                            "state": self.snapshot_state(),
                        },
                    )
                )
            finally:
                ui.close()
                with self._lock:
                    self._turn_active = False
                    self._cancel_event = None
                    self._active_client = None
                    for pev, decision in self._pending_approvals.values():
                        decision[:] = [False]
                        pev.set()
                    self._pending_approvals.clear()
                events.put(None)

        threading.Thread(target=_run, daemon=True).start()
        return events, cancel_event

    def shutdown(self) -> tuple[bool, str]:
        with self._lock:
            if self._shutdown_done:
                return False, ""
            self._shutdown_done = True
        self.cancel_turn()
        if self.keep_backend:
            return False, "backend kept running"
        return self.stop_backend()["stopped"], "stopped"


def _make_handler(app: FoxilaneWebApp, server_port_ref: list[int]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _port(self) -> int:
            return server_port_ref[0] or app.port

        def _host_ok(self) -> bool:
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            return host_hdr in {h.lower() for h in app.allowed_hosts(self._port())}

        def _origin_ok(self) -> bool:
            origin = (self.headers.get("Origin") or "").strip().lower()
            if not origin:
                return True
            return origin in {o.lower() for o in app.allowed_origins(self._port())}

        def _csrf_ok(self) -> bool:
            token = self.headers.get("X-Foxilane-Token") or ""
            return secrets.compare_digest(token, app.csrf_token)

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length") or "0"
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise HarnessError("Invalid Content-Length") from exc
            if length < 0 or length > _MAX_BODY_BYTES:
                raise HarnessError("Request body too large")
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise HarnessError(f"Invalid JSON body: {exc}") from exc
            if not isinstance(data, dict):
                raise HarnessError("JSON body must be an object")
            return data

        def _guard_api_write(self) -> bool:
            if not self._host_ok() or not self._origin_ok() or not self._csrf_ok():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden request origin or token"})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._host_ok():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid Host header"})
                return
            path = urllib.parse.urlparse(self.path).path
            if path in ("/", "/index.html"):
                html = (ASSETS_DIR / "index.html").read_text(encoding="utf-8")
                html = html.replace("__FOXILANE_TOKEN__", app.csrf_token)
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html.encode("utf-8"))
                return
            if path == "/web.css":
                data = (ASSETS_DIR / "web.css").read_bytes()
                self._send_bytes(HTTPStatus.OK, "text/css; charset=utf-8", data)
                return
            if path == "/web.js":
                data = (ASSETS_DIR / "web.js").read_bytes()
                self._send_bytes(HTTPStatus.OK, "application/javascript; charset=utf-8", data)
                return
            if path == "/api/state":
                self._send_json(HTTPStatus.OK, app.snapshot_state())
                return
            if path == "/api/models":
                self._send_json(HTTPStatus.OK, app.list_models())
                return
            if path == "/api/sessions":
                self._send_json(HTTPStatus.OK, {"sessions": app.store.summaries()[:40]})
                return
            if path.startswith("/api/sessions/"):
                sid = urllib.parse.unquote(path[len("/api/sessions/") :])
                try:
                    self._send_json(HTTPStatus.OK, app.store.resolve(sid))
                except HarnessError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._guard_api_write():
                return
            path = urllib.parse.urlparse(self.path).path
            try:
                data = self._read_json()
                if path == "/api/backend/start":
                    self._send_json(HTTPStatus.OK, app.start_backend_async())
                    return
                if path == "/api/backend/stop":
                    self._send_json(HTTPStatus.OK, app.stop_backend())
                    return
                if path == "/api/models/select":
                    res = app.select_model(
                        str(data.get("model") or ""),
                        spec_type=data.get("spec_type", "auto"),
                        persist=bool(data.get("persist", True)),
                        load=bool(data.get("load", False)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/sessions":
                    res = app.create_session(
                        cwd=data.get("cwd"),
                        title=str(data.get("title") or ""),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/sessions/select":
                    self._send_json(HTTPStatus.OK, app.select_session(str(data.get("id") or "")))
                    return
                if path == "/api/settings":
                    self._send_json(HTTPStatus.OK, app.update_settings(data))
                    return
                if path == "/api/compact":
                    target = data.get("target_tokens")
                    target_int = int(target) if target not in (None, "") else None
                    self._send_json(HTTPStatus.OK, app.compact_current(target_int))
                    return
                if path == "/api/cancel":
                    self._send_json(HTTPStatus.OK, {"cancelled": app.cancel_turn()})
                    return
                if path == "/api/approval":
                    aid = str(data.get("id") or "")
                    allow = bool(data.get("allow", False))
                    self._send_json(HTTPStatus.OK, {"resolved": app.resolve_approval(aid, allow)})
                    return
                if path == "/api/chat":
                    self._stream_chat(str(data.get("prompt") or ""))
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except HarnessError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def do_DELETE(self) -> None:  # noqa: N802
            if not self._guard_api_write():
                return
            path = urllib.parse.urlparse(self.path).path
            if path.startswith("/api/sessions/"):
                sid = urllib.parse.unquote(path[len("/api/sessions/") :])
                try:
                    self._send_json(HTTPStatus.OK, app.delete_session(sid))
                except HarnessError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def _stream_chat(self, prompt: str) -> None:
            events, cancel_event = app.begin_turn(prompt)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while True:
                    try:
                        item = events.get(timeout=8.0)
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    if item is None:
                        break
                    ev_name, payload = item
                    self.wfile.write(_format_sse(ev_name, payload))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel_event.set()
                app.cancel_turn()
            finally:
                self.close_connection = True

    return Handler


def create_server(app: FoxilaneWebApp) -> ThreadingHTTPServer:
    port_ref = [app.port]
    handler_cls = _make_handler(app, port_ref)
    server = ThreadingHTTPServer((app.host, app.port), handler_cls)
    server.daemon_threads = True
    actual_port = int(server.server_address[1])
    port_ref[0] = actual_port
    app.port = actual_port
    return server


def run_web_server(
    host: str = "127.0.0.1",
    port: int = 4173,
    cwd: str | None = None,
    effort: str | None = None,
    approval: str | None = None,
    keep_backend: bool = False,
    open_browser: bool = True,
    preload: bool = False,
    model: str | None = None,
    spec_type: str | None = None,
) -> int:
    cfg = load_config(create=False)
    if model:
        models = discover_models(str(cfg["backend"].get("model") or ""))
        chosen = resolve_model_choice(str(model), models)
        cfg["backend"]["model"] = chosen["path"]
        cfg["backend"]["alias"] = chosen["alias"]
        cfg["backend"]["spec_type"] = resolve_spec_type(spec_type or "auto", chosen)
    elif spec_type:
        models = discover_models(str(cfg["backend"].get("model") or ""))
        cur = next((m for m in models if m["active"]), None) or {"recommended_spec_type": "none"}
        cfg["backend"]["spec_type"] = resolve_spec_type(spec_type, cur)
    app = FoxilaneWebApp(
        cfg,
        host=host,
        port=port,
        cwd=cwd,
        effort=effort,
        approval=approval,
        keep_backend=keep_backend,
    )
    server = create_server(app)
    url = f"http://{app.host}:{app.port}/"
    print(f"Foxilane web chat ready at {url}", flush=True)
    if keep_backend:
        print("Backend will stay loaded in RAM after exit (--keep-backend).", flush=True)
    else:
        print("Model loads on demand and unloads automatically when this server stops.", flush=True)

    is_main = threading.current_thread() is threading.main_thread()
    stop_flag = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_flag.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    prev_int = None
    prev_term = None
    prev_hup = None
    if is_main:
        prev_int = signal.getsignal(signal.SIGINT)
        prev_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)
        if hasattr(signal, "SIGHUP"):
            prev_hup = signal.getsignal(signal.SIGHUP)
            signal.signal(signal.SIGHUP, _on_signal)

    if preload:
        app.start_backend_async()
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        with contextlib.suppress(Exception):
            server.server_close()
        stopped, _msg = app.shutdown()
        if is_main:
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
            if prev_hup is not None and hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, prev_hup)
        if stopped:
            print("Unloaded llama-server and freed RAM.", flush=True)
    return 0
