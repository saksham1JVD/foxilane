"""Managed llama.cpp server lifecycle for foxilane.

The backend is started detached (own session / process group) so it keeps
serving across CLI invocations and model loading only happens once. State is
kept in ``backend.json`` under the XDG state directory, and the server is
protected with a generated API key that only the harness reads.
"""

from __future__ import annotations

import contextlib
import ctypes
import datetime as _dt
import fcntl
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator

from .config import STATE_DIR, ensure_dirs
from .errors import BackendError

LOG_DIR = STATE_DIR / "logs"
LOG_FILE = LOG_DIR / "llama-server.log"
STATE_FILE = STATE_DIR / "backend.json"
LOCK_FILE = STATE_DIR / "backend.lock"
API_KEY_FILE = STATE_DIR / "api_key"

# Flags that take a value; known so we can present the command line cleanly.
_FLAG_NAMES = {
    "gpu_layers": "-ngl",
    "ctx_size": "-c",
    "parallel": "-np",
    "threads": "-t",
    "batch_size": "-b",
    "ubatch_size": "-ub",
    "flash_attn": "-fa",
    "cache_type_k": "-ctk",
    "cache_type_v": "-ctv",
    "load_mode": "-lm",
}


def _now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


_PR_SET_PDEATHSIG = 1


def _make_pdeathsig_preexec(parent_pid: int) -> Callable[[], None] | None:
    """Return a preexec_fn that kills llama-server when the spawning thread/process dies (Linux)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
    except OSError:
        return None

    def _preexec() -> None:
        try:
            libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
        except Exception:
            return
        # Close the fork-to-prctl race window if the parent already exited.
        if os.getppid() != parent_pid:
            os._exit(1)

    return _preexec


def _proc_starttime(pid: int) -> int | None:
    """Process start time in clock ticks from /proc/<pid>/stat (Linux)."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    try:
        after_comm = raw.rsplit(")", 1)[1].split()
        return int(after_comm[19])
    except (IndexError, ValueError):
        return None


def _proc_cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part]


def _pid_alive(pid: int, starttime: int | None = None) -> bool:
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    if starttime is not None:
        actual = _proc_starttime(pid)
        if actual is None or actual != starttime:
            return False
    return True


def _port_free(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _http_json(url: str, api_key: str = "", timeout: float = 3.0) -> tuple[int, Any]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(2_000_000)
            try:
                body: Any = json.loads(raw.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                body = raw.decode("utf-8", errors="replace")
            return resp.status, body
    except urllib.error.HTTPError as exc:
        raw = exc.read(200_000) if hasattr(exc, "read") else b""
        try:
            body = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            body = raw.decode("utf-8", errors="replace") or str(exc.reason)
        return exc.code, body
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return 0, str(reason)


def _host_for_client(host: str) -> str:
    if host in ("0.0.0.0", "::", "*"):
        return "127.0.0.1"
    return host


class BackendManager:
    def __init__(
        self,
        cfg: dict[str, Any],
        state_dir: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.b = cfg["backend"]
        global STATE_DIR
        if state_dir is not None:
            self.state_dir = Path(state_dir)
            self.log_dir = self.state_dir / "logs"
            self.log_file = self.log_dir / "llama-server.log"
            self.state_file = self.state_dir / "backend.json"
            self.lock_file = self.state_dir / "backend.lock"
            self.api_key_file = self.state_dir / "api_key"
        else:
            self.state_dir = STATE_DIR
            self.log_dir = LOG_DIR
            self.log_file = LOG_FILE
            self.state_file = STATE_FILE
            self.lock_file = LOCK_FILE
            self.api_key_file = API_KEY_FILE
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.client_host = _host_for_client(self.b["host"])
        self.base_url = f"http://{self.client_host}:{self.b['port']}"

    # ------------------------------------------------------------------ state
    def read_state(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _write_state(self, state: dict[str, Any]) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_name(f".{self.state_file.name}.tmp-{os.getpid()}")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(state, fh, indent=2, sort_keys=True)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.state_file)
        finally:
            with contextlib.suppress(OSError):
                if tmp.exists():
                    tmp.unlink()

    def _clear_state(self) -> None:
        with contextlib.suppress(OSError):
            self.state_file.unlink()

    @contextlib.contextmanager
    def _lock(self) -> Iterator[None]:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with open(self.lock_file, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _managed_pid(self, state: dict[str, Any] | None = None) -> int | None:
        state = state if state is not None else self.read_state()
        if not state:
            return None
        pid = state.get("pid")
        starttime = state.get("starttime")
        if not isinstance(pid, int):
            return None
        if not _pid_alive(pid, starttime if isinstance(starttime, int) else None):
            return None
        cmdline = _proc_cmdline(pid)
        # Guard against PID reuse by verifying the command line still points at
        # the configured server binary or port.
        joined = " ".join(cmdline)
        if cmdline and not (
            str(self.b["port"]) in joined or os.path.basename(str(self.b["binary"])) in joined
        ):
            return None
        return pid

    def is_managed_running(self, state: dict[str, Any] | None = None) -> bool:
        return self._managed_pid(state) is not None

    # --------------------------------------------------------------- http api
    def health(self, timeout: float = 2.0, api_key: str | None = None) -> tuple[bool, Any]:
        if api_key is None:
            state = self.read_state() or {}
            api_key = str(state.get("api_key") or "")
        status, body = _http_json(f"{self.base_url}/health", api_key=api_key, timeout=timeout)
        ok = status == 200 and (not isinstance(body, dict) or body.get("status") in (None, "ok"))
        return ok, body

    def props(self, timeout: float = 5.0) -> dict[str, Any]:
        state = self.read_state() or {}
        status, body = _http_json(
            f"{self.base_url}/props", api_key=str(state.get("api_key") or ""), timeout=timeout
        )
        if status != 200 or not isinstance(body, dict):
            raise BackendError(f"Could not read /props (HTTP {status}): {str(body)[:300]}")
        return body

    def log_tail(self, lines: int = 40) -> str:
        try:
            with open(self.log_file, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.readlines()
        except OSError:
            return ""
        return "".join(content[-max(1, lines) :])

    def _log_device_lost(self) -> bool:
        """True if the current server run logged a fatal Vulkan device loss.

        `/health` keeps returning ok after the i915 GPU context resets, so the
        log is the only reliable local signal that the backend needs a restart.
        """
        try:
            with open(self.log_file, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - 512 * 1024))
                text = fh.read().decode("utf-8", errors="replace")
        except OSError:
            return False
        marker = "===== foxilane start "
        idx = text.rfind(marker)
        if idx >= 0:
            text = text[idx:]
        low = text.lower()
        return "device lost on vulkan" in low or "device_lost" in low

    # --------------------------------------------------------------- commands
    def build_command(self, api_key: str) -> list[str]:
        b = self.b
        cmd: list[str] = [
            str(b["binary"]),
            "-m",
            str(b["model"]),
            "--alias",
            str(b["alias"]),
            "--host",
            str(b["host"]),
            "--port",
            str(b["port"]),
            "--api-key-file",
            str(self.api_key_file),
            "--jinja",
            "--no-webui",
            "--metrics",
            "--slots",
            "--no-reasoning-preserve",
            "--reasoning-format",
            "deepseek",
        ]
        for key, flag in _FLAG_NAMES.items():
            value = b.get(key)
            if value is None or value == "":
                continue
            cmd.extend([flag, str(value)])
        spec_type = str(b.get("spec_type") or "none")
        cmd.extend(["--spec-type", spec_type])
        if spec_type != "none":
            cmd.extend(["--spec-draft-n-max", str(b.get("spec_draft_n_max", 2))])
            cmd.extend(["--spec-draft-p-min", str(b.get("spec_draft_p_min", 0.0))])
            cmd.extend(["--spec-draft-sampling", str(b.get("spec_draft_sampling", "greedy"))])
        mmproj = str(b.get("mmproj") or "").strip()
        if mmproj:
            cmd.extend(["--mmproj", os.path.expanduser(mmproj)])
        extra = b.get("extra_args") or []
        if isinstance(extra, list):
            cmd.extend(str(x) for x in extra)
        return cmd

    def _prepare_key(self) -> str:
        key = secrets.token_urlsafe(32)
        self.api_key_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.api_key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(key + "\n")
        return key

    def _validate_paths(self) -> None:
        binary = os.path.expanduser(str(self.b["binary"]))
        model = os.path.expanduser(str(self.b["model"]))
        if not os.path.isfile(binary):
            raise BackendError(f"llama-server binary not found: {binary}")
        if not os.access(binary, os.X_OK):
            raise BackendError(f"llama-server binary is not executable: {binary}")
        if not os.path.isfile(model):
            raise BackendError(f"model file not found: {model}")
        mmproj = str(self.b.get("mmproj") or "").strip()
        if mmproj and not os.path.isfile(os.path.expanduser(mmproj)):
            raise BackendError(f"mmproj file not found: {os.path.expanduser(mmproj)}")

    def _maybe_set_power_profile(self, state: dict[str, Any]) -> None:
        if not self.b.get("manage_power_profile"):
            return
        tool = shutil.which("powerprofilesctl")
        if not tool:
            return
        try:
            cur = subprocess.run([tool, "get"], capture_output=True, text=True, timeout=5)
            previous = cur.stdout.strip() if cur.returncode == 0 else ""
            if previous:
                state["previous_power_profile"] = previous
            if previous != self.b.get("power_profile"):
                subprocess.run(
                    [tool, "set", str(self.b.get("power_profile"))],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
        except (OSError, subprocess.SubprocessError):
            pass

    def _restore_power_profile(self, state: dict[str, Any] | None) -> None:
        if not state or not self.b.get("manage_power_profile"):
            return
        previous = state.get("previous_power_profile")
        if not previous:
            return
        tool = shutil.which("powerprofilesctl")
        if not tool:
            return
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run([tool, "set", str(previous)], capture_output=True, text=True, timeout=5)

    def _wait_ready(
        self,
        state: dict[str, Any],
        timeout: float,
        on_wait: Callable[[], None] | None = None,
        poll: float = 0.5,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        api_key = str(state.get("api_key") or "")
        while True:
            if not _pid_alive(int(state["pid"]), state.get("starttime")):
                tail = self.log_tail(30)
                self._clear_state()
                raise BackendError(
                    "llama-server exited during startup."
                    + (f"\n--- last log lines ---\n{tail}" if tail else "")
                )
            ok, body = self.health(timeout=1.5, api_key=api_key)
            if ok:
                return state
            if time.monotonic() >= deadline:
                tail = self.log_tail(20)
                raise BackendError(
                    f"llama-server did not become ready within {int(timeout)}s "
                    f"(last health response: {str(body)[:200]}). "
                    f"It is still running as PID {state['pid']}; check: foxilane backend logs\n"
                    + (f"--- last log lines ---\n{tail}" if tail else "")
                )
            if on_wait:
                on_wait()
                on_wait = None
            time.sleep(poll)

    def start(
        self,
        on_spawn: Callable[[dict[str, Any]], None] | None = None,
        timeout: float | None = None,
        owned: bool = False,
    ) -> dict[str, Any]:
        """Start the server and wait for /health.

        When ``owned=True`` (llama-cli style), the child is bound to the
        spawning thread/process via Linux ``PR_SET_PDEATHSIG=SIGTERM`` so even
        a crash or ``kill -9`` cannot leave ``llama-server`` orphaned in RAM.
        """
        with self._lock():
            return self._start_locked(on_spawn=on_spawn, timeout=timeout, owned=owned)

    def _start_locked(
        self,
        on_spawn: Callable[[dict[str, Any]], None] | None = None,
        timeout: float | None = None,
        owned: bool = False,
    ) -> dict[str, Any]:
        ensure_dirs()
        existing = self.read_state()
        if self._managed_pid(existing) is not None:
            ok, _ = self.health(
                timeout=1.5, api_key=str((existing or {}).get("api_key") or "")
            )
            if ok and not self._log_device_lost():
                return existing  # type: ignore[return-value]
            if self._log_device_lost():
                # `/health` lies after a GPU context reset; replace the process.
                self._terminate(existing or {})
                existing = None
            else:
                return self._wait_ready(existing, timeout or float(self.b.get("startup_timeout", 180)))  # type: ignore[arg-type]

        # Stale state file (process gone): clean up before a fresh start.
        if existing:
            self._restore_power_profile(existing)
            self._clear_state()

        self._validate_paths()
        host = str(self.b["host"])
        port = int(self.b["port"])
        if not _port_free(host, port):
            raise BackendError(
                f"Port {host}:{port} is already in use by another process. "
                f"Stop it, or change backend.port in the harness config."
            )

        key = self._prepare_key()
        cmd = self.build_command(key)
        env = os.environ.copy()
        env.setdefault("LLAMA_ARG_NO_WEBUI", "1")
        for k, v in (self.b.get("env") or {}).items():
            env[str(k)] = str(v)

        # Keep the log bounded; rotate at ~8 MB.
        with contextlib.suppress(OSError):
            if self.log_file.exists() and self.log_file.stat().st_size > 8 * 1024 * 1024:
                self.log_file.replace(self.log_file.with_suffix(".log.1"))
        logf = open(self.log_file, "ab", buffering=0)
        try:
            stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            logf.write(f"\n===== foxilane start {stamp} =====\n".encode())
            preexec = _make_pdeathsig_preexec(os.getpid()) if owned else None
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=logf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=preexec,
                env=env,
                cwd=None,
            )
        except OSError as exc:
            logf.close()
            raise BackendError(f"Could not start llama-server: {exc}") from exc
        finally:
            with contextlib.suppress(Exception):
                logf.close()

        state: dict[str, Any] = {
            "pid": proc.pid,
            "starttime": _proc_starttime(proc.pid),
            "host": host,
            "port": port,
            "client_host": self.client_host,
            "base_url": self.base_url,
            "api_key": key,
            "alias": str(self.b["alias"]),
            "model": str(self.b["model"]),
            "binary": str(self.b["binary"]),
            "ctx_size": int(self.b["ctx_size"]),
            "parallel": int(self.b.get("parallel", 1)),
            "spec_type": str(self.b.get("spec_type") or "none"),
            "spec_draft_n_max": int(self.b.get("spec_draft_n_max", 2)),
            "log": str(self.log_file),
            "started_at": _now_iso(),
            "owned": bool(owned),
            "owner_pid": os.getpid() if owned else None,
            "cmd": cmd,
            "config_summary": {
                "threads": self.b.get("threads"),
                "batch_size": self.b.get("batch_size"),
                "ubatch_size": self.b.get("ubatch_size"),
                "flash_attn": self.b.get("flash_attn"),
                "cache_type_k": self.b.get("cache_type_k"),
                "cache_type_v": self.b.get("cache_type_v"),
                "load_mode": self.b.get("load_mode"),
                "gpu_layers": self.b.get("gpu_layers"),
                "spec_draft_p_min": self.b.get("spec_draft_p_min"),
                "spec_draft_sampling": self.b.get("spec_draft_sampling"),
                "mmproj": self.b.get("mmproj"),
            },
        }
        self._maybe_set_power_profile(state)
        self._write_state(state)
        if on_spawn:
            on_spawn(state)
        try:
            return self._wait_ready(
                state, timeout if timeout is not None else float(self.b.get("startup_timeout", 180))
            )
        except BackendError:
            # Leave a live-but-slow server alone if it is still loading; only
            # clear state when the process actually died.
            if not _pid_alive(proc.pid, state.get("starttime")):
                self._restore_power_profile(state)
                self._clear_state()
            raise

    def ensure_ready(
        self,
        on_spawn: Callable[[dict[str, Any]], None] | None = None,
        on_wait: Callable[[], None] | None = None,
        timeout: float | None = None,
        owned: bool = False,
    ) -> dict[str, Any]:
        """Return state for a healthy backend, starting it if needed."""
        state = self.read_state()
        if self._managed_pid(state) is not None:
            api_key = str((state or {}).get("api_key") or "")
            ok, _ = self.health(timeout=2.0, api_key=api_key)
            if ok and not self._log_device_lost():
                return state  # type: ignore[return-value]
            if self._log_device_lost():
                self.stop()
                return self.start(on_spawn=on_spawn, timeout=timeout, owned=owned)
            if on_wait:
                on_wait()
            with self._lock():
                state = self.read_state()
                if self._managed_pid(state) is not None:
                    ok, _ = self.health(timeout=1.5, api_key=str((state or {}).get("api_key") or ""))
                    if ok and not self._log_device_lost():
                        return state  # type: ignore[return-value]
                    if self._log_device_lost():
                        self._terminate(state or {})
                        return self._start_locked(on_spawn=on_spawn, timeout=timeout, owned=owned)
                    return self._wait_ready(
                        state, timeout or float(self.b.get("startup_timeout", 180))  # type: ignore[arg-type]
                    )
                return self._start_locked(on_spawn=on_spawn, timeout=timeout, owned=owned)

        with self._lock():
            # Re-check under the lock: another process may have started it.
            state = self.read_state()
            if self._managed_pid(state) is not None:
                ok, _ = self.health(timeout=2.0, api_key=str((state or {}).get("api_key") or ""))
                if ok and not self._log_device_lost():
                    return state  # type: ignore[return-value]
                if self._log_device_lost():
                    self._terminate(state or {})
                    return self._start_locked(on_spawn=on_spawn, timeout=timeout, owned=owned)
                if on_wait:
                    on_wait()
                return self._wait_ready(
                    state, timeout or float(self.b.get("startup_timeout", 180))  # type: ignore[arg-type]
                )
            return self._start_locked(on_spawn=on_spawn, timeout=timeout, owned=owned)

    def _terminate(self, state: dict[str, Any], timeout: float = 20.0) -> None:
        """Stop the recorded process (if still alive) and clear managed state."""
        pid = self._managed_pid(state)
        if pid is not None:
            try:
                pgid = os.getpgid(pid)
            except ProcessLookupError:
                pgid = pid
            # Prefer the recorded process group (server was started in a new session).
            try:
                os.killpg(pgid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if not _pid_alive(pid, state.get("starttime")):
                    break
                time.sleep(0.2)
            if _pid_alive(pid, state.get("starttime")):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.kill(pid, signal.SIGKILL)
                for _ in range(25):
                    if not _pid_alive(pid, state.get("starttime")):
                        break
                    time.sleep(0.1)
        self._restore_power_profile(state)
        self._clear_state()
        with contextlib.suppress(OSError):
            self.api_key_file.unlink()

    def stop(self, timeout: float = 20.0) -> tuple[bool, str]:
        with self._lock():
            state = self.read_state()
            if not state:
                return False, "No managed backend is recorded."
            pid = self._managed_pid(state)
            if pid is None:
                self._terminate(state)
                return False, "Backend was not running (removed stale state)."
            self._terminate(state, timeout=timeout)
            return True, f"Stopped llama-server (PID {pid})."

    def restart(
        self,
        on_spawn: Callable[[dict[str, Any]], None] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        self.stop()
        return self.ensure_ready(on_spawn=on_spawn, timeout=timeout)

    # ----------------------------------------------------------------- status
    def status_info(self) -> dict[str, Any]:
        state = self.read_state()
        pid = self._managed_pid(state) if state else None
        running = pid is not None
        healthy = False
        device_lost = False
        health_body: Any = None
        if state and running:
            healthy, health_body = self.health(
                timeout=1.5, api_key=str(state.get("api_key") or "")
            )
            device_lost = self._log_device_lost()
            if device_lost:
                healthy = False
        port_in_use = not _port_free(str(self.b["host"]), int(self.b["port"]))
        uptime = None
        if state and state.get("started_at"):
            try:
                started = _dt.datetime.fromisoformat(str(state["started_at"]))
                uptime = max(0, int((_dt.datetime.now().astimezone() - started).total_seconds()))
            except ValueError:
                pass
        safe_state: dict[str, Any] | None = None
        if isinstance(state, dict):
            safe_state = {k: v for k, v in state.items() if k != "api_key"}
        return {
            "managed": state is not None,
            "owned": bool((state or {}).get("owned", False)),
            "owner_pid": (state or {}).get("owner_pid"),
            "running": running,
            "healthy": healthy,
            "device_lost": device_lost,
            "pid": pid,
            "base_url": self.base_url,
            "port": int(self.b["port"]),
            "port_in_use": port_in_use,
            "started_at": (state or {}).get("started_at"),
            "uptime_seconds": uptime,
            "model": (state or {}).get("model") or self.b.get("model"),
            "alias": (state or {}).get("alias") or self.b.get("alias"),
            "ctx_size": (state or {}).get("ctx_size") or self.b.get("ctx_size"),
            "parallel": (state or {}).get("parallel") or self.b.get("parallel"),
            "spec_type": (state or {}).get("spec_type") or self.b.get("spec_type"),
            "spec_draft_n_max": (state or {}).get("spec_draft_n_max")
            or self.b.get("spec_draft_n_max"),
            "log": str(self.log_file),
            "health": (
                {"error": "Vulkan device lost; restart required (foxilane backend restart)"}
                if device_lost
                else (health_body if not healthy else "ok")
            ),
            "state": safe_state,
        }
