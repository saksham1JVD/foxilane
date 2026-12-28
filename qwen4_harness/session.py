"""JSON session persistence for qwen4-harness."""

from __future__ import annotations

import contextlib
import copy
import datetime as _dt
import json
import os
import re
import secrets
from pathlib import Path
from typing import Any

from .config import SESSIONS_DIR
from .errors import SessionError

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _default_stats() -> dict[str, Any]:
    return {
        "model_calls": 0,
        "tool_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "draft_tokens": 0,
        "accepted_draft_tokens": 0,
    }


def new_session(cwd: str, title: str = "") -> dict[str, Any]:
    now = _dt.datetime.now().astimezone()
    sid = now.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    return {
        "version": 1,
        "id": sid,
        "title": title,
        "cwd": os.path.abspath(os.path.expanduser(cwd)),
        "created_at": now.isoformat(timespec="seconds"),
        "updated_at": now.isoformat(timespec="seconds"),
        "messages": [],
        "compaction_note": "",
        "compaction_count": 0,
        "stats": _default_stats(),
    }


def _normalize_loaded(session: dict[str, Any], sid: str) -> dict[str, Any]:
    base = new_session(session.get("cwd") or os.getcwd(), str(session.get("title") or ""))
    base.update(session)
    base["id"] = sid
    base.setdefault("version", 1)
    base.setdefault("title", "")
    base.setdefault("cwd", os.getcwd())
    base.setdefault("created_at", _now_iso())
    base.setdefault("updated_at", base["created_at"])
    base.setdefault("messages", [])
    base.setdefault("compaction_note", "")
    base.setdefault("compaction_count", 0)
    stats = _default_stats()
    if isinstance(base.get("stats"), dict):
        stats.update(base["stats"])
    base["stats"] = stats
    if not isinstance(base["messages"], list):
        raise SessionError(f"Session {sid} is corrupt: 'messages' must be a list")
    return base


class SessionStore:
    def __init__(self, directory: Path | str | None = None) -> None:
        self.dir = Path(directory) if directory is not None else SESSIONS_DIR
        self.dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, sid: str) -> Path:
        if not _ID_RE.match(sid or ""):
            raise SessionError(f"Invalid session id: {sid!r}")
        return self.dir / f"{sid}.json"

    def create(self, cwd: str, title: str = "") -> dict[str, Any]:
        for _ in range(5):
            session = new_session(cwd, title=title)
            p = self.path_for(session["id"])
            if not p.exists():
                self.save(session)
                return session
        raise SessionError("Could not allocate a unique session id")

    def save(self, session: dict[str, Any]) -> None:
        sid = str(session.get("id") or "")
        path = self.path_for(sid)
        session["updated_at"] = _now_iso()
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(2)}")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(session, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except OSError as exc:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise SessionError(f"Could not save session {sid}: {exc}") from exc

    def load(self, sid: str) -> dict[str, Any]:
        p = self.path_for(sid)
        if not p.exists():
            raise SessionError(f"Session not found: {sid}")
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SessionError(f"Could not read session {sid}: {exc}") from exc
        if not isinstance(raw, dict):
            raise SessionError(f"Session {sid} is corrupt")
        return _normalize_loaded(raw, sid)

    def list(self) -> list[dict[str, Any]]:
        sessions: list[dict[str, Any]] = []
        if not self.dir.exists():
            return sessions
        for p in self.dir.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or not data.get("id"):
                continue
            sessions.append(data)
        sessions.sort(key=lambda s: str(s.get("updated_at") or ""), reverse=True)
        return sessions

    def summaries(self) -> list[dict[str, Any]]:
        out = []
        for s in self.list():
            stats = s.get("stats") if isinstance(s.get("stats"), dict) else {}
            out.append(
                {
                    "id": s.get("id"),
                    "title": s.get("title") or "",
                    "cwd": s.get("cwd") or "",
                    "created_at": s.get("created_at"),
                    "updated_at": s.get("updated_at"),
                    "messages": len(s.get("messages") or []),
                    "model_calls": stats.get("model_calls", 0),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "compaction_count": s.get("compaction_count", 0),
                }
            )
        return out

    def latest(self, cwd: str | None = None) -> dict[str, Any] | None:
        want = os.path.abspath(os.path.expanduser(cwd)) if cwd else None
        for s in self.list():  # already newest-first
            if want and os.path.abspath(os.path.expanduser(str(s.get("cwd") or ""))) != want:
                continue
            sid = str(s["id"])
            try:
                return self.load(sid)
            except SessionError:
                continue
        return None

    def resolve(self, ref: str, cwd: str | None = None) -> dict[str, Any]:
        if not ref:
            raise SessionError("Session id is required")
        low = ref.strip().lower()
        if low in ("latest", "last"):
            s = self.latest(cwd)
            if s is None:
                raise SessionError("No previous session found")
            return s
        try:
            return self.load(ref)
        except SessionError as exc:
            if not _ID_RE.match(ref):
                raise
            first_error = exc
        # Prefix lookup
        matches = []
        for s in self.list():
            sid = str(s.get("id") or "")
            if sid.startswith(ref):
                matches.append(sid)
        if len(matches) == 1:
            return self.load(matches[0])
        if len(matches) > 1:
            raise SessionError(f"Session id prefix '{ref}' is ambiguous: {', '.join(matches[:6])}")
        raise first_error

    def delete(self, sid: str) -> bool:
        p = self.path_for(sid)
        try:
            p.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise SessionError(f"Could not delete session {sid}: {exc}") from exc

    def copy(self, session: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(session)
