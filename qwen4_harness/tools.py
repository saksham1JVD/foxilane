"""Tool definitions and implementations for qwen4-harness.

Only the standard library is used. Tool outputs are deliberately bounded: on
this integrated GPU every extra token of prompt costs real prefill time.
"""

from __future__ import annotations

import contextlib
import fnmatch
import glob as globmod
import html
import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Callable

from .errors import ToolError

MUTATING_TOOLS = {"run_shell", "write_file", "edit_file"}
SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".cache",
}
MAX_READ_LINE_CHARS = 1000

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Run a bash command in the working directory. Returns combined stdout and stderr, "
                "the exit code, and notes if the command times out. Use for builds, tests, git, package "
                "commands and anything without a dedicated tool. Commands are non-interactive."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command line to execute."},
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds, 1-600 (default 120).",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a text file with line numbers. Use offset and limit for large files. "
                "Returns at most the configured output limit; use another read with a later offset if truncated."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path (absolute or relative to cwd)."},
                    "offset": {"type": "integer", "description": "1-based first line to read (default 1)."},
                    "limit": {"type": "integer", "description": "Maximum number of lines to read (default 300)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with the exact given text. Parent directories are created.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path (absolute or relative to cwd)."},
                    "content": {"type": "string", "description": "Complete file content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace an exact string in a file. old_string must match exactly once unless replace_all is true. "
                "Read the file first and include enough surrounding context to make the match unique."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path (absolute or relative to cwd)."},
                    "old_string": {"type": "string", "description": "Exact existing text to replace."},
                    "new_string": {"type": "string", "description": "Replacement text (may be empty to delete)."},
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace every occurrence instead of requiring a unique match.",
                    },
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_files",
            "description": (
                "Find files and directories by glob pattern. Use '**/*.py' to search recursively; "
                "common cache directories are skipped. Returns paths relative to the working directory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern, e.g. '**/*.py' or 'src/*.ts'."},
                    "path": {"type": "string", "description": "Base directory (default current directory)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": (
                "Search file contents with a Python regular expression. Returns path:line: text matches. "
                "Optionally filter files with an include glob such as '*.py'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression to search for."},
                    "path": {"type": "string", "description": "File or directory to search (default current directory)."},
                    "include": {"type": "string", "description": "Filename glob filter, e.g. '*.ts' (default '*')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": (
                "Fetch an http(s) URL and return its text. HTML pages are converted to plain text. "
                "Useful for documentation and error messages; responses are truncated."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "http:// or https:// URL to fetch."},
                },
                "required": ["url"],
            },
        },
    },
]


@dataclass
class ToolOutcome:
    ok: bool
    output: str


def _resolve(cwd: str, path: str) -> str:
    if not isinstance(path, str) or not path.strip():
        raise ToolError("path must be a non-empty string")
    p = os.path.expanduser(path)
    if not os.path.isabs(p):
        p = os.path.join(cwd, p)
    return os.path.abspath(p)


def _truncate_middle(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    marker = f"\n... [output truncated: {len(text) - limit} of {len(text)} characters omitted] ...\n"
    room = max(0, limit - len(marker))
    head = int(room * 0.7)
    tail = room - head
    if tail <= 0:
        return text[:limit] + "\n... [output truncated]"
    return text[:head] + marker + text[-tail:]


def _read_text(path: str, newline: str | None = None) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline=newline) as fh:
            return fh.read()
    except IsADirectoryError as exc:
        raise ToolError(f"{path} is a directory") from exc
    except FileNotFoundError as exc:
        raise ToolError(f"file not found: {path}") from exc
    except PermissionError as exc:
        raise ToolError(f"permission denied: {path}") from exc
    except OSError as exc:
        raise ToolError(f"could not read {path}: {exc}") from exc


def _is_binary(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            chunk = fh.read(4096)
        return b"\x00" in chunk
    except OSError:
        return False


def tool_run_shell(args: dict[str, Any], cwd: str, default_timeout: int = 120) -> ToolOutcome:
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ToolError("command must be a non-empty string")
    try:
        timeout = int(args.get("timeout", default_timeout))
    except (TypeError, ValueError):
        timeout = default_timeout
    timeout = max(1, min(600, timeout))

    env = os.environ.copy()
    env.setdefault("PAGER", "cat")
    env.setdefault("GIT_PAGER", "cat")
    env["QWEN4_HARNESS"] = "1"
    proc = subprocess.Popen(
        ["/bin/bash", "-c", command],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
        env=env,
    )
    timed_out = False
    try:
        output, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        try:
            output, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            output = ""
    except KeyboardInterrupt:
        # Don't leave the command running in the background when the user
        # cancels the agent turn.
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            with contextlib.suppress(OSError):
                proc.kill()
        with contextlib.suppress(Exception):
            proc.communicate(timeout=3)
        raise
    output = output or ""
    if not output.strip():
        output = "(no output)"
    if timed_out:
        output += f"\n[command timed out after {timeout}s; process group killed]"
        return ToolOutcome(False, output)
    if proc.returncode != 0:
        output = output.rstrip("\n") + f"\n[exit code: {proc.returncode}]"
        return ToolOutcome(False, output)
    return ToolOutcome(True, output)


def tool_read_file(args: dict[str, Any], cwd: str) -> ToolOutcome:
    path = _resolve(cwd, args.get("path", ""))
    if _is_binary(path):
        raise ToolError(f"{path} looks like a binary file; use run_shell for binary inspection")
    try:
        offset = max(1, int(args.get("offset", 1) or 1))
    except (TypeError, ValueError):
        raise ToolError("offset must be an integer")
    try:
        limit = max(1, min(5000, int(args.get("limit", 300) or 300)))
    except (TypeError, ValueError):
        raise ToolError("limit must be an integer")
    lines_out: list[str] = []
    total_chars = 0
    last_line_no = offset - 1
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for lineno, line in enumerate(fh, 1):
                if lineno < offset:
                    continue
                line = line.rstrip("\r\n")
                if len(line) > MAX_READ_LINE_CHARS:
                    line = line[:MAX_READ_LINE_CHARS] + " ... [line truncated]"
                rendered = f"{lineno:>5}: {line}"
                lines_out.append(rendered)
                total_chars += len(rendered) + 1
                last_line_no = lineno
                if len(lines_out) >= limit:
                    break
                if total_chars > 60000:  # registry will trim to its own limit
                    break
    except IsADirectoryError as exc:
        raise ToolError(f"{path} is a directory") from exc
    except FileNotFoundError as exc:
        raise ToolError(f"file not found: {path}") from exc
    except PermissionError as exc:
        raise ToolError(f"permission denied: {path}") from exc
    except OSError as exc:
        raise ToolError(f"could not read {path}: {exc}") from exc
    if not lines_out:
        return ToolOutcome(True, f"({path} has no lines at or after line {offset})")
    body = "\n".join(lines_out)
    # Detect whether more lines remain without loading the whole file.
    more = False
    if len(lines_out) >= limit:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                # cheap: count one extra line after the last rendered line
                for lineno, _ in enumerate(fh, 1):
                    if lineno > last_line_no:
                        more = True
                        break
        except OSError:
            pass
    if more:
        body += f"\n[showing lines {offset}-{last_line_no}; use offset={last_line_no + 1} to continue]"
    return ToolOutcome(True, body)


def tool_write_file(args: dict[str, Any], cwd: str) -> ToolOutcome:
    path = _resolve(cwd, args.get("path", ""))
    content = args.get("content")
    if not isinstance(content, str):
        raise ToolError("content must be a string")
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
    except IsADirectoryError as exc:
        raise ToolError(f"{path} is a directory") from exc
    except PermissionError as exc:
        raise ToolError(f"permission denied writing {path}") from exc
    except OSError as exc:
        raise ToolError(f"could not write {path}: {exc}") from exc
    lines = content.count("\n") + (0 if content.endswith("\n") or not content else 1)
    nbytes = len(content.encode("utf-8"))
    byte_word = "byte" if nbytes == 1 else "bytes"
    line_word = "line" if lines == 1 else "lines"
    return ToolOutcome(True, f"Wrote {nbytes} {byte_word} ({lines} {line_word}) to {path}")


def tool_edit_file(args: dict[str, Any], cwd: str) -> ToolOutcome:
    path = _resolve(cwd, args.get("path", ""))
    old = args.get("old_string")
    new = args.get("new_string")
    if not isinstance(old, str) or old == "":
        raise ToolError("old_string must be a non-empty string")
    if not isinstance(new, str):
        raise ToolError("new_string must be a string")
    replace_all = bool(args.get("replace_all", False))
    if _is_binary(path):
        raise ToolError(f"{path} looks like a binary file; refusing to edit")
    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
            text = fh.read()
    except FileNotFoundError as exc:
        raise ToolError(f"file not found: {path}") from exc
    except IsADirectoryError as exc:
        raise ToolError(f"{path} is a directory") from exc
    except OSError as exc:
        raise ToolError(f"could not read {path}: {exc}") from exc
    count = text.count(old)
    if count == 0:
        raise ToolError(f"old_string not found in {path}; read the file and use an exact substring")
    if count > 1 and not replace_all:
        raise ToolError(
            f"old_string occurs {count} times in {path}; include more context or set replace_all=true"
        )
    updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    try:
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(updated)
    except OSError as exc:
        raise ToolError(f"could not write {path}: {exc}") from exc
    replaced = count if replace_all else 1
    return ToolOutcome(True, f"Edited {path}: replaced {replaced} occurrence{'s' if replaced != 1 else ''}")


def _is_skipped(rel: str) -> bool:
    parts = rel.replace("\\", "/").split("/")
    return any(part in SKIP_DIRS for part in parts)


def tool_find_files(args: dict[str, Any], cwd: str, max_results: int = 200) -> ToolOutcome:
    pattern = args.get("pattern")
    if not isinstance(pattern, str) or not pattern.strip():
        raise ToolError("pattern must be a non-empty string")
    base = _resolve(cwd, args.get("path", "."))
    if not os.path.exists(base):
        raise ToolError(f"path not found: {base}")
    if os.path.isfile(base):
        return ToolOutcome(True, os.path.relpath(base, cwd))
    matches: list[str] = []
    try:
        raw = globmod.glob(os.path.join(globmod.escape(base), pattern), recursive=True)
    except (re.error, OSError):
        raw = []
    # Also allow patterns that begin with ./ or / relative to cwd
    if not raw and pattern.startswith("./"):
        raw = globmod.glob(os.path.join(base, pattern[2:]), recursive=True)
    seen = set()
    raw.sort()
    for p in raw:
        if p in seen:
            continue
        seen.add(p)
        rel = os.path.relpath(p, cwd)
        if _is_skipped(rel):
            continue
        if os.path.isdir(p):
            matches.append(rel.rstrip("/") + "/")
        elif os.path.exists(p):
            matches.append(rel)
        if len(matches) >= max_results:
            break
    # glob with '**' yields directories too; if pattern matches nothing directly,
    # try basename matching recursively for convenience (e.g. pattern='*.py').
    if not matches and "/" not in pattern and "**" not in pattern:
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for name in sorted(files + dirs):
                if fnmatch.fnmatch(name, pattern):
                    p = os.path.join(root, name)
                    rel = os.path.relpath(p, cwd)
                    if _is_skipped(rel):
                        continue
                    matches.append(rel + ("/" if os.path.isdir(p) else ""))
                    if len(matches) >= max_results:
                        break
            if len(matches) >= max_results:
                break
    if not matches:
        return ToolOutcome(True, "(no matches)")
    suffix = ""
    if len(matches) >= max_results:
        suffix = f"\n[truncated at {max_results} matches]"
    return ToolOutcome(True, "\n".join(matches) + suffix)


def tool_grep(args: dict[str, Any], cwd: str, max_results: int = 60) -> ToolOutcome:
    pattern = args.get("pattern")
    if not isinstance(pattern, str) or pattern == "":
        raise ToolError("pattern must be a non-empty regex string")
    try:
        rx = re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"invalid regex: {exc}") from exc
    base = _resolve(cwd, args.get("path", "."))
    include = args.get("include", "*") or "*"
    if not isinstance(include, str):
        include = "*"
    if not os.path.exists(base):
        raise ToolError(f"path not found: {base}")
    results: list[str] = []
    truncated = False

    def search_file(path: str) -> None:
        nonlocal truncated
        if len(results) >= max_results:
            truncated = True
            return
        try:
            if os.path.getsize(path) > 2_000_000:
                return
        except OSError:
            return
        if _is_binary(path):
            return
        rel = os.path.relpath(path, cwd)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for lineno, line in enumerate(fh, 1):
                    if rx.search(line):
                        text = line.rstrip("\r\n")
                        if len(text) > 400:
                            text = text[:400] + " ..."
                        results.append(f"{rel}:{lineno}: {text}")
                        if len(results) >= max_results:
                            truncated = True
                            return
        except (OSError, UnicodeError):
            return

    if os.path.isfile(base):
        search_file(base)
    else:
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for name in sorted(files):
                if not fnmatch.fnmatch(name, include):
                    continue
                search_file(os.path.join(root, name))
                if truncated:
                    break
            if truncated:
                break
    if not results:
        return ToolOutcome(True, "(no matches)")
    suffix = f"\n[truncated at {max_results} matches]" if truncated else ""
    return ToolOutcome(True, "\n".join(results) + suffix)


class _TextExtractor(HTMLParser):
    BLOCK = {
        "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article",
        "header", "footer", "main", "aside", "nav", "h1", "h2", "h3", "h4", "h5",
        "h6", "pre", "blockquote", "hr", "title", "form", "fieldset", "dl", "dt", "dd",
    }
    SKIP = {"script", "style", "noscript", "svg", "template", "canvas"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        tag = tag.lower()
        if tag in self.SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        if tag in self.BLOCK:
            self._out.append("\n")
        elif tag == "li":
            self._out.append("\n- ")
        elif tag in ("td", "th"):
            self._out.append("\t")
        elif tag == "img":
            alt = dict(attrs).get("alt")
            if alt:
                self._out.append(f" [image: {alt}] ")

    def handle_startendtag(self, tag: str, attrs: Any) -> None:
        if tag.lower() in self.SKIP:
            return
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self.SKIP:
            if self._skip > 0:
                self._skip -= 1
            return
        if self._skip:
            return
        if tag in self.BLOCK:
            self._out.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip == 0:
            self._out.append(data)

    def text(self) -> str:
        raw = "".join(self._out)
        lines = []
        for line in raw.splitlines():
            line = re.sub(r"[ \t\f\v]+", " ", line).strip()
            lines.append(line)
        # collapse runs of blank lines
        out: list[str] = []
        blank = 0
        for line in lines:
            if line:
                blank = 0
                out.append(line)
            else:
                blank += 1
                if blank <= 2:
                    out.append("")
        return "\n".join(out).strip()


def _html_to_text(markup: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(markup)
        parser.close()
    except Exception:
        return re.sub(r"<[^>]+>", " ", markup)
    return parser.text()


def tool_web_fetch(args: dict[str, Any], cwd: str) -> ToolOutcome:
    url = args.get("url")
    if not isinstance(url, str) or not url.strip():
        raise ToolError("url must be a non-empty string")
    url = url.strip()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ToolError("url must be an http:// or https:// URL")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) qwen4-harness/0.1",
            "Accept": "text/html,application/xhtml+xml,text/plain,application/json,*/*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read(2_000_001)
            ctype = resp.headers.get_content_type() or ""
            charset = resp.headers.get_content_charset() or "utf-8"
            truncated = len(raw) > 2_000_000
            raw = raw[:2_000_000]
    except urllib.error.HTTPError as exc:
        code, reason = exc.code, exc.reason
        with contextlib.suppress(Exception):
            exc.close()
        # Keep only real errors; once recorded, the exception is closed.
        raise ToolError(f"HTTP {code} fetching {url}: {reason}") from None
    except urllib.error.URLError as exc:
        raise ToolError(f"could not fetch {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ToolError(f"timed out fetching {url}") from exc
    except OSError as exc:
        raise ToolError(f"could not fetch {url}: {exc}") from exc
    try:
        text = raw.decode(charset, errors="replace")
    except LookupError:
        text = raw.decode("utf-8", errors="replace")
    if ctype in ("text/html", "application/xhtml+xml") or (
        ctype in ("", "application/octet-stream") and "<html" in text[:2000].lower()
    ):
        text = _html_to_text(text)
    else:
        text = text.strip()
    if truncated:
        text += "\n[response truncated at 2 MB]"
    return ToolOutcome(True, text or "(empty response)")


class ToolRegistry:
    """Binds tool schemas to implementations and enforces approval policy."""

    def __init__(
        self,
        cfg: dict[str, Any],
        cwd: str,
        approval_override: str | None = None,
        shell_timeout: int | None = None,
        max_output_chars: int | None = None,
    ) -> None:
        tools_cfg = cfg.get("tools", {})
        self.cwd = cwd
        self.approval = approval_override or tools_cfg.get("approval", "auto")
        self.shell_timeout = int(shell_timeout or tools_cfg.get("shell_timeout", 120))
        self.max_output_chars = int(max_output_chars or tools_cfg.get("max_output_chars", 8000))
        self._handlers: dict[str, Callable[[dict[str, Any], str], ToolOutcome]] = {
            "run_shell": lambda a, c: tool_run_shell(a, c, self.shell_timeout),
            "read_file": tool_read_file,
            "write_file": tool_write_file,
            "edit_file": tool_edit_file,
            "find_files": tool_find_files,
            "grep": tool_grep,
            "web_fetch": tool_web_fetch,
        }

    def specs(self) -> list[dict[str, Any]]:
        return TOOL_SPECS

    def names(self) -> list[str]:
        return [t["function"]["name"] for t in TOOL_SPECS]

    def approval_policy(self, name: str) -> str:
        """Return 'allow', 'ask' or 'deny' for a tool name."""
        if name not in MUTATING_TOOLS:
            return "allow"
        if self.approval == "auto":
            return "allow"
        if self.approval == "ask":
            return "ask"
        return "deny"

    def preview(self, name: str, args: dict[str, Any]) -> str:
        def short(key: str, limit: int = 140) -> str:
            val = args.get(key, "")
            s = str(val)
            if len(s) > limit:
                s = s[: limit - 1] + "…"
            return s

        if name == "run_shell":
            return short("command", 180)
        if name == "read_file":
            extra = []
            if args.get("offset") is not None:
                extra.append(f"offset={args.get('offset')}")
            if args.get("limit") is not None:
                extra.append(f"limit={args.get('limit')}")
            return short("path", 120) + (f" ({', '.join(extra)})" if extra else "")
        if name == "write_file":
            content = str(args.get("content", ""))
            return f"{short('path', 120)} ({len(content)} chars)"
        if name == "edit_file":
            return short("path", 120)
        if name == "find_files":
            return f"{short('pattern', 80)} in {short('path', 80) or '.'}"
        if name == "grep":
            inc = f" include={args.get('include')}" if args.get("include") else ""
            return f"{short('pattern', 80)} in {short('path', 80) or '.'}{inc}"
        if name == "web_fetch":
            return short("url", 200)
        return json.dumps(args, ensure_ascii=False)[:160]

    def execute(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        if not isinstance(args, dict):
            return ToolOutcome(False, "Error: tool arguments must be a JSON object")
        handler = self._handlers.get(name)
        if handler is None:
            return ToolOutcome(False, f"Error: unknown tool '{name}'. Available tools: {', '.join(self.names())}")
        try:
            outcome = handler(args, self.cwd)
        except ToolError as exc:
            return ToolOutcome(False, f"Error: {exc}")
        except Exception as exc:  # defensive: a tool bug must not kill the agent loop
            return ToolOutcome(False, f"Error: tool '{name}' failed: {type(exc).__name__}: {exc}")
        output = _truncate_middle(outcome.output, self.max_output_chars)
        return ToolOutcome(outcome.ok, output)
