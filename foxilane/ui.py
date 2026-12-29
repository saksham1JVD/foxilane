"""Terminal rendering, ANSI styling, and approval prompts for the agent loop."""

from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time
from typing import TextIO

from .client import StreamResult
from .tools import ToolOutcome

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


def should_color(stream: TextIO | None) -> bool:
    """Return True when ANSI styling is appropriate for ``stream``."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    if stream is None:
        return False
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except Exception:
        return False


def term_width(default: int = 80, minimum: int = 40, maximum: int | None = None) -> int:
    """Return the usable terminal column width."""
    try:
        cols = shutil.get_terminal_size((default, 24)).columns
    except Exception:
        cols = default
    cols = max(minimum, int(cols or default))
    if maximum is not None:
        cols = min(maximum, cols)
    return cols


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def visible_len(text: str) -> int:
    return len(strip_ansi(text))


def truncate_visible(text: str, max_width: int, suffix: str = "…") -> str:
    """Truncate a plain string to at most ``max_width`` characters."""
    if max_width <= 0:
        return ""
    if len(text) <= max_width:
        return text
    if max_width <= len(suffix):
        return suffix[:max_width]
    return text[: max_width - len(suffix)].rstrip() + suffix


def wrap_plain(
    text: str,
    width: int,
    initial_indent: str = "",
    subsequent_indent: str = "",
) -> list[str]:
    """Word-wrap plain text cleanly without splitting words unnecessarily."""
    width = max(16, width)
    paragraphs = text.splitlines() or [""]
    out: list[str] = []
    for p_idx, para in enumerate(paragraphs):
        prefix = initial_indent if p_idx == 0 else subsequent_indent
        sub = subsequent_indent
        stripped = para.strip()
        if not stripped:
            out.append(prefix.rstrip())
            continue
        words = stripped.split()
        cur = prefix
        cur_len = len(prefix)
        for word in words:
            if cur_len == len(prefix) and cur == prefix:
                if len(prefix) + len(word) <= width or len(word) > max(12, width - len(prefix)):
                    while len(prefix) + len(word) > width and width > len(prefix) + 8:
                        room = width - len(prefix)
                        out.append(prefix + word[:room])
                        word = word[room:]
                        prefix = sub
                        cur = prefix
                        cur_len = len(prefix)
                    cur = prefix + word
                    cur_len = len(cur)
                    continue
            if cur_len + 1 + len(word) <= width:
                cur += " " + word
                cur_len += 1 + len(word)
            else:
                out.append(cur)
                prefix = sub
                while len(prefix) + len(word) > width and width > len(prefix) + 8:
                    room = width - len(prefix)
                    out.append(prefix + word[:room])
                    word = word[room:]
                cur = prefix + word
                cur_len = len(cur)
        out.append(cur)
    return out


def short_path(path: str, max_width: int | None = None) -> str:
    """Shorten home directory prefix to ``~`` and optionally middle-truncate."""
    home = os.path.expanduser("~")
    if path == home:
        shown = "~"
    elif path.startswith(home + os.sep):
        shown = "~" + path[len(home) :]
    else:
        shown = path
    if max_width is not None and len(shown) > max_width and max_width > 6:
        tail_len = max_width - 2
        shown = "…" + shown[-tail_len:]
    return shown


class Style:
    """Tiny semantic ANSI palette that adapts to the active terminal theme."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled or not text:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def italic(self, text: str) -> str:
        return self._wrap("3", text)

    def dim_italic(self, text: str) -> str:
        return self._wrap("2;3", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def bold_cyan(self, text: str) -> str:
        return self._wrap("1;36", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def bold_green(self, text: str) -> str:
        return self._wrap("1;32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def bold_yellow(self, text: str) -> str:
        return self._wrap("1;33", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def bold_red(self, text: str) -> str:
        return self._wrap("1;31", text)

    def magenta(self, text: str) -> str:
        return self._wrap("35", text)

    def blue(self, text: str) -> str:
        return self._wrap("34", text)

    def rule(self, width: int, ch: str = "─") -> str:
        return self.dim(ch * max(1, width))

    def rl_wrap(self, code: str, text: str) -> str:
        """Wrap ANSI escapes with readline non-printing markers ``\\001``/``\\002``."""
        if not self.enabled or not text:
            return text
        return f"\x01\x1b[{code}m\x02{text}\x01\x1b[0m\x02"


def progress_bar(used: int, total: int, width: int = 16, style: Style | None = None) -> str:
    """Render a compact Unicode usage bar."""
    width = max(6, width)
    ratio = 0.0 if total <= 0 else max(0.0, min(1.0, used / total))
    filled = int(round(ratio * width))
    if used > 0 and filled == 0:
        filled = 1
    empty = max(0, width - filled)
    bar_fill = "█" * filled
    bar_empty = "░" * empty
    if style is None or not style.enabled:
        return bar_fill + bar_empty
    if ratio >= 0.85:
        colored_fill = style.red(bar_fill)
    elif ratio >= 0.65:
        colored_fill = style.yellow(bar_fill)
    else:
        colored_fill = style.cyan(bar_fill)
    return colored_fill + style.dim(bar_empty)


def render_box(
    title: str,
    rows: list[tuple[str, str]],
    width: int,
    style: Style,
    right_tag: str = "",
) -> str:
    """Render a rounded Unicode panel sized cleanly to ``width``."""
    box_w = max(36, min(width, 96))
    inner = box_w - 4  # "│ " + content + " │"

    # Top border: ╭─ title ──── right_tag ─╮
    title_plain = strip_ansi(title)
    right_plain = strip_ansi(right_tag)
    if right_plain:
        dashes = box_w - 8 - len(title_plain) - len(right_plain)
        if dashes >= 1:
            top = (
                style.dim("╭─ ")
                + title
                + style.dim(" " + "─" * dashes + " ")
                + right_tag
                + style.dim(" ─╮")
            )
        else:
            top = style.dim("╭─ ") + title + style.dim(" " + "─" * max(1, box_w - 5 - len(title_plain)) + "╮")
    else:
        top = style.dim("╭─ ") + title + style.dim(" " + "─" * max(1, box_w - 5 - len(title_plain)) + "╮")

    lines = [top]
    label_w = max((len(strip_ansi(k)) for k, _ in rows if k), default=0)
    label_w = min(label_w, max(6, inner // 3))

    for key, val in rows:
        if not key and not val:
            lines.append(style.dim("│") + " " * (box_w - 2) + style.dim("│"))
            continue
        if not key:
            # Full-width text row (wrapped plain if unstyled, padded carefully)
            val_vis = visible_len(val)
            if val_vis <= inner:
                pad = " " * (inner - val_vis)
                lines.append(style.dim("│ ") + val + pad + style.dim(" │"))
            else:
                for chunk in wrap_plain(strip_ansi(val), inner):
                    pad = " " * max(0, inner - len(chunk))
                    lines.append(style.dim("│ ") + style.dim(chunk) + pad + style.dim(" │"))
            continue
        key_vis = visible_len(key)
        gap = max(0, label_w - key_vis) + 2
        val_max = max(10, inner - key_vis - gap)
        val_vis = visible_len(val)
        if val_vis <= val_max:
            content = key + " " * gap + val
            pad = " " * max(0, inner - visible_len(content))
            lines.append(style.dim("│ ") + content + pad + style.dim(" │"))
        else:
            wrapped = wrap_plain(strip_ansi(val), val_max)
            for idx, chunk in enumerate(wrapped):
                if idx == 0:
                    prefix = key + " " * gap
                else:
                    prefix = " " * (key_vis + gap)
                content = prefix + chunk
                pad = " " * max(0, inner - visible_len(content))
                lines.append(style.dim("│ ") + prefix + chunk + pad + style.dim(" │"))

    lines.append(style.dim("╰" + "─" * (box_w - 2) + "╯"))
    return "\n".join(lines)


def format_duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    return f"{minutes}m{sec:02d}s"


def format_tokens_per_second(result: StreamResult) -> float | None:
    timings = result.timings or {}
    tps = timings.get("predicted_per_second")
    if isinstance(tps, (int, float)) and not isinstance(tps, bool):
        return float(tps)
    n = (result.usage or {}).get("completion_tokens")
    if isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0 and result.elapsed > 0:
        return float(n) / result.elapsed
    return None


def make_stats_line(result: StreamResult) -> str:
    timings = result.timings or {}
    usage = result.usage or {}
    parts: list[str] = [format_duration(result.elapsed)]
    completion = usage.get("completion_tokens")
    if completion is None:
        completion = timings.get("predicted_n")
    if isinstance(completion, (int, float)) and not isinstance(completion, bool):
        parts.append(f"{int(completion)} tok")
    tps = format_tokens_per_second(result)
    if tps is not None:
        parts.append(f"{tps:.1f} tok/s")
    if result.ttft is not None and result.ttft > 0.05:
        parts.append(f"ttft {format_duration(result.ttft)}")
    prompt_n = timings.get("prompt_n")
    if not isinstance(prompt_n, (int, float)) or isinstance(prompt_n, bool):
        prompt_n = usage.get("prompt_tokens")
    cache_n = timings.get("cache_n")
    if not isinstance(cache_n, (int, float)) or isinstance(cache_n, bool):
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cache_n = details.get("cached_tokens")
    if isinstance(prompt_n, (int, float)) and not isinstance(prompt_n, bool):
        prompt_part = f"prompt {int(prompt_n)}"
        if isinstance(cache_n, (int, float)) and not isinstance(cache_n, bool) and cache_n > 0:
            prompt_part += f" (cache {int(cache_n)})"
        pps = timings.get("prompt_per_second")
        if isinstance(pps, (int, float)) and not isinstance(pps, bool) and cache_n != prompt_n:
            prompt_part += f" @ {pps:.0f} tok/s"
        parts.append(prompt_part)
    draft_n = timings.get("draft_n")
    accepted = timings.get("draft_n_accepted")
    if isinstance(draft_n, (int, float)) and not isinstance(draft_n, bool) and draft_n > 0:
        acc = float(accepted or 0)
        parts.append(f"MTP {acc / draft_n * 100:.0f}% ({int(acc)}/{int(draft_n)})")
    return " · ".join(parts)


class _Spinner:
    """Minimal Braille spinner on stderr for long iGPU prefills."""

    def __init__(self, stream: TextIO, style: Style) -> None:
        self.stream = stream
        self.style = style
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._active = False
        self._label = "Thinking…"
        self._started = 0.0
        self._lock = threading.Lock()

    def start(self, label: str = "Thinking…") -> None:
        if not self.style.enabled:
            return
        with self._lock:
            if self._active:
                self._label = label
                return
            self._label = label
            self._started = time.monotonic()
            self._stop.clear()
            self._active = True
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _run(self) -> None:
        idx = 0
        while not self._stop.is_set():
            elapsed = time.monotonic() - self._started
            frame = _SPINNER_FRAMES[idx % len(_SPINNER_FRAMES)]
            line = (
                f"\r\x1b[2K  {self.style.cyan(frame)} "
                f"{self.style.dim(f'{self._label} {format_duration(elapsed)}')}"
            )
            try:
                self.stream.write(line)
                self.stream.flush()
            except Exception:
                break
            idx += 1
            self._stop.wait(0.1)

    def stop(self) -> None:
        with self._lock:
            if not self._active:
                return
            self._active = False
            self._stop.set()
            thread = self._thread
            self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.5)
        try:
            self.stream.write("\r\x1b[2K")
            self.stream.flush()
        except Exception:
            pass


class _StreamMarkdown:
    """Lossless, word-wrapped streaming markdown renderer for interactive TTY output."""

    def __init__(self, out: TextIO, style: Style, width: int, indent: str = "  ") -> None:
        self.out = out
        self.style = style
        self.width = max(36, width)
        self.indent = indent
        self._col = 0
        self._at_line_start = True
        self._in_code_block = False
        self._in_inline_code = False
        self._in_bold = False
        self._line_buf = ""
        self._word_buf = ""
        self._pending_star = False
        self._line_decided = False

    def reset(self) -> None:
        self._col = 0
        self._at_line_start = True
        self._in_code_block = False
        self._in_inline_code = False
        self._in_bold = False
        self._line_buf = ""
        self._word_buf = ""
        self._pending_star = False
        self._line_decided = False

    def _active_sgr(self) -> str:
        if self._in_inline_code:
            return "\x1b[36m"
        if self._in_bold:
            return "\x1b[1m"
        return ""

    def _write(self, text: str) -> None:
        self.out.write(text)

    def _write_indent(self, marker: str = "") -> None:
        prefix = self.indent + marker
        self._write(prefix)
        self._col = visible_len(prefix)
        self._at_line_start = False

    def _flush_word(self) -> None:
        if not self._word_buf:
            return
        word = self._word_buf
        self._word_buf = ""
        styled_parts: list[str] = []
        vis = 0
        i = 0
        # Render inline `code` and **bold** spans cleanly while preserving text.
        sgr = self._active_sgr()
        if sgr:
            styled_parts.append(sgr)
        while i < len(word):
            ch = word[i]
            if self._pending_star:
                self._pending_star = False
                if ch == "*" and not self._in_inline_code:
                    self._in_bold = not self._in_bold
                    styled_parts.append("\x1b[1m" if self._in_bold else "\x1b[0m")
                    i += 1
                    continue
                else:
                    styled_parts.append("*")
                    vis += 1
            if ch == "`":
                self._in_inline_code = not self._in_inline_code
                if self._in_inline_code:
                    styled_parts.append("\x1b[36m")
                else:
                    styled_parts.append("\x1b[0m" + ("\x1b[1m" if self._in_bold else ""))
                i += 1
                continue
            if ch == "*" and not self._in_inline_code:
                if i + 1 < len(word):
                    if word[i + 1] == "*":
                        self._in_bold = not self._in_bold
                        styled_parts.append("\x1b[1m" if self._in_bold else "\x1b[0m")
                        i += 2
                        continue
                else:
                    self._pending_star = True
                    i += 1
                    continue
            styled_parts.append(ch)
            vis += 1
            i += 1
        if self._in_inline_code or self._in_bold:
            styled_parts.append("\x1b[0m")
        rendered = "".join(styled_parts)

        if self._at_line_start:
            self._write_indent()
        elif self._col > len(self.indent) and self._col + vis > self.width:
            self._write("\n")
            self._write_indent()
        self._write(rendered)
        self._col += vis

    def _emit_space(self) -> None:
        self._flush_word()
        if self._pending_star:
            self._pending_star = False
            if self._at_line_start:
                self._write_indent()
            self._write("*")
            self._col += 1
        if self._at_line_start:
            return
        if self._col + 1 <= self.width:
            self._write(" ")
            self._col += 1
        else:
            self._write("\n")
            self._write_indent()

    def _emit_newline(self) -> None:
        self._flush_word()
        if self._pending_star:
            self._pending_star = False
            self._write("*")
        if self._in_inline_code or self._in_bold:
            self._write("\x1b[0m")
            self._in_inline_code = False
            self._in_bold = False
        self._write("\n")
        self._col = 0
        self._at_line_start = True
        self._line_decided = False

    def _feed_normal_char(self, ch: str) -> None:
        if ch == "\n":
            self._emit_newline()
        elif ch == " ":
            self._emit_space()
        elif ch == "\r":
            return
        else:
            self._word_buf += ch

    def _handle_line_prefix(self, complete_line: bool) -> None:
        buf = self._line_buf
        if not buf:
            if complete_line:
                self._line_decided = True
                self._emit_newline()
            return
        stripped = buf.lstrip(" ")
        if self._in_code_block:
            if stripped.startswith("```"):
                if not complete_line and len(stripped) < 4:
                    return
                if complete_line:
                    self._in_code_block = False
                    self._line_buf = ""
                    self._line_decided = False
                    bar_w = max(8, min(self.width - len(self.indent) - 2, 60))
                    self._write(self.indent + self.style.dim("└" + "─" * bar_w) + "\n")
                    self._col = 0
                    self._at_line_start = True
                    return
                return
            self._line_decided = True
            self._write_indent(self.style.dim("│ "))
            self._write(self.style.cyan(buf))
            self._col += len(buf)
            self._line_buf = ""
            if complete_line:
                self._emit_newline()
            return

        # Opening fenced code block: ```lang
        if stripped.startswith("```"):
            if complete_line:
                lang = stripped[3:].strip()
                self._in_code_block = True
                self._line_buf = ""
                self._line_decided = False
                bar_w = max(8, min(self.width - len(self.indent) - len(lang) - 4, 60))
                header = f"┌─ {lang} " if lang else "┌─"
                self._write(self.indent + self.style.dim(header + "─" * max(1, bar_w)) + "\n")
                self._col = 0
                self._at_line_start = True
            return
        if not complete_line and stripped and all(c == "`" for c in stripped) and len(stripped) < 3:
            return

        # Headings: # / ## / ###
        if stripped.startswith("#"):
            hashes = len(stripped) - len(stripped.lstrip("#"))
            if not complete_line and hashes == len(stripped) and hashes <= 6:
                return
            if hashes <= 6 and (len(stripped) > hashes and stripped[hashes] == " "):
                if not complete_line:
                    return
                text = stripped[hashes + 1 :].strip()
                self._line_buf = ""
                self._line_decided = False
                wrap_w = max(16, self.width - len(self.indent))
                for line in wrap_plain(text, wrap_w):
                    self._write(self.indent + self.style.bold_cyan(line) + "\n")
                self._col = 0
                self._at_line_start = True
                return

        # Unordered bullet: "- " or "* "
        lead_spaces = len(buf) - len(stripped)
        if not complete_line and stripped in ("-", "*"):
            return
        if stripped.startswith(("- ", "* ")):
            self._line_decided = True
            bullet_pad = " " * min(lead_spaces, 6)
            self._write_indent(bullet_pad + self.style.cyan("•") + " ")
            rest = stripped[2:]
            self._line_buf = ""
            for ch in rest:
                self._feed_normal_char(ch)
            if complete_line:
                self._emit_newline()
            return

        # Ordinary line
        self._line_decided = True
        self._line_buf = ""
        for ch in buf:
            self._feed_normal_char(ch)
        if complete_line:
            self._emit_newline()

    def feed(self, text: str) -> None:
        for ch in text:
            if not self._line_decided:
                if ch == "\r":
                    continue
                if ch == "\n":
                    self._handle_line_prefix(complete_line=True)
                    continue
                self._line_buf += ch
                if not self._in_code_block and len(self._line_buf) >= 5:
                    stripped = self._line_buf.lstrip(" ")
                    if not stripped.startswith(("```", "#")):
                        self._handle_line_prefix(complete_line=False)
                elif self._in_code_block and len(self._line_buf) >= 4:
                    stripped = self._line_buf.lstrip(" ")
                    if not stripped.startswith("```"):
                        self._handle_line_prefix(complete_line=False)
            else:
                if self._in_code_block:
                    if ch == "\r":
                        continue
                    if ch == "\n":
                        self._emit_newline()
                    else:
                        self._write(self.style.cyan(ch))
                        self._col += 1
                else:
                    self._feed_normal_char(ch)
        self.out.flush()

    def finish(self) -> bool:
        """Flush buffered text and close any open inline/fence styling.

        Returns True if the emitted stream ends with a newline.
        """
        if not self._line_decided and self._line_buf:
            self._handle_line_prefix(complete_line=True)
        self._flush_word()
        if self._pending_star:
            self._pending_star = False
            self._write("*")
        if self._in_inline_code or self._in_bold:
            self._write("\x1b[0m")
            self._in_inline_code = False
            self._in_bold = False
        if self._in_code_block:
            bar_w = max(8, min(self.width - len(self.indent) - 2, 60))
            self._write("\n" + self.indent + self.style.dim("└" + "─" * bar_w) + "\n")
            self._in_code_block = False
            self._col = 0
            self._at_line_start = True
            self.out.flush()
            return True
        ends_nl = self._at_line_start
        self.out.flush()
        return ends_nl


class ConsoleUI:
    """Streams styled reasoning, wrapped markdown answers, tool cards, and stats."""

    def __init__(
        self,
        out: TextIO | None = None,
        err: TextIO | None = None,
        show_reasoning: bool = False,
        verbose: bool = False,
        quiet: bool = False,
        color: bool | None = None,
    ) -> None:
        self.out = out or sys.stdout
        self.err = err or sys.stderr
        self.show_reasoning = show_reasoning
        self.verbose = verbose
        self.quiet = quiet
        if color is None:
            color = should_color(self.err)
        self.color = color
        self.style = Style(self.color)
        self._out_styled = self.color and should_color(self.out)
        self._spinner = _Spinner(self.err, self.style)
        self._md: _StreamMarkdown | None = None
        self._reasoning_open = False
        self._reasoning_col = 0
        self._reasoning_word = ""
        self._reasoning_line_start = True
        self._wrote_content = False
        self._content_ends_newline = False
        self._in_step = False
        self._first_token_seen = False

    # ------------------------------------------------------------------ width
    def _width(self) -> int:
        return term_width(default=80, minimum=40)

    # -------------------------------------------------------------- reasoning
    def _open_reasoning(self) -> None:
        if self._reasoning_open:
            return
        self._spinner.stop()
        self._reasoning_open = True
        self._reasoning_col = 0
        self._reasoning_word = ""
        self._reasoning_line_start = True
        if self.color:
            self.err.write(f"  {self.style.dim('╭ thinking')}\n")
        else:
            self.err.write("[thinking]\n")
        self.err.flush()

    def _flush_reasoning_word(self) -> None:
        if not self._reasoning_word:
            return
        word = self._reasoning_word
        self._reasoning_word = ""
        width = self._width()
        gutter = "  │ " if self.color else "  "
        if self._reasoning_line_start:
            self.err.write(self.style.dim(gutter) if self.color else gutter)
            self._reasoning_col = len(gutter)
            self._reasoning_line_start = False
        elif self._reasoning_col > len(gutter) and self._reasoning_col + len(word) > width:
            self.err.write("\n" + (self.style.dim(gutter) if self.color else gutter))
            self._reasoning_col = len(gutter)
        self.err.write(self.style.dim_italic(word) if self.color else word)
        self._reasoning_col += len(word)

    def _reset_reasoning_line(self) -> None:
        if not self._reasoning_open:
            return
        self._flush_reasoning_word()
        if not self._reasoning_line_start:
            self.err.write("\n")
        if self.color:
            self.err.write(f"  {self.style.dim('╰')}\n")
        self.err.flush()
        self._reasoning_open = False
        self._reasoning_col = 0
        self._reasoning_line_start = True

    def _close_reasoning_before_content(self) -> None:
        self._reset_reasoning_line()

    # -------------------------------------------------------------- streaming
    def begin_step(self) -> None:
        self._reasoning_open = False
        self._reasoning_col = 0
        self._reasoning_word = ""
        self._reasoning_line_start = True
        self._wrote_content = False
        self._content_ends_newline = False
        self._in_step = True
        self._first_token_seen = False
        if self._out_styled:
            self._md = _StreamMarkdown(self.out, self.style, self._width(), indent="  ")
        else:
            self._md = None
        if self.color and not self.quiet:
            self._spinner.start("Thinking…")

    def reasoning_delta(self, text: str) -> None:
        if not text:
            return
        if not self._first_token_seen:
            self._first_token_seen = True
            self._spinner.stop()
        if not self.show_reasoning:
            if self.color and not self.quiet:
                self._spinner.start("Thinking…")
            return
        self._open_reasoning()
        for ch in text:
            if ch == "\r":
                continue
            if ch == "\n":
                self._flush_reasoning_word()
                self.err.write("\n")
                self._reasoning_col = 0
                self._reasoning_line_start = True
            elif ch == " ":
                self._flush_reasoning_word()
                if not self._reasoning_line_start:
                    if self._reasoning_col + 1 <= self._width():
                        self.err.write(" ")
                        self._reasoning_col += 1
                    else:
                        self.err.write("\n")
                        self._reasoning_col = 0
                        self._reasoning_line_start = True
            else:
                self._reasoning_word += ch
        self.err.flush()

    def content_delta(self, text: str) -> None:
        if not text:
            return
        if not self._first_token_seen or self._spinner._active:
            self._first_token_seen = True
            self._spinner.stop()
        if self._reasoning_open:
            self._close_reasoning_before_content()
        if not self._wrote_content and self._out_styled:
            self.err.write(f"\n  {self.style.bold_cyan('◆ foxilane')}\n")
            self.err.flush()
        if self._md is not None:
            self._md.feed(text)
            self._wrote_content = True
            self._content_ends_newline = text.endswith("\n")
        else:
            self.out.write(text)
            self.out.flush()
            self._wrote_content = True
            self._content_ends_newline = text.endswith("\n")

    def end_step(self, result: StreamResult | None, step: int | None = None) -> None:
        self._spinner.stop()
        self._reset_reasoning_line()
        if self._md is not None and self._wrote_content:
            ends_nl = self._md.finish()
            if not ends_nl:
                self.out.write("\n")
                self.out.flush()
            self._content_ends_newline = True
            self._md = None
        elif self._wrote_content and not self._content_ends_newline:
            self.out.write("\n")
            self.out.flush()
            self._content_ends_newline = True
        if result is not None and not self.quiet:
            prefix = f"step {step} · " if step is not None else ""
            stats_text = prefix + make_stats_line(result)
            if self.color:
                wrap_w = max(24, self._width() - 4)
                for idx, chunk in enumerate(wrap_plain(stats_text, wrap_w)):
                    lead = "  ─ " if idx == 0 else "    "
                    self.err.write(self.style.dim(lead + chunk) + "\n")
                self.err.write("\n")
            else:
                tag = f"[step {step}] " if step is not None else ""
                self.err.write(f"{tag}{make_stats_line(result)}\n")
            self.err.flush()
        self._in_step = False

    # --------------------------------------------------------------- messages
    def notice(self, text: str, kind: str = "info") -> None:
        if self.quiet and kind == "info":
            return
        self._spinner.stop()
        self._reset_reasoning_line()
        if self.color:
            icon = {"warn": "▲", "error": "✗", "ok": "✓"}.get(kind, "›")
            color_fn = {
                "warn": self.style.yellow,
                "error": self.style.red,
                "ok": self.style.green,
            }.get(kind, self.style.dim)
            wrap_w = max(24, self._width() - 4)
            for idx, chunk in enumerate(wrap_plain(text, wrap_w)):
                lead = f"  {icon} " if idx == 0 else "    "
                self.err.write(color_fn(lead + chunk) + "\n")
        else:
            self.err.write(f"[{kind}] {text}\n")
        self.err.flush()

    def tool_start(self, name: str, preview: str) -> None:
        self._spinner.stop()
        self._reset_reasoning_line()
        if self.color:
            max_prev = max(20, self._width() - len(name) - 8)
            shown_prev = truncate_visible(preview.replace("\n", " "), max_prev)
            self.err.write(
                f"  {self.style.cyan('▸')} {self.style.bold_cyan(name)}"
                + (f"  {self.style.dim(shown_prev)}" if shown_prev else "")
                + "\n"
            )
        else:
            self.err.write(f"[tool] {name}: {preview}\n")
        self.err.flush()

    def tool_result(self, name: str, outcome: ToolOutcome, preview: str = "") -> None:
        del preview
        self._spinner.stop()
        mark = "OK" if outcome.ok else "ERR"
        text = outcome.output.strip()
        first = ""
        if text:
            first = text.splitlines()[0].strip()
        summary = first or ("done" if outcome.ok else "failed")
        max_sum = max(20, self._width() - 12) if self.color else 160
        summary = truncate_visible(summary, max_sum)
        if self.color:
            badge = self.style.green("✓ OK ") if outcome.ok else self.style.red("✗ ERR")
            self.err.write(f"    {badge}  {self.style.dim(summary)}\n")
        else:
            self.err.write(f"  [{mark}] {summary}\n")
        if self.verbose and text:
            lines = text.splitlines()
            limit = 40
            shown = lines[:limit]
            max_line = max(24, self._width() - 8) if self.color else 240
            gutter = self.style.dim("    │ ") if self.color else "    "
            for line in shown:
                line = truncate_visible(line, max_line)
                self.err.write(f"{gutter}{line}\n")
            if len(lines) > limit:
                self.err.write(
                    f"{gutter}{self.style.dim(f'... ({len(lines) - limit} more lines)')}\n"
                    if self.color
                    else f"    ... ({len(lines) - limit} more lines; see tool output limit)\n"
                )
        self.err.flush()

    def confirm_tool(self, name: str, preview: str) -> bool:
        """Ask the user for approval. Returns False if not interactive/EOF."""
        self._spinner.stop()
        self._reset_reasoning_line()
        stdin = sys.stdin
        is_tty = getattr(stdin, "isatty", lambda: False)()
        if not is_tty:
            self.err.write("  approval denied: stdin is not interactive\n")
            self.err.flush()
            return False
        if self.color:
            self.err.write(
                f"  {self.style.bold_yellow('?')} Allow {self.style.bold(name)} "
                f"{self.style.dim(f'({preview})')}? {self.style.dim('[y/N]')} "
            )
        else:
            self.err.write(f"  Allow {name} ({preview})? [y/N] ")
        self.err.flush()
        try:
            answer = stdin.readline()
        except (KeyboardInterrupt, EOFError):
            self.err.write("\n")
            self.err.flush()
            return False
        return answer.strip().lower() in ("y", "yes")

    def close(self) -> None:
        self._spinner.stop()
        self._reset_reasoning_line()
        if self._md is not None:
            self._md.finish()
            self._md = None


class NullUI(ConsoleUI):
    """UI used in tests and embedded usage: renders nothing, auto-approval handled by policy."""

    def __init__(self, approve: bool = False) -> None:
        super().__init__(show_reasoning=False, verbose=False, quiet=True, color=False)
        self._approve = approve
        self.notices: list[str] = []
        self.tool_lines: list[tuple[str, str]] = []

    def notice(self, text: str, kind: str = "info") -> None:
        self.notices.append(f"{kind}: {text}")

    def tool_start(self, name: str, preview: str) -> None:
        self.tool_lines.append(("start", f"{name}:{preview}"))

    def tool_result(self, name: str, outcome: ToolOutcome, preview: str = "") -> None:
        self.tool_lines.append(("result", f"{'ok' if outcome.ok else 'err'}:{outcome.output[:120]}"))

    def confirm_tool(self, name: str, preview: str) -> bool:
        return self._approve

    def end_step(self, result: StreamResult | None, step: int | None = None) -> None:
        self._in_step = False
