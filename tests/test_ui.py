from __future__ import annotations

import io
import os
import unittest
from unittest.mock import patch

from qwen4_harness.client import StreamResult
from qwen4_harness.tools import ToolOutcome
from qwen4_harness.ui import (
    ConsoleUI,
    Style,
    _StreamMarkdown,
    progress_bar,
    render_box,
    should_color,
    strip_ansi,
    visible_len,
    wrap_plain,
)


class UiFormattingTests(unittest.TestCase):
    def test_wrap_plain_never_splits_normal_words(self) -> None:
        text = "Type /help for commands, /exit to quit. The backend stays running in the background."
        lines = wrap_plain(text, 34)
        self.assertTrue(all(len(line) <= 34 for line in lines), lines)
        self.assertEqual(" ".join(lines), text)

    def test_render_box_borders_align_exactly(self) -> None:
        style = Style(True)
        box = render_box(
            style.bold_cyan("◆ qwen4-harness") + " " + style.dim("v0.1.0"),
            [
                (style.dim("model"), "qwen4 · wolle-one-checkpoint-Q3_K_XL.gguf"),
                (style.dim("runtime"), f"effort={style.cyan('low')}  approval={style.green('auto')}"),
                (style.dim("cwd"), "/home/saksham/Work/some/very/long/project/directory/name"),
            ],
            width=64,
            style=style,
            right_tag=style.green("● ready"),
        )
        widths = [visible_len(line) for line in box.splitlines()]
        self.assertTrue(len(widths) >= 5)
        self.assertTrue(all(w == 64 for w in widths), f"Misaligned box widths: {widths}\n{strip_ansi(box)}")
        plain_lines = strip_ansi(box).splitlines()[1:-1]
        value_cols = {
            next(line.index(tok) for tok in ("qwen4", "effort=", "/home") if tok in line)
            for line in plain_lines
            if any(tok in line for tok in ("qwen4", "effort=", "/home"))
        }
        self.assertEqual(len(value_cols), 1, f"Misaligned value columns:\n{strip_ansi(box)}")

    def test_progress_bar_clamps_bounds(self) -> None:
        self.assertEqual(progress_bar(0, 100, width=10), "░" * 10)
        self.assertEqual(progress_bar(10, 100, width=10), "█" + "░" * 9)
        self.assertEqual(progress_bar(150, 100, width=10), "█" * 10)

    def test_should_color_respects_no_color(self) -> None:
        class _FakeTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        with patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False):
            self.assertFalse(should_color(_FakeTTY()))
        with patch.dict(os.environ, {"NO_COLOR": "", "TERM": "xterm-256color"}, clear=False):
            self.assertTrue(should_color(_FakeTTY()))

    def test_stream_markdown_char_by_char_and_wrapping(self) -> None:
        buf = io.StringIO()
        md = _StreamMarkdown(buf, Style(True), width=42, indent="  ")
        sample = (
            "## Heading\n"
            "Hi! I'm ready in `/home/saksham`. What would you like to work on?\n"
            "- **first** item with a * star\n"
            "```python\n"
            "x = 1 + 2\n"
            "```\n"
        )
        for ch in sample:
            md.feed(ch)
        md.finish()
        plain = strip_ansi(buf.getvalue())
        self.assertIn("Heading", plain)
        self.assertIn("/home/saksham", plain)
        self.assertNotIn("`/home/saksham`", plain)
        self.assertIn("• first item with a * star", plain)
        self.assertIn("┌─ python", plain)
        self.assertIn("│ x = 1 + 2", plain)
        self.assertIn("└─", plain)
        self.assertNotIn("yo\n  u", plain)

    def test_stream_markdown_preserves_lone_trailing_star_before_space(self) -> None:
        buf = io.StringIO()
        md = _StreamMarkdown(buf, Style(True), width=60, indent="")
        md.feed("2* 3")
        md.finish()
        self.assertEqual(strip_ansi(buf.getvalue()), "2* 3\n")

    def test_console_ui_colored_reasoning_and_tool_cards(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        ui = ConsoleUI(out=out, err=err, show_reasoning=True, verbose=True, quiet=False, color=True)
        ui.begin_step()
        ui.reasoning_delta("The user just said hi. Respond concisely.")
        ui.content_delta("Hi there!")
        ui.tool_start("read_file", "README.md")
        ui.tool_result("read_file", ToolOutcome(True, "line 1\nline 2"))
        ui.end_step(
            StreamResult(
                content="Hi there!",
                elapsed=3.2,
                ttft=1.1,
                usage={"completion_tokens": 12, "prompt_tokens": 100},
                timings={"predicted_per_second": 5.5, "prompt_per_second": 50.0, "draft_n": 10, "draft_n_accepted": 8},
            ),
            step=1,
        )
        err_plain = strip_ansi(err.getvalue())
        self.assertIn("╭ thinking", err_plain)
        self.assertIn("│ The user just said hi.", err_plain)
        self.assertIn("╰", err_plain)
        self.assertIn("▸ read_file", err_plain)
        self.assertIn("✓ OK", err_plain)
        self.assertIn("step 1 · 3.2s", err_plain)
        self.assertEqual(out.getvalue(), "Hi there!\n")

    def test_console_ui_confirm_closes_reasoning_before_prompt(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        ui = ConsoleUI(out=out, err=err, show_reasoning=True, color=True)
        ui.begin_step()
        ui.reasoning_delta("Thinking...")
        # Non-TTY stdin triggers early deny after closing reasoning block.
        with patch("sys.stdin", io.StringIO("y\n")):
            ok = ui.confirm_tool("write_file", "a.py")
        self.assertFalse(ok)
        err_plain = strip_ansi(err.getvalue())
        close_idx = err_plain.find("╰")
        msg_idx = err_plain.find("approval denied")
        self.assertGreater(close_idx, -1)
        self.assertGreater(msg_idx, close_idx)


if __name__ == "__main__":
    unittest.main()
