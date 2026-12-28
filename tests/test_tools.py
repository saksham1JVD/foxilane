from __future__ import annotations

import http.server
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from qwen4_harness.config import default_config
from qwen4_harness.errors import ToolError
from qwen4_harness.tools import (
    TOOL_SPECS,
    ToolOutcome,
    ToolRegistry,
    tool_edit_file,
    tool_find_files,
    tool_grep,
    tool_read_file,
    tool_run_shell,
    tool_web_fetch,
    tool_write_file,
)


class ToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.cwd = self._td.name

    def tearDown(self) -> None:
        self._td.cleanup()

    def _write(self, rel: str, content: str) -> str:
        p = Path(self.cwd) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return str(p)

    def test_tool_specs_have_unique_names_and_valid_shape(self) -> None:
        names = [t["function"]["name"] for t in TOOL_SPECS]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(
            set(names),
            {"run_shell", "read_file", "write_file", "edit_file", "find_files", "grep", "web_fetch"},
        )
        for t in TOOL_SPECS:
            self.assertEqual(t["type"], "function")
            fn = t["function"]
            self.assertTrue(fn["description"])
            self.assertEqual(fn["parameters"]["type"], "object")
            self.assertIsInstance(fn["parameters"]["properties"], dict)
            self.assertIsInstance(fn["parameters"]["required"], list)

    def test_write_file_creates_parent_dirs(self) -> None:
        out = tool_write_file({"path": "a/b/hello.txt", "content": "hello\nworld\n"}, self.cwd)
        self.assertTrue(out.ok)
        self.assertIn("12 bytes", out.output)
        self.assertEqual(Path(self.cwd, "a/b/hello.txt").read_text(), "hello\nworld\n")
        # Overwrites existing content
        out2 = tool_write_file({"path": "a/b/hello.txt", "content": ""}, self.cwd)
        self.assertTrue(out2.ok)
        self.assertEqual(Path(self.cwd, "a/b/hello.txt").read_text(), "")

    def test_write_file_rejects_bad_args(self) -> None:
        with self.assertRaises(ToolError):
            tool_write_file({"path": "", "content": "x"}, self.cwd)
        with self.assertRaises(ToolError):
            tool_write_file({"path": "x", "content": 5}, self.cwd)
        with self.assertRaises(ToolError):
            tool_write_file({"path": self.cwd, "content": "x"}, self.cwd)

    def test_read_file_lines_offset_limit_and_numbers(self) -> None:
        self._write("lines.txt", "one\ntwo\nthree\nfour\n")
        out = tool_read_file({"path": "lines.txt"}, self.cwd)
        self.assertTrue(out.ok)
        self.assertIn("    1: one", out.output)
        self.assertIn("    4: four", out.output)
        out = tool_read_file({"path": "lines.txt", "offset": 2, "limit": 2}, self.cwd)
        self.assertIn("    2: two", out.output)
        self.assertIn("    3: three", out.output)
        self.assertNotIn("one", out.output)
        self.assertNotIn("four", out.output)
        self.assertIn("offset=4", out.output)  # continuation hint
        out = tool_read_file({"path": "lines.txt", "offset": 10}, self.cwd)
        self.assertTrue(out.ok)
        self.assertIn("no lines", out.output)

    def test_read_file_errors_binary_and_long_lines(self) -> None:
        with self.assertRaises(ToolError):
            tool_read_file({"path": "missing.txt"}, self.cwd)
        with self.assertRaises(ToolError):
            tool_read_file({"path": "."}, self.cwd)
        Path(self.cwd, "bin.dat").write_bytes(b"\x00\x01\x02abc")
        with self.assertRaises(ToolError):
            tool_read_file({"path": "bin.dat"}, self.cwd)
        Path(self.cwd, "long.txt").write_text("x" * 2500 + "\n", encoding="utf-8")
        out = tool_read_file({"path": "long.txt"}, self.cwd)
        self.assertIn("[line truncated]", out.output)
        with self.assertRaises(ToolError):
            tool_read_file({"path": "lines.txt", "offset": "abc"}, self.cwd)

    def test_edit_file_unique_replace_and_errors(self) -> None:
        self._write("code.py", "alpha = 1\nbeta = 2\nalpha = 3\n")
        out = tool_edit_file({"path": "code.py", "old_string": "beta = 2", "new_string": "beta = 20"}, self.cwd)
        self.assertTrue(out.ok)
        self.assertIn("replaced 1 occurrence", out.output)
        self.assertEqual(Path(self.cwd, "code.py").read_text(), "alpha = 1\nbeta = 20\nalpha = 3\n")
        # ambiguous match is rejected without modifying the file
        with self.assertRaises(ToolError) as ctx:
            tool_edit_file({"path": "code.py", "old_string": "alpha", "new_string": "gamma"}, self.cwd)
        self.assertIn("occurs 2 times", str(ctx.exception))
        self.assertIn("alpha = 1", Path(self.cwd, "code.py").read_text())
        # replace_all replaces every occurrence
        out = tool_edit_file(
            {"path": "code.py", "old_string": "alpha", "new_string": "gamma", "replace_all": True}, self.cwd
        )
        self.assertTrue(out.ok)
        self.assertIn("replaced 2 occurrences", out.output)
        self.assertNotIn("alpha", Path(self.cwd, "code.py").read_text())
        with self.assertRaises(ToolError):
            tool_edit_file({"path": "code.py", "old_string": "nope", "new_string": "x"}, self.cwd)
        with self.assertRaises(ToolError):
            tool_edit_file({"path": "code.py", "old_string": "", "new_string": "x"}, self.cwd)
        with self.assertRaises(ToolError):
            tool_edit_file({"path": "missing.py", "old_string": "a", "new_string": "b"}, self.cwd)

    def test_run_shell_captures_output_exit_code_and_timeout(self) -> None:
        out = tool_run_shell({"command": "echo out; echo err >&2; exit 3"}, self.cwd)
        self.assertFalse(out.ok)
        self.assertIn("out", out.output)
        self.assertIn("err", out.output)
        self.assertIn("[exit code: 3]", out.output)
        ok = tool_run_shell({"command": "pwd"}, self.cwd)
        self.assertTrue(ok.ok)
        self.assertEqual(os.path.realpath(ok.output.strip()), os.path.realpath(self.cwd))
        empty = tool_run_shell({"command": "true"}, self.cwd)
        self.assertEqual(empty.output, "(no output)")
        t0 = time.monotonic()
        timed = tool_run_shell({"command": "sleep 10 & wait"}, self.cwd, default_timeout=1)
        elapsed = time.monotonic() - t0
        self.assertFalse(timed.ok)
        self.assertIn("timed out", timed.output)
        self.assertLess(elapsed, 5.0)
        with self.assertRaises(ToolError):
            tool_run_shell({"command": "  "}, self.cwd)

    def test_find_files_recursive_and_skips_cache_dirs(self) -> None:
        self._write("a.py", "")
        self._write("src/b.py", "")
        self._write("src/deep/c.py", "")
        self._write("src/readme.md", "")
        self._write("node_modules/x.py", "")
        self._write(".git/hooks/y.py", "")
        out = tool_find_files({"pattern": "**/*.py"}, self.cwd)
        self.assertTrue(out.ok)
        lines = out.output.splitlines()
        self.assertIn("a.py", lines)
        self.assertIn("src/b.py", lines)
        self.assertIn("src/deep/c.py", lines)
        self.assertFalse(any("node_modules" in l or ".git" in l for l in lines))
        out = tool_find_files({"pattern": "*.md", "path": "src"}, self.cwd)
        self.assertIn("src/readme.md", out.output)
        out = tool_find_files({"pattern": "*.nomatch"}, self.cwd)
        self.assertIn("no matches", out.output)
        with self.assertRaises(ToolError):
            tool_find_files({"pattern": "*.py", "path": "missing"}, self.cwd)

    def test_grep_regex_include_and_errors(self) -> None:
        self._write("a.py", "def foo():\n    return 1\n")
        self._write("b.txt", "foo bar\n")
        self._write("sub/c.py", "class Foo:\n    foo = 2\n")
        out = tool_grep({"pattern": r"foo\s*=", "include": "*.py"}, self.cwd)
        self.assertTrue(out.ok)
        self.assertIn("sub/c.py:2:", out.output)
        self.assertNotIn("a.py", out.output)
        out2 = tool_grep({"pattern": "foo"}, self.cwd)
        self.assertIn("a.py:1:", out2.output)
        self.assertIn("b.txt:1:", out2.output)
        out3 = tool_grep({"pattern": "zzz_notthere"}, self.cwd)
        self.assertIn("no matches", out3.output)
        with self.assertRaises(ToolError):
            tool_grep({"pattern": "("}, self.cwd)
        with self.assertRaises(ToolError):
            tool_grep({"pattern": ""}, self.cwd)
        with self.assertRaises(ToolError):
            tool_grep({"pattern": "x", "path": "missing"}, self.cwd)

    def test_web_fetch_extracts_text_and_rejects_bad_urls(self) -> None:
        payload = (
            "<html><head><style>.x{color:red}</style><script>var secret=1;</script></head>"
            "<body><h1>Title</h1><p>Hello &amp; bye</p><script>bad()</script></body></html>"
        ).encode()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/missing":
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args) -> None:
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            out = tool_web_fetch({"url": base + "/page"}, self.cwd)
            self.assertTrue(out.ok)
            self.assertIn("Title", out.output)
            self.assertIn("Hello & bye", out.output)
            self.assertNotIn("secret", out.output)
            self.assertNotIn("bad()", out.output)
            with self.assertRaises(ToolError):
                tool_web_fetch({"url": base + "/missing"}, self.cwd)
        finally:
            srv.shutdown()
            srv.server_close()
        for bad in ("", "file:///etc/passwd", "ftp://example.com/x", "not a url"):
            with self.assertRaises(ToolError):
                tool_web_fetch({"url": bad}, self.cwd)

    def test_registry_approval_policy_and_execution(self) -> None:
        cfg = default_config()
        reg_auto = ToolRegistry(cfg, self.cwd, approval_override="auto")
        reg_ask = ToolRegistry(cfg, self.cwd, approval_override="ask")
        reg_never = ToolRegistry(cfg, self.cwd, approval_override="never")
        for name in ("run_shell", "write_file", "edit_file"):
            self.assertEqual(reg_auto.approval_policy(name), "allow")
            self.assertEqual(reg_ask.approval_policy(name), "ask")
            self.assertEqual(reg_never.approval_policy(name), "deny")
        for name in ("read_file", "find_files", "grep", "web_fetch"):
            for reg in (reg_auto, reg_ask, reg_never):
                self.assertEqual(reg.approval_policy(name), "allow")
        out = reg_auto.execute("write_file", {"path": "x.txt", "content": "hi"})
        self.assertTrue(out.ok)
        unknown = reg_auto.execute("does_not_exist", {})
        self.assertFalse(unknown.ok)
        self.assertIn("unknown tool", unknown.output)
        bad_args = reg_auto.execute("write_file", ["not", "a", "dict"])  # type: ignore[arg-type]
        self.assertFalse(bad_args.ok)
        missing = reg_auto.execute("read_file", {"path": "missing"})
        self.assertFalse(missing.ok)
        self.assertTrue(missing.output.startswith("Error:"))

    def test_registry_previews_and_output_truncation(self) -> None:
        cfg = default_config()
        reg = ToolRegistry(cfg, self.cwd, approval_override="auto", max_output_chars=120)
        self.assertIn("echo", reg.preview("run_shell", {"command": "echo hi"}))
        self.assertIn("f.txt", reg.preview("read_file", {"path": "f.txt", "offset": 3, "limit": 5}))
        self.assertIn("f.txt", reg.preview("write_file", {"path": "f.txt", "content": "abc"}))
        self.assertIn("*.py", reg.preview("find_files", {"pattern": "*.py"}))
        self.assertIn("foo", reg.preview("grep", {"pattern": "foo", "include": "*.py"}))
        self.assertIn("http", reg.preview("web_fetch", {"url": "http://example.com"}))
        long_out = reg.execute("run_shell", {"command": "python3 -c \"print('x'*500)\""})
        self.assertTrue(long_out.ok)
        self.assertLessEqual(len(long_out.output), 160)
        self.assertIn("truncated", long_out.output)


if __name__ == "__main__":
    unittest.main()
