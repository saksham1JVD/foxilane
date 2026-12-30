from __future__ import annotations

import http.client
import json
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from foxilane.client import StreamResult
from foxilane.config import default_config
from foxilane.session import SessionStore
from foxilane.web import FoxilaneWebApp, create_server


class _FakeClient:
    def __init__(self, script: list[StreamResult]) -> None:
        self._script = list(script)
        self._cancelled = False

    def reset_cancel(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def count_prompt_tokens(self, messages, tools, kwargs):
        return 100

    def stream_chat(self, payload, on_content=None, on_reasoning=None, timeout=None):
        if self._cancelled:
            raise KeyboardInterrupt
        res = self._script.pop(0)
        if res.reasoning and on_reasoning:
            on_reasoning(res.reasoning)
        if res.content and on_content:
            on_content(res.content)
        return res


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    for block in raw.split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        ev = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            out.append((ev, json.loads("\n".join(data_lines))))
    return out


class WebServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.cwd = Path(self._td.name)
        (self.cwd / "hello.txt").write_text("hi foxilane\n", encoding="utf-8")
        self.store = SessionStore(self.cwd / ".sessions")
        self.cfg = default_config()
        self.mgr = MagicMock()
        self.mgr.base_url = "http://127.0.0.1:18080"
        self.mgr.read_state.return_value = {"port": 18080, "api_key": "super-secret-key"}
        self.mgr.status_info.return_value = {
            "running": True,
            "healthy": True,
            "device_lost": False,
            "pid": 9999,
            "base_url": "http://127.0.0.1:18080",
            "model": "wolle-one-checkpoint-Q3_K_XL.gguf",
            "alias": "qwen4",
            "ctx_size": 32768,
            "spec_type": "draft-mtp",
            "spec_draft_n_max": 2,
        }
        self.mgr.ensure_ready.return_value = {"port": 18080, "api_key": "super-secret-key"}
        self.mgr.stop.return_value = (True, "Stopped.")
        self.next_script: list[StreamResult] = []
        self.app = FoxilaneWebApp(
            self.cfg,
            host="127.0.0.1",
            port=0,
            cwd=str(self.cwd),
            mgr=self.mgr,
            store=self.store,
            client_factory=lambda _cfg, _st: _FakeClient(self.next_script),
        )
        self.server = create_server(self.app)
        self.port = self.app.port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self._td.cleanup()

    def _req(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, str]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        hdrs = dict(headers or {})
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        if raw is not None:
            hdrs.setdefault("Content-Type", "application/json")
        try:
            conn.request(method, path, body=raw, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read().decode("utf-8")
            return resp.status, data
        finally:
            conn.close()

    def test_assets_and_security_guards(self) -> None:
        code, html = self._req("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn("Foxilane — Local Coding Agent", html)
        m = re.search(r'name="foxilane-token" content="([^"]+)"', html)
        self.assertIsNotNone(m)
        assert m is not None
        self.assertEqual(m.group(1), self.app.csrf_token)
        self.assertNotIn("super-secret-key", html)

        self.assertEqual(self._req("GET", "/web.css")[0], 200)
        self.assertEqual(self._req("GET", "/web.js")[0], 200)

        code, state_raw = self._req("GET", "/api/state")
        self.assertEqual(code, 200)
        self.assertNotIn("super-secret-key", state_raw)
        state = json.loads(state_raw)
        self.assertEqual(state["backend"]["state"], "ready")

        # Reject invalid Host (DNS rebinding guard)
        code, _ = self._req("GET", "/api/state", headers={"Host": "evil.example"})
        self.assertEqual(code, 403)

        # Reject missing CSRF token
        code, _ = self._req("POST", "/api/sessions", body={"title": "x"})
        self.assertEqual(code, 403)

        # Reject cross-origin POST even with valid token
        code, _ = self._req(
            "POST",
            "/api/sessions",
            body={"title": "x"},
            headers={"X-Foxilane-Token": self.app.csrf_token, "Origin": "https://evil.example"},
        )
        self.assertEqual(code, 403)

    def test_sessions_and_settings_crud(self) -> None:
        hdr = {"X-Foxilane-Token": self.app.csrf_token}
        code, raw = self._req("POST", "/api/sessions", body={"title": "Second"}, headers=hdr)
        self.assertEqual(code, 200)
        st = json.loads(raw)
        sid = st["session"]["id"]
        self.assertEqual(st["session"]["title"], "Second")

        code, raw = self._req("POST", "/api/settings", body={"effort": "high", "approval": "ask"}, headers=hdr)
        self.assertEqual(code, 200)
        st = json.loads(raw)
        self.assertEqual(st["runtime"]["effort"], "high")
        self.assertEqual(st["runtime"]["approval"], "ask")

        code, _ = self._req("DELETE", f"/api/sessions/{sid}", headers=hdr)
        self.assertEqual(code, 200)

    def test_sse_chat_streams_reasoning_tools_and_content(self) -> None:
        self.next_script = [
            StreamResult(
                reasoning="Let me read hello.txt.",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "hello.txt"}'},
                    }
                ],
                finish_reason="tool_calls",
                usage={"prompt_tokens": 100, "completion_tokens": 20},
                timings={"predicted_per_second": 6.0, "draft_n": 10, "draft_n_accepted": 8},
            ),
            StreamResult(
                content="The file says `hi foxilane`.",
                finish_reason="stop",
                usage={"prompt_tokens": 120, "completion_tokens": 12},
            ),
        ]
        hdr = {"X-Foxilane-Token": self.app.csrf_token}
        code, raw = self._req("POST", "/api/chat", body={"prompt": "Read hello.txt"}, headers=hdr)
        self.assertEqual(code, 200)
        events = _parse_sse(raw)
        names = [e for e, _ in events]
        self.assertIn("reasoning", names)
        self.assertIn("tool_start", names)
        self.assertIn("tool_result", names)
        self.assertIn("content", names)
        self.assertIn("done", names)
        tool_res = next(d for e, d in events if e == "tool_result")
        self.assertTrue(tool_res["ok"])
        self.assertIn("hi foxilane", tool_res["output"])

    def test_interactive_approval_flow(self) -> None:
        hdr = {"X-Foxilane-Token": self.app.csrf_token}
        self._req("POST", "/api/settings", body={"approval": "ask"}, headers=hdr)
        self.next_script = [
            StreamResult(
                tool_calls=[
                    {
                        "id": "call_w",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": '{"path": "approved.txt", "content": "ok"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            ),
            StreamResult(content="Wrote approved.txt.", finish_reason="stop"),
        ]

        # Start streaming chat and approve in a helper thread.
        result_box: list[str] = []

        def _client_run() -> None:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            body = json.dumps({"prompt": "Create approved.txt"}).encode("utf-8")
            conn.request(
                "POST",
                "/api/chat",
                body=body,
                headers={"Content-Type": "application/json", "X-Foxilane-Token": self.app.csrf_token},
            )
            resp = conn.getresponse()
            buf = ""
            approved = False
            while True:
                chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(256)
                if not chunk:
                    break
                buf += chunk.decode("utf-8")
                if not approved and "approval_request" in buf:
                    for ev, d in _parse_sse(buf):
                        if ev == "approval_request":
                            self._req(
                                "POST",
                                "/api/approval",
                                body={"id": d["id"], "allow": True},
                                headers=hdr,
                            )
                            approved = True
            conn.close()
            result_box.append(buf)

        t = threading.Thread(target=_client_run)
        t.start()
        t.join(timeout=8)
        self.assertFalse(t.is_alive())
        self.assertTrue((self.cwd / "approved.txt").exists())
        self.assertEqual((self.cwd / "approved.txt").read_text(encoding="utf-8"), "ok")

    def test_models_list_and_select_endpoint(self) -> None:
        alt_model = self.cwd / "alt-model-Q4_K_M.gguf"
        alt_model.write_bytes(b"z" * 64)
        hdr = {"X-Foxilane-Token": self.app.csrf_token}
        code, raw = self._req("GET", "/api/models")
        self.assertEqual(code, 200)
        data = json.loads(raw)
        self.assertIn("models", data)
        self.assertIn("current_model", data)

        code, raw = self._req(
            "POST",
            "/api/models/select",
            body={"model": str(alt_model), "spec_type": "auto", "persist": False, "load": False},
            headers=hdr,
        )
        self.assertEqual(code, 200)
        res = json.loads(raw)
        self.assertEqual(res["selected"]["path"], str(alt_model))
        self.assertEqual(res["spec_type"], "none")
        self.assertEqual(self.cfg["backend"]["model"], str(alt_model))
        # Model changed while backend was marked running -> stopped old backend cleanly
        self.mgr.stop.assert_called()


if __name__ == "__main__":
    unittest.main()
