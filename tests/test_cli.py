from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "bin" / "foxilane"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.config_home = self.root / "config"
        self.state_home = self.root / "state"
        self.data_home = self.root / "data"
        self.env = os.environ.copy()
        self.env.update(
            {
                "XDG_CONFIG_HOME": str(self.config_home),
                "XDG_STATE_HOME": str(self.state_home),
                "XDG_DATA_HOME": str(self.data_home),
                "NO_COLOR": "1",
            }
        )
        self.port = _free_port()
        cfg_path = self.config_home / "foxilane" / "config.toml"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(f"[backend]\nport = {self.port}\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._td.cleanup()

    def cli(self, *args: str, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(LAUNCHER), *args],
            env=self.env,
            input=stdin_text,
            stdin=subprocess.DEVNULL if stdin_text is None else None,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_version_and_help(self) -> None:
        ver = self.cli("--version")
        self.assertEqual(ver.returncode, 0)
        self.assertIn("foxilane 0.1.0", ver.stdout)
        helptext = self.cli("--help")
        self.assertEqual(helptext.returncode, 0)
        for word in ("run", "chat", "backend", "config", "sessions", "doctor", "bench", "status"):
            self.assertIn(word, helptext.stdout)

    def test_config_path_show_summary_init(self) -> None:
        path_out = self.cli("config", "path")
        self.assertEqual(path_out.returncode, 0)
        self.assertEqual(
            Path(path_out.stdout.strip()),
            self.config_home / "foxilane" / "config.toml",
        )
        show = self.cli("config", "show")
        self.assertEqual(show.returncode, 0)
        self.assertIn("[backend]", show.stdout)
        self.assertIn(f"port = {self.port}", show.stdout)
        summary = self.cli("config", "summary")
        self.assertEqual(summary.returncode, 0)
        data = json.loads(summary.stdout)
        self.assertEqual(data["backend"]["port"], self.port)
        self.assertEqual(data["backend"]["ubatch_size"], 512)
        self.assertEqual(data["chat"]["effort"], "low")
        # init refuses to overwrite an existing config without --force
        first = self.cli("config", "init")
        self.assertEqual(first.returncode, 0)
        self.assertIn("already exists", first.stdout)
        data_after = json.loads(self.cli("config", "summary").stdout)
        self.assertEqual(data_after["backend"]["port"], self.port)
        forced = self.cli("config", "init", "--force")
        self.assertEqual(forced.returncode, 0)
        forced_data = json.loads(self.cli("config", "summary").stdout)
        self.assertEqual(forced_data["backend"]["port"], 18080)

    def test_status_json_and_backend_status_logs_stop(self) -> None:
        status = self.cli("status", "--json")
        self.assertEqual(status.returncode, 0, status.stderr)
        data = json.loads(status.stdout)
        self.assertFalse(data["backend"]["running"])
        self.assertEqual(data["backend"]["port"], self.port)
        self.assertNotIn("api_key", json.dumps(data))
        self.assertEqual(data["sessions"]["count"], 0)
        self.assertEqual(data["backend_flags"]["ubatch_size"], 512)
        bstat = self.cli("backend", "status", "--json")
        self.assertEqual(bstat.returncode, 0)
        bdata = json.loads(bstat.stdout)
        self.assertFalse(bdata["running"])
        self.assertNotIn("api_key", json.dumps(bdata))
        stop = self.cli("backend", "stop")
        self.assertEqual(stop.returncode, 0)
        self.assertIn("No managed backend", stop.stdout)
        logs = self.cli("backend", "logs")
        self.assertNotEqual(logs.returncode, 0)
        self.assertIn("No log file", logs.stderr)

    def test_doctor_json(self) -> None:
        res = self.cli("doctor", "--json")
        # Hardware/power-profile warnings do not fail, but missing files or a
        # busy test port would. The config/binaries exist on the dev machine.
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        checks = json.loads(res.stdout)
        by_name = {c["name"]: c for c in checks}
        self.assertEqual(by_name["config"]["level"], "ok")
        self.assertEqual(by_name["model"]["level"], "ok")
        self.assertEqual(by_name["server binary"]["level"], "ok")
        self.assertEqual(by_name["backend"]["level"], "ok")
        self.assertTrue(any(c["name"] == "memory" for c in checks))

    def test_doctor_reports_invalid_config_as_json(self) -> None:
        cfg_path = self.config_home / "foxilane" / "config.toml"
        cfg_path.write_text("[backend\nport = 1", encoding="utf-8")
        res = self.cli("doctor", "--json")
        self.assertEqual(res.returncode, 1)
        checks = json.loads(res.stdout)
        self.assertEqual(checks[0]["name"], "config")
        self.assertEqual(checks[0]["level"], "fail")
        show = self.cli("config", "show")
        self.assertNotEqual(show.returncode, 0)
        self.assertIn("Could not read config", show.stderr)

    def test_sessions_list_show_rm_and_path(self) -> None:
        path_res = self.cli("sessions", "path")
        self.assertEqual(path_res.returncode, 0)
        sessions_dir = Path(path_res.stdout.strip())
        self.assertEqual(sessions_dir, self.data_home / "foxilane" / "sessions")
        empty = self.cli("sessions", "list", "--json")
        self.assertEqual(empty.returncode, 0)
        self.assertEqual(json.loads(empty.stdout), [])

        session = {
            "version": 1,
            "id": "20260101-120000-abcd",
            "title": "demo session",
            "cwd": "/tmp/project",
            "created_at": "2026-01-01T12:00:00+00:00",
            "updated_at": "2026-01-01T12:05:00+00:00",
            "messages": [
                {"role": "user", "content": "hello"},
                {
                    "role": "assistant",
                    "content": "working",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "grep", "arguments": '{"pattern": "x"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "grep", "content": "a.py:1: x"},
                {"role": "assistant", "content": "done " + "z" * 500},
            ],
            "compaction_note": "",
            "compaction_count": 0,
            "stats": {
                "model_calls": 2,
                "tool_calls": 1,
                "prompt_tokens": 100,
                "completion_tokens": 30,
                "cached_tokens": 40,
            },
        }
        p = sessions_dir / f"{session['id']}.json"
        p.write_text(json.dumps(session), encoding="utf-8")
        listing = self.cli("sessions", "list")
        self.assertEqual(listing.returncode, 0)
        self.assertIn("demo session", listing.stdout)
        self.assertIn("20260101-120000-abcd", listing.stdout)
        listing_json = self.cli("sessions", "list", "--json")
        items = json.loads(listing_json.stdout)
        self.assertEqual(items[0]["messages"], 4)
        self.assertEqual(items[0]["model_calls"], 2)

        shown = self.cli("sessions", "show", "20260101-120000")
        self.assertEqual(shown.returncode, 0, shown.stderr)
        self.assertIn("demo session", shown.stdout)
        self.assertIn("tool_calls: grep(", shown.stdout)
        self.assertIn("tool(grep)> a.py:1: x", shown.stdout)
        self.assertIn("calls=2 tools=1", shown.stdout)
        full = self.cli("sessions", "show", session["id"], "--json")
        full_data = json.loads(full.stdout)
        self.assertEqual(full_data["id"], session["id"])
        full_plain = self.cli("sessions", "show", session["id"], "--full")
        self.assertIn("done " + "z" * 500, full_plain.stdout)

        missing = self.cli("sessions", "show", "nope")
        self.assertEqual(missing.returncode, 1)
        self.assertIn("Session not found", missing.stderr)

        refused = self.cli("sessions", "rm", session["id"])
        self.assertEqual(refused.returncode, 1)
        self.assertTrue(p.exists())
        removed = self.cli("sessions", "rm", session["id"], "--yes")
        self.assertEqual(removed.returncode, 0)
        self.assertFalse(p.exists())
        again = self.cli("sessions", "rm", session["id"], "--yes")
        self.assertEqual(again.returncode, 1)
        self.assertIn("Session not found", again.stderr)

    def test_run_rejects_empty_prompt_before_backend(self) -> None:
        res = self.cli("run")
        self.assertEqual(res.returncode, 2)
        self.assertIn("prompt is empty", res.stderr)
        res2 = self.cli("run", "--effort", "bogus", "hi")
        self.assertEqual(res2.returncode, 2)
        self.assertIn("invalid choice", res2.stderr)

    def test_slash_compact_target_parsing_helpers(self) -> None:
        # Parser construction itself stays importable and stable.
        from foxilane.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["run", "--effort", "off", "-C", "/tmp", "hello", "world"])
        self.assertEqual(args.command, "run")
        self.assertEqual(args.effort, "off")
        self.assertEqual(args.prompt, ["hello", "world"])
        self.assertEqual(args.cwd, "/tmp")
        self.assertEqual(args.func.__name__, "cmd_run")
        chat_args = parser.parse_args(["chat", "--approval", "ask", "--no-show-reasoning"])
        self.assertEqual(chat_args.func.__name__, "cmd_chat")
        self.assertFalse(chat_args.show_reasoning)
        self.assertFalse(chat_args.keep_backend)
        keep_args = parser.parse_args(["chat", "--keep-backend"])
        self.assertTrue(keep_args.keep_backend)

    def test_chat_unloads_backend_on_exit_and_double_ctrl_c(self) -> None:
        from unittest.mock import MagicMock, patch
        from foxilane import cli

        def make_fake_mgr(owned: bool = True) -> MagicMock:
            mgr = MagicMock()
            mgr.read_state.return_value = {"pid": 12345, "owned": owned}
            mgr.status_info.return_value = {"running": True, "healthy": True, "base_url": "http://127.0.0.1:1"}
            mgr.stop.return_value = (True, "Stopped llama-server (PID 12345).")
            return mgr

        fake_agent = MagicMock()
        fake_agent.session = {"id": "s1", "cwd": "/tmp", "title": ""}
        fake_agent.cwd = "/tmp"
        fake_agent.effort_mode = "low"
        fake_agent.approval_mode = "auto"

        parser = cli.build_parser()
        # 1) /exit unloads backend
        mgr1 = make_fake_mgr()
        with (
            patch.object(cli, "load_config", return_value={"backend": {"model": "m", "ctx_size": 32768}, "chat": {}}),
            patch.object(cli, "_maybe_pick_or_apply_model"),
            patch.object(cli, "BackendManager", return_value=mgr1),
            patch.object(cli, "prepare_agent", return_value=(fake_agent, MagicMock(), fake_agent.session)),
            patch("builtins.input", side_effect=["/exit"]),
        ):
            rc = cli.cmd_chat(parser.parse_args(["chat"]))
        self.assertEqual(rc, 0)
        mgr1.stop.assert_called_once()

        # 2) --keep-backend leaves backend running
        mgr2 = make_fake_mgr()
        with (
            patch.object(cli, "load_config", return_value={"backend": {"model": "m", "ctx_size": 32768}, "chat": {}}),
            patch.object(cli, "_maybe_pick_or_apply_model"),
            patch.object(cli, "BackendManager", return_value=mgr2),
            patch.object(cli, "prepare_agent", return_value=(fake_agent, MagicMock(), fake_agent.session)),
            patch("builtins.input", side_effect=["/exit"]),
        ):
            rc = cli.cmd_chat(parser.parse_args(["chat", "--keep-backend"]))
        self.assertEqual(rc, 0)
        mgr2.stop.assert_not_called()

        # 3) Double Ctrl+C at prompt exits and unloads backend
        mgr3 = make_fake_mgr()
        with (
            patch.object(cli, "load_config", return_value={"backend": {"model": "m", "ctx_size": 32768}, "chat": {}}),
            patch.object(cli, "_maybe_pick_or_apply_model"),
            patch.object(cli, "BackendManager", return_value=mgr3),
            patch.object(cli, "prepare_agent", return_value=(fake_agent, MagicMock(), fake_agent.session)),
            patch("builtins.input", side_effect=[KeyboardInterrupt(), KeyboardInterrupt()]),
        ):
            rc = cli.cmd_chat(parser.parse_args(["chat"]))
        self.assertEqual(rc, 0)
        mgr3.stop.assert_called_once()

        # 4) Ctrl+C during startup unloads any spawned backend
        mgr4 = make_fake_mgr()
        mgr4.status_info.return_value = {"running": False, "healthy": False, "base_url": "http://127.0.0.1:1"}
        with (
            patch.object(cli, "load_config", return_value={"backend": {"model": "m", "ctx_size": 32768}, "chat": {}}),
            patch.object(cli, "_maybe_pick_or_apply_model"),
            patch.object(cli, "BackendManager", return_value=mgr4),
            patch.object(cli, "prepare_agent", side_effect=KeyboardInterrupt()),
        ):
            rc = cli.cmd_chat(parser.parse_args(["chat"]))
        self.assertEqual(rc, 130)
        mgr4.stop.assert_called_once()

        # 5) Explicit detached foxilane server (owned=False) stays running on /exit
        mgr5 = make_fake_mgr(owned=False)
        with (
            patch.object(cli, "load_config", return_value={"backend": {"model": "m", "ctx_size": 32768}, "chat": {}}),
            patch.object(cli, "_maybe_pick_or_apply_model"),
            patch.object(cli, "BackendManager", return_value=mgr5),
            patch.object(cli, "prepare_agent", return_value=(fake_agent, MagicMock(), fake_agent.session)),
            patch("builtins.input", side_effect=["/exit"]),
        ):
            rc = cli.cmd_chat(parser.parse_args(["chat"]))
        self.assertEqual(rc, 0)
        mgr5.stop.assert_not_called()

    def test_run_stops_backend_only_when_it_started_it(self) -> None:
        from unittest.mock import MagicMock, patch
        from foxilane import cli

        fake_agent = MagicMock()
        fake_agent.run_turn.return_value = MagicMock(stop_reason="stop")
        parser = cli.build_parser()

        # Started by run -> stops on exit
        mgr1 = MagicMock()
        mgr1.read_state.return_value = {"pid": 12345}
        mgr1.status_info.return_value = {"running": False}
        mgr1.stop.return_value = (True, "Stopped.")
        with (
            patch.object(cli, "load_config", return_value={"backend": {}, "chat": {}}),
            patch.object(cli, "BackendManager", return_value=mgr1),
            patch.object(cli, "prepare_agent", return_value=(fake_agent, MagicMock(), {})),
        ):
            rc = cli.cmd_run(parser.parse_args(["run", "hi"]))
        self.assertEqual(rc, 0)
        mgr1.stop.assert_called_once()

        # Already running before run -> left alone
        mgr2 = MagicMock()
        mgr2.read_state.return_value = {"pid": 12345}
        mgr2.status_info.return_value = {"running": True}
        with (
            patch.object(cli, "load_config", return_value={"backend": {}, "chat": {}}),
            patch.object(cli, "BackendManager", return_value=mgr2),
            patch.object(cli, "prepare_agent", return_value=(fake_agent, MagicMock(), {})),
        ):
            rc = cli.cmd_run(parser.parse_args(["run", "hi"]))
        self.assertEqual(rc, 0)
        mgr2.stop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
