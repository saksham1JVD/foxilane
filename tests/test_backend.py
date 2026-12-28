from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from qwen4_harness.backend import BackendManager, _port_free, _proc_starttime
from qwen4_harness.config import default_config
from qwen4_harness.errors import BackendError


class BackendManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.cfg = default_config()
        self.cfg["backend"]["model"] = str(self.root / "model.gguf")
        Path(self.cfg["backend"]["model"]).write_bytes(b"fake")
        self.cfg["backend"]["binary"] = "/usr/bin/true"
        self.cfg["backend"]["port"] = 18123
        self.mgr = BackendManager(self.cfg, state_dir=self.root / "state")

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_build_command_core_and_optional_flags(self) -> None:
        cmd = self.mgr.build_command("secret")
        self.assertEqual(cmd[0], "/usr/bin/true")
        self.assertIn("-m", cmd)
        self.assertEqual(cmd[cmd.index("-m") + 1], self.cfg["backend"]["model"])
        self.assertEqual(cmd[cmd.index("--api-key-file") + 1], str(self.mgr.api_key_file))
        self.assertEqual(cmd[cmd.index("--port") + 1], "18123")
        self.assertEqual(cmd[cmd.index("-c") + 1], "32768")
        self.assertEqual(cmd[cmd.index("-t") + 1], "4")
        self.assertEqual(cmd[cmd.index("-b") + 1], "1024")
        self.assertEqual(cmd[cmd.index("-ub") + 1], "512")
        self.assertEqual(cmd[cmd.index("-fa") + 1], "on")
        self.assertEqual(cmd[cmd.index("-ctk") + 1], "q8_0")
        self.assertEqual(cmd[cmd.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "2")
        self.assertIn("--reasoning-format", cmd)
        self.assertIn("deepseek", cmd)
        self.assertNotIn("--mmproj", cmd)
        self.assertNotIn("--foo", cmd)

        self.cfg["backend"]["spec_type"] = "none"
        self.cfg["backend"]["mmproj"] = str(self.root / "mmproj.gguf")
        self.cfg["backend"]["extra_args"] = ["--foo", "bar"]
        cmd2 = self.mgr.build_command("secret")
        self.assertEqual(cmd2[cmd2.index("--spec-type") + 1], "none")
        self.assertNotIn("--spec-draft-n-max", cmd2)
        self.assertEqual(cmd2[cmd2.index("--mmproj") + 1], self.cfg["backend"]["mmproj"])
        self.assertEqual(cmd2[-2:], ["--foo", "bar"])

    def test_prepare_key_file_mode_and_contents(self) -> None:
        key = self.mgr._prepare_key()
        self.assertGreaterEqual(len(key), 32)
        self.assertEqual(self.mgr.api_key_file.read_text().strip(), key)
        mode = stat.S_IMODE(self.mgr.api_key_file.stat().st_mode)
        self.assertEqual(mode & 0o077, 0)
        key2 = self.mgr._prepare_key()
        self.assertNotEqual(key, key2)
        self.assertEqual(self.mgr.api_key_file.read_text().strip(), key2)

    def test_status_info_without_state_and_port_free(self) -> None:
        info = self.mgr.status_info()
        self.assertFalse(info["managed"])
        self.assertFalse(info["running"])
        self.assertFalse(info["healthy"])
        self.assertIsNone(info["state"])
        self.assertEqual(info["base_url"], "http://127.0.0.1:18123")
        self.assertNotIn("api_key", json.dumps(info))
        self.assertTrue(_port_free("127.0.0.1", 18123))

    def test_status_info_redacts_api_key_from_state(self) -> None:
        state = {
            "pid": os.getpid(),
            "starttime": _proc_starttime(os.getpid()),
            "port": 18123,
            "api_key": "very-secret",
            "model": "m",
            "started_at": "2026-01-01T00:00:00+00:00",
        }
        self.mgr._write_state(state)
        mode = stat.S_IMODE(self.mgr.state_file.stat().st_mode)
        self.assertEqual(mode & 0o077, 0)
        info = self.mgr.status_info()
        self.assertNotIn("very-secret", json.dumps(info))
        self.assertNotIn("api_key", info["state"])
        # Not our llama-server process, so it must not be treated as managed.
        self.assertFalse(info["running"])

    def test_corrupt_state_is_ignored(self) -> None:
        self.mgr.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.mgr.state_file.write_text("{broken", encoding="utf-8")
        self.assertIsNone(self.mgr.read_state())
        info = self.mgr.status_info()
        self.assertFalse(info["managed"])
        self.assertFalse(info["running"])

    def test_stop_no_state_and_stale_state(self) -> None:
        stopped, msg = self.mgr.stop()
        self.assertFalse(stopped)
        self.assertIn("No managed backend", msg)
        self.mgr._write_state({"pid": 99999999, "starttime": 1, "port": 18123})
        stopped2, msg2 = self.mgr.stop()
        self.assertFalse(stopped2)
        self.assertIn("not running", msg2)
        self.assertIsNone(self.mgr.read_state())

    def test_wait_ready_dead_process_raises_and_clears(self) -> None:
        state = {"pid": 99999999, "starttime": 1, "api_key": "k"}
        self.mgr._write_state(state)
        with self.assertRaises(BackendError):
            self.mgr._wait_ready(state, timeout=1.0, poll=0.05)
        self.assertIsNone(self.mgr.read_state())

    def test_validate_paths(self) -> None:
        self.mgr._validate_paths()
        self.cfg["backend"]["model"] = str(self.root / "missing.gguf")
        with self.assertRaises(BackendError):
            self.mgr._validate_paths()
        self.cfg["backend"]["model"] = str(self.root / "model.gguf")
        self.cfg["backend"]["mmproj"] = str(self.root / "missing-mp.gguf")
        with self.assertRaises(BackendError):
            self.mgr._validate_paths()
        self.cfg["backend"]["mmproj"] = ""
        self.cfg["backend"]["binary"] = str(self.root / "no-such-server")
        with self.assertRaises(BackendError):
            self.mgr._validate_paths()

    def test_log_tail(self) -> None:
        self.mgr.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.mgr.log_file.write_text("a\nb\nc\nd\n", encoding="utf-8")
        self.assertEqual(self.mgr.log_tail(2), "c\nd\n")
        self.mgr.log_file.unlink()
        self.assertEqual(self.mgr.log_tail(2), "")

    def test_device_lost_detection_only_for_current_run(self) -> None:
        self.mgr.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.mgr.log_file.write_text(
            "===== qwen4-harness start old =====\n"
            "E ggml_vulkan: device lost on Vulkan0\n",
            encoding="utf-8",
        )
        self.assertTrue(self.mgr._log_device_lost())
        self.mgr.log_file.write_text(
            "===== qwen4-harness start old =====\n"
            "E ggml_vulkan: device lost on Vulkan0\n"
            "===== qwen4-harness start new =====\n"
            "I healthy run\n",
            encoding="utf-8",
        )
        self.assertFalse(self.mgr._log_device_lost())
        self.mgr.log_file.write_text(
            "===== qwen4-harness start new =====\n"
            "I decoding fine\n"
            "E ggml_vulkan: device lost on Vulkan0\n",
            encoding="utf-8",
        )
        self.assertTrue(self.mgr._log_device_lost())


if __name__ == "__main__":
    unittest.main()
