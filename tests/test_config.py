from __future__ import annotations

import tempfile
import tomllib
import unittest
from pathlib import Path

from qwen4_harness import config
from qwen4_harness.errors import ConfigError


class ConfigTests(unittest.TestCase):
    def test_defaults_target_qwen4_and_tuned_flags(self) -> None:
        cfg = config.default_config()
        b = cfg["backend"]
        self.assertEqual(b["alias"], "qwen4")
        self.assertEqual(b["ctx_size"], 32768)
        self.assertEqual(b["batch_size"], 1024)
        self.assertEqual(b["ubatch_size"], 512)
        self.assertEqual(b["env"], {"GGML_VK_SERIALIZE_SUBMISSIONS": "1"})
        self.assertEqual(b["threads"], 4)
        self.assertEqual(b["cache_type_k"], "q8_0")
        self.assertEqual(b["spec_type"], "draft-mtp")
        self.assertEqual(b["spec_draft_n_max"], 2)
        self.assertEqual(cfg["chat"]["effort"], "low")
        self.assertEqual(cfg["tools"]["approval"], "auto")
        self.assertEqual(cfg["tools"]["max_output_chars"], 8000)
        self.assertIn("wolle-one-checkpoint-Q3_K_XL.gguf", b["model"])
        self.assertTrue(b["binary"].endswith("llama-server"))

    def test_default_template_is_valid_toml_and_roundtrips(self) -> None:
        text = config.render_default_toml()
        parsed = tomllib.loads(text)
        self.assertEqual(parsed["backend"]["ctx_size"], 32768)
        self.assertEqual(
            parsed["backend"]["env"], {"GGML_VK_SERIALIZE_SUBMISSIONS": "1"}
        )
        self.assertEqual(parsed["chat"]["effort"], "low")
        self.assertEqual(parsed["chat"]["request_timeout"], 900)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "config.toml"
            path.write_text(text, encoding="utf-8")
            loaded = config.load_config(path)
            self.assertEqual(loaded["backend"]["spec_draft_n_max"], 2)
            self.assertEqual(loaded["chat"]["compact_at"], 0.72)

    def test_load_merges_partial_override_with_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "config.toml"
            path.write_text(
                '[backend]\nport = 19000\nctx_size = 16384\n\n[chat]\neffort = "high"\nmax_tokens = 1024\n',
                encoding="utf-8",
            )
            cfg = config.load_config(path)
            self.assertEqual(cfg["backend"]["port"], 19000)
            self.assertEqual(cfg["backend"]["ctx_size"], 16384)
            self.assertEqual(cfg["backend"]["threads"], 4)  # default retained
            self.assertEqual(cfg["backend"]["env"], {"GGML_VK_SERIALIZE_SUBMISSIONS": "1"})
            self.assertEqual(cfg["chat"]["effort"], "high")
            self.assertEqual(cfg["chat"]["max_tokens"], 1024)

    def test_backend_env_table_replaces_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "config.toml"
            path.write_text('[backend]\nenv = { GGML_VK_DISABLE_ASYNC = "1" }\n', encoding="utf-8")
            cfg = config.load_config(path)
            self.assertEqual(cfg["backend"]["env"], {"GGML_VK_DISABLE_ASYNC": "1"})
            path.write_text("[backend]\nenv = {}\n", encoding="utf-8")
            cfg = config.load_config(path)
            self.assertEqual(cfg["backend"]["env"], {})
            self.assertEqual(cfg["chat"]["compact_at"], 0.72)

    def test_load_creates_default_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sub" / "config.toml"
            cfg = config.load_config(path)
            self.assertTrue(path.exists())
            self.assertEqual(cfg["backend"]["ctx_size"], 32768)
            # loading again does not rewrite/alter the file
            before = path.read_text(encoding="utf-8")
            config.load_config(path)
            self.assertEqual(before, path.read_text(encoding="utf-8"))

    def test_write_default_config_does_not_overwrite_without_force(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "config.toml"
            path.write_text("custom = 1\n", encoding="utf-8")
            config.write_default_config(path)
            self.assertEqual(path.read_text(encoding="utf-8"), "custom = 1\n")
            config.write_default_config(path, force=True)
            self.assertIn("[backend]", path.read_text(encoding="utf-8"))

    def test_validation_rejects_bad_values(self) -> None:
        base = config.default_config()
        cases = [
            ("backend", "port", 70000),
            ("backend", "ctx_size", 128),
            ("backend", "spec_draft_sampling", "random"),
            ("backend", "extra_args", "not-a-list"),
            ("backend", "env", "not-a-table"),
            ("backend", "threads", 0),
            ("backend", "parallel", 0),
            ("backend", "batch_size", 0),
            ("backend", "ubatch_size", -1),
            ("backend", "gpu_layers", -2),
            ("backend", "spec_draft_n_max", -1),
            ("backend", "spec_draft_p_min", 1.5),
            ("backend", "flash_attn", "sometimes"),
            ("backend", "load_mode", "fast"),
            ("backend", "startup_timeout", 5),
            ("backend", "manage_power_profile", "yes"),
            ("chat", "effort", "medium"),
            ("chat", "compact_at", 1.5),
            ("chat", "compact_keep_atoms", 0),
            ("chat", "max_tokens", 0),
            ("chat", "request_timeout", 1),
            ("chat", "temperature", "hot"),
            ("chat", "temperature", float("nan")),
            ("chat", "top_p", 1.5),
            ("chat", "top_k", -1),
            ("chat", "min_p", -0.2),
            ("chat", "auto_compact", "yes"),
            ("chat", "show_reasoning", 1),
            ("tools", "approval", "sometimes"),
            ("tools", "max_output_chars", 10),
        ]
        for section, key, value in cases:
            with self.subTest(section=section, key=key, value=value):
                cfg = config.default_config()
                cfg[section][key] = value
                with self.assertRaises(ConfigError):
                    config._validate(cfg, Path("x.toml"))

    def test_validation_accepts_valid_overrides(self) -> None:
        cfg = config.default_config()
        cfg["backend"]["port"] = 1
        cfg["backend"]["port"] = 65535
        cfg["chat"]["effort"] = "xhigh"
        cfg["chat"]["temperature"] = 0.6
        cfg["chat"]["top_p"] = 0.9
        cfg["chat"]["presence_penalty"] = 0.2
        cfg["tools"]["approval"] = "never"
        config._validate(cfg, Path("x.toml"))

    def test_bad_toml_raises_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "config.toml"
            path.write_text("[backend\nport = 1", encoding="utf-8")
            with self.assertRaises(ConfigError):
                config.load_config(path)

    def test_dump_toml_roundtrips_nested_and_special_strings(self) -> None:
        cfg = config.default_config()
        cfg["backend"]["extra_args"] = ["--foo", 'a"b']
        cfg["backend"]["env"] = {"GGML_VK_DISABLE_F16": "1"}
        cfg["chat"]["system_prompt"] = "line1\nline2\t\"quoted\""
        cfg["backend"]["port"] = 18081
        text = config.dump_toml(cfg)
        parsed = tomllib.loads(text)
        self.assertEqual(parsed["backend"]["extra_args"], ["--foo", 'a"b'])
        self.assertEqual(parsed["backend"]["env"], {"GGML_VK_DISABLE_F16": "1"})
        self.assertEqual(parsed["chat"]["system_prompt"], "line1\nline2\t\"quoted\"")
        self.assertEqual(parsed["backend"]["port"], 18081)

    def test_render_default_toml_with_custom_mapping(self) -> None:
        cfg = config.default_config()
        cfg["backend"]["port"] = 19001
        text = config.render_default_toml(cfg)
        self.assertEqual(tomllib.loads(text)["backend"]["port"], 19001)


if __name__ == "__main__":
    unittest.main()
