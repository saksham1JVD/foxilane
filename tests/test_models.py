from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from foxilane import cli
from foxilane.config import default_config, load_config, save_config
from foxilane.errors import ConfigError
from foxilane.models import (
    discover_models,
    is_ignored_gguf,
    model_total_bytes,
    resolve_model_choice,
    resolve_spec_type,
)


class ModelsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_is_ignored_gguf_filters_mmproj_and_extra_shards(self) -> None:
        self.assertTrue(is_ignored_gguf("/tmp/mmproj-BF16.gguf"))
        self.assertTrue(is_ignored_gguf("/tmp/model-00002-of-00002.gguf"))
        self.assertTrue(is_ignored_gguf("/tmp/notes.txt"))
        self.assertFalse(is_ignored_gguf("/tmp/model-00001-of-00002.gguf"))
        self.assertFalse(is_ignored_gguf("/tmp/wolle-one-checkpoint-Q3_K_XL.gguf"))

    def test_discover_models_sums_shards_dedupes_and_marks_active(self) -> None:
        models_dir = self.root / "models"
        models_dir.mkdir()
        single = models_dir / "wolle-one-checkpoint-Q3_K_XL.gguf"
        single.write_bytes(b"a" * 100)
        (models_dir / "mmproj-BF16.gguf").write_bytes(b"m" * 50)
        split_dir = models_dir / "UD-IQ2_XXS"
        split_dir.mkdir()
        p1 = split_dir / "Qwen4-UD-IQ2_XXS-00001-of-00002.gguf"
        p2 = split_dir / "Qwen4-UD-IQ2_XXS-00002-of-00002.gguf"
        p1.write_bytes(b"x" * 120)
        p2.write_bytes(b"y" * 80)

        # Symlink pointing to the same file must deduplicate
        sym = models_dir / "alias-link.gguf"
        os.symlink(single, sym)

        total, shards = model_total_bytes(str(p1))
        self.assertEqual(total, 200)
        self.assertEqual(shards, 2)

        items = discover_models(configured_model=str(single), search_dirs=[models_dir])
        self.assertEqual(len(items), 2)
        self.assertTrue(items[0]["active"])
        self.assertTrue(items[0]["supports_mtp"])
        self.assertEqual(items[0]["recommended_spec_type"], "draft-mtp")
        self.assertEqual(items[1]["shards"], 2)
        self.assertEqual(items[1]["size_bytes"], 200)
        self.assertFalse(items[1]["supports_mtp"])
        self.assertEqual(items[1]["recommended_spec_type"], "none")

        # Resolve by index, substring, and path
        self.assertEqual(resolve_model_choice("1", items)["realpath"], os.path.realpath(single))
        self.assertEqual(resolve_model_choice("IQ2_XXS", items)["realpath"], os.path.realpath(p1))
        self.assertEqual(resolve_model_choice(str(p1), items)["realpath"], os.path.realpath(p1))
        self.assertEqual(resolve_spec_type("auto", items[0]), "draft-mtp")
        self.assertEqual(resolve_spec_type("auto", items[1]), "none")
        self.assertEqual(resolve_spec_type("none", items[0]), "none")

        with self.assertRaises(ConfigError):
            resolve_model_choice("99", items)
        with self.assertRaises(ConfigError):
            resolve_model_choice("nonexistent-model", items)

    def test_save_config_roundtrips_model_selection(self) -> None:
        cfg_path = self.root / "config.toml"
        cfg = default_config()
        model_file = self.root / "custom.gguf"
        model_file.write_bytes(b"z" * 10)
        cfg["backend"]["model"] = str(model_file)
        cfg["backend"]["alias"] = "custom"
        cfg["backend"]["spec_type"] = "none"
        save_config(cfg, path=cfg_path)
        loaded = load_config(path=cfg_path, create=False)
        self.assertEqual(loaded["backend"]["model"], str(model_file))
        self.assertEqual(loaded["backend"]["alias"], "custom")
        self.assertEqual(loaded["backend"]["spec_type"], "none")

    def test_cli_models_parser_and_flags(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["chat", "-m", "IQ2_XXS", "--spec-type", "none", "--pick-model"])
        self.assertEqual(args.model, "IQ2_XXS")
        self.assertEqual(args.spec_type, "none")
        self.assertTrue(args.pick_model)

        srv = parser.parse_args(["server", "-m", "1"])
        self.assertEqual(srv.func.__name__, "cmd_server")
        self.assertEqual(srv.model, "1")

        m_use = parser.parse_args(["models", "use", "2", "--spec-type", "none"])
        self.assertEqual(m_use.func.__name__, "cmd_models")
        self.assertEqual(m_use.models_action, "use")
        self.assertEqual(m_use.model, "2")

        m_list = parser.parse_args(["models", "list", "--json"])
        self.assertEqual(m_list.models_action, "list")
        self.assertTrue(m_list.json)

    def test_cmd_models_list_json(self) -> None:
        import io
        from contextlib import redirect_stdout

        fake_model = self.root / "demo-Q4_K_M.gguf"
        fake_model.write_bytes(b"x" * 10)
        fake_list = [
            {
                "path": str(fake_model),
                "realpath": str(fake_model),
                "filename": fake_model.name,
                "name": "demo-Q4_K_M",
                "repo": "",
                "label": "demo-Q4_K_M",
                "alias": "demo-q4-k-m",
                "size_bytes": 10,
                "size_gib": 0.0,
                "shards": 1,
                "supports_mtp": False,
                "recommended_spec_type": "none",
                "mmproj": "",
                "active": True,
                "mtime": 1.0,
            }
        ]
        buf = io.StringIO()
        with patch.object(cli, "discover_models", return_value=fake_list), redirect_stdout(buf):
            rc = cli.cmd_models(cli.build_parser().parse_args(["models", "list", "--json"]))
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed[0]["alias"], "demo-q4-k-m")


if __name__ == "__main__":
    unittest.main()
