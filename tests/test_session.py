from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from qwen4_harness.errors import SessionError
from qwen4_harness.session import SessionStore


class SessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.dir = Path(self._td.name) / "sessions"
        self.store = SessionStore(self.dir)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_create_save_load_roundtrip(self) -> None:
        s = self.store.create("/tmp", title="first")
        self.assertTrue((self.dir / f"{s['id']}.json").exists())
        self.assertEqual(s["messages"], [])
        self.assertEqual(s["stats"]["model_calls"], 0)
        s["messages"].append({"role": "user", "content": "hello"})
        s["messages"].append({"role": "assistant", "content": "hi"})
        s["stats"]["model_calls"] = 1
        self.store.save(s)
        loaded = self.store.load(s["id"])
        self.assertEqual(loaded["title"], "first")
        self.assertEqual(len(loaded["messages"]), 2)
        self.assertEqual(loaded["stats"]["model_calls"], 1)
        self.assertEqual(loaded["cwd"], os.path.abspath("/tmp"))

    def test_session_file_is_private(self) -> None:
        s = self.store.create("/tmp")
        mode = stat.S_IMODE(os.stat(self.dir / f"{s['id']}.json").st_mode)
        self.assertEqual(mode & 0o077, 0)

    def test_resolve_exact_prefix_and_ambiguity(self) -> None:
        # Use handcrafted ids with a shared prefix to test ambiguity.
        for sid in ("20260101-000000-aaaa", "20260101-000000-aabb", "20260102-000000-cccc"):
            p = self.dir / f"{sid}.json"
            p.write_text(json.dumps({"id": sid, "cwd": "/tmp", "messages": []}), encoding="utf-8")
        self.assertEqual(self.store.resolve("20260102-000000-cccc")["id"], "20260102-000000-cccc")
        self.assertEqual(self.store.resolve("20260102")["id"], "20260102-000000-cccc")
        with self.assertRaises(SessionError):
            self.store.resolve("20260101")
        with self.assertRaises(SessionError):
            self.store.resolve("nope")
        with self.assertRaises(SessionError):
            self.store.resolve("../etc/passwd")

    def test_invalid_ids_rejected(self) -> None:
        for bad in ("../x", "a/b", "", ".hidden", "x" * 200, "a b"):
            with self.subTest(bad=bad):
                with self.assertRaises(SessionError):
                    self.store.load(bad)

    def test_latest_and_latest_by_cwd(self) -> None:
        a = self.store.create("/tmp/a", title="A")
        b = self.store.create("/tmp/b", title="B")
        # Ensure distinct updated_at ordering deterministically.
        a["updated_at"] = "2026-01-01T00:00:00+00:00"
        b["updated_at"] = "2026-01-02T00:00:00+00:00"
        self.store.save(a)
        b["updated_at"] = "2026-01-02T00:00:00+00:00"
        self.store.save(b)
        # save() rewrites updated_at; rewrite the files manually for the test.
        for s, ts in ((a, "2026-01-01T00:00:00+00:00"), (b, "2026-01-02T00:00:00+00:00")):
            data = json.loads((self.dir / f"{s['id']}.json").read_text())
            data["updated_at"] = ts
            (self.dir / f"{s['id']}.json").write_text(json.dumps(data))
        self.assertEqual(self.store.latest()["id"], b["id"])
        self.assertEqual(self.store.resolve("latest")["id"], b["id"])
        self.assertEqual(self.store.latest(cwd="/tmp/a")["id"], a["id"])
        self.assertIsNone(self.store.latest(cwd="/tmp/zzz"))
        self.assertEqual(self.store.resolve("last", cwd="/tmp/a")["id"], a["id"])

    def test_summaries_sorted_newest_first(self) -> None:
        s1 = self.store.create("/tmp", title="one")
        s2 = self.store.create("/tmp", title="two")
        for s, ts in ((s1, "2026-01-01T00:00:00+00:00"), (s2, "2026-01-03T00:00:00+00:00")):
            data = json.loads((self.dir / f"{s['id']}.json").read_text())
            data["updated_at"] = ts
            (self.dir / f"{s['id']}.json").write_text(json.dumps(data))
        summaries = self.store.summaries()
        self.assertEqual([x["id"] for x in summaries], [s2["id"], s1["id"]])
        self.assertEqual(summaries[0]["title"], "two")

    def test_corrupt_session_raises_cleanly(self) -> None:
        p = self.dir / "bad.json"
        p.write_text("{not json", encoding="utf-8")
        with self.assertRaises(SessionError):
            self.store.load("bad")
        # list() skips corrupt files instead of crashing
        self.assertEqual(self.store.summaries(), [])
        p.write_text(json.dumps({"id": "bad", "messages": "wrong"}), encoding="utf-8")
        with self.assertRaises(SessionError):
            self.store.load("bad")

    def test_normalize_fills_missing_stats(self) -> None:
        p = self.dir / "old.json"
        p.write_text(json.dumps({"id": "old", "cwd": "/tmp", "messages": [], "stats": {"model_calls": 2}}))
        s = self.store.load("old")
        self.assertEqual(s["stats"]["model_calls"], 2)
        self.assertEqual(s["stats"]["tool_calls"], 0)
        self.assertEqual(s["compaction_note"], "")
        self.assertIn("created_at", s)

    def test_delete(self) -> None:
        s = self.store.create("/tmp")
        self.assertTrue(self.store.delete(s["id"]))
        self.assertFalse(self.store.delete(s["id"]))
        with self.assertRaises(SessionError):
            self.store.load(s["id"])


if __name__ == "__main__":
    unittest.main()
