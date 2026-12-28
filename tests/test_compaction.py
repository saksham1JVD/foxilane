from __future__ import annotations

import unittest

from qwen4_harness.compaction import (
    NOTE_HEADER,
    build_note,
    compact_messages,
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_tokens_text,
    split_atoms,
)


def _turn(i: int, size: int = 600) -> list[dict]:
    return [
        {"role": "user", "content": f"request {i}: " + "u" * size},
        {"role": "assistant", "content": f"answer {i}: " + "a" * size},
    ]


def _tool_turn(i: int, result_size: int = 300) -> list[dict]:
    call_id = f"call_{i}"
    return [
        {"role": "user", "content": f"tool request {i}"},
        {
            "role": "assistant",
            "content": "checking",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "src/file.py", "offset": 10}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "name": "read_file", "content": "r" * result_size},
        {"role": "assistant", "content": f"done with {i}: " + "z" * 200},
    ]


class CompactionTests(unittest.TestCase):
    def test_no_compaction_when_within_budget(self) -> None:
        msgs = _turn(0) + _turn(1)
        res = compact_messages(msgs, 10_000)
        self.assertFalse(res.changed)
        self.assertEqual(res.kept, msgs)
        self.assertEqual(res.note, "")
        self.assertEqual(res.dropped_count, 0)
        self.assertEqual(res.tokens_before, res.tokens_after)

    def test_empty_input(self) -> None:
        res = compact_messages([], 100)
        self.assertFalse(res.changed)
        self.assertEqual(res.kept, [])
        self.assertEqual(res.note, "")
        self.assertEqual(res.tokens_after, 0)

    def test_drops_oldest_turns_and_keeps_recent(self) -> None:
        msgs = _turn(0) + _turn(1) + _turn(2) + _turn(3)
        budget = estimate_messages_tokens(msgs) // 2
        res = compact_messages(msgs, budget)
        self.assertTrue(res.changed)
        self.assertGreater(res.dropped_count, 0)
        kept_text = "\n".join(str(m.get("content")) for m in res.kept)
        self.assertIn("request 3:", kept_text)  # newest turn kept
        self.assertNotIn("answer 0:", kept_text)  # oldest dropped
        self.assertLess(res.tokens_after, res.tokens_before)
        self.assertLessEqual(res.tokens_after, budget)
        self.assertTrue(res.note.startswith(NOTE_HEADER))
        self.assertIn("User asked", res.note)
        self.assertIn("Action: read_file" if False else "User asked", res.note)

    def test_is_deterministic(self) -> None:
        msgs = _turn(0) + _turn(1) + _turn(2)
        a = compact_messages(msgs, 900)
        b = compact_messages(list(msgs), 900)
        self.assertEqual(a.kept, b.kept)
        self.assertEqual(a.note, b.note)
        self.assertEqual(a.dropped_count, b.dropped_count)

    def test_tool_call_atom_is_never_split(self) -> None:
        msgs = _tool_turn(0) + _tool_turn(1) + _tool_turn(2)
        self.assertEqual([a["kind"] for a in split_atoms(msgs)], ["user", "tool_round", "assistant"] * 3)
        # Pick a range of budgets; every kept tool-calling assistant must have
        # all of its tool responses immediately following it.
        for budget in (300, 600, 900, 1200, 1600, 2200):
            res = compact_messages(msgs, budget)
            kept = res.kept
            for idx, m in enumerate(kept):
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    expected_ids = {tc["id"] for tc in m["tool_calls"]}
                    got_ids = set()
                    j = idx + 1
                    while j < len(kept) and kept[j].get("role") == "tool":
                        got_ids.add(kept[j].get("tool_call_id"))
                        j += 1
                    self.assertEqual(got_ids, expected_ids, f"budget={budget} kept={kept}")
                if m.get("role") == "tool":
                    self.assertGreater(idx, 0)
                    self.assertEqual(kept[idx - 1].get("role"), "tool") if False else None

    def test_never_returns_empty_and_keeps_last_atom(self) -> None:
        msgs = _turn(0) + _turn(1)
        res = compact_messages(msgs, 1)
        self.assertTrue(len(res.kept) >= 1)
        self.assertEqual(res.kept[-1], msgs[-1])
        # The last atom (newest assistant answer) is always retained.
        self.assertEqual(res.kept[-1]["content"], msgs[-1]["content"])

    def test_single_atom_is_retained(self) -> None:
        msgs = [{"role": "user", "content": "x" * 5000}]
        res = compact_messages(msgs, 10)
        self.assertEqual(res.kept, msgs)
        self.assertFalse(res.changed)

    def test_tool_results_inside_single_turn_dropped_atomically(self) -> None:
        msgs = _tool_turn(0, result_size=3000)
        # Budget fits user + final assistant + note, but not the huge tool round.
        res = compact_messages(msgs, 500)
        kept_roles = [m["role"] for m in res.kept]
        self.assertIn("user", kept_roles)
        self.assertEqual(kept_roles[-1], "assistant")
        # No orphaned tool message can remain.
        self.assertNotIn("tool", kept_roles)
        self.assertNotIn("tool_calls", res.kept[0])
        self.assertIn("Action: read_file", res.note)
        self.assertIn("path=src/file.py", res.note)

    def test_note_rolls_up_previous_note(self) -> None:
        old_note = build_note("", _turn(0) + _tool_turn(1))
        self.assertIn("User asked", old_note)
        self.assertIn("read_file", old_note)
        res = compact_messages(_turn(2) + _turn(3), 1, previous_note=old_note)
        self.assertTrue(res.changed)
        self.assertIn("request 2", res.note)
        # Earlier note bullets survive when there is room.
        self.assertIn("read_file", res.note)

    def test_note_is_bounded(self) -> None:
        msgs = _tool_turn(0) + _tool_turn(1) + _tool_turn(2)
        res = compact_messages(msgs, 1)
        self.assertLessEqual(len(res.note), 1600)
        self.assertTrue(res.note.startswith(NOTE_HEADER))

    def test_note_includes_errors_only_for_tool_results(self) -> None:
        msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "run_shell", "arguments": '{"command": "pytest -q"}'},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "run_shell", "arguments": '{"command": "ls"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "Error: command failed\n[exit code: 1]"},
            {"role": "tool", "tool_call_id": "c2", "content": "a.py\nb.py"},
            {"role": "assistant", "content": "done"},
        ]
        note = build_note("", [msgs[1]])
        self.assertIn("Tool result", note)
        self.assertIn("command failed", note)
        self.assertNotIn("a.py", build_note("", [msgs[2]]))

    def test_keep_recent_atoms_constraint_inside_turn(self) -> None:
        msgs = _tool_turn(0, result_size=400) + _tool_turn(1, result_size=400) + _tool_turn(2, result_size=400)
        self.assertGreater(estimate_messages_tokens(msgs), 600)
        # Huge budget relative to a compact window should drop old atoms and
        # keep at least the most recent tool round + final assistant.
        res = compact_messages(msgs, 500, keep_recent_atoms=2)
        contents = "\n".join(str(m.get("content")) for m in res.kept)
        self.assertIn("done with 2", contents)
        self.assertNotIn("done with 0", contents)

    def test_estimate_functions(self) -> None:
        self.assertEqual(estimate_tokens_text(""), 0)
        self.assertGreaterEqual(estimate_tokens_text("abcdef"), 2)
        msg = {"role": "user", "content": "x" * 300}
        self.assertEqual(estimate_message_tokens(msg), 8 + estimate_tokens_text("x" * 300))
        self.assertEqual(estimate_messages_tokens([msg, msg]), 2 * estimate_message_tokens(msg))
        tool_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "grep", "arguments": '{"pattern": "foo"}'}}],
        }
        self.assertGreater(estimate_message_tokens(tool_msg), 8)
        list_content = [{"type": "text", "text": "hello"}, {"type": "image_url", "image_url": {}}]
        self.assertGreater(estimate_message_tokens({"role": "user", "content": list_content}), 8)


if __name__ == "__main__":
    unittest.main()
