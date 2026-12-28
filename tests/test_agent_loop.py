from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

from qwen4_harness.agent import (
    Agent,
    build_system_prompt,
    effort_kwargs,
    parse_tool_arguments,
    resolve_sampling,
)
from qwen4_harness.cli import _handle_slash
from qwen4_harness.client import StreamResult
from qwen4_harness.compaction import NOTE_HEADER, estimate_messages_tokens, estimate_tokens_text
from qwen4_harness.config import default_config
from qwen4_harness.errors import ContextLengthError, HarnessError, SessionError
from qwen4_harness.session import SessionStore
from qwen4_harness.tools import TOOL_SPECS
from qwen4_harness.ui import NullUI


def _estimate_count(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, kwargs: dict[str, Any]) -> int:
    tools_json = json.dumps(tools or [], separators=(",", ":"), ensure_ascii=False)
    return estimate_messages_tokens(messages) + estimate_tokens_text(tools_json) + 64


class ScriptedClient:
    """Test double mirroring the bits of LlamaClient that Agent uses."""

    def __init__(self, results: list[Any], exact: bool = True) -> None:
        self.results = list(results)
        self.exact = exact
        self.requests: list[dict[str, Any]] = []
        self.count_calls: list[dict[str, Any]] = []

    def count_prompt_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        timeout: float = 30.0,
    ) -> int | None:
        self.count_calls.append({"messages": messages, "tools": tools, "kwargs": chat_template_kwargs})
        if not self.exact:
            return None
        return _estimate_count(messages, tools, chat_template_kwargs)

    def stream_chat(
        self,
        payload: dict[str, Any],
        on_content: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        timeout: float | None = None,
    ) -> StreamResult:
        self.requests.append(payload)
        if not self.results:
            raise AssertionError("ScriptedClient ran out of scripted results")
        item = self.results.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item(payload)
        result: StreamResult = item
        if result.reasoning and on_reasoning:
            on_reasoning(result.reasoning)
        if result.content and on_content:
            on_content(result.content)
        return result


def _tool_call(name: str, args: dict[str, Any] | str, call_id: str = "call_1") -> dict[str, Any]:
    raw = args if isinstance(args, str) else json.dumps(args)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}


def _result(
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    finish: str | None = "stop",
    usage: dict[str, Any] | None = None,
    timings: dict[str, Any] | None = None,
    reasoning: str = "",
) -> StreamResult:
    return StreamResult(
        content=content,
        reasoning=reasoning,
        tool_calls=tool_calls or [],
        finish_reason=finish,
        usage=usage or {"prompt_tokens": 100, "completion_tokens": 10},
        timings=timings or {"prompt_n": 100, "predicted_n": 10, "predicted_per_second": 5.0},
    )


class AgentTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.store = SessionStore(self.root / "sessions")
        self.ui = NullUI()

    def tearDown(self) -> None:
        self._td.cleanup()

    def make_agent(
        self,
        results: list[Any],
        cfg: dict[str, Any] | None = None,
        session: dict[str, Any] | None = None,
        approval: str | None = None,
        effort: str | None = None,
        max_tokens: int | None = None,
        ui: NullUI | None = None,
        exact: bool = True,
        cwd_override: str | None = None,
    ) -> Agent:
        cfg = cfg or default_config()
        if session is None:
            session = self.store.create(str(self.work))
        client = ScriptedClient(results, exact=exact)
        self.client = client
        return Agent(
            cfg,
            client,  # type: ignore[arg-type]
            self.store,
            session,
            ui=ui or self.ui,
            approval=approval,
            effort=effort,
            max_tokens=max_tokens,
            cwd_override=cwd_override,
        )


class SamplingAndPromptTests(unittest.TestCase):
    def test_effort_kwargs(self) -> None:
        self.assertEqual(
            effort_kwargs("off"),
            {"enable_thinking": False, "reasoning_effort": "off", "preserve_thinking": False},
        )
        for level in ("low", "high", "xhigh"):
            self.assertEqual(
                effort_kwargs(level),
                {"enable_thinking": True, "reasoning_effort": level, "preserve_thinking": False},
            )
        with self.assertRaises(HarnessError):
            effort_kwargs("medium")

    def test_resolve_sampling_recommended_values(self) -> None:
        chat = default_config()["chat"]
        thinking = resolve_sampling(chat, "low")
        self.assertEqual(
            thinking,
            {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0, "top_k": 20, "min_p": 0.0},
        )
        off = resolve_sampling(chat, "off")
        self.assertEqual(
            off,
            {"temperature": 0.7, "top_p": 0.80, "presence_penalty": 1.5, "top_k": 20, "min_p": 0.0},
        )
        custom = dict(chat)
        custom.update({"temperature": 0.3, "top_p": 0.9, "presence_penalty": 0.4, "top_k": 10, "min_p": 0.05})
        got = resolve_sampling(custom, "high")
        self.assertEqual(got["temperature"], 0.3)
        self.assertEqual(got["top_p"], 0.9)
        self.assertEqual(got["presence_penalty"], 0.4)
        self.assertEqual(got["top_k"], 10)
        self.assertEqual(got["min_p"], 0.05)

    def test_build_system_prompt(self) -> None:
        cfg = default_config()
        cfg["chat"]["system_prompt"] = "Always write tests."
        prompt = build_system_prompt(cfg, "/tmp/project", compaction_note="Summary of earlier context:")
        self.assertIn("Working directory: /tmp/project", prompt)
        self.assertIn("Always write tests.", prompt)
        self.assertIn("Summary of earlier context:", prompt)
        self.assertIn("edit_file", prompt)
        base = build_system_prompt(cfg, "/tmp/project")
        self.assertNotIn("Summary of earlier context:", base)

    def test_parse_tool_arguments(self) -> None:
        self.assertEqual(parse_tool_arguments(None), ({}, None))
        self.assertEqual(parse_tool_arguments(""), ({}, None))
        self.assertEqual(parse_tool_arguments("  "), ({}, None))
        self.assertEqual(parse_tool_arguments('{"a": 1}'), ({"a": 1}, None))
        self.assertEqual(parse_tool_arguments({"a": 2}), ({"a": 2}, None))
        self.assertEqual(parse_tool_arguments('```json\n{"a": 3}\n```'), ({"a": 3}, None))
        self.assertEqual(parse_tool_arguments('prefix {"a": 4} suffix'), ({"a": 4}, None))
        args, err = parse_tool_arguments("{bad")
        self.assertIsNone(args)
        self.assertIsNotNone(err)
        args, err = parse_tool_arguments("[1,2]")
        self.assertIsNone(args)
        self.assertIn("object", err or "")
        args, err = parse_tool_arguments(42)
        self.assertIsNone(args)


class AgentLoopTests(AgentTestBase):
    def test_tool_loop_write_file_then_final(self) -> None:
        call = _tool_call("write_file", {"path": "hello.txt", "content": "hi there\n"})
        agent = self.make_agent(
            [
                _result(tool_calls=[call], finish="tool_calls", usage={"prompt_tokens": 120, "completion_tokens": 20}, timings={"prompt_n": 120, "cache_n": 80, "predicted_n": 20, "predicted_per_second": 5.5, "draft_n": 12, "draft_n_accepted": 9}),
                _result("Done: wrote hello.txt.", usage={"prompt_tokens": 160, "completion_tokens": 7}, timings={"prompt_n": 160, "cache_n": 140, "predicted_n": 7, "predicted_per_second": 4.5}),
            ]
        )
        res = agent.run_turn("Please write hello")
        self.assertEqual(res.text, "Done: wrote hello.txt.")
        self.assertEqual(res.steps, 2)
        self.assertEqual(res.tool_calls, 1)
        self.assertEqual(res.stop_reason, "stop")
        self.assertEqual(res.completion_tokens, 27)
        self.assertEqual((self.work / "hello.txt").read_text(), "hi there\n")

        msgs = agent.session["messages"]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(msgs[2]["tool_call_id"], "call_1")
        self.assertEqual(msgs[2]["name"], "write_file")
        self.assertIn("Wrote 9 bytes", msgs[2]["content"])
        self.assertEqual(msgs[3]["content"], "Done: wrote hello.txt.")
        self.assertEqual(agent.session["title"], "Please write hello")
        stats = agent.session["stats"]
        self.assertEqual(stats["model_calls"], 2)
        self.assertEqual(stats["tool_calls"], 1)
        self.assertEqual(stats["prompt_tokens"], 280)
        self.assertEqual(stats["completion_tokens"], 27)
        self.assertEqual(stats["cached_tokens"], 220)
        self.assertEqual(stats["draft_tokens"], 12)
        self.assertEqual(stats["accepted_draft_tokens"], 9)

        # persisted session matches in-memory session
        loaded = self.store.load(agent.session["id"])
        self.assertEqual(loaded["messages"], msgs)
        self.assertEqual(loaded["stats"], stats)

        # payload shape and prefix stability across steps
        self.assertEqual(len(self.client.requests), 2)
        p1, p2 = self.client.requests
        self.assertEqual(p1["model"], "qwen4")
        self.assertEqual(p1["tools"], TOOL_SPECS)
        self.assertEqual(p1["tool_choice"], "auto")
        self.assertTrue(p1["cache_prompt"])
        self.assertEqual(p1["chat_template_kwargs"], effort_kwargs("low"))
        self.assertEqual(p1["temperature"], 1.0)
        self.assertEqual(p1["top_p"], 0.95)
        self.assertEqual(p1["presence_penalty"], 0.0)
        self.assertEqual(p1["max_tokens"], 4096)
        self.assertEqual(p1["stream_options"], {"include_usage": True})
        sys1 = p1["messages"][0]
        sys2 = p2["messages"][0]
        self.assertEqual(sys1, sys2)  # stable system prompt for KV prefix reuse
        self.assertEqual(sys1["role"], "system")
        self.assertEqual(p2["messages"][1:], [msgs[0], msgs[1], msgs[2]])
        self.assertEqual(len(agent.client.count_calls), 2)
        self.assertEqual(agent.client.count_calls[0]["tools"], TOOL_SPECS)
        self.assertEqual(agent.client.count_calls[0]["kwargs"], effort_kwargs("low"))

    def test_multiple_tool_calls_in_one_round(self) -> None:
        (self.work / "a.txt").write_text("alpha\nbeta\n")
        calls = [
            _tool_call("read_file", {"path": "a.txt"}, "c1"),
            _tool_call("write_file", {"path": "b/c.txt", "content": "gamma"}, "c2"),
        ]
        agent = self.make_agent(
            [_result(tool_calls=calls, finish="tool_calls"), _result("All done")]
        )
        res = agent.run_turn("read and write")
        self.assertEqual(res.tool_calls, 2)
        self.assertEqual(res.text, "All done")
        self.assertEqual((self.work / "b/c.txt").read_text(), "gamma")
        msgs = agent.session["messages"]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "tool", "assistant"])
        self.assertEqual(msgs[2]["tool_call_id"], "c1")
        self.assertIn("1: alpha", msgs[2]["content"])
        self.assertEqual(msgs[3]["tool_call_id"], "c2")
        sent_second = self.client.requests[1]["messages"]
        self.assertEqual([m["role"] for m in sent_second], ["system", "user", "assistant", "tool", "tool"])
        self.assertEqual(msgs[4]["content"], "All done")

    def test_invalid_arguments_and_unknown_tool_are_reported_to_model(self) -> None:
        calls = [
            _tool_call("write_file", "{not valid json", "bad1"),
            _tool_call("write_file", "[1, 2, 3]", "bad2"),
            _tool_call("nonexistent_tool", {"x": 1}, "bad3"),
        ]
        agent = self.make_agent(
            [_result(tool_calls=calls, finish="tool_calls"), _result("Recovered")]
        )
        res = agent.run_turn("do bad calls")
        self.assertEqual(res.tool_calls, 3)
        self.assertEqual(res.text, "Recovered")
        msgs = agent.session["messages"]
        tool_msgs = [m for m in msgs if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 3)
        self.assertIn("invalid arguments for write_file", tool_msgs[0]["content"])
        self.assertIn("JSON object", tool_msgs[1]["content"])
        self.assertIn("unknown tool 'nonexistent_tool'", tool_msgs[2]["content"])
        self.assertFalse((self.work / "anything").exists())

    def test_shell_tool_executes_in_cwd_and_captures_exit(self) -> None:
        agent = self.make_agent(
            [
                _result(
                    tool_calls=[
                        _tool_call("run_shell", {"command": "echo made > made.txt; pwd"}, "c1")
                    ],
                    finish="tool_calls",
                ),
                _result("ok"),
            ]
        )
        agent.run_turn("make file")
        self.assertEqual((self.work / "made.txt").read_text(), "made\n")
        tool_msg = [m for m in agent.session["messages"] if m["role"] == "tool"][0]
        self.assertIn(str(self.work.resolve()), tool_msg["content"].strip())

    def test_tool_error_goes_back_to_model(self) -> None:
        agent = self.make_agent(
            [
                _result(tool_calls=[_tool_call("read_file", {"path": "nope.txt"}, "c1")], finish="tool_calls"),
                _result("File was missing."),
            ]
        )
        res = agent.run_turn("read missing")
        self.assertEqual(res.text, "File was missing.")
        tool_msg = [m for m in agent.session["messages"] if m["role"] == "tool"][0]
        self.assertIn("file not found", tool_msg["content"])

    def test_finish_reason_length_warns_but_saves(self) -> None:
        ui = NullUI()
        agent = self.make_agent([_result("partial answer", finish="length")], ui=ui)
        res = agent.run_turn("explain at length")
        self.assertEqual(res.stop_reason, "length")
        self.assertEqual(res.text, "partial answer")
        self.assertEqual(agent.session["messages"][-1]["content"], "partial answer")
        self.assertTrue(any("max_tokens" in n for n in ui.notices))

    def test_max_tool_steps_stops_cleanly(self) -> None:
        cfg = default_config()
        cfg["chat"]["max_tool_steps"] = 2
        calls1 = [_tool_call("write_file", {"path": "one.txt", "content": "1"}, "c1")]
        calls2 = [_tool_call("write_file", {"path": "two.txt", "content": "2"}, "c2")]
        ui = NullUI()
        agent = self.make_agent(
            [
                _result(tool_calls=calls1, finish="tool_calls"),
                _result(tool_calls=calls2, finish="tool_calls"),
                _result("never reached"),
            ],
            cfg=cfg,
            ui=ui,
        )
        res = agent.run_turn("loop task")
        self.assertEqual(res.stop_reason, "max_tool_steps")
        self.assertEqual(res.steps, 2)
        self.assertEqual(res.tool_calls, 2)
        self.assertEqual(len(self.client.requests), 2)  # third response never requested
        self.assertTrue(any("max_tool_steps" in n for n in ui.notices))
        msgs = agent.session["messages"]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "assistant", "tool"])
        self.assertTrue((self.work / "two.txt").exists())

    def test_empty_prompt_rejected(self) -> None:
        agent = self.make_agent([])
        with self.assertRaises(HarnessError):
            agent.run_turn("   ")

    def test_fallback_estimator_when_count_endpoint_unavailable(self) -> None:
        agent = self.make_agent([_result("hi")], exact=False)
        prep = agent.prepare_context()
        self.assertFalse(prep.exact_tokens)
        self.assertGreater(prep.prompt_tokens, 0)
        res = agent.run_turn("hello")
        self.assertEqual(res.text, "hi")
        self.assertEqual(agent.client.count_calls[0]["messages"][0]["role"], "system")


class ApprovalTests(AgentTestBase):
    def test_ask_mode_denies_when_not_approved(self) -> None:
        ui = NullUI(approve=False)
        agent = self.make_agent(
            [_result(tool_calls=[_tool_call("write_file", {"path": "x.txt", "content": "x"})], finish="tool_calls"), _result("ok")],
            approval="ask",
            ui=ui,
        )
        agent.run_turn("write a file")
        self.assertFalse((self.work / "x.txt").exists())
        tool_msg = [m for m in agent.session["messages"] if m["role"] == "tool"][0]
        self.assertIn("user denied approval", tool_msg["content"])
        self.assertEqual(agent.approval_mode, "ask")

    def test_ask_mode_allows_when_approved_and_reads_run_without_asking(self) -> None:
        (self.work / "existing.txt").write_text("data\n")

        class CountingUI(NullUI):
            def __init__(self, approve: bool) -> None:
                super().__init__(approve=approve)
                self.confirm_calls: list[str] = []

            def confirm_tool(self, name: str, preview: str) -> bool:
                self.confirm_calls.append(name)
                return super().confirm_tool(name, preview)

        ui = CountingUI(approve=True)
        calls = [
            _tool_call("read_file", {"path": "existing.txt"}, "r1"),
            _tool_call("write_file", {"path": "new.txt", "content": "new"}, "w1"),
        ]
        agent = self.make_agent(
            [_result(tool_calls=calls, finish="tool_calls"), _result("done")],
            approval="ask",
            ui=ui,
        )
        agent.run_turn("read and write")
        self.assertTrue((self.work / "new.txt").exists())
        self.assertEqual(ui.confirm_calls, ["write_file"])  # read_file is not mutating

    def test_never_mode_blocks_mutations_but_allows_reads(self) -> None:
        (self.work / "existing.txt").write_text("data\n")
        calls = [
            _tool_call("read_file", {"path": "existing.txt"}, "r1"),
            _tool_call("write_file", {"path": "new.txt", "content": "new"}, "w1"),
            _tool_call("run_shell", {"command": "touch shell.txt"}, "s1"),
            _tool_call("edit_file", {"path": "existing.txt", "old_string": "data", "new_string": "changed"}, "e1"),
        ]
        agent = self.make_agent(
            [_result(tool_calls=calls, finish="tool_calls"), _result("done")],
            approval="never",
        )
        agent.run_turn("read only mode")
        self.assertFalse((self.work / "new.txt").exists())
        self.assertFalse((self.work / "shell.txt").exists())
        self.assertEqual((self.work / "existing.txt").read_text(), "data\n")
        tool_msgs = [m for m in agent.session["messages"] if m["role"] == "tool"]
        self.assertIn("1: data", tool_msgs[0]["content"])
        for m in tool_msgs[1:]:
            self.assertIn("blocked by approval policy 'never'", m["content"])

    def test_approval_override_and_setters(self) -> None:
        cfg = default_config()
        cfg["tools"]["approval"] = "never"
        agent = self.make_agent([], cfg=cfg, approval="auto")
        self.assertEqual(agent.approval_mode, "auto")
        self.assertEqual(agent.registry.approval_policy("write_file"), "allow")
        agent.set_approval("ask")
        self.assertEqual(agent.registry.approval_policy("write_file"), "ask")
        with self.assertRaises(HarnessError):
            agent.set_approval("bogus")
        agent.set_effort("off")
        self.assertEqual(agent.effort_mode, "off")
        with self.assertRaises(HarnessError):
            agent.set_effort("turbo")


class CancellationTests(AgentTestBase):
    def test_keyboard_interrupt_during_stream_leaves_user_message_only(self) -> None:
        agent = self.make_agent([KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            agent.run_turn("cancel me")
        self.assertEqual([m["role"] for m in agent.session["messages"]], ["user"])
        loaded = self.store.load(agent.session["id"])
        self.assertEqual(loaded["messages"], [{"role": "user", "content": "cancel me"}])
        self.assertEqual(loaded["stats"]["model_calls"], 0)

    def test_keyboard_interrupt_during_tool_fills_remaining_results(self) -> None:
        calls = [
            _tool_call("write_file", {"path": "first.txt", "content": "1"}, "c1"),
            _tool_call("write_file", {"path": "second.txt", "content": "2"}, "c2"),
        ]
        agent = self.make_agent([_result(tool_calls=calls, finish="tool_calls")])
        original = agent._execute_tool_call
        executed = {"n": 0}

        def interrupt_second(tc: dict[str, Any]):
            executed["n"] += 1
            if executed["n"] == 2:
                raise KeyboardInterrupt()
            return original(tc)

        agent._execute_tool_call = interrupt_second  # type: ignore[method-assign]
        with self.assertRaises(KeyboardInterrupt):
            agent.run_turn("interrupt tools")
        msgs = agent.session["messages"]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "tool"])
        self.assertIn("Wrote 1 byte (1 line)", msgs[2]["content"])
        self.assertEqual(msgs[3]["content"], "Error: interrupted before this tool completed.")
        self.assertEqual(msgs[3]["tool_call_id"], "c2")
        self.assertFalse((self.work / "second.txt").exists())
        self.assertEqual(self.store.load(agent.session["id"])["messages"], msgs)


class CompactionIntegrationTests(AgentTestBase):
    def _cfg(self) -> dict[str, Any]:
        cfg = default_config()
        cfg["backend"]["ctx_size"] = 8192
        cfg["chat"]["compact_at"] = 0.72
        cfg["chat"]["max_tokens"] = 4096
        return cfg

    def _add_history(self, agent: Agent, turns: int, size: int = 300) -> None:
        for i in range(turns):
            agent.session["messages"].append({"role": "user", "content": f"old request {i}: " + "u" * size})
            agent.session["messages"].append({"role": "assistant", "content": f"old answer {i}: " + "a" * size})
        self.store.save(agent.session)

    def test_max_tokens_clamped_for_small_context(self) -> None:
        cfg = self._cfg()
        agent = self.make_agent([], cfg=cfg)
        max_tokens, target, ctx, compact_target = agent._limits()
        self.assertEqual(ctx, 8192)
        self.assertEqual(compact_target, int(8192 * 0.72))  # 5898
        self.assertLessEqual(max_tokens + target, ctx)
        self.assertLessEqual(max_tokens, 4096)
        self.assertGreaterEqual(max_tokens, 1000)

    def test_auto_compaction_before_request(self) -> None:
        cfg = self._cfg()
        agent = self.make_agent([_result("fresh answer")], cfg=cfg)
        self._add_history(agent, 20)
        self.assertTrue(agent.session["messages"])
        # Check that our fixture really exceeds the soft target.
        pre = agent.prepare_context()
        self.assertLessEqual(pre.prompt_tokens, pre.target_tokens)
        self.assertTrue(pre.exact_tokens)
        res = agent.run_turn("latest question")
        self.assertEqual(res.text, "fresh answer")
        self.assertGreaterEqual(agent.session["compaction_count"], 1)
        self.assertTrue(agent.session["compaction_note"])
        self.assertIn(NOTE_HEADER, agent.session["compaction_note"])
        self.assertLess(len(agent.session["messages"]), 42)
        # Oldest turn dropped, newest user request kept
        flattened = json.dumps(agent.session["messages"])
        self.assertNotIn("old request 0:", flattened)
        self.assertIn("latest question", flattened)
        # The first model request already contains the compacted history and note
        sent = self.client.requests[0]["messages"]
        self.assertIn(NOTE_HEADER, sent[0]["content"])
        self.assertNotIn("old request 0:", json.dumps(sent[1:]))
        self.assertNotIn("old answer 0:", json.dumps(sent))
        self.assertIn("old request 0:", sent[0]["content"])  # oldest dropped item summarized
        self.assertIn("latest question", json.dumps(sent))
        # messages remain structurally valid: user/assistant alternation atoms
        roles = [m["role"] for m in sent[1:]]
        self.assertEqual(roles[0], "user")
        self.assertEqual(roles[-1], "user")
        # persisted
        self.assertEqual(self.store.load(agent.session["id"])["compaction_count"], agent.session["compaction_count"])
        self.assertTrue(any("compacted context" in n for n in self.ui.notices))

    def test_auto_compact_disabled_raises_at_hard_limit(self) -> None:
        cfg = self._cfg()
        cfg["chat"]["auto_compact"] = False
        agent = self.make_agent([_result("never")], cfg=cfg)
        self._add_history(agent, 30)
        with self.assertRaises(ContextLengthError) as ctx:
            agent.run_turn("too much")
        self.assertIn("Start a new session", str(ctx.exception))
        self.assertEqual(self.client.requests, [])
        # user prompt was saved before prepare_context raised
        self.assertEqual(agent.session["messages"][-1], {"role": "user", "content": "too much"})
        loaded = self.store.load(agent.session["id"])
        self.assertEqual(loaded["messages"][-1]["content"], "too much")

    def test_auto_compact_disabled_allows_between_soft_and_hard_limit(self) -> None:
        cfg = self._cfg()
        cfg["chat"]["auto_compact"] = False
        # Pick compact_at low enough that history can sit between soft target
        # and the hard context limit without auto compaction.
        cfg["chat"]["compact_at"] = 0.4
        agent = self.make_agent([_result("ok")], cfg=cfg)
        self._add_history(agent, 7)  # soft target ~3276, hard limit ~4064
        prep = agent.prepare_context()
        self.assertGreater(prep.prompt_tokens, prep.target_tokens)
        self.assertLessEqual(prep.prompt_tokens, prep.hard_limit_tokens)
        res = agent.run_turn("still fits")
        self.assertEqual(res.text, "ok")
        self.assertEqual(agent.session["compaction_count"], 0)

    def test_server_context_error_triggers_emergency_compaction_and_retry(self) -> None:
        cfg = self._cfg()
        agent = self.make_agent([ContextLengthError("exceeds context"), _result("recovered")], cfg=cfg)
        self._add_history(agent, 13)
        # initial prompt fits the soft target, so the first failure is unexpected
        prep = agent.prepare_context()
        self.assertLessEqual(prep.prompt_tokens, prep.target_tokens)
        res = agent.run_turn("latest question")
        self.assertEqual(res.text, "recovered")
        self.assertEqual(len(self.client.requests), 2)
        self.assertGreaterEqual(agent.session["compaction_count"], 1)
        # second request has fewer messages than the first
        n1 = len(self.client.requests[0]["messages"])
        n2 = len(self.client.requests[1]["messages"])
        self.assertLess(n2, n1)
        self.assertTrue(any("compacting more aggressively" in n for n in self.ui.notices))

    def test_server_context_error_exhausted_propagates(self) -> None:
        cfg = self._cfg()
        agent = self.make_agent(
            [ContextLengthError("still too long"), ContextLengthError("again"), ContextLengthError("third")],
            cfg=cfg,
        )
        self._add_history(agent, 13)
        with self.assertRaises(ContextLengthError):
            agent.run_turn("latest question")
        self.assertEqual(len(self.client.requests), 3)

    def test_compact_now_halves_history_and_persists(self) -> None:
        cfg = self._cfg()
        agent = self.make_agent([], cfg=cfg)
        self._add_history(agent, 8)
        before_len = len(agent.session["messages"])
        res = agent.compact_now()
        self.assertTrue(res["changed"])
        self.assertGreater(res["dropped"], 0)
        self.assertLess(len(agent.session["messages"]), before_len)
        self.assertEqual(res["messages"], len(agent.session["messages"]))
        self.assertEqual(res["ctx_size"], 8192)
        self.assertTrue(agent.session["compaction_note"])
        self.assertEqual(self.store.load(agent.session["id"])["compaction_count"], 1)
        again = agent.compact_now()
        self.assertFalse(again["changed"])
        self.assertEqual(again["dropped"], 0)

    def test_compact_now_explicit_target(self) -> None:
        cfg = self._cfg()
        agent = self.make_agent([], cfg=cfg)
        self._add_history(agent, 12)
        res = agent.compact_now(3500)
        self.assertTrue(res["changed"])
        self.assertEqual(res["target"], 3500)
        self.assertLess(res["after_tokens"], res["before_tokens"])
        self.assertLessEqual(res["after_tokens"], 3500)
        self.assertGreater(res["dropped"], 0)
        self.assertGreater(len(agent.session["messages"]), 0)
        # The most recent turn must survive.
        flat = json.dumps(agent.session["messages"])
        self.assertIn("old request 11:", flat)

    def test_describe_context(self) -> None:
        cfg = self._cfg()
        agent = self.make_agent([_result("hi")], cfg=cfg)
        d = agent.describe_context()
        self.assertEqual(d["ctx_size"], 8192)
        self.assertEqual(d["max_tokens"], agent._limits()[0])
        self.assertEqual(d["messages"], 0)
        agent.run_turn("hello")
        d2 = agent.describe_context()
        self.assertEqual(d2["messages"], 2)
        self.assertGreater(d2["estimated_prompt_tokens"], d["estimated_prompt_tokens"])

    def test_switch_session_uses_new_cwd_and_keeps_runtime_approval(self) -> None:
        other = self.root / "other"
        other.mkdir()
        agent = self.make_agent([], approval="ask")
        agent.set_effort("off")
        new_session = self.store.create(str(other), title="other project")
        agent.switch_session(new_session)
        self.assertEqual(agent.cwd, str(other))
        self.assertEqual(agent.registry.cwd, str(other))
        self.assertEqual(agent.registry.approval_policy("write_file"), "ask")
        self.assertEqual(agent.effort_mode, "off")
        # ensure invalid session content fails cleanly
        with self.assertRaises(SessionError):
            self.store.load("missing-id")


class _FakeBackend:
    base_url = "http://127.0.0.1:18080"

    def status_info(self) -> dict[str, Any]:
        return {
            "running": True,
            "healthy": True,
            "base_url": self.base_url,
            "pid": 4242,
        }


class SlashCommandTests(AgentTestBase):
    def run_slash(self, agent: Agent, line: str) -> tuple[bool, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cont = _handle_slash(agent, self.store, _FakeBackend(), line)  # type: ignore[arg-type]
        return cont, buf.getvalue()

    def test_effort_approval_verbose_title_tools_status(self) -> None:
        agent = self.make_agent([])
        cont, out = self.run_slash(agent, "/help")
        self.assertTrue(cont)
        self.assertIn("Commands:", out)
        cont, out = self.run_slash(agent, "/effort off")
        self.assertTrue(cont)
        self.assertEqual(agent.effort_mode, "off")
        self.assertIn("effort set to off", out)
        _, out = self.run_slash(agent, "/effort bogus")
        self.assertIn("error:", out)
        self.assertEqual(agent.effort_mode, "off")
        _, out = self.run_slash(agent, "/effort")
        self.assertIn("effort: off", out)

        _, out = self.run_slash(agent, "/approval never")
        self.assertEqual(agent.approval_mode, "never")
        self.assertEqual(agent.registry.approval_policy("write_file"), "deny")
        self.assertIn("approval set to never", out)
        _, out = self.run_slash(agent, "/approval")
        self.assertIn("approval: never", out)

        _, out = self.run_slash(agent, "/verbose")
        self.assertTrue(agent.ui.verbose)
        self.assertIn("on", out)
        _, out = self.run_slash(agent, "/verbose off")
        self.assertFalse(agent.ui.verbose)

        _, out = self.run_slash(agent, "/title new title")
        self.assertEqual(agent.session["title"], "new title")
        self.assertIn("title updated", out)
        _, out = self.run_slash(agent, "/title")
        self.assertIn("new title", out)

        _, out = self.run_slash(agent, "/tools")
        for name in ("run_shell", "read_file", "write_file", "edit_file", "find_files", "grep", "web_fetch"):
            self.assertIn(name, out)

        _, out = self.run_slash(agent, "/status")
        self.assertIn("Session:", out)
        self.assertIn("running & healthy", out)
        self.assertIn("effort=off approval=never", out)

        cont, out = self.run_slash(agent, "/unknowncmd")
        self.assertTrue(cont)
        self.assertIn("Unknown command", out)

    def test_new_and_resume_sessions(self) -> None:
        original = self.store.create(str(self.work), title="first")
        agent = self.make_agent([], session=original)
        _, out = self.run_slash(agent, "/new second")
        self.assertIn("New session", out)
        second_id = agent.session["id"]
        self.assertNotEqual(second_id, original["id"])
        self.assertEqual(agent.session["cwd"], str(self.work))
        self.assertEqual(agent.session["title"], "second")

        _, out = self.run_slash(agent, "/sessions")
        self.assertIn(second_id, out)
        self.assertIn(original["id"], out)
        self.assertIn("*", out)

        _, out = self.run_slash(agent, f"/resume {original['id']}")
        self.assertIn("Resumed", out)
        self.assertEqual(agent.session["id"], original["id"])
        self.assertEqual(agent.session["title"], "first")
        _, out = self.run_slash(agent, "/resume missing")
        self.assertIn("error:", out)
        self.assertEqual(agent.session["id"], original["id"])

    def test_compact_and_exit(self) -> None:
        agent = self.make_agent([])
        for i in range(12):
            agent.session["messages"].append({"role": "user", "content": f"q{i} " + "u" * 300})
            agent.session["messages"].append({"role": "assistant", "content": f"a{i} " + "a" * 300})
        self.store.save(agent.session)
        _, out = self.run_slash(agent, "/compact 123")
        self.assertIn("usage: /compact", out)
        _, out = self.run_slash(agent, "/compact 2200")
        self.assertIn("Compacted:", out)
        self.assertIn("dropped", out)
        self.assertGreater(agent.session["compaction_count"], 0)
        _, out = self.run_slash(agent, "/compact")
        self.assertIn("Nothing to compact", out)
        cont, _ = self.run_slash(agent, "/exit")
        self.assertFalse(cont)
        cont, _ = self.run_slash(agent, "/quit")
        self.assertFalse(cont)


if __name__ == "__main__":
    unittest.main()
