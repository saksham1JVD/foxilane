from __future__ import annotations

import http.server
import json
import socket
import threading
import time
import unittest
from typing import Any

from qwen4_harness.client import LlamaClient, StreamAccumulator, iter_sse
from qwen4_harness.errors import ClientError, ContextLengthError


class SseParserTests(unittest.TestCase):
    def test_iter_sse_basic_comments_crlf_and_multiline(self) -> None:
        lines = [
            ": keepalive\n",
            "data: {\"a\": 1}\r\n",
            "\r\n",
            "event: message\n",
            "data: line1\n",
            "data: line2\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ]
        self.assertEqual(list(iter_sse(lines)), ['{"a": 1}', "line1\nline2", "[DONE]"])

    def test_iter_sse_handles_bytes_non_data_and_unterminated(self) -> None:
        lines = [b"data:one\n", b"id: 5\n", b"data: two\n"]
        self.assertEqual(list(iter_sse(lines)), ["one\ntwo"])
        self.assertEqual(list(iter_sse([])), [])
        self.assertEqual(list(iter_sse(["data:no-space\n", "\n"])), ["no-space"])


class AccumulatorTests(unittest.TestCase):
    def test_reasoning_content_and_streamed_tool_calls(self) -> None:
        content_events: list[str] = []
        reasoning_events: list[str] = []
        acc = StreamAccumulator(on_content=content_events.append, on_reasoning=reasoning_events.append)
        chunks = [
            {"choices": [{"delta": {"role": "assistant", "content": None}, "finish_reason": None}]},
            {"choices": [{"delta": {"reasoning_content": "Let me "}, "finish_reason": None}]},
            {"choices": [{"delta": {"reasoning_content": "think."}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "lo"}, "finish_reason": None}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_a", "type": "function", "function": {"name": "write_file", "arguments": ""}}]}, "finish_reason": None}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"path":'}}]}, "finish_reason": None}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"a.txt"}'}}]}, "finish_reason": None}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 1, "id": "call_b", "function": {"name": "read_file", "arguments": '{"path":"b"}'}}]}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 8}, "timings": {"predicted_per_second": 9.5, "draft_n": 4, "draft_n_accepted": 3}},
        ]
        for ch in chunks:
            acc.feed(ch)
        res = acc.result()
        self.assertEqual(res.content, "Hello")
        self.assertEqual(res.reasoning, "Let me think.")
        self.assertEqual(res.finish_reason, "tool_calls")
        self.assertEqual(res.usage["prompt_tokens"], 12)
        self.assertEqual(res.usage["completion_tokens"], 8)
        self.assertEqual(res.timings["draft_n"], 4)
        self.assertEqual(res.timings["draft_n_accepted"], 3)
        self.assertEqual(len(res.tool_calls), 2)
        self.assertEqual(res.tool_calls[0]["id"], "call_a")
        self.assertEqual(res.tool_calls[0]["function"]["name"], "write_file")
        self.assertEqual(res.tool_calls[0]["function"]["arguments"], '{"path":"a.txt"}')
        self.assertEqual(res.tool_calls[1]["id"], "call_b")
        self.assertEqual(res.tool_calls[1]["function"]["arguments"], '{"path":"b"}')
        self.assertEqual(content_events, ["Hel", "lo"])
        self.assertEqual(reasoning_events, ["Let me ", "think."])
        self.assertIsNotNone(res.ttft)
        self.assertEqual(res.chunks, len(chunks))

    def test_name_fragments_repeated_names_and_missing_index(self) -> None:
        acc = StreamAccumulator()
        acc.feed({"choices": [{"delta": {"tool_calls": [{"id": "c1", "function": {"name": "write"}}]}}]})
        acc.feed({"choices": [{"delta": {"tool_calls": [{"function": {"name": "_file"}}]}}]})
        acc.feed({"choices": [{"delta": {"tool_calls": [{"function": {"name": "write_file", "arguments": "{}"}}]}}]})
        res = acc.result()
        self.assertEqual(res.tool_calls[0]["function"]["name"], "write_file")
        self.assertEqual(res.tool_calls[0]["function"]["arguments"], "{}")
        self.assertEqual(res.tool_calls[0]["id"], "c1")

    def test_multiple_tools_without_index_field(self) -> None:
        acc = StreamAccumulator()
        acc.feed({"choices": [{"delta": {"tool_calls": [{"id": "one", "function": {"name": "grep", "arguments": "{}"}}]}}]})
        acc.feed({"choices": [{"delta": {"tool_calls": [{"id": "two", "function": {"name": "read_file", "arguments": "{}"}}]}}]})
        res = acc.result()
        self.assertEqual([t["id"] for t in res.tool_calls], ["one", "two"])
        self.assertEqual([t["function"]["name"] for t in res.tool_calls], ["grep", "read_file"])

    def test_idless_single_tool_fragments_and_generated_id(self) -> None:
        acc = StreamAccumulator()
        acc.feed({"choices": [{"delta": {"tool_calls": [{"function": {"name": "run_shell", "arguments": '{"command":'}}]}}]})
        acc.feed({"choices": [{"delta": {"tool_calls": [{"function": {"arguments": '"ls"}'}}]}}]})
        res = acc.result()
        self.assertEqual(res.tool_calls[0]["id"], "call_1")
        self.assertEqual(res.tool_calls[0]["function"]["arguments"], '{"command":"ls"}')

    def test_dict_arguments_and_alternate_reasoning_field(self) -> None:
        acc = StreamAccumulator()
        acc.feed({"choices": [{"delta": {"reasoning": "alt", "tool_calls": [{"index": 0, "id": "x", "function": {"name": "grep", "arguments": {"pattern": "x"}}}]}}]})
        res = acc.result()
        self.assertEqual(res.reasoning, "alt")
        self.assertEqual(res.tool_calls[0]["function"]["arguments"], '{"pattern": "x"}')

    def test_ignores_non_dict_and_empty(self) -> None:
        acc = StreamAccumulator()
        acc.feed({})
        acc.feed({"choices": []})
        acc.feed({"choices": [{"delta": {"content": ""}, "finish_reason": None}]})
        res = acc.result()
        self.assertEqual(res.content, "")
        self.assertEqual(res.tool_calls, [])
        self.assertIsNone(res.ttft)


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    requests: list[dict[str, Any]] = []

    def log_message(self, *args: Any) -> None:
        pass

    def _send_json(self, status: int, obj: Any) -> None:
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_sse(self, events: list[str]) -> None:
        body = "".join(events).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode() or "{}")
        except json.JSONDecodeError:
            payload = {}
        self.requests.append(
            {"path": self.path, "auth": self.headers.get("Authorization"), "payload": payload}
        )
        if self.path == "/v1/chat/completions":
            model = payload.get("model")
            if model == "ctx_error":
                self._send_json(
                    400,
                    {
                        "error": {
                            "code": 400,
                            "message": "the request exceeds the available context size, try increasing it",
                            "type": "exceed_context_size_error",
                        }
                    },
                )
                return
            if model == "auth_error":
                self._send_json(401, {"error": {"message": "Invalid API Key"}})
                return
            if model == "compute_error":
                self._send_json(500, {"error": {"message": "Compute error.", "type": "server_error"}})
                return
            if model == "stream_error_chunk":
                self._send_sse(
                    [
                        'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}\n\n',
                        'data: {"error":{"message":"generation failed"}}\n\n',
                    ]
                )
                return
            if model == "nonstream_json":
                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "plain",
                                    "reasoning_content": "why",
                                    "tool_calls": [
                                        {
                                            "id": "t1",
                                            "type": "function",
                                            "function": {"name": "grep", "arguments": '{"pattern":"x"}'},
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                        "timings": {"predicted_per_second": 4.0},
                    },
                )
                return
            # Default: stream reasoning + content + a tool call
            chunks = [
                {"choices": [{"delta": {"role": "assistant", "content": None}, "finish_reason": None}]},
                {"choices": [{"delta": {"reasoning_content": "Think "}, "finish_reason": None}]},
                {"choices": [{"delta": {"reasoning_content": "hard."}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "Hi "}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "there"}, "finish_reason": None}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "abc", "type": "function", "function": {"name": "read_file", "arguments": ""}}]}, "finish_reason": None}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"path":"x"}'}}]}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 9},
                    "timings": {"prompt_n": 20, "predicted_n": 9, "predicted_per_second": 11.5, "draft_n": 2, "draft_n_accepted": 1},
                },
            ]
            events = [": comment\n\n"] + [f"data: {json.dumps(c)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
            self._send_sse(events)
            return
        if self.path == "/apply-template":
            if payload.get("messages") and payload["messages"][0].get("content") == "fail-template":
                self._send_json(400, {"error": {"message": "bad template"}})
                return
            prompt = "one two three four " + json.dumps(payload.get("chat_template_kwargs", {}))
            self._send_json(200, {"prompt": prompt})
            return
        if self.path == "/tokenize":
            content = payload.get("content", "")
            # 7 tokens regardless of add_special, so both paths are deterministic.
            self._send_json(200, {"tokens": [1, 2, 3, 4, 5, 6, 7]})
            return
        self._send_json(404, {"error": {"message": "not found"}})

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            _Handler.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "payload": {}})
            self._send_json(200, {"status": "ok"})
            return
        self._send_json(404, {"error": {"message": "not found"}})


class ClientHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        _Handler.requests.clear()
        self.client = LlamaClient("127.0.0.1", self.port, api_key="secret-key", timeout=10)

    def test_stream_chat_success_payload_and_callbacks(self) -> None:
        content: list[str] = []
        reasoning: list[str] = []
        payload = {"model": "stream", "messages": [{"role": "user", "content": "hi"}], "stream": False}
        res = self.client.stream_chat(payload, on_content=content.append, on_reasoning=reasoning.append)
        self.assertEqual(res.content, "Hi there")
        self.assertEqual(res.reasoning, "Think hard.")
        self.assertEqual(res.finish_reason, "tool_calls")
        self.assertEqual(res.tool_calls[0]["id"], "abc")
        self.assertEqual(res.tool_calls[0]["function"]["name"], "read_file")
        self.assertEqual(res.tool_calls[0]["function"]["arguments"], '{"path":"x"}')
        self.assertEqual(res.usage["prompt_tokens"], 20)
        self.assertEqual(res.timings["draft_n"], 2)
        self.assertEqual(content, ["Hi ", "there"])
        self.assertEqual(reasoning, ["Think ", "hard."])
        # stream=True and usage requested were forced by the client
        sent = _Handler.requests[-1]
        self.assertEqual(sent["path"], "/v1/chat/completions")
        self.assertEqual(sent["auth"], "Bearer secret-key")
        self.assertTrue(sent["payload"]["stream"])
        self.assertEqual(sent["payload"]["stream_options"], {"include_usage": True})

    def test_stream_context_error_http(self) -> None:
        with self.assertRaises(ContextLengthError):
            self.client.stream_chat({"model": "ctx_error", "messages": []})

    def test_auth_error_message(self) -> None:
        with self.assertRaises(ClientError) as ctx:
            self.client.stream_chat({"model": "auth_error", "messages": []})
        self.assertIn("401", str(ctx.exception))
        self.assertIn("API key", str(ctx.exception))

    def test_gpu_compute_error_has_restart_hint(self) -> None:
        with self.assertRaises(ClientError) as ctx:
            self.client.stream_chat({"model": "compute_error", "messages": []})
        self.assertIn("GPU compute failed", str(ctx.exception))
        self.assertIn("backend restart", str(ctx.exception))

    def test_error_chunk_mid_stream(self) -> None:
        with self.assertRaises(ClientError) as ctx:
            self.client.stream_chat({"model": "stream_error_chunk", "messages": []})
        self.assertIn("generation failed", str(ctx.exception))

    def test_json_fallback_when_server_ignores_stream(self) -> None:
        res = self.client.stream_chat({"model": "nonstream_json", "messages": []})
        self.assertEqual(res.content, "plain")
        self.assertEqual(res.reasoning, "why")
        self.assertEqual(res.finish_reason, "stop")
        self.assertEqual(res.tool_calls[0]["function"]["name"], "grep")
        self.assertEqual(res.timings["predicted_per_second"], 4.0)

    def test_connection_refused_is_client_error(self) -> None:
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        client = LlamaClient("127.0.0.1", port, timeout=2)
        with self.assertRaises(ClientError):
            client.stream_chat({"model": "x", "messages": []})

    def test_complete_nonstream(self) -> None:
        data = self.client.complete({"model": "nonstream_json", "messages": []})
        self.assertEqual(data["choices"][0]["message"]["content"], "plain")
        sent = _Handler.requests[-1]["payload"]
        self.assertFalse(sent["stream"])
        self.assertNotIn("stream_options", sent)

    def test_count_prompt_tokens_via_apply_template_and_tokenize(self) -> None:
        n = self.client.count_prompt_tokens(
            [{"role": "user", "content": "hi"}],
            [{"type": "function", "function": {"name": "x"}}],
            {"reasoning_effort": "low", "enable_thinking": True},
        )
        self.assertEqual(n, 7)
        paths = [r["path"] for r in _Handler.requests]
        self.assertEqual(paths[-2:], ["/apply-template", "/tokenize"])
        tpl_payload = [r for r in _Handler.requests if r["path"] == "/apply-template"][-1]["payload"]
        self.assertIn("tools", tpl_payload)
        self.assertEqual(tpl_payload["chat_template_kwargs"]["reasoning_effort"], "low")
        tok_requests = [r for r in _Handler.requests if r["path"] == "/tokenize"]
        self.assertEqual(len(tok_requests), 1)
        self.assertFalse(tok_requests[0]["payload"]["add_special"])

    def test_count_prompt_tokens_returns_none_on_error(self) -> None:
        n = self.client.count_prompt_tokens(
            [{"role": "user", "content": "fail-template"}], None, {"reasoning_effort": "low"}
        )
        self.assertIsNone(n)

    def test_health(self) -> None:
        self.assertTrue(self.client.health())
        self.assertEqual(_Handler.requests[-1]["auth"], "Bearer secret-key")


if __name__ == "__main__":
    unittest.main()
