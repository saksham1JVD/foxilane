"""Minimal OpenAI-compatible client for llama-server (stdlib only).

Supports SSE streaming with separate reasoning / content / tool-call deltas,
non-streaming completions for benchmarks, exact prompt token counting through
/apply-template + /tokenize, and clear mapping of context-length errors.
"""

from __future__ import annotations

import copy
import http.client
import json
import socket
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

from .errors import BackendError, ClientError, ContextLengthError


@dataclass
class StreamResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, Any] = field(default_factory=dict)
    elapsed: float = 0.0
    ttft: float | None = None
    chunks: int = 0


def iter_sse(lines: Iterable[str | bytes]) -> Iterator[str]:
    """Yield SSE data payloads from an iterable of lines.

    Handles comments, blank-line event separators, ``data:`` with or without a
    space, CRLF, multi-line data fields and a final event without trailing blank
    line.
    """
    data: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else raw
        line = line.rstrip("\r\n")
        if line == "":
            if data:
                yield "\n".join(data)
                data = []
            continue
        if line.startswith(":"):
            continue
        field, sep, value = line.partition(":")
        if not sep or field != "data":
            continue
        if value.startswith(" "):
            value = value[1:]
        data.append(value)
    if data:
        yield "\n".join(data)


class StreamAccumulator:
    """Assembles llama-server streaming chunks into one assistant message."""

    def __init__(
        self,
        on_content: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ) -> None:
        self.on_content = on_content
        self.on_reasoning = on_reasoning
        self._content: list[str] = []
        self._reasoning: list[str] = []
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._tool_id_to_index: dict[str, int] = {}
        self._last_tool_index: int | None = None
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] = {}
        self.timings: dict[str, Any] = {}
        self.chunks = 0
        self.first_token_time: float | None = None
        self._start = time.monotonic()

    def feed(self, chunk: dict[str, Any]) -> None:
        if not isinstance(chunk, dict):
            return
        self.chunks += 1
        if isinstance(chunk.get("timings"), dict):
            self.timings = chunk["timings"]
        if isinstance(chunk.get("usage"), dict):
            self.usage = chunk["usage"]
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                delta = {}
            # Some non-stream-shaped chunks put the message under 'message'.
            if "message" in choice and isinstance(choice["message"], dict) and not delta:
                delta = choice["message"]
            fr = choice.get("finish_reason")
            if fr:
                self.finish_reason = str(fr)

            reasoning = delta.get("reasoning_content")
            if reasoning is None:
                reasoning = delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                if self.first_token_time is None:
                    self.first_token_time = time.monotonic()
                self._reasoning.append(reasoning)
                if self.on_reasoning:
                    self.on_reasoning(reasoning)

            content = delta.get("content")
            if isinstance(content, str) and content:
                if self.first_token_time is None:
                    self.first_token_time = time.monotonic()
                self._content.append(content)
                if self.on_content:
                    self.on_content(content)

            tcs = delta.get("tool_calls")
            if isinstance(tcs, list):
                for pos, tc in enumerate(tcs):
                    if isinstance(tc, dict):
                        self._merge_tool_call(tc, pos)

    def _merge_tool_call(self, tc: dict[str, Any], pos: int) -> None:
        if self.first_token_time is None:
            self.first_token_time = time.monotonic()
        raw_index = tc.get("index")
        tc_id = tc.get("id") if isinstance(tc.get("id"), str) else ""
        if isinstance(raw_index, int):
            idx = raw_index
        elif tc_id and tc_id in self._tool_id_to_index:
            idx = self._tool_id_to_index[tc_id]
        elif tc_id:
            idx = len(self._tool_calls)
        elif self._last_tool_index is not None:
            idx = self._last_tool_index
        else:
            idx = pos
        self._last_tool_index = idx
        entry = self._tool_calls.get(idx)
        if entry is None:
            entry = {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            }
            self._tool_calls[idx] = entry
        if tc_id:
            entry["id"] = tc_id
            self._tool_id_to_index[tc_id] = idx
        if isinstance(tc.get("type"), str) and tc["type"]:
            entry["type"] = tc["type"]
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
            if isinstance(name, str) and name:
                current = entry["function"]["name"]
                if not current:
                    entry["function"]["name"] = name
                elif current != name:
                    # Streamed name fragments vs. a repeated full name.
                    if name.startswith(current):
                        entry["function"]["name"] = name
                    elif not current.startswith(name):
                        entry["function"]["name"] = current + name
            args = fn.get("arguments")
            if isinstance(args, str) and args:
                entry["function"]["arguments"] += args
            elif isinstance(args, dict):
                entry["function"]["arguments"] += json.dumps(args, ensure_ascii=False)

    def tool_calls(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for n, idx in enumerate(sorted(self._tool_calls)):
            raw = self._tool_calls[idx]
            tc_id = raw.get("id") or f"call_{n + 1}"
            args = raw["function"].get("arguments", "")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            out.append(
                {
                    "id": tc_id,
                    "type": raw.get("type") or "function",
                    "function": {
                        "name": raw["function"].get("name", ""),
                        "arguments": args,
                    },
                }
            )
        return out

    def result(self) -> StreamResult:
        now = time.monotonic()
        ttft = None
        if self.first_token_time is not None:
            ttft = max(0.0, self.first_token_time - self._start)
        return StreamResult(
            content="".join(self._content),
            reasoning="".join(self._reasoning),
            tool_calls=self.tool_calls(),
            finish_reason=self.finish_reason,
            usage=copy.deepcopy(self.usage),
            timings=copy.deepcopy(self.timings),
            elapsed=max(0.0, now - self._start),
            ttft=ttft,
            chunks=self.chunks,
        )


def _extract_error(body: Any, status: int, reason: str) -> tuple[str, str]:
    """Return (message, error_type) from a llama-server error body."""
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            msg = str(err.get("message") or err.get("detail") or json.dumps(err)[:500])
            etype = str(err.get("type") or err.get("code") or "")
            return msg, etype
        return str(err), ""
    if isinstance(body, bytes):
        body = body.decode("utf-8", errors="replace")
    text = str(body or "").strip()
    return (text[:800] if text else f"HTTP {status} {reason}"), ""


def _is_context_error(message: str, error_type: str, status: int) -> bool:
    low = message.lower()
    if "exceed_context" in error_type.lower() or "context_length" in error_type.lower():
        return True
    if status == 400 and (
        "exceed" in low and "context" in low
        or "context size" in low
        or "context window" in low and ("exceed" in low or "too long" in low or "larger" in low)
        or "n_ctx" in low
        or "prompt is too long" in low
        or "tokens exceed" in low
    ):
        return True
    return False


class LlamaClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18080,
        api_key: str = "",
        timeout: float = 900.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.api_key = api_key
        self.timeout = float(timeout)
        self._conn_lock = threading.Lock()
        self._active_conn: http.client.HTTPConnection | None = None
        self._cancelled = False

    def cancel(self) -> None:
        """Interrupt any in-flight streaming request from another thread."""
        with self._conn_lock:
            self._cancelled = True
            conn = self._active_conn
        if conn is not None:
            sock = conn.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            try:
                conn.close()
            except OSError:
                pass

    def reset_cancel(self) -> None:
        with self._conn_lock:
            self._cancelled = False

    def _is_cancelled(self) -> bool:
        with self._conn_lock:
            return self._cancelled

    # --------------------------------------------------------------- helpers
    def _headers(self, content_type: bool = True) -> dict[str, str]:
        headers = {"Accept": "application/json, text/event-stream"}
        if content_type:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _connection(self, timeout: float | None = None) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout or self.timeout)

    def _json_request(
        self, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 20.0
    ) -> tuple[int, Any]:
        conn = self._connection(timeout=timeout)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        try:
            conn.request(method, path, body=body, headers=self._headers(content_type=payload is not None))
            resp = conn.getresponse()
            raw = resp.read(4_000_000)
            status = resp.status
            reason = resp.reason
            ctype = resp.getheader("Content-Type", "")
        except (OSError, socket.timeout, http.client.HTTPException) as exc:
            raise ClientError(
                f"Could not reach llama-server at http://{self.host}:{self.port}: {exc}"
            ) from exc
        finally:
            conn.close()
        try:
            data: Any = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            data = raw.decode("utf-8", errors="replace")
        return status, data

    def _raise_for_status(self, status: int, reason: str, body: Any, context: str = "") -> None:
        if 200 <= status < 300:
            return
        msg, etype = _extract_error(body, status, reason)
        prefix = f"{context}: " if context else ""
        context_error = _is_context_error(msg, etype, status)
        if context_error:
            raise ContextLengthError(f"{prefix}{msg}")
        if status == 401:
            raise ClientError(
                "llama-server rejected the API key (HTTP 401). The backend may have been "
                "restarted outside the harness; try: foxilane backend restart"
            )
        if status == 503:
            raise ClientError(f"llama-server unavailable (HTTP 503): {prefix}{msg}")
        low = msg.lower()
        if status == 500 and any(
            marker in low
            for marker in ("compute error", "device lost", "failed to process speculative batch")
        ):
            raise ClientError(
                f"llama-server GPU compute failed: {prefix}{msg}. The Vulkan device context may "
                "have been lost after a GPU hang. Restart the backend with: foxilane backend restart"
            )
        raise ClientError(f"llama-server error (HTTP {status}): {prefix}{msg}")

    # ------------------------------------------------------------- completions
    def stream_chat(
        self,
        payload: dict[str, Any],
        on_content: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        timeout: float | None = None,
    ) -> StreamResult:
        acc = StreamAccumulator(on_content=on_content, on_reasoning=on_reasoning)
        body = dict(payload)
        body["stream"] = True
        body.setdefault("stream_options", {"include_usage": True})
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        conn = self._connection(timeout=timeout)
        with self._conn_lock:
            if self._cancelled:
                raise KeyboardInterrupt("Request cancelled")
            self._active_conn = conn
        try:
            try:
                conn.request("POST", "/v1/chat/completions", body=encoded, headers=self._headers())
                resp = conn.getresponse()
            except (OSError, socket.timeout, http.client.HTTPException) as exc:
                if self._is_cancelled():
                    raise KeyboardInterrupt("Request cancelled") from exc
                raise ClientError(
                    f"Could not reach llama-server at http://{self.host}:{self.port}: {exc}"
                ) from exc
            if resp.status != 200:
                raw = resp.read(1_000_000)
                try:
                    err_body: Any = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    err_body = raw.decode("utf-8", errors="replace")
                self._raise_for_status(resp.status, resp.reason, err_body)
                raise ClientError(f"llama-server returned HTTP {resp.status}")
            ctype = (resp.getheader("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                # Server returned a plain JSON completion despite stream=true.
                raw = resp.read(4_000_000)
                try:
                    data = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError as exc:
                    raise ClientError(f"Unexpected non-JSON response from llama-server: {exc}") from exc
                if isinstance(data, dict) and "error" in data:
                    msg, etype = _extract_error(data, 500, "")
                    if _is_context_error(msg, etype, 400):
                        raise ContextLengthError(msg)
                    raise ClientError(msg)
                self._feed_nonstream(data, acc)
                return acc.result()
            try:
                for event in iter_sse(resp):
                    data_str = event.strip()
                    if not data_str:
                        continue
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        # Ignore malformed keepalive/non-JSON data lines.
                        continue
                    if isinstance(chunk, dict) and "error" in chunk and not chunk.get("choices"):
                        msg, etype = _extract_error(chunk, 400, "")
                        if _is_context_error(msg, etype, 400):
                            raise ContextLengthError(msg)
                        raise ClientError(msg)
                    acc.feed(chunk)
            except (socket.timeout, TimeoutError) as exc:
                raise ClientError(
                    f"Timed out after {int(timeout or self.timeout)}s waiting for llama-server"
                ) from exc
            except (OSError, http.client.HTTPException) as exc:
                if self._is_cancelled():
                    raise KeyboardInterrupt("Request cancelled") from exc
                raise ClientError(f"Connection to llama-server failed mid-stream: {exc}") from exc
            if self._is_cancelled():
                raise KeyboardInterrupt("Request cancelled")
            return acc.result()
        finally:
            with self._conn_lock:
                if self._active_conn is conn:
                    self._active_conn = None
            conn.close()

    def _feed_nonstream(self, data: Any, acc: StreamAccumulator) -> None:
        if not isinstance(data, dict):
            raise ClientError("llama-server returned a non-object JSON response")
        usage = data.get("usage")
        if isinstance(usage, dict):
            acc.usage = usage
        timings = data.get("timings")
        if isinstance(timings, dict):
            acc.timings = timings
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            ch = choices[0]
            msg = ch.get("message") or {}
            delta = {
                "content": msg.get("content"),
                "reasoning_content": msg.get("reasoning_content"),
                "tool_calls": msg.get("tool_calls"),
            }
            acc.feed(
                {
                    "choices": [
                        {
                            "delta": delta,
                            "finish_reason": ch.get("finish_reason"),
                        }
                    ],
                    "usage": usage,
                    "timings": timings,
                }
            )

    def complete(self, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        """Non-streaming chat completion; returns the raw response dict."""
        body = dict(payload)
        body["stream"] = False
        body.pop("stream_options", None)
        status, data = self._json_request(
            "POST", "/v1/chat/completions", body, timeout=timeout or self.timeout
        )
        if status != 200:
            self._raise_for_status(status, "", data)
        if not isinstance(data, dict):
            raise ClientError("llama-server returned a non-object response")
        return data

    # --------------------------------------------------------------- tokenize
    def count_prompt_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        timeout: float = 30.0,
    ) -> int | None:
        """Exact prompt token count via /apply-template + /tokenize.

        Returns None when the endpoints are unavailable so callers can fall
        back to a conservative local estimate.
        """
        payload: dict[str, Any] = {
            "messages": messages,
            "chat_template_kwargs": chat_template_kwargs,
        }
        if tools:
            payload["tools"] = tools
        status, data = self._json_request("POST", "/apply-template", payload, timeout=timeout)
        if status != 200 or not isinstance(data, dict) or not isinstance(data.get("prompt"), str):
            return None
        prompt = data["prompt"]
        for add_special in (False, True):
            status2, tok = self._json_request(
                "POST",
                "/tokenize",
                {"content": prompt, "add_special": add_special},
                timeout=timeout,
            )
            if status2 == 200 and isinstance(tok, dict) and isinstance(tok.get("tokens"), list):
                return len(tok["tokens"])
        return None

    def health(self) -> bool:
        status, body = self._json_request("GET", "/health", timeout=3.0)
        return status == 200 and (not isinstance(body, dict) or body.get("status") in (None, "ok"))
