"""Deterministic conversation compaction.

llama-server keeps one KV cache per slot. Re-writing old history is expensive on
an integrated GPU (~70-90 tok/s prefill), so compaction is deterministic and
summary-only: it drops the oldest complete conversation atoms, never separates
an assistant tool_call from its tool responses, and records a short summary of
what was dropped.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

NOTE_HEADER = "Summary of earlier context that was trimmed to fit the context window:"
_SALIENT_KEYS = ("path", "command", "pattern", "url", "query", "old_string", "include")


@dataclass
class CompactionResult:
    kept: list[dict[str, Any]]
    note: str
    dropped_count: int
    tokens_before: int
    tokens_after: int
    changed: bool


def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif item.get("type") in ("image_url", "image"):
                    parts.append("[image]")
        return "\n".join(parts)
    return str(content)


def estimate_tokens_text(text: str) -> int:
    if not text:
        return 0
    # Deliberately conservative (~3 chars/token) because this only drives
    # compaction heuristics; the exact token count is checked against the server.
    return max(1, (len(text) + 2) // 3)


def estimate_message_tokens(message: dict[str, Any]) -> int:
    total = 8
    total += estimate_tokens_text(_text_of(message.get("content")))
    if message.get("reasoning_content"):
        total += estimate_tokens_text(str(message.get("reasoning_content")))
    if message.get("role") == "assistant" and message.get("tool_calls"):
        for tc in message["tool_calls"]:
            fn = tc.get("function") or {}
            total += 6 + estimate_tokens_text(str(fn.get("name", "")))
            args = fn.get("arguments", "")
            if isinstance(args, str):
                total += estimate_tokens_text(args)
            else:
                total += estimate_tokens_text(json.dumps(args, ensure_ascii=False))
    return total


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def split_atoms(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group messages into atoms that must be kept or dropped together."""
    atoms: list[dict[str, Any]] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            group = [m]
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                group.append(messages[j])
                j += 1
            atoms.append({"kind": "tool_round", "messages": group})
            i = j
        elif role == "assistant":
            atoms.append({"kind": "assistant", "messages": [m]})
            i += 1
        elif role == "user":
            atoms.append({"kind": "user", "messages": [m]})
            i += 1
        elif role == "tool":
            atoms.append({"kind": "tool", "messages": [m]})
            i += 1
        else:
            atoms.append({"kind": "system", "messages": [m]})
            i += 1
    return atoms


def _flatten(atoms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a in atoms:
        out.extend(a["messages"])
    return out


def _segments_from_atoms(atoms: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    segments: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for atom in atoms:
        if atom["kind"] == "user" and cur:
            segments.append(cur)
            cur = []
        cur.append(atom)
    if cur:
        segments.append(cur)
    return segments


def _preview(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[: max(1, limit - 1)].rstrip() + "…"
    return text


def _arg_preview(fn: dict[str, Any]) -> str:
    args = fn.get("arguments", "")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except Exception:
            return _preview(args, 70)
    if isinstance(args, dict):
        parts = []
        for key in _SALIENT_KEYS:
            if key in args and args[key] not in (None, ""):
                parts.append(f"{key}={_preview(str(args[key]), 48)}")
        if not parts:
            return _preview(json.dumps(args, ensure_ascii=False), 70)
        return ", ".join(parts)
    return _preview(str(args), 70)


def _extract_items(messages: list[dict[str, Any]]) -> list[str]:
    items: list[str] = []
    for m in messages:
        role = m.get("role")
        if role == "user":
            text = _preview(_text_of(m.get("content")), 140)
            if text:
                items.append(f'User asked: "{text}"')
        elif role == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = fn.get("name") or "tool"
                items.append(f"Action: {name}({_arg_preview(fn)})")
        elif role == "tool":
            # Only note errors; successful outputs are usually just data.
            out = _text_of(m.get("content"))
            low = out.lower()
            if out.startswith(("Error:", "[exit code:")) or "timed out" in low[:120]:
                items.append(f"Tool result: {_preview(out, 100)}")
    return items


def _previous_items(previous_note: str) -> list[str]:
    if not previous_note:
        return []
    items = []
    for line in previous_note.splitlines():
        line = line.strip()
        if line.startswith("- "):
            items.append(line[2:].strip())
    return items


def build_note(previous_note: str, dropped_messages: list[dict[str, Any]], max_items: int = 12, max_chars: int = 1600) -> str:
    items = _previous_items(previous_note) + _extract_items(dropped_messages)
    if not items:
        return ""
    items = items[-max_items:]
    lines: list[str] = []
    for item in items:
        item = _preview(item, 190)
        lines.append(f"- {item}")
    # Keep the newest bullets if the note itself would be too long.
    while lines and len(NOTE_HEADER) + 1 + len("\n".join(lines)) > max_chars:
        if len(lines) == 1:
            lines[0] = _preview(lines[0], max(20, max_chars - len(NOTE_HEADER) - 5))
            break
        lines.pop(0)
    note = NOTE_HEADER + "\n" + "\n".join(lines)
    return note if len(note) > len(NOTE_HEADER) + 1 else ""


def compact_messages(
    messages: list[dict[str, Any]],
    budget_tokens: int,
    previous_note: str = "",
    keep_recent_atoms: int = 6,
) -> CompactionResult:
    """Trim messages until estimated kept tokens + note fit within budget_tokens.

    Args:
        messages: conversation messages (user/assistant/tool), without system prompt.
        budget_tokens: maximum estimated tokens for the kept messages plus the note.
        previous_note: summary note from an earlier compaction, if any.
        keep_recent_atoms: preferred number of recent atoms to retain in the
            current (last) user turn before dropping older ones inside it.

    The last atom is never dropped, and tool_round atoms always keep their
    assistant tool_calls together with the matching tool responses.
    """
    tokens_before = estimate_messages_tokens(messages)
    if not messages:
        return CompactionResult([], previous_note, 0, tokens_before, tokens_before, False)

    budget_tokens = max(64, int(budget_tokens))
    keep_recent_atoms = max(2, int(keep_recent_atoms))

    def note_for(dropped: list[dict[str, Any]]) -> str:
        return build_note(previous_note, dropped)

    def total_for(msgs: list[dict[str, Any]], dropped: list[dict[str, Any]]) -> int:
        note = note_for(dropped)
        return estimate_messages_tokens(msgs) + estimate_tokens_text(note)

    if total_for(messages, []) <= budget_tokens:
        return CompactionResult(
            list(messages), previous_note, 0, tokens_before, total_for(messages, []), False
        )

    atoms = split_atoms(messages)
    segments = _segments_from_atoms(atoms)
    dropped: list[dict[str, Any]] = []

    # 1) Drop oldest complete user turns while more than one turn remains.
    while len(segments) > 1:
        candidate_segments = segments[1:]
        candidate_dropped = dropped + _flatten(segments[0])
        candidate_msgs = _flatten([a for seg in candidate_segments for a in seg])
        if total_for(candidate_msgs, candidate_dropped) <= budget_tokens:
            segments = candidate_segments
            dropped = candidate_dropped
            break
        segments = candidate_segments
        dropped = candidate_dropped

    # 2) If the remaining turn is still too large, drop its oldest atoms while
    #    keeping the user message and the most recent rounds as long as possible.
    kept_atoms = list(segments[-1]) if segments else []
    while kept_atoms:
        kept_msgs = _flatten(kept_atoms)
        if total_for(kept_msgs, dropped) <= budget_tokens:
            break
        if len(kept_atoms) == 1:
            break  # never drop the final atom
        # Keep the leading user message and the latest atom; drop the oldest
        # droppable atom one at a time until the budget is met. If even
        # user+latest is too large, stop and let the caller check the exact count.
        start = 1 if kept_atoms[0]["kind"] == "user" else 0
        if start >= len(kept_atoms) - 1:
            break
        atom = kept_atoms.pop(start)
        dropped = dropped + atom["messages"]

    kept = _flatten(kept_atoms)
    note = note_for(dropped)
    tokens_after = estimate_messages_tokens(kept) + estimate_tokens_text(note)
    dropped_count = len(dropped)
    changed = dropped_count > 0 or note != previous_note
    return CompactionResult(kept, note, dropped_count, tokens_before, tokens_after, changed)
