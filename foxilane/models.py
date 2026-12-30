"""Local GGUF model discovery, inspection, and selection helpers for Foxilane."""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import Any

from .errors import ConfigError

_SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_HF_REPO_RE = re.compile(r"models--([^/]+)--([^/]+)")

DEFAULT_SEARCH_DIRS = (
    "~/.cache/huggingface/hub",
    "~/models",
    "~/ai-models",
    "~/.lmstudio/models",
)


def is_ignored_gguf(path: str) -> bool:
    """True for multimodal projectors and non-first shards of split GGUF files."""
    name = os.path.basename(path)
    low = name.lower()
    if not low.endswith(".gguf"):
        return True
    if low.startswith("mmproj") or "mmproj" in low:
        return True
    match = _SPLIT_RE.match(name)
    if match and match.group(1) is not None and match.group(2) != "00001":
        return True
    return False


def model_total_bytes(entry_path: str) -> tuple[int, int]:
    """Return ``(total_bytes, shard_count)`` for a single or split GGUF entry."""
    name = os.path.basename(entry_path)
    parent = os.path.dirname(entry_path)
    match = _SPLIT_RE.match(name)
    if match:
        prefix, _idx, total_str = match.groups()
        try:
            expected = int(total_str)
        except ValueError:
            expected = 1
        total = 0
        found = 0
        for part in range(1, expected + 1):
            shard = os.path.join(parent, f"{prefix}-{part:05d}-of-{total_str}.gguf")
            try:
                if os.path.isfile(shard):
                    total += os.path.getsize(shard)
                    found += 1
            except OSError:
                continue
        if found > 0:
            return total, found
    try:
        return os.path.getsize(entry_path), 1
    except OSError:
        return 0, 1


def _slug_alias(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    return slug[:40] or "local-model"


def _repo_from_path(path: str) -> str:
    match = _HF_REPO_RE.search(path)
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    return ""


def _supports_mtp(path: str, name: str, repo: str) -> bool:
    hay = f"{path} {name} {repo}".lower()
    return any(tok in hay for tok in ("tablefree", "wolle-one-checkpoint", "-mtp", "_mtp"))


def _sibling_mmproj(entry_path: str) -> str:
    parent = os.path.dirname(entry_path)
    for base in (parent, os.path.dirname(parent)):
        if not base or not os.path.isdir(base):
            continue
        try:
            hits = sorted(
                os.path.join(base, f)
                for f in os.listdir(base)
                if f.lower().endswith(".gguf") and "mmproj" in f.lower()
            )
        except OSError:
            continue
        if hits:
            return hits[0]
    return ""


def describe_model(path: str, active_real: str = "") -> dict[str, Any]:
    """Build display metadata for a local GGUF model path."""
    abs_path = os.path.abspath(os.path.expanduser(path))
    real_path = os.path.realpath(abs_path)
    fname = os.path.basename(abs_path)
    match = _SPLIT_RE.match(fname)
    stem = match.group(1) if match else re.sub(r"\.gguf$", "", fname, flags=re.IGNORECASE)
    repo = _repo_from_path(abs_path)
    total_bytes, shards = model_total_bytes(abs_path)
    size_gib = round(total_bytes / (1024**3), 2) if total_bytes else 0.0
    supports_mtp = _supports_mtp(f"{abs_path} {real_path}", stem, repo)

    if repo:
        short_repo = repo.removesuffix("-GGUF")
        repo_base = short_repo.split("/", 1)[-1]
        short_stem = stem
        if stem.lower().startswith(repo_base.lower() + "-"):
            short_stem = stem[len(repo_base) + 1 :]
        label = f"{short_repo} · {short_stem}"
    else:
        parent_name = os.path.basename(os.path.dirname(abs_path))
        parent_base = re.sub(r"-gguf$", "", parent_name, flags=re.IGNORECASE)
        if parent_base and parent_base != "models" and stem.lower().startswith(parent_base.lower() + "-"):
            short_stem = stem[len(parent_base) + 1 :]
            label = f"{parent_base} · {short_stem}"
        else:
            label = f"{parent_base}/{stem}" if parent_base and parent_base != "models" else stem

    alias = "qwen4" if "wolle-one-checkpoint-q3_k_xl" in fname.lower() else _slug_alias(stem)
    try:
        mtime = os.path.getmtime(real_path)
    except OSError:
        mtime = 0.0

    return {
        "path": abs_path,
        "realpath": real_path,
        "filename": fname,
        "name": stem,
        "repo": repo,
        "label": label,
        "alias": alias,
        "size_bytes": total_bytes,
        "size_gib": size_gib,
        "shards": shards,
        "supports_mtp": supports_mtp,
        "recommended_spec_type": "draft-mtp" if supports_mtp else "none",
        "mmproj": _sibling_mmproj(abs_path),
        "active": bool(active_real and real_path == active_real),
        "mtime": mtime,
    }


def _iter_gguf_candidates(search_dirs: list[str | Path]) -> list[str]:
    found: list[str] = []
    for raw_dir in search_dirs:
        root = os.path.abspath(os.path.expanduser(str(raw_dir)))
        if not os.path.isdir(root):
            continue
        if os.path.basename(root) == "hub" and ".cache/huggingface" in root.replace("\\", "/"):
            patterns = (
                os.path.join(root, "models--*", "snapshots", "*", "*.gguf"),
                os.path.join(root, "models--*", "snapshots", "*", "*", "*.gguf"),
                os.path.join(root, "models--*", "snapshots", "*", "*", "*", "*.gguf"),
            )
            for pat in patterns:
                for p in glob.glob(pat):
                    if os.path.isfile(p):
                        found.append(p)
            continue
        seen_dirs: set[tuple[int, int]] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            try:
                st = os.stat(dirpath)
                key = (st.st_dev, st.st_ino)
            except OSError:
                dirnames[:] = []
                continue
            if key in seen_dirs:
                dirnames[:] = []
                continue
            seen_dirs.add(key)
            for fn in filenames:
                if fn.lower().endswith(".gguf"):
                    full = os.path.join(dirpath, fn)
                    if os.path.isfile(full):
                        found.append(full)
    return found


def discover_models(
    configured_model: str = "",
    search_dirs: list[str | Path] | None = None,
) -> list[dict[str, Any]]:
    """Discover local GGUF model entry files across standard model folders."""
    dirs: list[str | Path] = list(search_dirs) if search_dirs is not None else list(DEFAULT_SEARCH_DIRS)
    active_abs = os.path.abspath(os.path.expanduser(configured_model)) if configured_model else ""
    active_real = os.path.realpath(active_abs) if active_abs and os.path.isfile(active_abs) else ""

    by_real: dict[str, dict[str, Any]] = {}
    for cand in _iter_gguf_candidates(dirs):
        if is_ignored_gguf(cand):
            continue
        info = describe_model(cand, active_real=active_real)
        prev = by_real.get(info["realpath"])
        if prev is None:
            by_real[info["realpath"]] = info
        else:
            # Prefer real files over arbitrary symlinks; otherwise shorter path.
            cur_is_link = os.path.islink(info["path"])
            prev_is_link = os.path.islink(prev["path"])
            if (prev_is_link and not cur_is_link) or (
                cur_is_link == prev_is_link and len(info["path"]) < len(prev["path"])
            ):
                by_real[info["realpath"]] = info

    if active_abs and os.path.isfile(active_abs) and active_real not in by_real:
        info = describe_model(active_abs, active_real=active_real)
        by_real[info["realpath"]] = info

    items = list(by_real.values())
    items.sort(key=lambda m: (not m["active"], -m["mtime"], m["label"].lower()))
    return items


def resolve_model_choice(
    ref: str,
    models: list[dict[str, Any]],
) -> dict[str, Any]:
    """Resolve a 1-based index, file path, or substring match to a model dict."""
    raw = str(ref or "").strip()
    if not raw:
        raise ConfigError("Model choice cannot be empty.")

    if raw.isdigit():
        idx = int(raw)
        if 1 <= idx <= len(models):
            return models[idx - 1]
        raise ConfigError(f"Model number {idx} out of range (1-{len(models)}).")

    expanded = os.path.abspath(os.path.expanduser(raw))
    if os.path.isfile(expanded):
        if not expanded.lower().endswith(".gguf"):
            raise ConfigError(f"Not a .gguf file: {expanded}")
        real = os.path.realpath(expanded)
        for m in models:
            if m["realpath"] == real:
                return m
        return describe_model(expanded, active_real=real)

    low = raw.lower()
    exact = [
        m
        for m in models
        if low in (m["name"].lower(), m["filename"].lower(), m["alias"].lower(), m["label"].lower())
    ]
    if len(exact) == 1:
        return exact[0]

    matches = [
        m
        for m in models
        if low in m["label"].lower()
        or low in m["name"].lower()
        or low in m["repo"].lower()
        or low in m["alias"].lower()
        or low in m["path"].lower()
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        options = ", ".join(m["label"] for m in matches[:5])
        raise ConfigError(f"Model '{raw}' is ambiguous ({options}). Use a number or fuller name.")
    raise ConfigError(
        f"Model not found: {raw}. Place .gguf files in ~/models or ~/.cache/huggingface/hub, "
        "or pass a full path."
    )


def resolve_spec_type(choice: str | None, model_info: dict[str, Any]) -> str:
    """Resolve ``auto`` / ``None`` / explicit speculative decoding mode."""
    raw = str(choice or "auto").strip().lower()
    if raw == "auto":
        return str(model_info.get("recommended_spec_type") or "none")
    return raw


def format_model_list(models: list[dict[str, Any]]) -> str:
    if not models:
        return "(no local .gguf models found in ~/models, ~/ai-models, ~/.lmstudio/models, or ~/.cache/huggingface/hub)"
    lines: list[str] = []
    for i, m in enumerate(models, 1):
        mark = "*" if m["active"] else " "
        shard_note = f" ({m['shards']} parts)" if m["shards"] > 1 else ""
        mtp_note = " · MTP" if m["supports_mtp"] else ""
        lines.append(f"{mark} {i:>2}. {m['label']}  [{m['size_gib']:.2f} GiB{shard_note}{mtp_note}]")
        lines.append(f"      {m['path']}")
    return "\n".join(lines)
