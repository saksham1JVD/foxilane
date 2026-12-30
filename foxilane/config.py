"""Configuration handling for foxilane.

All configuration lives in a single TOML file (XDG_CONFIG_HOME aware).
Defaults target the Qwen4-35B-A3B TableFree Q3_K_XL model on the local
llama.cpp b13722 Vulkan build, but every important backend flag is exposed.
"""

from __future__ import annotations

import copy
import glob
import math
import os
import tomllib
from pathlib import Path
from typing import Any

from .errors import ConfigError

APP = "foxilane"


def _xdg(var: str, default: str) -> Path:
    return Path(os.environ.get(var) or os.path.expanduser(default)) / APP


CONFIG_DIR = _xdg("XDG_CONFIG_HOME", "~/.config")
STATE_DIR = _xdg("XDG_STATE_HOME", "~/.local/state")
DATA_DIR = _xdg("XDG_DATA_HOME", "~/.local/share")
SESSIONS_DIR = DATA_DIR / "sessions"
BENCH_DIR = DATA_DIR / "benchmarks"
CONFIG_FILE = CONFIG_DIR / "config.toml"

MODEL_GLOB = (
    "~/.cache/huggingface/hub/"
    "models--wolledotai--Qwen4-35B-A3B-TableFree-GGUF/snapshots/*/"
    "wolle-one-checkpoint-Q3_K_XL.gguf"
)
DEFAULT_BINARY = "~/opt/llama.cpp-b13722/llama-b13722/llama-server"


def default_binary() -> str:
    env = os.environ.get("FOXILANE_LLAMA_SERVER") or os.environ.get("QWEN4_LLAMA_SERVER")
    return os.path.abspath(os.path.expanduser(env)) if env else os.path.abspath(
        os.path.expanduser(DEFAULT_BINARY)
    )


def find_default_model() -> str:
    env = os.environ.get("FOXILANE_MODEL") or os.environ.get("QWEN4_MODEL")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    hits = [p for p in glob.glob(os.path.expanduser(MODEL_GLOB)) if os.path.isfile(p)]
    if hits:
        hits.sort(key=os.path.getmtime, reverse=True)
        return hits[0]
    return os.path.expanduser("~/models/wolle-one-checkpoint-Q3_K_XL.gguf")


def default_config() -> dict[str, Any]:
    return {
        "backend": {
            "binary": default_binary(),
            "model": find_default_model(),
            "alias": "qwen4",
            "host": "127.0.0.1",
            "port": 18080,
            "gpu_layers": 99,
            "ctx_size": 32768,
            "parallel": 1,
            "threads": 4,
            "batch_size": 1024,
            "ubatch_size": 512,
            "flash_attn": "on",
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "load_mode": "mmap",
            "spec_type": "draft-mtp",
            "spec_draft_n_max": 2,
            "spec_draft_p_min": 0.0,
            "spec_draft_sampling": "greedy",
            "mmproj": "",
            "extra_args": [],
            "env": {"GGML_VK_SERIALIZE_SUBMISSIONS": "1"},
            "startup_timeout": 180,
            "manage_power_profile": False,
            "power_profile": "performance",
        },
        "chat": {
            "effort": "low",
            "max_tokens": 4096,
            "request_timeout": 900,
            "auto_compact": True,
            "compact_at": 0.72,
            "compact_keep_atoms": 6,
            "show_reasoning": True,
            "max_tool_steps": 40,
            "system_prompt": "",
            "temperature": "auto",
            "top_p": "auto",
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": "auto",
        },
        "tools": {
            "approval": "auto",
            "shell_timeout": 120,
            "max_output_chars": 8000,
        },
    }


DEFAULT_CONFIG_TEMPLATE = """\
# foxilane configuration
# Edit this file or run: foxilane config edit
# Changes to [backend] take effect after: foxilane backend restart

[backend]
# llama.cpp server binary and GGUF model
binary = {binary}
model = {model}
alias = "qwen4"
host = "127.0.0.1"
port = 18080

# Hardware tuning for this machine (Core Ultra 5 125H + Intel Arc iGPU, 24 GB shared RAM)
gpu_layers = 99
ctx_size = 32768          # q8_0 KV cache; lower to 16384 if memory is tight on this 24 GB shared-RAM machine.
parallel = 1              # one slot keeps the whole KV cache for a single agent session
threads = 4               # CPU threads used by llama-server; fewer threads leave power for the iGPU
batch_size = 1024
ubatch_size = 512         # 512 stays responsive with serialized submissions; avoid larger chunks on this iGPU
flash_attn = "on"
cache_type_k = "q8_0"
cache_type_v = "q8_0"
load_mode = "mmap"

# MTP speculative decoding (built into TableFree Q3_K_XL; use spec_type = "none" to disable)
spec_type = "draft-mtp"
spec_draft_n_max = 2      # 2 is the best default for agent workloads on this GPU; try 1 or 3
spec_draft_p_min = 0.0
spec_draft_sampling = "greedy"   # "probabilistic" may help at high sampling temperature

# Optional multimodal projector (not needed for text-only use)
mmproj = ""
extra_args = []
# Extra environment variables for the server process.
# GGML_VK_SERIALIZE_SUBMISSIONS=1 waits after each internal Vulkan submission so no
# request sits queued past the i915 20s watchdog (source of GPU hangs; see PERFORMANCE.md).
env = {{"GGML_VK_SERIALIZE_SUBMISSIONS" = "1"}}
startup_timeout = 180

# Optional: switch power-profiles-daemon profile while the backend runs, restoring it on stop.
manage_power_profile = false
power_profile = "performance"

[chat]
effort = "low"            # off | low | high | xhigh  (Qwen4 thinking effort; low is fastest)
max_tokens = 4096
request_timeout = 900     # seconds to wait for the first streamed token (long prefills are slow on iGPU)
auto_compact = true
compact_at = 0.72         # compact when prompt tokens reach this fraction of ctx_size
compact_keep_atoms = 6    # recent tool/assistant rounds kept inside the current request
show_reasoning = true     # stream thinking tokens dimmed to stderr when interactive

system_prompt = ""        # optional extra system instructions, appended verbatim

# "auto" selects Qwen4's recommended sampling for the effort:
# thinking:  temp 1.0 / top_p 0.95 / presence_penalty 0.0
# non-thinking (off): temp 0.7 / top_p 0.80 / presence_penalty 1.5
temperature = "auto"
top_p = "auto"
top_k = 20
min_p = 0.0
presence_penalty = "auto"
max_tool_steps = 40

[tools]
approval = "auto"         # auto: run tools freely | ask: confirm shell/writes | never: block mutations
shell_timeout = 120       # default seconds for run_shell
max_output_chars = 8000   # per-tool-result cap sent back to the model
"""


def render_default_toml(cfg: dict[str, Any] | None = None) -> str:
    base = default_config()
    if cfg:
        base = deep_merge(base, cfg)

    def lit(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        if isinstance(v, str):
            return _toml_string(v)
        if isinstance(v, list):
            return "[" + ", ".join(lit(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{" + ", ".join(f"{lit(k)} = {lit(val)}" for k, val in v.items()) + "}"
        return _toml_string(str(v))

    b = base["backend"]
    text = DEFAULT_CONFIG_TEMPLATE
    # Render the template directly from the default config so generated files
    # stay in sync with the defaults above.
    values = {
        "binary": lit(b["binary"]),
        "model": lit(b["model"]),
    }
    text = text.format(**values)
    # The template above is hand-maintained; if a user passes cfg to render a
    # custom file, fall back to a plain generated dump.
    if cfg:
        return "# foxilane configuration\n" + dump_toml(base)
    return text


def _toml_string(value: str) -> str:
    out = ['"']
    for ch in value:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_toml_key(str(k))} = {_toml_value(v)}" for k, v in value.items()) + " }"
    return _toml_string(str(value))


def _toml_key(key: str) -> str:
    if key and all(c.isalnum() or c in "_-" for c in key):
        return key
    return _toml_string(key)


def dump_toml(cfg: dict[str, Any]) -> str:
    """Small TOML serializer for the config's shape (tables, scalars, lists, inline tables)."""
    lines: list[str] = []
    scalars: list[tuple[str, Any]] = []
    tables: list[tuple[str, dict[str, Any]]] = []
    nested: list[tuple[str, dict[str, Any]]] = []
    for k, v in cfg.items():
        if isinstance(v, dict):
            tables.append((k, v))
        else:
            scalars.append((k, v))
    for k, v in scalars:
        lines.append(f"{_toml_key(k)} = {_toml_value(v)}")
    if scalars and tables:
        lines.append("")
    for tname, table in tables:
        lines.append(f"[{_toml_key(tname)}]")
        for k, v in table.items():
            if isinstance(v, dict):
                nested.append((f"{tname}.{k}", v))
            else:
                lines.append(f"{_toml_key(k)} = {_toml_value(v)}")
        lines.append("")
    for nname, table in nested:
        lines.append(f"[{nname}]")
        for k, v in table.items():
            lines.append(f"{_toml_key(k)} = {_toml_value(v)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def ensure_dirs() -> None:
    for d in (CONFIG_DIR, STATE_DIR, DATA_DIR, SESSIONS_DIR, BENCH_DIR):
        d.mkdir(parents=True, exist_ok=True)


def write_default_config(path: Path | None = None, force: bool = False) -> Path:
    path = path or CONFIG_FILE
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_default_toml(), encoding="utf-8")
    return path


def save_config(cfg: dict[str, Any], path: Path | None = None) -> Path:
    """Validate and atomically write ``cfg`` to TOML."""
    target = path or CONFIG_FILE
    _validate(cfg, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    tmp.write_text("# foxilane configuration\n" + dump_toml(cfg), encoding="utf-8")
    os.replace(tmp, target)
    return target


def load_config(path: Path | None = None, create: bool = True) -> dict[str, Any]:
    """Load config from TOML, merged over defaults.

    If the file does not exist and create=True, a commented default is written.
    """
    path = path or CONFIG_FILE
    if not path.exists():
        if create:
            write_default_config(path)
            return default_config()
        return default_config()
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Could not read config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Config {path} must be a TOML table")
    for section in ("backend", "chat", "tools"):
        if section in raw and not isinstance(raw[section], dict):
            raise ConfigError(f"[{section}] in {path} must be a table")
    cfg = deep_merge(default_config(), raw)
    # The default env carries the Vulkan stability workaround. Treat a user
    # [backend].env table as a full replacement so it can be overridden or cleared.
    raw_backend = raw.get("backend")
    if isinstance(raw_backend, dict) and "env" in raw_backend:
        cfg["backend"]["env"] = copy.deepcopy(raw_backend["env"])
    _validate(cfg, path)
    return cfg


def _validate(cfg: dict[str, Any], path: Path) -> None:
    b = cfg["backend"]
    if not isinstance(b.get("port"), int) or not (1 <= b["port"] <= 65535):
        raise ConfigError(f"backend.port in {path} must be an integer between 1 and 65535")
    if not isinstance(b.get("ctx_size"), int) or b["ctx_size"] < 512:
        raise ConfigError(f"backend.ctx_size in {path} must be an integer >= 512")
    if not isinstance(b.get("spec_draft_n_max"), int) or b["spec_draft_n_max"] < 0:
        raise ConfigError("backend.spec_draft_n_max must be a non-negative integer")
    if (
        not isinstance(b.get("spec_draft_p_min"), (int, float))
        or isinstance(b["spec_draft_p_min"], bool)
        or not math.isfinite(float(b["spec_draft_p_min"]))
        or not (0.0 <= float(b["spec_draft_p_min"]) <= 1.0)
    ):
        raise ConfigError("backend.spec_draft_p_min must be between 0 and 1")
    if b.get("spec_draft_sampling") not in ("greedy", "probabilistic"):
        raise ConfigError("backend.spec_draft_sampling must be 'greedy' or 'probabilistic'")
    if not isinstance(b.get("gpu_layers"), int) or not (-1 <= b["gpu_layers"] <= 999):
        raise ConfigError("backend.gpu_layers must be an integer >= -1")
    if not isinstance(b.get("parallel"), int) or not (1 <= b["parallel"] <= 64):
        raise ConfigError("backend.parallel must be an integer between 1 and 64")
    if not isinstance(b.get("threads"), int) or not (1 <= b["threads"] <= 512):
        raise ConfigError("backend.threads must be a positive integer")
    for key in ("batch_size", "ubatch_size"):
        if not isinstance(b.get(key), int) or b[key] < 1:
            raise ConfigError(f"backend.{key} must be a positive integer")
    if b.get("flash_attn") not in ("auto", "on", "off", True, False):
        raise ConfigError("backend.flash_attn must be 'auto', 'on', 'off' or a boolean")
    if b.get("load_mode") not in ("mmap", "none", "none-mmap"):
        raise ConfigError("backend.load_mode must be one of: mmap, none, none-mmap")
    if not isinstance(b.get("startup_timeout"), (int, float)) or isinstance(b["startup_timeout"], bool) or not math.isfinite(float(b["startup_timeout"])) or b["startup_timeout"] < 10:
        raise ConfigError("backend.startup_timeout must be a number >= 10")
    if not isinstance(b.get("extra_args", []), list):
        raise ConfigError("backend.extra_args must be a list of strings")
    if not isinstance(b.get("env", {}), dict):
        raise ConfigError("backend.env must be a table of strings")
    if not isinstance(b.get("manage_power_profile"), bool):
        raise ConfigError("backend.manage_power_profile must be a boolean")
    c = cfg["chat"]
    if not isinstance(c.get("max_tokens"), int) or c["max_tokens"] < 1:
        raise ConfigError("chat.max_tokens must be a positive integer")
    if not isinstance(c.get("request_timeout"), (int, float)) or isinstance(c["request_timeout"], bool) or not math.isfinite(float(c["request_timeout"])) or c["request_timeout"] < 10:
        raise ConfigError("chat.request_timeout must be a number >= 10")
    if c.get("effort") not in ("off", "low", "high", "xhigh"):
        raise ConfigError("chat.effort must be one of: off, low, high, xhigh")
    if not isinstance(c.get("compact_keep_atoms"), int) or c["compact_keep_atoms"] < 1:
        raise ConfigError("chat.compact_keep_atoms must be a positive integer")
    if not isinstance(c.get("max_tool_steps"), int) or c["max_tool_steps"] < 1:
        raise ConfigError("chat.max_tool_steps must be a positive integer")
    for key in ("temperature", "top_p", "presence_penalty"):
        val = c.get(key)
        if val != "auto" and (
            not isinstance(val, (int, float))
            or isinstance(val, bool)
            or not math.isfinite(float(val))
        ):
            raise ConfigError(f"chat.{key} must be 'auto' or a number")
    if c["temperature"] != "auto" and float(c["temperature"]) < 0:
        raise ConfigError("chat.temperature must be >= 0")
    if c["top_p"] != "auto" and not (0.0 < float(c["top_p"]) <= 1.0):
        raise ConfigError("chat.top_p must be between 0 (exclusive) and 1")
    if not isinstance(c.get("top_k"), (int, float)) or isinstance(c["top_k"], bool) or int(c["top_k"]) < 0:
        raise ConfigError("chat.top_k must be a non-negative integer")
    if (
        not isinstance(c.get("min_p"), (int, float))
        or isinstance(c["min_p"], bool)
        or not math.isfinite(float(c["min_p"]))
        or not (0.0 <= float(c["min_p"]) <= 1.0)
    ):
        raise ConfigError("chat.min_p must be between 0 and 1")
    if not isinstance(c.get("compact_at"), (int, float)) or isinstance(c["compact_at"], bool) or not math.isfinite(float(c["compact_at"])) or not (0.2 <= float(c["compact_at"]) <= 0.95):
        raise ConfigError("chat.compact_at must be between 0.2 and 0.95")
    for key in ("auto_compact", "show_reasoning"):
        if not isinstance(c.get(key), bool):
            raise ConfigError(f"chat.{key} must be a boolean")
    if not isinstance(c.get("system_prompt", ""), str):
        raise ConfigError("chat.system_prompt must be a string")
    t = cfg["tools"]
    if t.get("approval") not in ("auto", "ask", "never"):
        raise ConfigError("tools.approval must be one of: auto, ask, never")
    if not isinstance(t.get("shell_timeout"), int) or t["shell_timeout"] < 1:
        raise ConfigError("tools.shell_timeout must be a positive integer")
    if not isinstance(t.get("max_output_chars"), int) or t["max_output_chars"] < 100:
        raise ConfigError("tools.max_output_chars must be an integer >= 100")


def config_summary(cfg: dict[str, Any]) -> dict[str, Any]:
    """Hint used by tests: deep copy of the merged configuration."""
    return copy.deepcopy(cfg)
