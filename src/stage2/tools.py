"""Frozen Stage 2 5-Tool atomic schema, GBNF grammar, and safe workspace executor.

Aligned strictly with docs/06 §2 (Layer 1 frozen 5-Tool core + Layer 2 load_skill):
  - bash(cmd, timeout_s=10)
  - read_file(path, start_line, end_line)
  - edit_file(path, old_str, new_str)
  - search_code(pattern, path=".")
  - load_skill(name)
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.stage2.sandbox import (
    MAX_OUTPUT_CHARS,
    SandboxLimits,
    SandboxPolicyError,
    run_sandboxed_bash,
    truncate_output,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = REPO_ROOT / "skills"

TOOL_CALL_OPEN = "<|tool_call|>"
TOOL_CALL_CLOSE = "<|/tool_call|>"
TOOL_NAMES: tuple[str, ...] = ("bash", "read_file", "edit_file", "search_code", "load_skill")

_TOOL_CALL_RE = re.compile(
    rf"{re.escape(TOOL_CALL_OPEN)}(.*?){re.escape(TOOL_CALL_CLOSE)}",
    re.DOTALL,
)
_MALFORMED_XML_TOOL_RE = re.compile(r"</?(?:real_name|tool_call)>")
_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
_MAX_READ_LINES = 200
_MAX_SEARCH_HITS = 30


@dataclass(frozen=True)
class ParsedToolCall:
    name: str
    args: dict[str, Any]
    raw_json: str


@dataclass(frozen=True)
class ToolParseResult:
    text_before: str
    calls: tuple[ParsedToolCall, ...]
    had_tag: bool
    valid_schema: bool
    error: str | None = None


def build_tool_gbnf() -> str:
    """Return GBNF grammar constraining optional assistant text + at most 1 5-Tool call.

    Uses natural `"name"`-first and causal inner-`args` key order matching
    eval/chat_template.jinja verbatim, and splits short vs long string bounds to
    prevent runaway JSON string truncation.
    """
    return "\n".join(
        [
            "root ::= assistant-text (tool-call ws)?",
            "",
            'assistant-text ::= ([^<{] | lt-safe | brace-safe)*',
            'lt-safe ::= "<" ([^|rt/] | "|" [^t/] | "r" ([^e] | "e" [^a] | "ea" [^l] | "eal" [^_]) '
            '| "t" ([^o] | "o" [^o] | "oo" [^l] | "ool" [^_]) '
            '| "/" ([^tr] | "t" ([^o] | "o" [^o] | "oo" [^l] | "ool" [^_]) '
            '| "r" ([^e] | "e" [^a] | "ea" [^l] | "eal" [^_])))',
            'brace-safe ::= "{" ([^" \\t\\n\\r] | [ \\t\\n\\r]+ [^"] '
            '| [ \\t\\n\\r]* "\\"" ([^n] | "n" [^a] | "na" [^m] | "nam" [^e] | "name" [^"]))',
            'tool-call ::= "<|tool_call|>" ws call-body ws "<|/tool_call|>"',
            "call-body ::= call-bash | call-read | call-edit | call-search | call-skill",
            "",
            'call-bash ::= "{" ws "\\"name\\"" ws ":" ws "\\"bash\\"" ws "," ws '
            '"\\"args\\"" ws ":" ws "{" ws "\\"cmd\\"" ws ":" ws long-string '
            '(ws "," ws "\\"timeout_s\\"" ws ":" ws integer)? ws "}" ws "}"',
            'call-read ::= "{" ws "\\"name\\"" ws ":" ws "\\"read_file\\"" ws "," ws '
            '"\\"args\\"" ws ":" ws "{" ws '
            '"\\"path\\"" ws ":" ws short-string ws "," ws '
            '"\\"start_line\\"" ws ":" ws integer ws "," ws '
            '"\\"end_line\\"" ws ":" ws integer ws "}" ws "}"',
            'call-edit ::= "{" ws "\\"name\\"" ws ":" ws "\\"edit_file\\"" ws "," ws '
            '"\\"args\\"" ws ":" ws "{" ws '
            '"\\"path\\"" ws ":" ws short-string ws "," ws '
            '"\\"old_str\\"" ws ":" ws long-string ws "," ws '
            '"\\"new_str\\"" ws ":" ws long-string ws "}" ws "}"',
            'call-search ::= "{" ws "\\"name\\"" ws ":" ws "\\"search_code\\"" ws "," ws '
            '"\\"args\\"" ws ":" ws "{" ws '
            '"\\"pattern\\"" ws ":" ws short-string '
            '(ws "," ws "\\"path\\"" ws ":" ws short-string)? ws "}" ws "}"',
            'call-skill ::= "{" ws "\\"name\\"" ws ":" ws "\\"load_skill\\"" ws "," ws '
            '"\\"args\\"" ws ":" ws "{" ws '
            '"\\"name\\"" ws ":" ws short-string ws "}" ws "}"',
            "",
            'short-string ::= "\\"" char{0,160} "\\""',
            'long-string ::= "\\"" char{0,1500} "\\""',
            'char ::= [^"\\\\\\x7F\\x00-\\x1F] | "\\\\" (["\\\\/bfnrt] | "u" [0-9a-fA-F]{4})',
            'integer ::= ("0" | [1-9][0-9]*)',
            "ws ::= [ \\t\\n\\r]*",
            "",
        ]
    )


def _validate_tool_payload(obj: Any) -> tuple[str | None, dict[str, Any] | None, str | None]:
    if not isinstance(obj, dict):
        return None, None, "Tool call payload must be a JSON object."
    name = obj.get("name")
    args = obj.get("args")
    if name not in TOOL_NAMES:
        return None, None, f"Unknown tool name: {name!r}"
    if not isinstance(args, dict):
        return None, None, f"Tool {name!r} args must be an object."

    if name == "bash":
        if not isinstance(args.get("cmd"), str) or not args["cmd"].strip():
            return None, None, "bash requires non-empty string 'cmd'."
        if "timeout_s" in args and (
            not isinstance(args["timeout_s"], int)
            or isinstance(args["timeout_s"], bool)
            or not (1 <= args["timeout_s"] <= 30)
        ):
            return None, None, "bash 'timeout_s' must be an int in [1, 30]."
        allowed = {"cmd", "timeout_s"}
    elif name == "read_file":
        if not isinstance(args.get("path"), str) or not args["path"].strip():
            return None, None, "read_file requires non-empty string 'path'."
        for k in ("start_line", "end_line"):
            v = args.get(k)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                return None, None, f"read_file requires positive int '{k}'."
        if args["end_line"] < args["start_line"]:
            return None, None, "read_file 'end_line' must be >= 'start_line'."
        allowed = {"path", "start_line", "end_line"}
    elif name == "edit_file":
        for k in ("path", "old_str", "new_str"):
            if not isinstance(args.get(k), str):
                return None, None, f"edit_file requires string '{k}'."
        if not args["path"].strip():
            return None, None, "edit_file 'path' must be non-empty."
        allowed = {"path", "old_str", "new_str"}
    elif name == "search_code":
        if not isinstance(args.get("pattern"), str) or not args["pattern"]:
            return None, None, "search_code requires non-empty string 'pattern'."
        if "path" in args and not isinstance(args["path"], str):
            return None, None, "search_code 'path' must be a string."
        allowed = {"pattern", "path"}
    else:  # load_skill
        if not isinstance(args.get("name"), str) or not args["name"].strip():
            return None, None, "load_skill requires non-empty string 'name'."
        allowed = {"name"}

    extra = set(args.keys()) - allowed
    if extra:
        return None, None, f"Unexpected arg(s) for {name}: {sorted(extra)}"
    return name, args, None


def parse_tool_calls(text: str) -> ToolParseResult:
    """Parse and strictly validate <|tool_call|>{...}<|/tool_call|> blocks."""
    had_open = TOOL_CALL_OPEN in text
    had_close = TOOL_CALL_CLOSE in text
    matches = list(_TOOL_CALL_RE.finditer(text))
    if not matches:
        if had_open:
            return ToolParseResult(
                text_before=text.split(TOOL_CALL_OPEN, 1)[0].strip(),
                calls=(),
                had_tag=True,
                valid_schema=False,
                error="Unclosed <|tool_call|> tag.",
            )
        if had_close:
            return ToolParseResult(
                text_before=text.split(TOOL_CALL_CLOSE, 1)[0].strip(),
                calls=(),
                had_tag=True,
                valid_schema=False,
                error="Orphaned <|/tool_call|> tag without <|tool_call|> opener.",
            )
        xml_match = _MALFORMED_XML_TOOL_RE.search(text)
        if xml_match is not None:
            return ToolParseResult(
                text_before=text[: xml_match.start()].strip(),
                calls=(),
                had_tag=True,
                valid_schema=False,
                error="Malformed XML tool tag detected.",
            )
        return ToolParseResult(
            text_before=text.strip(),
            calls=(),
            had_tag=False,
            valid_schema=True,
            error=None,
        )

    calls: list[ParsedToolCall] = []
    for m in matches:
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            return ToolParseResult(
                text_before=text[: matches[0].start()].strip(),
                calls=(),
                had_tag=True,
                valid_schema=False,
                error=f"Invalid JSON in tool_call: {exc}",
            )
        name, args, err = _validate_tool_payload(obj)
        if err is not None or name is None or args is None:
            return ToolParseResult(
                text_before=text[: matches[0].start()].strip(),
                calls=(),
                had_tag=True,
                valid_schema=False,
                error=err,
            )
        calls.append(ParsedToolCall(name=name, args=args, raw_json=raw))

    return ToolParseResult(
        text_before=text[: matches[0].start()].strip(),
        calls=tuple(calls),
        had_tag=True,
        valid_schema=True,
        error=None,
    )


def _resolve_ws_path(workspace_dir: Path, rel_path: str) -> Path:
    ws_root = workspace_dir.resolve()
    normalized = rel_path
    if normalized == "/workspace":
        normalized = "."
    elif normalized.startswith("/workspace/"):
        normalized = normalized[len("/workspace/") :]
    candidate = (ws_root / normalized).resolve()
    if candidate != ws_root and ws_root not in candidate.parents:
        raise SandboxPolicyError(f"Path escapes workspace: {rel_path!r}")
    return candidate


def _closest_anchor_feedback(content: str, old_str: str) -> str:
    lines = content.splitlines()
    if not lines:
        return "edit_file error: file is empty."
    first_needle = next((ln.strip() for ln in old_str.splitlines() if ln.strip()), "")
    best_idx = 0
    best_score = -1
    if first_needle:
        needle_tokens = set(re.findall(r"\w+", first_needle.lower()))
        for i, line in enumerate(lines):
            if first_needle in line:
                best_idx = i
                best_score = 10_000
                break
            line_tokens = set(re.findall(r"\w+", line.lower()))
            score = len(needle_tokens & line_tokens)
            if score > best_score:
                best_score = score
                best_idx = i
    lo = max(0, best_idx - 5)
    hi = min(len(lines), best_idx + 6)
    snippet = "\n".join(f"{i + 1}: {lines[i]}" for i in range(lo, hi))
    return (
        "edit_file error: old_str not found verbatim. "
        f"Closest lines ({lo + 1}-{hi}):\n{snippet}"
    )


class ToolExecutor:
    """Execute validated 5-Tool calls strictly inside an ephemeral workspace."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        host_repo_root: Path | None = REPO_ROOT,
        skills_dir: Path = SKILLS_DIR,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.host_repo_root = host_repo_root
        self.skills_dir = skills_dir.resolve()

    def execute(self, call: ParsedToolCall) -> str:
        try:
            if call.name == "bash":
                timeout_s = int(call.args.get("timeout_s", 10))
                res = run_sandboxed_bash(
                    str(call.args["cmd"]),
                    workspace_dir=self.workspace_dir,
                    limits=SandboxLimits(timeout_s=min(max(timeout_s, 1), 15)),
                    host_repo_root=self.host_repo_root,
                )
                parts = [f"exit_code={res['exit_code']}"]
                if res["stdout"]:
                    parts.append(f"stdout:\n{res['stdout']}")
                if res["stderr"]:
                    parts.append(f"stderr:\n{res['stderr']}")
                return truncate_output("\n".join(parts), MAX_OUTPUT_CHARS)

            if call.name == "read_file":
                target = _resolve_ws_path(self.workspace_dir, str(call.args["path"]))
                if not target.is_file():
                    return f"read_file error: file not found: {call.args['path']}"
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                start = int(call.args["start_line"])
                end = min(int(call.args["end_line"]), start + _MAX_READ_LINES - 1, len(lines))
                if start > len(lines):
                    return f"read_file error: start_line {start} > line count {len(lines)}"
                numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
                return truncate_output("\n".join(numbered), MAX_OUTPUT_CHARS)

            if call.name == "edit_file":
                target = _resolve_ws_path(self.workspace_dir, str(call.args["path"]))
                if not target.is_file():
                    return f"edit_file error: file not found: {call.args['path']}"
                old_str = str(call.args["old_str"])
                new_str = str(call.args["new_str"])
                content = target.read_text(encoding="utf-8")
                count = content.count(old_str)
                if count == 0:
                    return truncate_output(
                        _closest_anchor_feedback(content, old_str), MAX_OUTPUT_CHARS
                    )
                if count > 1:
                    return (
                        f"edit_file error: old_str matched {count} locations; "
                        "provide more surrounding context."
                    )
                target.write_text(content.replace(old_str, new_str, 1), encoding="utf-8")
                return f"edit_file ok: updated {call.args['path']}"

            if call.name == "search_code":
                base = _resolve_ws_path(self.workspace_dir, str(call.args.get("path", ".")))
                pattern = str(call.args["pattern"])
                return self._search_workspace(pattern, base)

            if call.name == "load_skill":
                skill_name = str(call.args["name"]).strip()
                if not _SKILL_NAME_RE.match(skill_name):
                    return f"load_skill error: invalid skill name {skill_name!r}"
                card = (self.skills_dir / skill_name / "SKILL.md").resolve()
                if self.skills_dir not in card.parents or not card.is_file():
                    return f"load_skill error: unknown skill {skill_name!r}"
                return truncate_output(card.read_text(encoding="utf-8"), MAX_OUTPUT_CHARS)

            return f"tool error: unsupported tool {call.name!r}"
        except SandboxPolicyError as exc:
            return f"sandbox_policy_error: {exc}"
        except Exception as exc:
            return truncate_output(f"tool_error ({type(exc).__name__}): {exc}", MAX_OUTPUT_CHARS)

    def _search_workspace(self, pattern: str, base: Path) -> str:
        if not base.exists():
            return f"search_code error: path not found: {base.name}"
        rg_bin = shutil.which("rg")
        if rg_bin is not None:
            proc = subprocess.run(  # noqa: S603 - resolved rg binary, shell=False
                [rg_bin, "-n", "--no-heading", "--max-count", "30", pattern, str(base)],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode in (0, 1):
                raw = proc.stdout.strip()
                if not raw:
                    return "search_code: no matches"
                lines = raw.splitlines()[:_MAX_SEARCH_HITS]
                ws_prefix = str(self.workspace_dir) + "/"
                cleaned = [ln.replace(ws_prefix, "") for ln in lines]
                return truncate_output("\n".join(cleaned), MAX_OUTPUT_CHARS)

        # Pure-Python fallback if rg is unavailable.
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return f"search_code error: invalid regex: {exc}"
        hits: list[str] = []
        files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file())
        for fp in files:
            rel = fp.relative_to(self.workspace_dir)
            for idx, line in enumerate(
                fp.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
            ):
                if rx.search(line):
                    hits.append(f"{rel}:{idx}:{line}")
                    if len(hits) >= _MAX_SEARCH_HITS:
                        break
            if len(hits) >= _MAX_SEARCH_HITS:
                break
        return truncate_output("\n".join(hits) if hits else "search_code: no matches")
