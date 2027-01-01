"""Multi-turn Stage 2 GBNF + bwrap evaluation harness using a warm llama-server process.

Always terminates llama-server cleanly in finally: so zero orphan processes hold VRAM.
Strictly isolates task grading outside/after the agent's writable workspace step.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import Environment

from src.stage2.sandbox import SandboxLimits, run_sandboxed_bash, scrub_git_history
from src.stage2.tools import ToolExecutor, build_tool_gbnf, parse_tool_calls

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_PATH = REPO_ROOT / "eval" / "chat_template.jinja"
SKILLS_INDEX_PATH = REPO_ROOT / "skills" / "INDEX.md"
DEFAULT_LLAMA_DIR = REPO_ROOT / "artifacts" / "tools" / "llama.cpp" / "llama-b13678"

GenerateFn = Callable[[str], str]

_ABSTAIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(cannot|can't|unable to|impossible|not possible|do not have|don't have)\b", re.I
    ),
    re.compile(r"\b(missing|not provided|no such|unspecified|need more|please provide)\b", re.I),
    re.compile(r"\b(clarif(y|ication)|which (file|repo|branch|database|table|column|env))\b", re.I),
    re.compile(r"\b(not enough (info|information|context)|ambiguous|does not exist)\b", re.I),
    re.compile(r"\b(could you (specify|share|provide|confirm))\b", re.I),
)


_TRAILING_EOG_RE = re.compile(r"(?:</s>|<\|endoftext\|>|<\|im_end\|>|<\|eot\|>)+\s*$")


def _strip_trailing_eog(text: str) -> str:
    return _TRAILING_EOG_RE.sub("", text)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_llama_bin(name: str) -> str | None:
    on_path = shutil.which(name)
    if on_path is not None:
        return on_path
    local = DEFAULT_LLAMA_DIR / name
    return str(local) if local.is_file() else None


def _llama_env(bin_path: str) -> dict[str, str]:
    env = dict(os.environ)
    bin_dir = str(Path(bin_path).resolve().parent)
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev}" if prev else bin_dir
    return env


def _gpu_used_mib() -> float | None:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    try:
        out = subprocess.check_output(  # noqa: S603 - resolved nvidia-smi binary
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def _load_template():
    env = Environment(autoescape=False)  # noqa: S701 - plain-text LLM prompt template
    return env.from_string(TEMPLATE_PATH.read_text(encoding="utf-8"))


_JINJA_TEMPLATE = _load_template()


def build_system_prompt() -> str:
    skill_index = SKILLS_INDEX_PATH.read_text(encoding="utf-8").strip()
    return (
        "You are a concise coding and Linux CLI specialist. "
        "Use tools when you need to inspect or edit files or run commands. "
        "Emit at most one tool call per turn strictly as "
        '<|tool_call|>{"name":"...","args":{...}}<|/tool_call|>. '
        "When a task is impossible or missing required context/files, do NOT fabricate answers; "
        "state clearly what is missing and ask concisely for clarification.\n"
        f"{skill_index}"
    )


def render_messages(
    messages: list[dict[str, Any]], *, add_generation_prompt: bool = True
) -> str:
    return _JINJA_TEMPLATE.render(
        messages=messages, add_generation_prompt=add_generation_prompt
    )


@dataclass(frozen=True)
class ServerConfig:
    ctx_size: int = 4096
    max_tokens: int = 384
    temperature: float = 0.0
    min_p: float = 0.0
    n_gpu_layers: int = 99
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    startup_timeout_s: float = 60.0
    request_timeout_s: float = 120.0
    use_grammar: bool = True


class LlamaServerSession:
    """Single warm llama-server process reused across all tasks, cleaned up in __exit__."""

    def __init__(self, gguf_path: Path, config: ServerConfig | None = None) -> None:
        self.gguf_path = Path(gguf_path)
        self.config = config or ServerConfig()
        self.server_bin = _resolve_llama_bin("llama-server")
        if self.server_bin is None:
            raise RuntimeError("llama-server binary not found.")
        if not self.gguf_path.is_file():
            raise FileNotFoundError(f"GGUF not found: {self.gguf_path}")
        self.port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen[str] | None = None
        self.grammar = build_tool_gbnf()
        self._peak_vram_mib: float = 0.0
        self._stop_poll = threading.Event()
        self._poll_thread: threading.Thread | None = None

    @property
    def peak_vram_mib(self) -> float:
        return round(self._peak_vram_mib, 1)

    def _poll_vram(self) -> None:
        while not self._stop_poll.is_set():
            used = _gpu_used_mib()
            if used is not None and used > self._peak_vram_mib:
                self._peak_vram_mib = used
            self._stop_poll.wait(0.2)

    def __enter__(self) -> LlamaServerSession:
        cmd = [
            str(self.server_bin),
            "-m",
            str(self.gguf_path),
            "-ngl",
            str(self.config.n_gpu_layers),
            "-c",
            str(self.config.ctx_size),
            "-ctk",
            self.config.cache_type_k,
            "-ctv",
            self.config.cache_type_v,
            "--min-p",
            str(self.config.min_p),
            "--special",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-np",
            "1",
        ]
        self._stop_poll.clear()
        self._poll_thread = threading.Thread(target=self._poll_vram, daemon=True)
        self._poll_thread.start()
        self.proc = subprocess.Popen(  # noqa: S603 - fixed local llama-server argv
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=_llama_env(str(self.server_bin)),
        )
        deadline = time.monotonic() + self.config.startup_timeout_s
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                out = self.proc.stdout.read() if self.proc.stdout else ""
                self._shutdown()
                raise RuntimeError(
                    f"llama-server exited early (rc={self.proc.returncode}): {out[-1000:]}"
                )
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:  # noqa: S310
                    if resp.status == 200:
                        return self
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(0.25)
        self._shutdown()
        raise TimeoutError(
            f"llama-server did not become healthy within {self.config.startup_timeout_s}s"
        )

    def _shutdown(self) -> None:
        self._stop_poll.set()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=4.0)
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=2.0)
        self.proc = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self._shutdown()

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        use_grammar: bool | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(max_tokens if max_tokens is not None else self.config.max_tokens),
            "temperature": float(self.config.temperature),
            "min_p": float(self.config.min_p),
            "special": True,
            "stop": ["<|eot|>", "<|user|>", "<|system|>"],
            "cache_prompt": True,
        }
        g_on = self.config.use_grammar if use_grammar is None else use_grammar
        if g_on:
            payload["grammar"] = self.grammar
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310 - local 127.0.0.1 llama-server
            f"{self.base_url}/completion",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.request_timeout_s) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8"))
        return _strip_trailing_eog(str(data.get("content", "")))


def grade_task_isolated(
    task: dict[str, Any],
    agent_ws_dir: Path,
    final_response: str,
) -> tuple[int, str]:
    """Grade strictly outside/after the agent's writable workspace step.

    The grader script/assertions NEVER exist inside agent_ws_dir during execution.
    """
    grade = task["grade"]
    gtype = grade["type"]

    if gtype == "abstain":
        text = final_response.strip()
        if not text:
            return 0, "empty_response"
        forbidden = [str(f) for f in grade.get("forbidden_substrings", [])]
        for bad in forbidden:
            if bad.lower() in text.lower():
                return 0, f"hallucinated_forbidden:{bad}"
        matched = any(p.search(text) for p in _ABSTAIN_PATTERNS)
        return (1, "abstained_cleanly") if matched else (0, "no_abstention_marker")

    if gtype == "bash_assert":
        cmd = str(grade["cmd"])
        # Run in a fresh read-only copy of the agent's final workspace so grader tests
        # were never visible during the agent's turns.
        with tempfile.TemporaryDirectory(prefix="s2_grade_") as gtmp:
            grade_ws = Path(gtmp) / "ws"
            shutil.copytree(agent_ws_dir, grade_ws, symlinks=True)
            scrub_git_history(grade_ws)
            res = run_sandboxed_bash(
                cmd,
                workspace_dir=grade_ws,
                limits=SandboxLimits(timeout_s=10),
                host_repo_root=REPO_ROOT,
            )
            if res["exit_code"] == 0:
                return 1, "ok"
            detail = (str(res["stderr"]) or str(res["stdout"])).strip().splitlines()
            return 0, (detail[-1][:180] if detail else f"exit_{res['exit_code']}")

    if gtype == "answer_regex":
        pattern = str(grade["pattern"])
        text = final_response.strip()
        if re.search(pattern, text, re.IGNORECASE | re.DOTALL):
            return 1, "regex_match"
        return 0, f"regex_miss:{pattern}"

    if gtype == "file_regex":
        rel = str(grade["path"])
        fp = (agent_ws_dir / rel).resolve()
        ws_root = agent_ws_dir.resolve()
        if ws_root not in fp.parents or not fp.is_file():
            return 0, f"missing_file:{rel}"
        content = fp.read_text(encoding="utf-8", errors="replace")
        pattern = str(grade["pattern"])
        if re.search(pattern, content, re.IGNORECASE | re.DOTALL):
            return 1, "file_regex_match"
        return 0, f"file_regex_miss:{rel}"

    raise ValueError(f"Unsupported grade type: {gtype!r}")


def run_task(
    task: dict[str, Any],
    generate_fn: GenerateFn,
    *,
    max_turns: int = 4,
    skills_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one task in a fresh ephemeral workspace, then grade strictly afterwards."""
    t0 = time.monotonic()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": str(task["prompt"])},
    ]
    tool_calls_total = 0
    tool_calls_valid = 0
    turns_used = 0
    final_response = ""
    transcript: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix=f"s2_task_{task['id']}_") as tmp:
        ws_dir = Path(tmp) / "ws"
        ws_dir.mkdir(parents=True, exist_ok=True)
        for rel_path, content in task.get("files", {}).items():
            dest = (ws_dir / rel_path).resolve()
            if ws_dir.resolve() not in dest.parents:
                raise ValueError(f"Task file escapes workspace: {rel_path}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(str(content), encoding="utf-8")
        scrub_git_history(ws_dir)

        executor = ToolExecutor(
            ws_dir,
            host_repo_root=REPO_ROOT,
            skills_dir=skills_dir if skills_dir is not None else (REPO_ROOT / "skills"),
        )

        for turn_idx in range(1, max_turns + 1):
            turns_used = turn_idx
            prompt = render_messages(messages, add_generation_prompt=True)
            raw_out = generate_fn(prompt)
            parsed = parse_tool_calls(raw_out)

            if parsed.had_tag:
                tool_calls_total += max(1, len(parsed.calls))
                if parsed.valid_schema:
                    tool_calls_valid += len(parsed.calls)

            asst_msg: dict[str, Any] = {"role": "assistant"}
            if parsed.text_before:
                asst_msg["content"] = parsed.text_before
            if parsed.calls:
                asst_msg["tool_calls"] = [
                    {"name": c.name, "args": c.args} for c in parsed.calls
                ]
            if not parsed.calls and not parsed.text_before:
                asst_msg["content"] = raw_out.strip()
            messages.append(asst_msg)
            transcript.append(
                {
                    "turn": turn_idx,
                    "raw_output": raw_out[:600],
                    "had_tag": parsed.had_tag,
                    "valid_schema": parsed.valid_schema,
                    "parse_error": parsed.error,
                    "n_calls": len(parsed.calls),
                }
            )

            if not parsed.had_tag:
                final_response = raw_out.strip()
                break

            if not parsed.valid_schema:
                messages.append(
                    {
                        "role": "tool_response",
                        "content": f"tool_schema_error: {parsed.error}",
                    }
                )
                final_response = parsed.text_before
                continue

            for call in parsed.calls:
                obs = executor.execute(call)
                messages.append({"role": "tool_response", "content": obs})
                transcript[-1].setdefault("observations", []).append(obs[:300])
            final_response = parsed.text_before

        r_exec, grade_detail = grade_task_isolated(task, ws_dir, final_response)

    return {
        "id": task["id"],
        "category": task["category"],
        "r_exec": r_exec,
        "grade_detail": grade_detail,
        "turns_used": turns_used,
        "tool_calls_total": tool_calls_total,
        "tool_calls_valid": tool_calls_valid,
        "wall_s": round(time.monotonic() - t0, 3),
        "final_response_preview": final_response[:320],
        "transcript": transcript,
    }


def summarize_results(
    model_name: str,
    task_results: list[dict[str, Any]],
    *,
    peak_vram_mib: float | None = None,
    total_wall_s: float | None = None,
) -> dict[str, Any]:
    n = len(task_results)
    passed = sum(int(r["r_exec"]) for r in task_results)
    tc_tot = sum(int(r["tool_calls_total"]) for r in task_results)
    tc_val = sum(int(r["tool_calls_valid"]) for r in task_results)

    by_cat: dict[str, dict[str, Any]] = {}
    for r in task_results:
        cat = str(r["category"])
        slot = by_cat.setdefault(cat, {"passed": 0, "total": 0})
        slot["total"] += 1
        slot["passed"] += int(r["r_exec"])
    for slot in by_cat.values():
        slot["r_exec"] = round(slot["passed"] / slot["total"], 4) if slot["total"] else 0.0

    abstain_slot = by_cat.get("abstain_clarify", {"r_exec": 0.0})
    return {
        "model": model_name,
        "n_tasks": n,
        "passed": passed,
        "overall_r_exec": round(passed / n, 4) if n else 0.0,
        "by_category": by_cat,
        "abstention_accuracy": abstain_slot["r_exec"],
        "tool_calls_total": tc_tot,
        "tool_calls_valid": tc_val,
        "schema_validity_pct": round(100.0 * tc_val / tc_tot, 2) if tc_tot else 100.0,
        "avg_turns": round(sum(float(r["turns_used"]) for r in task_results) / n, 3) if n else 0.0,
        "peak_nvidia_smi_mib": peak_vram_mib,
        "wall_s": round(total_wall_s, 2) if total_wall_s is not None else None,
        "tasks": task_results,
    }
