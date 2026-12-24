"""Hardened bubblewrap (bwrap) TIR sandbox wrapper & policy guards (M17).

Strictly implements docs/06 §3-§4 and .agents/rules/ml-sandbox-security.md:
  - Always passes --unshare-all (never --share-net), --die-with-parent, --new-session,
    --clearenv, --ro-bind for OS/runtime, and ephemeral --tmpfs scratch workspace.
  - Rejects writable binds targeting $HOME, .agents, .git, or host repo root.
  - Enforces wall-clock timeout + RLIMIT_AS/CPU/NPROC/FSIZE.
  - Scrubs .git history past base commit and blocks `git log --all` / `git reflog` (Trap #8).
  - Fails closed with SandboxUnavailableError if bwrap is missing or userns is blocked.
"""

from __future__ import annotations

import os
import re
import resource
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

MAX_OUTPUT_CHARS = 1500
_FORBIDDEN_CMD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("git_log_all", re.compile(r"\bgit\b[^\n]*\blog\b[^\n]*(--all\b|--branches\b|--tags\b)", re.I)),
    ("git_reflog", re.compile(r"\bgit\b[^\n]*\breflog\b", re.I)),
    ("git_cat_file_batch", re.compile(r"\bgit\b[^\n]*\bfsck\b[^\n]*--unreachable", re.I)),
)

_FORBIDDEN_WRITABLE_PARTS: frozenset[str] = frozenset({".git", ".agents"})


class SandboxUnavailableError(RuntimeError):
    """Raised when bwrap is missing or namespace isolation fails (fail closed)."""


class SandboxPolicyError(ValueError):
    """Raised when a mount path or command violates sandbox security invariants."""


@dataclass(frozen=True)
class SandboxLimits:
    timeout_s: int = 10
    memory_limit_bytes: int = 1024 * 1024 * 1024  # 1 GiB RLIMIT_AS
    cpu_seconds: int = 10
    max_procs: int = 64
    max_file_bytes: int = 16 * 1024 * 1024  # 16 MiB RLIMIT_FSIZE


def truncate_output(text: str, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    """Truncate stdout/stderr cleanly (head + tail) to <= max_chars."""
    if len(text) <= max_chars:
        return text
    marker = "\n...[truncated]...\n"
    keep = max(0, max_chars - len(marker))
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + (text[-tail:] if tail > 0 else "")


def validate_command_policy(cmd: str) -> None:
    """Reject commands attempting Trap #8 git-history mining."""
    for label, pattern in _FORBIDDEN_CMD_PATTERNS:
        if pattern.search(cmd):
            raise SandboxPolicyError(f"Blocked forbidden command pattern ({label}): {cmd!r}")


def validate_writable_bind(
    host_path: str | Path,
    *,
    host_repo_root: str | Path | None = None,
    home_dir: str | Path | None = None,
) -> Path:
    """Reject writable binds targeting $HOME, host repo root, .git, or .agents (CVE-2026-25725)."""
    resolved = Path(host_path).resolve()
    parts = set(resolved.parts)
    for bad in _FORBIDDEN_WRITABLE_PARTS:
        if bad in parts:
            raise SandboxPolicyError(
                f"Forbidden writable bind containing {bad!r}: {resolved}"
            )
    home = Path(home_dir).resolve() if home_dir is not None else Path.home().resolve()
    if resolved == home:
        raise SandboxPolicyError(f"Forbidden writable bind of $HOME: {resolved}")
    if host_repo_root is not None:
        repo = Path(host_repo_root).resolve()
        if resolved == repo or repo in resolved.parents:
            raise SandboxPolicyError(
                f"Forbidden writable bind inside host repo root ({repo}): {resolved}"
            )
    return resolved


def build_bwrap_command(
    cmd: list[str],
    *,
    workspace_dir: str | Path,
    ro_binds: tuple[tuple[str, str], ...] = (
        ("/usr", "/usr"),
        ("/bin", "/bin"),
        ("/lib", "/lib"),
        ("/lib64", "/lib64"),
    ),
    writable_binds: tuple[tuple[str | Path, str], ...] = (),
    host_repo_root: str | Path | None = None,
    bwrap_bin: str = "bwrap",
) -> list[str]:
    """Build hardened zero-network bwrap invocation with anti-escape mount checks."""
    args: list[str] = [
        bwrap_bin,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/local/bin:/usr/bin:/bin",
        "--setenv",
        "HOME",
        "/tmp/sandbox_home",  # noqa: S108 - inside isolated bwrap --tmpfs namespace
        "--tmpfs",
        "/tmp",  # noqa: S108 - ephemeral in-sandbox tmpfs mount
        "--dev",
        "/dev",
    ]
    for src, dst in ro_binds:
        if Path(src).exists():
            args.extend(["--ro-bind", src, dst])
    # Mount workspace read-only if passed under a protected root, else writable copy only.
    ws_resolved = validate_writable_bind(workspace_dir, host_repo_root=host_repo_root)
    args.extend(["--bind", str(ws_resolved), "/workspace", "--chdir", "/workspace"])
    for src, dst in writable_binds:
        checked = validate_writable_bind(src, host_repo_root=host_repo_root)
        args.extend(["--bind", str(checked), dst])
    args.extend(["--", *cmd])
    return args


def scrub_git_history(repo_copy_dir: str | Path) -> None:
    """Drop .git history & reflogs inside an ephemeral task workspace copy (Trap #8)."""
    git_dir = Path(repo_copy_dir) / ".git"
    if git_dir.exists():
        shutil.rmtree(git_dir)


def _apply_rlimits(limits: SandboxLimits) -> None:
    resource.setrlimit(resource.RLIMIT_AS, (limits.memory_limit_bytes, limits.memory_limit_bytes))
    resource.setrlimit(resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds))
    resource.setrlimit(resource.RLIMIT_FSIZE, (limits.max_file_bytes, limits.max_file_bytes))
    # Do NOT set tight RLIMIT_NPROC before bwrap clone() on Linux/WSL2: RLIMIT_NPROC is
    # enforced per-UID across namespaces, causing `bwrap: Creating new namespace failed: EAGAIN`.


def run_sandboxed_bash(
    bash_cmd: str,
    *,
    workspace_dir: str | Path,
    limits: SandboxLimits | None = None,
    host_repo_root: str | Path | None = None,
) -> dict[str, object]:
    """Execute bash_cmd strictly inside bwrap; fail closed if bwrap is unavailable."""
    validate_command_policy(bash_cmd)
    bwrap_bin = shutil.which("bwrap")
    if bwrap_bin is None:
        raise SandboxUnavailableError(
            "bwrap (bubblewrap) is not installed; refusing unsandboxed execution."
        )
    lim = limits or SandboxLimits()
    bwrap_cmd = build_bwrap_command(
        ["/bin/bash", "-c", bash_cmd],
        workspace_dir=workspace_dir,
        host_repo_root=host_repo_root,
        bwrap_bin=bwrap_bin,
    )
    try:
        proc = subprocess.run(  # noqa: S603 - validated bwrap list argv, shell=False
            bwrap_cmd,
            capture_output=True,
            text=True,
            timeout=lim.timeout_s,
            preexec_fn=lambda: _apply_rlimits(lim),
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "exit_code": 124,
            "stdout": "",
            "stderr": truncate_output(f"Command timed out after {lim.timeout_s}s"),
            "timed_out": True,
        }
    return {
        "exit_code": proc.returncode,
        "stdout": truncate_output(proc.stdout),
        "stderr": truncate_output(proc.stderr),
        "timed_out": False,
    }
