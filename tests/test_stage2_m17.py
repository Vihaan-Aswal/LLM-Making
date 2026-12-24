"""Unit tests for Stage 2 M17 scaffolding (skills, chat template, bwrap sandbox)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from jinja2 import Environment

from src.stage2.sandbox import (
    MAX_OUTPUT_CHARS,
    SandboxPolicyError,
    SandboxUnavailableError,
    build_bwrap_command,
    run_sandboxed_bash,
    scrub_git_history,
    truncate_output,
    validate_command_policy,
    validate_writable_bind,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = REPO_ROOT / "skills"
TEMPLATE_PATH = REPO_ROOT / "eval" / "chat_template.jinja"

EXPECTED_SKILLS = (
    "python-debug",
    "git-recovery",
    "bash-posix",
    "sql-perf",
    "regex-safe",
    "docker-cli",
    "abstain-clarify",
)


@pytest.mark.cpu
def test_skills_index_and_card_token_budget() -> None:
    index_text = (SKILLS_DIR / "INDEX.md").read_text(encoding="utf-8")
    # Conservative char/3.5 upper bound ensuring index stays compact (~150 tok).
    assert len(index_text) <= 900
    for name in EXPECTED_SKILLS:
        assert f"`{name}`" in index_text
        card = SKILLS_DIR / name / "SKILL.md"
        assert card.is_file(), f"Missing skill card: {card}"
        body = card.read_text(encoding="utf-8")
        # Each card must stay <= 300 tokens (conservative proxy: <= 200 words).
        assert len(body.split()) <= 200, f"Skill card too long: {name}"


@pytest.mark.cpu
def test_chat_template_rendering_and_loss_mask_isolation() -> None:
    env = Environment(autoescape=False)
    tmpl = env.from_string(TEMPLATE_PATH.read_text(encoding="utf-8"))
    messages = [
        {"role": "system", "content": "Be exact."},
        {"role": "user", "content": "Run pytest."},
        {
            "role": "assistant",
            "content": "Checking tests.",
            "tool_calls": [{"name": "bash", "args": {"cmd": "pytest -q"}}],
        },
        {"role": "tool_response", "content": "1 passed"},
        {"role": "assistant", "content": "All green."},
    ]
    rendered = tmpl.render(messages=messages, add_generation_prompt=False)
    for tag in ("<|system|>", "<|user|>", "<|assistant|>", "<|tool_call|>", "<|tool_response|>"):
        assert tag in rendered

    # Compute span-level loss mask: 1 strictly on <|assistant|> ... <|eot|> spans.
    def _build_char_mask(text: str) -> list[int]:
        mask = [0] * len(text)
        pos = 0
        while True:
            start = text.find("<|assistant|>\n", pos)
            if start == -1:
                break
            body_start = start + len("<|assistant|>\n")
            end = text.find("<|eot|>", body_start)
            assert end != -1
            for i in range(body_start, end + len("<|eot|>")):
                mask[i] = 1
            pos = end + len("<|eot|>")
        return mask

    mask = _build_char_mask(rendered)
    for non_asst in ("Be exact.", "Run pytest.", "1 passed"):
        idx = rendered.index(non_asst)
        assert all(m == 0 for m in mask[idx : idx + len(non_asst)])
    for asst in ("Checking tests.", "All green.", "<|tool_call|>"):
        idx = rendered.index(asst)
        assert all(m == 1 for m in mask[idx : idx + len(asst)])


@pytest.mark.cpu
def test_bwrap_command_construction_and_security_guards(tmp_path: Path) -> None:
    ws = tmp_path / "task_ws"
    ws.mkdir()
    cmd = build_bwrap_command(
        ["/bin/bash", "-c", "echo ok"], workspace_dir=ws, host_repo_root=REPO_ROOT
    )
    assert "--unshare-all" in cmd
    assert "--share-net" not in cmd
    assert "--die-with-parent" in cmd
    assert "--new-session" in cmd
    assert "--clearenv" in cmd
    assert "--ro-bind" in cmd
    assert "--tmpfs" in cmd
    assert "--dev" in cmd
    assert "/dev" in cmd

    # Anti-escape writable bind rejections (CVE-2026-25725).
    for bad in (REPO_ROOT, REPO_ROOT / "src", Path.home(), tmp_path / ".git", tmp_path / ".agents"):
        with pytest.raises(SandboxPolicyError):
            validate_writable_bind(bad, host_repo_root=REPO_ROOT, home_dir=Path.home())

    # Trap #8 command policy rejections (including git -C / --git-dir bypasses).
    for bad_cmd in (
        "git log --all -p",
        "git log --branches",
        "git reflog show",
        "git -C . log --all",
        "git --git-dir=/tmp/g reflog",
        "git --git-dir=/tmp/g fsck --unreachable",
    ):
        with pytest.raises(SandboxPolicyError):
            validate_command_policy(bad_cmd)
    validate_command_policy("pytest -q tests/")

    # .git history scrub removes .git cleanly from ephemeral copy.
    fake_git = ws / ".git"
    fake_git.mkdir()
    (fake_git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    scrub_git_history(ws)
    assert not fake_git.exists()

    # Output truncation <= MAX_OUTPUT_CHARS.
    long_out = "A" * 1000 + "B" * 2000 + "C" * 1000
    trunc = truncate_output(long_out)
    assert len(trunc) <= MAX_OUTPUT_CHARS
    assert "truncated" in trunc

    # Fail-closed when bwrap is missing; live isolation check when installed.
    if shutil.which("bwrap") is None:
        with pytest.raises(SandboxUnavailableError):
            run_sandboxed_bash("echo hi", workspace_dir=ws, host_repo_root=REPO_ROOT)
    else:
        res = run_sandboxed_bash(
            "echo hi 2>/dev/null && echo LIVE_BWRAP_OK && test ! -e /workspace/.git",
            workspace_dir=ws,
            host_repo_root=REPO_ROOT,
        )
        assert res["exit_code"] == 0, f"bwrap failed: {res}"
        assert "LIVE_BWRAP_OK" in str(res["stdout"])
