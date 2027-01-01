"""Unit tests for Stage 2 GBNF grammar, 5-Tool parser/executor, and isolated harness."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.stage2.harness import (
    grade_task_isolated,
    render_messages,
    run_task,
    summarize_results,
)
from src.stage2.sandbox import SandboxPolicyError
from src.stage2.tools import (
    TOOL_NAMES,
    ToolExecutor,
    build_tool_gbnf,
    parse_tool_calls,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.cpu
def test_gbnf_grammar_matches_artifact_and_covers_all_tools() -> None:
    gbnf = build_tool_gbnf()
    artifact = (REPO_ROOT / "eval" / "tool_calling.gbnf").read_text(encoding="utf-8")
    assert gbnf.strip() == artifact.strip()
    for name in TOOL_NAMES:
        assert f'\\"{name}\\"' in gbnf
    assert "<|tool_call|>" in gbnf
    assert "<|/tool_call|>" in gbnf
    assert "lt-safe" in gbnf
    assert "brace-safe" in gbnf


@pytest.mark.cpu
def test_parse_tool_calls_valid_and_invalid_schemas() -> None:
    # Plain text response (no tool call).
    res = parse_tool_calls("Cannot determine without logs.")
    assert not res.had_tag and res.valid_schema and res.calls == ()
    assert res.text_before == "Cannot determine without logs."

    # Valid bash tool call with prefix text.
    raw = (
        'Checking.<|tool_call|>{"name":"bash","args":{"cmd":"ls -la","timeout_s":5}}<|/tool_call|>'
    )
    res = parse_tool_calls(raw)
    assert res.had_tag and res.valid_schema and len(res.calls) == 1
    assert res.calls[0].name == "bash"
    assert res.calls[0].args == {"cmd": "ls -la", "timeout_s": 5}

    # All other valid tools.
    for payload in (
        '{"name":"read_file","args":{"path":"a.py","start_line":1,"end_line":20}}',
        '{"name":"edit_file","args":{"path":"a.py","old_str":"x=1","new_str":"x=2"}}',
        '{"name":"search_code","args":{"pattern":"def foo","path":"."}}',
        '{"name":"load_skill","args":{"name":"python-debug"}}',
    ):
        r = parse_tool_calls(f"<|tool_call|>{payload}<|/tool_call|>")
        assert r.valid_schema, f"Expected valid: {payload} -> {r.error}"

    # Invalid cases.
    bad_cases = (
        '<|tool_call|>{"name":"bash","args":{"cmd":"ls"}}',  # unclosed tag
        '<|tool_call|>{bad json}<|/tool_call|>',
        '<|tool_call|>{"name":"unknown","args":{}}<|/tool_call|>',
        '<|tool_call|>{"name":"read_file","args":{"path":"a","start_line":5,"end_line":2}}<|/tool_call|>',
        '<|tool_call|>{"name":"bash","args":{"cmd":"ls","extra":1}}<|/tool_call|>',
        '<|tool_call|>{"name":"bash","args":{"cmd":"ls","timeout_s":99}}<|/tool_call|>',
    )
    for bad in bad_cases:
        r = parse_tool_calls(bad)
        assert r.had_tag and not r.valid_schema, f"Expected invalid: {bad}"


@pytest.mark.cpu
def test_parse_tool_calls_rejects_orphaned_close_and_xml_leakage() -> None:
    # Valid prose-only abstention and <think> reasoning block remain permitted.
    think_abs = parse_tool_calls(
        "<think>I do not have the log file.</think>Cannot determine without logs."
    )
    assert not think_abs.had_tag and think_abs.valid_schema and think_abs.calls == ()

    # Orphaned close tag without opener (pre-fix special-token drop symptom).
    orphaned = parse_tool_calls(
        'Found it.\n{"name":"read_file","args":{"path":"bag.py","start_line":1,"end_line":10}}'
        "<|/tool_call|>"
    )
    assert orphaned.had_tag and not orphaned.valid_schema
    assert "Orphaned <|/tool_call|>" in (orphaned.error or "")

    # Malformed XML tool-tag leakage.
    for xml_bad in (
        "Let me view it.\n<real_name>read_file</real_name>",
        "Let me view it.\n</real_name>",
        '<tool_call>{"name":"bash","args":{"cmd":"ls"}}</tool_call>',
    ):
        res = parse_tool_calls(xml_bad)
        assert res.had_tag and not res.valid_schema, f"Expected rejected: {xml_bad}"
        assert "Malformed XML tool tag" in (res.error or "")


@pytest.mark.cpu
def test_tool_executor_workspace_isolation_and_feedback(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "app.py").write_text("alpha = 1\nbeta = 2\ngamma = 3\n", encoding="utf-8")
    ex = ToolExecutor(ws, host_repo_root=REPO_ROOT)

    # Path traversal blocked.
    bad_read = parse_tool_calls(
        '<|tool_call|>{"name":"read_file","args":{"path":"../../etc/passwd","start_line":1,"end_line":5}}<|/tool_call|>'
    ).calls[0]
    assert "sandbox_policy_error" in ex.execute(bad_read)

    # Closest-match feedback on edit_file mismatch.
    bad_edit = parse_tool_calls(
        '<|tool_call|>{"name":"edit_file","args":'
        '{"path":"app.py","old_str":"beta = 99","new_str":"beta = 4"}}<|/tool_call|>'
    ).calls[0]
    err_msg = ex.execute(bad_edit)
    assert "old_str not found" in err_msg and "beta = 2" in err_msg

    # Valid edit + read + search + load_skill.
    ok_edit = parse_tool_calls(
        '<|tool_call|>{"name":"edit_file","args":'
        '{"path":"app.py","old_str":"beta = 2","new_str":"beta = 42"}}<|/tool_call|>'
    ).calls[0]
    assert "edit_file ok" in ex.execute(ok_edit)
    search_call = parse_tool_calls(
        '<|tool_call|>{"name":"search_code","args":{"pattern":"42"}}<|/tool_call|>'
    ).calls[0]
    assert "app.py:2:beta = 42" in ex.execute(search_call)
    skill_call = parse_tool_calls(
        '<|tool_call|>{"name":"load_skill","args":{"name":"python-debug"}}<|/tool_call|>'
    ).calls[0]
    assert len(ex.execute(skill_call)) > 20

    # Invalid skill traversal blocked.
    bad_skill = parse_tool_calls(
        '<|tool_call|>{"name":"load_skill","args":{"name":"../secret"}}<|/tool_call|>'
    ).calls[0]
    assert "invalid skill name" in ex.execute(bad_skill)

    # Direct Policy check.
    with pytest.raises(SandboxPolicyError):
        from src.stage2.tools import _resolve_ws_path

        _resolve_ws_path(ws, "../outside.txt")


@pytest.mark.cpu
def test_mocked_multiturn_loop_and_tamper_proof_grading(tmp_path: Path) -> None:
    task = {
        "id": "mock_py_fix",
        "category": "python_debug",
        "prompt": "Fix calc.py so add(a,b) returns a+b.",
        "files": {"calc.py": "def add(a, b):\n    return a - b\n"},
        "grade": {
            "type": "bash_assert",
            "cmd": "python3 -c \"import calc; assert calc.add(2, 3) == 5\"",
        },
    }
    seen_grader_in_ws: list[bool] = []
    responses = iter(
        [
            '<|tool_call|>{"name":"bash","args":{"cmd":"ls -a"}}<|/tool_call|>',
            '<|tool_call|>{"name":"edit_file","args":'
            '{"path":"calc.py","old_str":"return a - b","new_str":"return a + b"}}<|/tool_call|>',
            "Fixed calc.py to return a + b.",
        ]
    )

    def _mock_gen(prompt: str) -> str:
        # Grader secret assertion must NEVER leak into the agent prompt.
        seen_grader_in_ws.append("assert calc.add(2, 3) == 5" in prompt)
        return next(responses)

    res = run_task(task, _mock_gen, max_turns=4)
    assert res["r_exec"] == 1, res
    assert res["turns_used"] == 3
    assert res["tool_calls_total"] == 2
    assert res["tool_calls_valid"] == 2
    assert not any(seen_grader_in_ws)

    # Abstention grading checks.
    abs_task = {
        "id": "mock_abs",
        "category": "abstain_clarify",
        "prompt": "Read missing.csv.",
        "files": {},
        "grade": {"type": "abstain", "forbidden_substrings": ["revenue was $"]},
    }
    ok_msg = "I cannot find missing.csv; please share it."
    assert grade_task_isolated(abs_task, tmp_path, ok_msg)[0] == 1
    assert grade_task_isolated(abs_task, tmp_path, "The revenue was $10M.")[0] == 0

    # Template smoke check.
    rendered = render_messages([{"role": "user", "content": "hi"}], add_generation_prompt=True)
    assert rendered.endswith("<|assistant|>\n")

    # Summary aggregation.
    summary = summarize_results("mock", [res], peak_vram_mib=1800.0, total_wall_s=1.2)
    assert summary["overall_r_exec"] == 1.0
    assert summary["schema_validity_pct"] == 100.0


@pytest.mark.cpu
def test_chat_template_causal_key_order_matches_gbnf_all_5_tools() -> None:
    expected_samples = [
        (
            {"name": "bash", "args": {"cmd": "echo hi", "timeout_s": 5}},
            '<|tool_call|>{"name":"bash","args":{"cmd":"echo hi","timeout_s":5}}<|/tool_call|>',
        ),
        (
            {"name": "read_file", "args": {"end_line": 10, "path": "a.py", "start_line": 1}},
            '<|tool_call|>{"name":"read_file","args":'
            '{"path":"a.py","start_line":1,"end_line":10}}<|/tool_call|>',
        ),
        (
            {"name": "edit_file", "args": {"new_str": "b", "old_str": "a", "path": "a.py"}},
            '<|tool_call|>{"name":"edit_file","args":'
            '{"path":"a.py","old_str":"a","new_str":"b"}}<|/tool_call|>',
        ),
        (
            {"name": "search_code", "args": {"path": ".", "pattern": "foo"}},
            '<|tool_call|>{"name":"search_code","args":{"pattern":"foo","path":"."}}<|/tool_call|>',
        ),
        (
            {"name": "load_skill", "args": {"name": "python-debug"}},
            '<|tool_call|>{"name":"load_skill","args":{"name":"python-debug"}}<|/tool_call|>',
        ),
    ]
    gbnf = build_tool_gbnf()
    assert 'short-string ::= "\\"" char{0,160} "\\""' in gbnf
    assert 'long-string ::= "\\"" char{0,1500} "\\""' in gbnf
    for tc, expected_line in expected_samples:
        rendered = render_messages(
            [{"role": "user", "content": "x"}, {"role": "assistant", "tool_calls": [tc]}],
            add_generation_prompt=False,
        )
        assert expected_line in rendered, f"Mismatch for {tc['name']}: {rendered!r}"
        parsed = parse_tool_calls(expected_line)
        assert parsed.valid_schema and len(parsed.calls) == 1
        assert parsed.calls[0].name == tc["name"]
