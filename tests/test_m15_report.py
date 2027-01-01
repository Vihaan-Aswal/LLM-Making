"""Fast unit test for the idempotent M15 report & plot pipeline (Wave 2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.build_m15_report import build_report

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.cpu
def test_build_m15_report_outputs_all_five_arms(tmp_path: Path) -> None:
    logs_dir = REPO_ROOT / "logs"
    out_dir = tmp_path / "m15"
    outputs = build_report(logs_dir, out_dir)
    names = {p.name for p in outputs}

    expected = {
        "fig1_lr_bowls_adr010_adr011.png",
        "fig1_lr_bowls_adr010_adr011.svg",
        "fig2_training_curves.png",
        "fig2_training_curves.svg",
        "fig3_m13_popqa_bars.png",
        "fig3_m13_popqa_bars.svg",
        "fig4_sv_rank_vs_m12_quant.png",
        "fig4_sv_rank_vs_m12_quant.svg",
        "tables.md",
        "tables.tex",
    }
    assert expected.issubset(names)
    for p in outputs:
        assert p.stat().st_size > 0, f"Empty output artifact: {p.name}"

    md_text = (out_dir / "tables.md").read_text(encoding="utf-8")
    tex_text = (out_dir / "tables.tex").read_text(encoding="utf-8")
    for arm_name in (
        "Arm 0 (Dense AdamW)",
        "Arm 1 (Dense Polar5)",
        "Arm 2 (2+4×3+2 Loop-μP)",
        "Arm 3 (Dense+Engram)",
        "Arm 4 (2+4×3+2 Hero)",
    ):
        assert arm_name in md_text
    for table_hdr in ("Table 1", "Table 2", "Table 3", "Table 4"):
        assert table_hdr in md_text
        assert table_hdr in tex_text
    assert "PENDING_MONTH_2" not in md_text
    assert "PENDING\\_MONTH\\_2" not in tex_text
    assert "n/a" not in md_text
    assert "n/a" not in tex_text
    assert "\\textasciitilde{}\\$8.55" in tex_text
    assert "\\~$" not in tex_text

    # Re-running is idempotent (identical table bytes).
    build_report(logs_dir, out_dir)
    assert (out_dir / "tables.md").read_text(encoding="utf-8") == md_text
    assert (out_dir / "tables.tex").read_text(encoding="utf-8") == tex_text


@pytest.mark.cpu
def test_build_m15_report_pending_fallback(tmp_path: Path) -> None:
    import json

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "arm0_dense_adamw_summary.json").write_text(
        json.dumps({"ema_val_bpb": 0.96, "est_usd": 8.55}), encoding="utf-8"
    )
    out_dir = tmp_path / "m15_pending"
    build_report(logs_dir, out_dir)
    md_text = (out_dir / "tables.md").read_text(encoding="utf-8")
    tex_text = (out_dir / "tables.tex").read_text(encoding="utf-8")
    assert "PENDING_MONTH_2" in md_text
    assert "PENDING\\_MONTH\\_2" in tex_text


@pytest.mark.cpu
def test_build_m15_report_merges_per_arm_json(tmp_path: Path) -> None:
    import json

    from scripts.build_m15_report import _merge_eval_jsons

    ev = tmp_path / "eval"
    ev.mkdir()
    (ev / "m13_arm0_vs_arm1.json").write_text(
        json.dumps({"arm0_dense_adamw": {"ok": 1}}), encoding="utf-8"
    )
    (ev / "m13_arm3_dense_engram.json").write_text(
        json.dumps({"arm_label": "arm3_dense_engram", "ok": 3}), encoding="utf-8"
    )
    (ev / "m12_arm2.json").write_text(
        json.dumps({"arms": {"arm2_loop_lpt": {"ok": 2}}}), encoding="utf-8"
    )
    m13_merged = _merge_eval_jsons(ev, "m13_*.json")
    assert set(m13_merged.keys()) == {"arm0_dense_adamw", "arm3_dense_engram"}
    m12_merged = _merge_eval_jsons(ev, "m12_*.json")
    assert set(m12_merged.keys()) == {"arm2_loop_lpt"}
