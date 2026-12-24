"""Fast unit test for the idempotent M15 report & plot pipeline (Wave 2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.build_m15_report import build_report

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.cpu
def test_build_m15_report_outputs_and_pending_slots(tmp_path: Path) -> None:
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
    assert "Arm 0 (Dense AdamW)" in md_text
    assert "Arm 1 (Dense Polar5)" in md_text
    assert "PENDING_MONTH_2" in md_text
    assert "PENDING\\_MONTH\\_2" in tex_text

    # Re-running is idempotent (identical table bytes).
    build_report(logs_dir, out_dir)
    assert (out_dir / "tables.md").read_text(encoding="utf-8") == md_text
    assert (out_dir / "tables.tex").read_text(encoding="utf-8") == tex_text
