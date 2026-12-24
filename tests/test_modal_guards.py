"""CPU unit tests and AST static audit for Modal cost guardrails (Layer 3)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.train.modal_guards import (
    BudgetExceededError,
    CostWatchdog,
    estimate_all_in_rate_per_sec,
    modal_safe_kwargs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.cpu
def test_rate_math_matches_dec_2026_baselines() -> None:
    rtx_hr = estimate_all_in_rate_per_sec(gpu="RTX_PRO_6000", cpu=4, memory_mib=32768) * 3600
    assert rtx_hr == pytest.approx(3.835584, rel=1e-4)

    cpu_hr = estimate_all_in_rate_per_sec(gpu=None, cpu=8, memory_mib=16384) * 3600
    assert cpu_hr == pytest.approx(0.505152, rel=1e-4)

    h100_hr = estimate_all_in_rate_per_sec(gpu="H100", cpu=4, memory_mib=32768) * 3600
    assert h100_hr == pytest.approx(4.735584, rel=1e-4)

    # Alias and override support
    alias_rate = estimate_all_in_rate_per_sec(gpu="rtx-pro-6000", cpu=4, memory_mib=32768)
    canon_rate = estimate_all_in_rate_per_sec(gpu="RTX_PRO_6000", cpu=4, memory_mib=32768)
    assert alias_rate == pytest.approx(canon_rate)
    custom = estimate_all_in_rate_per_sec(
        gpu="RTX_PRO_6000", cpu=4, memory_mib=32768, rate_overrides={"RTX_PRO_6000": 0.001}
    )
    assert custom > estimate_all_in_rate_per_sec(gpu="RTX_PRO_6000", cpu=4, memory_mib=32768)

    with pytest.raises(ValueError, match="Unknown Modal GPU tier"):
        estimate_all_in_rate_per_sec(gpu="B999")


@pytest.mark.cpu
def test_modal_safe_kwargs_valid_and_rejections() -> None:
    ok = modal_safe_kwargs(gpu=None, cpu=8, memory=16384, timeout=1200)
    assert ok["max_containers"] == 1
    assert ok["min_containers"] == 0
    assert ok["scaledown_window"] == 5
    assert ok["timeout"] == 1200
    assert ok["retries"] == 0
    assert "gpu" not in ok

    with_gpu = modal_safe_kwargs(gpu="RTX_PRO_6000", cpu=4, memory=32768, timeout=3600)
    assert with_gpu["gpu"] == "RTX_PRO_6000"

    with pytest.raises(ValueError, match="max_containers"):
        modal_safe_kwargs(timeout=60, max_containers=2)
    with pytest.raises(ValueError, match="min_containers"):
        modal_safe_kwargs(timeout=60, min_containers=1)
    with pytest.raises(ValueError, match="scaledown_window"):
        modal_safe_kwargs(timeout=60, scaledown_window=1)
    with pytest.raises(ValueError, match="scaledown_window"):
        modal_safe_kwargs(timeout=60, scaledown_window=61)
    with pytest.raises(ValueError, match="timeout"):
        modal_safe_kwargs(timeout=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timeout"):
        modal_safe_kwargs(timeout=0)
    with pytest.raises(ValueError, match="timeout"):
        modal_safe_kwargs(timeout=9001)
    with pytest.raises(ValueError, match="retries"):
        modal_safe_kwargs(timeout=60, retries=1)
    ok_retry = modal_safe_kwargs(
        timeout=60, retries=1, allow_retries_reason="spot preemption test"
    )
    assert ok_retry["retries"] == 1
    with pytest.raises(ValueError, match="nonpreemptible"):
        modal_safe_kwargs(timeout=60, nonpreemptible=True)
    with pytest.raises(ValueError, match="region"):
        modal_safe_kwargs(timeout=60, region="us-east-1")


@pytest.mark.cpu
def test_cost_watchdog_trips_once_via_fake_clock() -> None:
    now = [100.0]
    trips: list[tuple[float, float]] = []

    def fake_clock() -> float:
        return now[0]

    def on_trip(elapsed_s: float, est_usd: float) -> None:
        trips.append((elapsed_s, est_usd))

    wd = CostWatchdog(
        max_job_usd=1.00,
        rate_per_sec=0.01,
        trip_fraction=0.90,
        clock=fake_clock,
        on_trip=on_trip,
    )
    assert wd.check() == pytest.approx(0.0)
    now[0] = 189.0  # $0.89 < $0.90
    assert wd.check() == pytest.approx(0.89)
    assert trips == []

    now[0] = 190.0  # $0.90 == trip threshold
    with pytest.raises(BudgetExceededError):
        wd.check()
    assert len(trips) == 1
    assert trips[0][0] == pytest.approx(90.0)
    assert trips[0][1] == pytest.approx(0.90)

    # Calling check() again raises without double-invoking on_trip.
    now[0] = 200.0
    with pytest.raises(BudgetExceededError):
        wd.check()
    assert len(trips) == 1


@pytest.mark.cpu
def test_ast_static_audit_no_banned_modal_patterns() -> None:
    scan_files = sorted(
        list((REPO_ROOT / "src").rglob("*.py")) + list((REPO_ROOT / "scripts").rglob("*.py"))
    )
    assert len(scan_files) >= 4

    banned_urls = ("modal.run/v1", "api.modal.com/v1", "modal.com/endpoints")

    for path in scan_files:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        rel = path.relative_to(REPO_ROOT)

        for url in banned_urls:
            assert url not in text.lower(), f"Banned Modal API URL {url!r} in {rel}"

        for node in ast.walk(tree):
            # Ban modal.Sandbox references
            if isinstance(node, ast.Attribute) and node.attr == "Sandbox":
                if isinstance(node.value, ast.Name) and node.value.id == "modal":
                    raise AssertionError(f"Banned modal.Sandbox usage in {rel}:{node.lineno}")

            # Ban nonpreemptible=True and region=... in calls (skip modal_guards definition/tests)
            if isinstance(node, ast.Call):
                func_name = ""
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr

                if func_name != "modal_safe_kwargs":
                    for kw in node.keywords:
                        if kw.arg == "nonpreemptible" and isinstance(kw.value, ast.Constant):
                            if kw.value.value is True:
                                raise AssertionError(
                                    f"Banned nonpreemptible=True in {rel}:{node.lineno}"
                                )
                        if kw.arg == "region":
                            raise AssertionError(f"Banned region= pinning in {rel}:{node.lineno}")

            # Ensure @app.function(...) passes **modal_safe_kwargs(...)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if (
                        isinstance(dec, ast.Call)
                        and isinstance(dec.func, ast.Attribute)
                        and dec.func.attr == "function"
                        and isinstance(dec.func.value, ast.Name)
                        and dec.func.value.id == "app"
                    ):
                        uses_guard = any(
                            kw.arg is None
                            and isinstance(kw.value, ast.Call)
                            and isinstance(kw.value.func, ast.Name)
                            and kw.value.func.id == "modal_safe_kwargs"
                            for kw in dec.keywords
                        )
                        assert uses_guard, (
                            f"@app.function in {rel}:{node.lineno} must unpack "
                            "**modal_safe_kwargs(...)"
                        )


@pytest.mark.cpu
def test_modal_scripts_packaging_imports_audit() -> None:
    """Ensure every scripts/modal_*.py only imports stdlib, modal, src.*, or image deps."""
    import sys

    assert (REPO_ROOT / "src" / "train" / "modal_common.py").is_file()
    common_src = (REPO_ROOT / "src" / "train" / "modal_common.py").read_text(encoding="utf-8")
    for required_mount in ('remote_path="/app/src"', 'remote_path="/app/configs"',
                           'remote_path="/app/artifacts/tokenizer/tokenizer.json"'):
        assert required_mount in common_src, f"Missing image mount {required_mount}"

    gpu_image_pkgs = {"torch", "numpy", "yaml", "tokenizers"}
    cpu_image_pkgs = {"numpy", "pyarrow", "yaml", "tokenizers", "huggingface_hub"}
    base_allowed = set(sys.stdlib_module_names) | {"modal", "__future__", "src"}

    modal_scripts = sorted((REPO_ROOT / "scripts").glob("modal_*.py"))
    assert len(modal_scripts) >= 4

    for path in modal_scripts:
        if path.name == "modal_common.py":
            continue
        allowed = base_allowed | (
            cpu_image_pkgs if path.name == "modal_shard_m02.py" else gpu_image_pkgs
        )
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top in allowed, (
                        f"Unpackaged import {alias.name!r} in {path.name}:{node.lineno}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.module is None:
                    continue
                top = node.module.split(".", 1)[0]
                assert top in allowed, (
                    f"Unpackaged import {node.module!r} in {path.name}:{node.lineno}"
                )
