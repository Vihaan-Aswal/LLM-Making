"""CPU unit tests for M02 uint16 sharding, doc-causal masking, and resumable 2K->8K loader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts.modal_shard_m02 import run_sharding_core
from src.data.loader import (
    CurriculumConfig,
    CurriculumDataLoader,
    build_doc_causal_mask,
    compute_doc_pos_targets,
    iter_micro_batches,
)
from src.data.shards import (
    UINT16_DTYPE,
    compute_stage1_token_budget,
    verify_disjoint_splits,
    verify_frozen_tokenizer,
    write_pool_shards,
)
from src.data.tokenizer import EOS_TOKEN_ID

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"


@pytest.fixture(scope="module")
def tokenizer():
    return verify_frozen_tokenizer(TOKENIZER_PATH)


@pytest.mark.cpu
def test_stage1_token_budget_exact() -> None:
    b = compute_stage1_token_budget()
    assert b["total_steps"] == 9537
    assert b["phase1_tokens"] == 7629 * 262_144
    assert b["phase2_tokens"] == 477 * 262_144
    assert b["phase3_tokens"] == 1431 * 262_144
    assert b["total_train_tokens"] == 9537 * 262_144 == 2_500_067_328
    assert b["phase3_fineweb_tokens"] + b["phase3_anneal_tokens"] == b["phase3_tokens"]

    mix_cfg = yaml.safe_load((REPO_ROOT / "configs" / "data_mix.yaml").read_text())
    assert mix_cfg["pools"]["fineweb_train"]["target_tokens"] > b["total_fineweb_demand"]
    anneal_total = sum(
        mix_cfg["pools"][k]["target_tokens"]
        for k in ("anneal_math", "anneal_synth", "anneal_code")
    )
    assert anneal_total > b["phase3_anneal_tokens"]
    assert mix_cfg["pools"]["fineweb_val"]["target_tokens"] == 25_000_000


@pytest.mark.cpu
def test_uint16_roundtrip_eos_idempotent_resume_and_disjoint(tokenizer, tmp_path: Path) -> None:
    docs = [f"Document {i}: hello world 123456\n" for i in range(40)]
    manifest = write_pool_shards(
        pool_name="fineweb_train",
        doc_iterator=iter(docs),
        tokenizer=tokenizer,
        out_root=tmp_path,
        target_tokens=200,
        tokens_per_shard=90,
        repo_id="test/repo",
        revision="deadbeef",
        license_id="ODC-By-1.0",
        source_parquets=["train_000.parquet"],
    )
    assert manifest["total_tokens"] >= 200
    assert len(manifest["shards"]) >= 2

    # Round-trip uint16 and verify every document ends with <|eos|> (2).
    all_ids = np.concatenate(
        [
            np.fromfile(tmp_path / "fineweb_train" / rec["filename"], dtype=UINT16_DTYPE)
            for rec in manifest["shards"]
        ]
    )
    assert all_ids.dtype == UINT16_DTYPE
    assert all_ids.size == manifest["total_tokens"]
    assert int(all_ids[-1]) == EOS_TOKEN_ID
    assert int((all_ids == EOS_TOKEN_ID).sum()) == manifest["total_docs"]

    # Idempotent skip: re-running with the same target_tokens keeps exact same shards.
    before_shas = [s["sha256"] for s in manifest["shards"]]
    manifest_again = write_pool_shards(
        pool_name="fineweb_train",
        doc_iterator=iter([]),  # empty iterator proves zero rewriting
        tokenizer=tokenizer,
        out_root=tmp_path,
        target_tokens=200,
        tokens_per_shard=90,
        repo_id="test/repo",
        revision="deadbeef",
        license_id="ODC-By-1.0",
        source_parquets=["train_000.parquet"],
    )
    assert [s["sha256"] for s in manifest_again["shards"]] == before_shas

    # Disjoint check passes on different shards, raises on overlap.
    val_ok = {"source_parquets": ["val_013.parquet"], "shards": []}
    assert verify_disjoint_splits(manifest, val_ok)["disjoint"] is True

    val_bad = {"source_parquets": ["train_000.parquet"], "shards": []}
    with pytest.raises(ValueError, match="overlap"):
        verify_disjoint_splits(manifest, val_bad)


@pytest.mark.cpu
def test_partial_resume_zero_duplicates_bit_identical(tokenizer, tmp_path: Path) -> None:
    docs = [f"Doc {i}: testing zero-duplicate R_D=0 resume {i * 17}\n" for i in range(120)]

    # Single-pass reference up to 450 tokens
    ref_root = tmp_path / "ref"
    ref_manifest = write_pool_shards(
        pool_name="fineweb_train",
        doc_iterator=iter(docs),
        tokenizer=tokenizer,
        out_root=ref_root,
        target_tokens=450,
        tokens_per_shard=100,
        repo_id="test/repo",
        revision="deadbeef",
        license_id="ODC-By-1.0",
        source_parquets=["train_000.parquet"],
        encode_batch_size=8,
    )
    ref_ids = np.concatenate(
        [
            np.fromfile(ref_root / "fineweb_train" / rec["filename"], dtype=UINT16_DTYPE)
            for rec in ref_manifest["shards"]
        ]
    )

    # Split pass: write first >=200 tokens, then resume from the exact same iterator to 450 tokens
    res_root = tmp_path / "res"
    part1 = write_pool_shards(
        pool_name="fineweb_train",
        doc_iterator=iter(docs),
        tokenizer=tokenizer,
        out_root=res_root,
        target_tokens=200,
        tokens_per_shard=100,
        repo_id="test/repo",
        revision="deadbeef",
        license_id="ODC-By-1.0",
        source_parquets=["train_000.parquet"],
        encode_batch_size=8,
    )
    assert part1["total_tokens"] < ref_manifest["total_tokens"]

    part2 = write_pool_shards(
        pool_name="fineweb_train",
        doc_iterator=iter(docs),
        tokenizer=tokenizer,
        out_root=res_root,
        target_tokens=450,
        tokens_per_shard=100,
        repo_id="test/repo",
        revision="deadbeef",
        license_id="ODC-By-1.0",
        source_parquets=["train_000.parquet"],
        encode_batch_size=8,
    )
    res_ids = np.concatenate(
        [
            np.fromfile(res_root / "fineweb_train" / rec["filename"], dtype=UINT16_DTYPE)
            for rec in part2["shards"]
        ]
    )

    assert part2["total_docs"] == ref_manifest["total_docs"]
    assert part2["total_tokens"] == ref_manifest["total_tokens"]
    assert np.array_equal(res_ids, ref_ids)


@pytest.mark.cpu
def test_doc_pos_targets_and_zero_cross_eos_attention() -> None:
    # Two packed documents separated by EOS=2:
    # doc0: [10, 11, 12, 2] | doc1: [20, 21, 2] | doc2: [30, 31]
    raw = torch.tensor([[10, 11, 12, 2, 20, 21, 2, 30, 31, 32]], dtype=torch.int64)
    input_ids, targets, doc_ids, pos_ids = compute_doc_pos_targets(raw, eos_token_id=2)

    assert doc_ids[0].tolist() == [0, 0, 0, 0, 1, 1, 1, 2, 2]
    assert pos_ids[0].tolist() == [0, 1, 2, 3, 0, 1, 2, 0, 1]
    # Token right before <|eos|> predicts <|eos|> (2); <|eos|> itself is masked (-100).
    assert targets[0, 2].item() == 2
    assert targets[0, 3].item() == -100
    assert targets[0, 5].item() == 2
    assert targets[0, 6].item() == -100
    assert targets[0, 8].item() == 32

    # Check exact boolean mask properties.
    mask = build_doc_causal_mask(doc_ids)  # [1, 1, T, T]
    assert mask.shape == (1, 1, 9, 9)
    for q in range(9):
        for k in range(9):
            expected = (k <= q) and (doc_ids[0, q].item() == doc_ids[0, k].item())
            assert bool(mask[0, 0, q, k].item()) is expected

    # Perturbing doc0 tokens produces exact 0.0 change on doc1/doc2 attention outputs.
    torch.manual_seed(0)
    x = torch.randn(1, 1, 9, 8, dtype=torch.float32)
    x_pert = x.clone()
    x_pert[:, :, :4, :] += 100.0  # corrupt doc0 completely

    def attn(t: torch.Tensor) -> torch.Tensor:
        scores = (t @ t.transpose(-2, -1)) / (8.0**0.5)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return weights @ t

    out_ref = attn(x)
    out_pert = attn(x_pert)
    assert torch.equal(out_ref[:, :, 4:, :], out_pert[:, :, 4:, :])


def _make_mini_shards(root: Path, tokenizer, tokens_per_pool: int = 800) -> None:
    for name in ("fineweb_train", "anneal_math", "anneal_synth", "anneal_code"):
        docs = (f"[{name}] sample doc {i}: x = {i} * 2 # code\n" for i in range(500))
        write_pool_shards(
            pool_name=name,
            doc_iterator=docs,
            tokenizer=tokenizer,
            out_root=root,
            target_tokens=tokens_per_pool,
            tokens_per_shard=200,
            repo_id=f"test/{name}",
            revision="abc",
            license_id="MIT",
            source_parquets=[f"{name}_0.parquet"],
        )


@pytest.mark.cpu
def test_phase_boundaries_cooldown_ratio_and_bit_identical_resume(
    tokenizer, tmp_path: Path
) -> None:
    # Scaled schedule: batch_tokens = 32 -> (B=4, T=8) short, (B=2, T=16) long
    # Phase 1: [0, 4), Phase 2: [4, 6), Phase 3: [6, 10)
    _make_mini_shards(tmp_path, tokenizer, tokens_per_pool=600)
    cfg = CurriculumConfig(
        batch_tokens=32,
        t_short=8,
        b_short=4,
        t_long=16,
        b_long=2,
        phase1_steps=4,
        phase2_steps=2,
        phase3_steps=4,
        cooldown_fineweb_ratio=0.55,
        seed=123,
    )

    loader = CurriculumDataLoader(tmp_path, cfg)
    shapes = []
    cooldown_fw = 0
    cooldown_total = 0

    # Checkpoints saved at boundaries 3->4, 5->6, and inside Phase 3 (7->8)
    ckpts: dict[int, tuple[dict, dict]] = {}
    for step in range(cfg.total_steps):
        if step in (2, 4, 6, 8):
            ckpts[step] = (loader.state_dict(), {})
        batch = loader.next_batch()
        assert batch["step"] == step
        shapes.append((batch["phase"], tuple(batch["input_ids"].shape)))
        if batch["phase"] == 3:
            cooldown_fw += sum(1 for p in batch["pool_names"] if p == "fineweb_train")
            cooldown_total += len(batch["pool_names"])
        if step in ckpts:
            ckpts[step] = (ckpts[step][0], batch)

    assert shapes == [
        (1, (4, 8)),
        (1, (4, 8)),
        (1, (4, 8)),
        (1, (4, 8)),
        (2, (2, 16)),
        (2, (2, 16)),
        (3, (4, 8)),
        (3, (2, 16)),
        (3, (4, 8)),
        (3, (2, 16)),
    ]
    # Exact rounded pool split: 2*(2/4) + 2*(1/2) = 6/12 = 0.50 (close to 0.55 on small B=2/4)
    assert cooldown_fw / cooldown_total == pytest.approx(0.50, abs=0.10)

    # Bit-identical resume across Phase 1, Phase 2, and Phase 3 boundaries.
    for step, (saved_state, expected_batch) in ckpts.items():
        fresh = CurriculumDataLoader(tmp_path, cfg)
        fresh.load_state_dict(saved_state)
        replayed = fresh.next_batch()
        assert replayed["step"] == step
        assert replayed["pool_names"] == expected_batch["pool_names"]
        for key in ("input_ids", "targets", "doc_ids", "pos_ids"):
            assert torch.equal(replayed[key], expected_batch[key])

    # Verify micro-batch slicing preserves full step batch.
    mbs = list(iter_micro_batches(ckpts[2][1], micro_batch_size=2))
    assert len(mbs) == 2
    assert torch.equal(
        torch.cat([m["input_ids"] for m in mbs], dim=0),
        ckpts[2][1]["input_ids"],
    )


@pytest.mark.cpu
def test_pool_exhaustion_raises_eof_no_repeat(tokenizer, tmp_path: Path) -> None:
    _make_mini_shards(tmp_path, tokenizer, tokens_per_pool=50)
    cfg = CurriculumConfig(
        batch_tokens=32,
        t_short=8,
        b_short=4,
        t_long=16,
        b_long=2,
        phase1_steps=4,
        phase2_steps=0,
        phase3_steps=0,
    )
    loader = CurriculumDataLoader(tmp_path, cfg)
    loader.next_batch()  # consumes 32 tokens
    with pytest.raises(EOFError, match="R_D=0"):
        loader.next_batch()  # needs 33 more, only ~18-40 left -> must raise EOFError


@pytest.mark.cpu
def test_modal_shard_local_dry_run_integration(tmp_path: Path) -> None:
    splits_cfg = yaml.safe_load((REPO_ROOT / "configs" / "data_splits.yaml").read_text())
    mix_cfg = yaml.safe_load((REPO_ROOT / "configs" / "data_mix.yaml").read_text())
    summary = run_sharding_core(
        out_root=tmp_path,
        tokenizer_path=TOKENIZER_PATH,
        splits_cfg=splits_cfg,
        mix_cfg=mix_cfg,
        local_dry_run=True,
        dry_run_tokens_per_pool=1200,
    )
    assert summary["local_dry_run"] is True
    assert summary["disjoint_check"]["disjoint"] is True
    assert set(summary["pools"].keys()) == {
        "fineweb_train",
        "fineweb_val",
        "anneal_math",
        "anneal_synth",
        "anneal_code",
    }
    assert json.loads((tmp_path / "manifest.json").read_text())["disjoint_check"]["disjoint"]

    cfg = CurriculumConfig(
        batch_tokens=64,
        t_short=16,
        b_short=4,
        t_long=32,
        b_long=2,
        phase1_steps=2,
        phase2_steps=1,
        phase3_steps=2,
    )
    loader = CurriculumDataLoader(tmp_path, cfg)
    batch = loader.next_batch()
    assert tuple(batch["input_ids"].shape) == (4, 16)
