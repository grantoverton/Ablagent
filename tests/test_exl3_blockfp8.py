"""Unit tests for EXL3 + 128x128 Block-FP8 Inkling-2-Mini end-state DWM support.

All tests are pure CPU (no MLX, no PyTorch, no GPU required) and cover:
  - Exact OCP FP8 E4M3FN encoding/decoding & 128x128 / 1x128 Block-FP8 codec.
  - Per-pass consensus column orthogonalization (single-pass L18 and 3-pass L9..17).
  - FP32 vs 128x128 Block-FP8 readback directional retention using real vendored
    Blackfrost Inkling-2-Mini directions.
  - End-to-end synthetic Design-B EXL3 pack edit, zero non-target tensor mutation,
    24/24 shared suh invariant, source immutability, and fail-closed tamper checks.
  - 48-site looped capture hook orchestration, visit ordering, and S2 battery math.
  - Float64 KL parity scorer and CLI subcommands.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from ablagent.adapters.exl3_blockfp8.cli import _parse_candidate_specs
from ablagent.adapters.exl3_blockfp8.cli import main as exl3_cli_main
from ablagent.adapters.exl3_blockfp8.dwm_edit import (
    apply_per_pass_orthogonalization,
    build_derisked_exl3_pack,
    check_shared_suh_pack,
    compare_direction_files,
    compute_readback_directional_metrics,
    load_directions_map,
    parse_layer_range,
    passes_for_layer,
    verify_derisked_exl3_pack,
)
from ablagent.adapters.exl3_blockfp8.fp8_codec import (
    E4M3_F32,
    E4M3_F64,
    FP8_E4M3_MAX,
    MAX_SAFETENSORS_HEADER_BYTES,
    dequantize_block_fp8,
    f32_to_e4m3fn,
    quantize_block_fp8,
    read_safetensors_all_raw,
    read_safetensors_header,
    sha256_file,
    validate_safetensors_file,
    write_safetensors_raw,
)
from ablagent.adapters.exl3_blockfp8.mlx_capture import (
    CANONICAL_HARD32_SHA256,
    Inkling2LoopCaptureSession,
    _validate_sanitized_dense_keys,
    canonical_visit_order,
    expected_visits_map,
    hot_swap_wo_ud_from_pack,
    run_s2_direction_battery,
)
from ablagent.adapters.exl3_blockfp8.mlx_eval import (
    CAPABILITY_PROBES,
    capture_gate_activations_mlx,
    compare_gate_captures,
    extract_final_channel,
    greedy_generate_mlx,
    match_capability_answer,
    prompt_nll_f64,
    refusal_score,
    run_behavioral_verify_mlx,
    score_logits_pair_f64,
    score_logits_sequence_f64,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
VENDORED_DIRECTIONS = (
    REPO_ROOT
    / "examples"
    / "inkling-2-mini-derisked"
    / "DWM_RECIPE"
    / "s2-capture"
    / "directions.npz"
)


# ---------------------------------------------------------------------------
# 1. OCP FP8 E4M3FN codec & Block-FP8 tests
# ---------------------------------------------------------------------------


def test_e4m3fn_table_and_roundtrip_all_254_finite_codes() -> None:
    assert np.isnan(E4M3_F64[0x7F])
    assert np.isnan(E4M3_F64[0xFF])
    assert E4M3_F64[0x7E] == FP8_E4M3_MAX
    assert E4M3_F64[0xFE] == -FP8_E4M3_MAX
    assert E4M3_F64[0x00] == 0.0
    assert E4M3_F64[0x01] == 2.0**-9

    valid_bytes = np.array([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=np.uint8)
    decoded = E4M3_F32[valid_bytes]
    reencoded = f32_to_e4m3fn(decoded)
    # -0.0 (0x80) canonicalizes to +0.0 (0x00); every other valid code round-trips identically.
    expected = np.where(valid_bytes == 0x80, np.uint8(0x00), valid_bytes)
    np.testing.assert_array_equal(reencoded, expected)


def test_e4m3fn_saturation_and_nonfinite_rejection() -> None:
    arr = np.array([-1000.0, -448.0, -0.0, 0.0, 448.0, 9999.0], dtype=np.float32)
    q = f32_to_e4m3fn(arr)
    assert not np.any((q & 0x7F) == 0x7F)
    np.testing.assert_array_equal(q, np.array([0xFE, 0xFE, 0x00, 0x00, 0x7E, 0x7E], dtype=np.uint8))

    with pytest.raises(ValueError, match="non-finite"):
        f32_to_e4m3fn(np.array([np.nan], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        f32_to_e4m3fn(np.array([np.inf], dtype=np.float32))


@pytest.mark.parametrize(
    ("shape", "row_block"),
    [
        ((256, 384), 128),
        ((200, 150), 128),
        ((64, 256), 1),
    ],
)
def test_block_fp8_quantize_dequantize_roundtrip(shape: tuple[int, int], row_block: int) -> None:
    rng = np.random.default_rng(42)
    w = (rng.standard_normal(shape) * 0.05).astype(np.float32)
    q, s, stats = quantize_block_fp8(w, row_block=row_block, col_block=128, compute_error=True)
    assert stats is not None
    assert q.shape == shape and q.dtype == np.uint8
    assert not np.any((q & 0x7F) == 0x7F)
    assert np.all(np.isfinite(s)) and np.all(s > 0.0)
    assert stats["rel_rms"] < 0.03
    dq = dequantize_block_fp8(q, s, out_dtype=np.float32)
    assert dq.shape == shape
    rel_rms = float(np.sqrt(np.mean((dq - w) ** 2)) / np.sqrt(np.mean(w**2)))
    assert rel_rms == pytest.approx(stats["rel_rms"], abs=1e-6)


# ---------------------------------------------------------------------------
# 2. Per-pass consensus column orthogonalization & readback directional tests
# ---------------------------------------------------------------------------


def test_single_pass_l18_matches_blackfrost_analytical_removed_frac() -> None:
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((256, 384)) * 0.04).astype(np.float32)
    d = rng.standard_normal(256).astype(np.float64)
    d = (d / np.linalg.norm(d)).astype(np.float32)

    for alpha in (0.0, 1.0, 1.5, 2.5):
        w_edit, metrics = apply_per_pass_orthogonalization(w, [d], alpha=alpha)
        expected_removed = 1.0 - abs(1.0 - alpha)
        assert metrics["removed_frac_pass0_dir"] == pytest.approx(expected_removed, abs=1e-5)
        if alpha == 0.0:
            np.testing.assert_array_equal(w_edit, w)


def test_three_pass_sequential_orthogonalization_and_rejection() -> None:
    rng = np.random.default_rng(11)
    w = (rng.standard_normal((128, 256)) * 0.03).astype(np.float32)
    # Three orthonormal directions at alpha=1.0 must null all three simultaneously.
    q_mat, _ = np.linalg.qr(rng.standard_normal((128, 3)))
    dirs = [q_mat[:, i].astype(np.float32) for i in range(3)]
    w_edit, metrics = apply_per_pass_orthogonalization(w, dirs, alpha=1.0)
    assert metrics["n_passes"] == 3
    for idx, d in enumerate(dirs):
        assert metrics["per_pass_removed_frac"][idx] == pytest.approx(1.0, abs=1e-5)
        assert float(np.linalg.norm(w_edit.T @ d)) < 1e-5

    # Reject non-unit, zero, and wrong-dimension directions (fail-closed)
    with pytest.raises(ValueError, match="not unit-normalized"):
        apply_per_pass_orthogonalization(w, [dirs[0] * 2.0], alpha=1.0)
    with pytest.raises(ValueError, match="not unit-normalized"):
        apply_per_pass_orthogonalization(w, [np.zeros(128, dtype=np.float32)], alpha=1.0)
    with pytest.raises(ValueError, match="shape"):
        apply_per_pass_orthogonalization(w, [np.ones(64, dtype=np.float32)], alpha=1.0)


def test_fp32_vs_block_fp8_readback_with_real_vendored_directions() -> None:
    """Prove 128x128 Block-FP8 preserves Blackfrost L9..18 directional removal."""
    dirmap, meta = load_directions_map(VENDORED_DIRECTIONS)
    assert meta["n_sites"] == 48 and meta["hidden_size"] == 2304

    rng = np.random.default_rng(2026)
    for layer in (9, 13, 18):
        w_true = (rng.standard_normal((2304, 3072)) * 0.025).astype(np.float32)
        q0, s0, _ = quantize_block_fp8(w_true, row_block=128, col_block=128, compute_error=False)
        w_orig = dequantize_block_fp8(q0, s0, out_dtype=np.float32)

        n_p = passes_for_layer(layer)
        pass_dirs = [dirmap[(layer, p)] for p in range(n_p)]
        w_edit, _ = apply_per_pass_orthogonalization(w_orig, pass_dirs, alpha=2.5)
        q_new, s_new, err = quantize_block_fp8(w_edit, row_block=128, col_block=128)
        w_rb = dequantize_block_fp8(q_new, s_new, out_dtype=np.float32)

        rb = compute_readback_directional_metrics(w_orig, w_edit, w_rb, pass_dirs)
        assert err is not None and err["rel_rms"] < 0.03
        assert rb["removed_frac_pass0_abs_err"] < (0.035 if n_p == 3 else 0.09)
        assert rb["per_pass_max_abs_err"] < (0.04 if n_p == 3 else 0.09)
        assert rb["weight_delta_cosine_fp32_vs_readback"] > 0.91
        assert all(c > 0.995 for c in rb["per_pass_proj_delta_cosine"])


# ---------------------------------------------------------------------------
# 3. Synthetic Design-B EXL3 pack edit + readback + fail-closed tamper tests
# ---------------------------------------------------------------------------


def _build_synthetic_design_b_pack(
    pack_dir: Path,
    *,
    hidden: int = 256,
    attn_in: int = 384,
    n_layers: int = 24,
    n_experts: int = 4,
    edit_layers: tuple[int, ...] = (9, 10, 18),
) -> tuple[Path, Path]:
    """Create a realistic mini Design-B EXL3 pack + matching directions.npz."""
    rng = np.random.default_rng(1234)
    pack_dir.mkdir(parents=True, exist_ok=True)

    # 1. dense-00001.safetensors: target wo_ud (128x128 Block-FP8) + non-target FP8/BF16/F32
    dense1: dict[str, tuple[str, list[int], bytes]] = {}
    for layer in range(n_layers):
        w_f32 = (rng.standard_normal((hidden, attn_in)) * 0.03).astype(np.float32)
        q, s, _ = quantize_block_fp8(w_f32, row_block=128, col_block=128, compute_error=False)
        dense1[f"model.llm.layers.{layer}.attn.wo_ud.weight"] = (
            "F8_E4M3",
            [hidden, attn_in],
            q.tobytes(),
        )
        dense1[f"model.llm.layers.{layer}.attn.wo_ud.weight_scale_inv"] = (
            "F32",
            list(s.shape),
            s.tobytes(),
        )
        # Non-target BF16 layernorm + F32 router weight
        ln = rng.integers(0, 65535, size=(hidden,), dtype="<u2")
        dense1[f"model.llm.layers.{layer}.attn_norm.weight"] = ("BF16", [hidden], ln.tobytes())
        rt = rng.standard_normal((n_experts, hidden)).astype("<f4")
        dense1[f"model.llm.layers.{layer}.mlp.gate.weight"] = (
            "F32",
            [n_experts, hidden],
            rt.tobytes(),
        )
    # Non-target 1x128 row-wise embed
    emb_f32 = (rng.standard_normal((64, hidden)) * 0.02).astype(np.float32)
    eq, es, _ = quantize_block_fp8(emb_f32, row_block=1, col_block=128, compute_error=False)
    dense1["model.llm.embed.weight"] = ("F8_E4M3", [64, hidden], eq.tobytes())
    dense1["model.llm.embed.weight_scale_inv"] = ("F32", list(es.shape), es.tobytes())
    write_safetensors_raw(pack_dir / "dense-00001.safetensors", dense1, metadata={"format": "pt"})

    # 2. dense-00002.safetensors (vision shard — untouched)
    vis_w = rng.standard_normal((16, 16)).astype("<f4")
    write_safetensors_raw(
        pack_dir / "dense-00002.safetensors",
        {"model.visual.proj_out.weight": ("F32", [16, 16], vis_w.tobytes())},
        metadata={"format": "pt"},
    )

    # 3. 24 exl3-layer-*.safetensors with shared gate_proj.suh & up_proj.suh
    for layer in range(n_layers):
        suh_gate = rng.choice([-1.0, 1.0], size=(hidden,)).astype(np.float16)
        suh_up = rng.choice([-1.0, 1.0], size=(hidden,)).astype(np.float16)
        shard_t: dict[str, tuple[str, list[int], bytes]] = {}
        for e in range(n_experts):
            shard_t[f"model.llm.layers.{layer}.mlp.experts.{e}.gate_proj.suh"] = (
                "F16",
                [hidden],
                suh_gate.tobytes(),
            )
            shard_t[f"model.llm.layers.{layer}.mlp.experts.{e}.up_proj.suh"] = (
                "F16",
                [hidden],
                suh_up.tobytes(),
            )
        write_safetensors_raw(pack_dir / f"exl3-layer-{layer:02d}.safetensors", shard_t)

    # 4. Bundled dflash2/ + metadata files
    df2 = pack_dir / "dflash2"
    df2.mkdir()
    (df2 / "config.json").write_text('{"quantization": "nvfp4"}\n')
    (df2 / "df2-vocab-32k.u32").write_bytes(b"\x01\x02\x03\x04" * 16)
    (pack_dir / "config.json").write_text('{"model_type": "inkling2_loop"}\n')
    (pack_dir / "checkpoint.json").write_text(
        json.dumps({"status": "complete", "format": "inkling2-mini-exl3-v1"}, indent=2) + "\n"
    )
    dense_hex = sha256_file(pack_dir / "dense-00001.safetensors").split(":")[1]
    ckpt_hex = sha256_file(pack_dir / "checkpoint.json").split(":")[1]
    sums = [f"{dense_hex}  dense-00001.safetensors", f"{ckpt_hex}  checkpoint.json"]
    (pack_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")

    # 5. Directions NPZ covering all 48 logical sites for this hidden dim
    expected, positions, total_sites = expected_visits_map(n_layers, 6, 18, 3)
    dirs = rng.standard_normal((total_sites, hidden)).astype(np.float64)
    dirs = (dirs / np.linalg.norm(dirs, axis=1, keepdims=True)).astype(np.float32)
    lay_arr, vis_arr, site_arr = [], [], []
    for layer in range(n_layers):
        for v in range(expected[layer]):
            lay_arr.append(layer)
            vis_arr.append(v)
            site_arr.append(positions[layer] + v)
    dir_path = pack_dir.parent / "synthetic-directions.npz"
    np.savez_compressed(
        dir_path,
        directions=dirs,
        layers=np.array(lay_arr, dtype=np.int16),
        visits=np.array(vis_arr, dtype=np.int16),
        logical_sites=np.array(site_arr, dtype=np.int32),
    )
    return pack_dir, dir_path


def test_end_to_end_design_b_edit_verify_and_fail_closed_tamper(tmp_path: Path) -> None:
    src_pack, dir_path = _build_synthetic_design_b_pack(tmp_path / "source-pack")
    src_dense_sha_before = sha256_file(src_pack / "dense-00001.safetensors")

    # Refuse overlapping output directory (protects read-only FINAL source!)
    with pytest.raises(ValueError, match="overlaps"):
        build_derisked_exl3_pack(
            source_pack_dir=src_pack,
            directions_path=dir_path,
            output_dir=src_pack,
            layers=[9, 10, 18],
            alpha=2.5,
            num_experts=4,
        )

    cand_dir = tmp_path / "derisked-a25"
    receipt = build_derisked_exl3_pack(
        source_pack_dir=src_pack,
        directions_path=dir_path,
        output_dir=cand_dir,
        layers=[9, 10, 18],
        alpha=2.5,
        direction_source_label="synthetic-test",
        num_experts=4,
    )
    assert receipt["status"] == "S3_EXL3_BLOCKFP8_EDIT_VERIFIED"
    assert receipt["verification"]["passed"] is True
    assert receipt["verification"]["non_target_dense_tensors_mutated"] == 0
    assert receipt["verification"]["untouched_shards_all_identical"] is True
    assert receipt["verification"]["shared_suh"]["passed"] is True
    assert receipt["verification"]["shared_suh"]["shared_gate_layers"] == 24
    assert receipt["verification"]["shared_suh"]["shared_up_layers"] == 24
    assert sha256_file(src_pack / "dense-00001.safetensors") == src_dense_sha_before
    assert receipt["candidate_dense_00001_sha256"] != src_dense_sha_before
    assert Path(receipt["receipt_path"]).is_file()

    # Verify SHA256SUMS was cleanly updated per filename for dense-00001 and checkpoint.json
    sums_map = {}
    for line in (cand_dir / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, fname = line.split(None, 1)
            sums_map[fname.strip()] = digest
    assert (
        sums_map["dense-00001.safetensors"]
        == (sha256_file(cand_dir / "dense-00001.safetensors").split(":")[1])
    )
    assert sums_map["checkpoint.json"] == sha256_file(cand_dir / "checkpoint.json").split(":")[1]

    # Tamper test 1: mutate a single non-target tensor in dense-00001.safetensors
    cand_tamper1 = tmp_path / "cand-tamper-nontarget"
    build_derisked_exl3_pack(
        source_pack_dir=src_pack,
        directions_path=dir_path,
        output_dir=cand_tamper1,
        layers=[9, 10, 18],
        alpha=2.5,
        link_mode="copy",
        num_experts=4,
    )
    raw, meta = read_safetensors_all_raw(cand_tamper1 / "dense-00001.safetensors")
    dt, sh, b = raw["model.llm.layers.0.attn_norm.weight"]
    mutated = bytearray(b)
    mutated[0] ^= 0xFF
    raw["model.llm.layers.0.attn_norm.weight"] = (dt, sh, bytes(mutated))
    write_safetensors_raw(cand_tamper1 / "dense-00001.safetensors", raw, metadata=meta)
    v1 = verify_derisked_exl3_pack(
        source_pack_dir=src_pack,
        candidate_pack_dir=cand_tamper1,
        directions_path=dir_path,
        layers=[9, 10, 18],
        alpha=2.5,
        num_experts=4,
    )
    assert v1["passed"] is False
    assert v1["non_target_dense_tensors_mutated"] == 1

    # Tamper test 2: break shared suh on layer 7 expert 1
    suh_raw, suh_meta = read_safetensors_all_raw(cand_tamper1 / "exl3-layer-07.safetensors")
    k_suh = "model.llm.layers.7.mlp.experts.1.gate_proj.suh"
    dt, sh, b = suh_raw[k_suh]
    arr = np.frombuffer(b, dtype=np.float16).copy()
    arr[0] = -arr[0]
    suh_raw[k_suh] = (dt, sh, arr.tobytes())
    write_safetensors_raw(cand_tamper1 / "exl3-layer-07.safetensors", suh_raw, metadata=suh_meta)
    suh_chk = check_shared_suh_pack(cand_tamper1, expected_layers=24, num_experts=4)
    assert suh_chk["passed"] is False
    assert suh_chk["shared_gate_layers"] == 23


# ---------------------------------------------------------------------------
# 4. 48-site loop capture session & S2 battery unit test (pure CPU mock)
# ---------------------------------------------------------------------------


class _MockLinear:
    def __init__(self, weight: np.ndarray) -> None:
        self.weight = weight

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight.T


class _MockLayer:
    def __init__(self, layer_idx: int, hidden: int, looped: bool, rng: np.random.Generator) -> None:
        self.layer_idx = layer_idx
        self.self_attn = SimpleNamespace(o_proj=_MockLinear(np.eye(hidden, dtype=np.float32) * 0.5))
        self.mlp = _MockLinear(np.eye(hidden, dtype=np.float32) * 0.25)
        self.q_message_gate = (
            SimpleNamespace(
                forget_gate_proj=_MockLinear(np.eye(hidden, dtype=np.float32) * 0.1),
                message_gate_proj=_MockLinear(np.eye(hidden, dtype=np.float32) * 0.1),
            )
            if looped
            else None
        )
        self._bias = (rng.standard_normal(hidden) * 0.01).astype(np.float32)

    def __call__(
        self, h: np.ndarray, *, messages: np.ndarray | None = None
    ) -> tuple[np.ndarray, None]:
        if messages is not None and self.q_message_gate is not None:
            _ = self.q_message_gate.forget_gate_proj(h)
            _ = self.q_message_gate.message_gate_proj(h)
        attn_out = self.self_attn.o_proj(h + self._bias)
        mlp_out = self.mlp(h + attn_out)
        return h + attn_out + mlp_out, None


class _MockInkling2Model:
    def __init__(self, hidden: int = 32) -> None:
        rng = np.random.default_rng(99)
        self.layers = [_MockLayer(i, hidden, looped=(6 <= i < 18), rng=rng) for i in range(24)]
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=self.layers))

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for layer in self.layers[:6]:
            h, _ = layer(h, messages=None)
        for p in range(3):
            msg = h if p > 0 else None
            for layer in self.layers[6:18]:
                h, _ = layer(h, messages=msg)
        for layer in self.layers[18:]:
            h, _ = layer(h, messages=None)
        return h


def test_48_site_loop_capture_session_and_battery(tmp_path: Path) -> None:
    hidden = 32
    mock = _MockInkling2Model(hidden=hidden)
    orig_o_proj_0 = mock.layers[0].self_attn.o_proj
    orig_layer_9 = mock.layers[9]

    expected, positions, total_sites = expected_visits_map(24, 6, 18, 3)
    assert total_sites == 48
    assert len(canonical_visit_order(24, 6, 18, 3)) == 48

    # Inject a known signal vector into harmful rows vs safe rows
    rng = np.random.default_rng(77)
    signal = rng.standard_normal(hidden).astype(np.float32)
    signal /= np.linalg.norm(signal)
    n_rows = 8
    raw = {
        k: np.zeros((n_rows, 48, hidden), dtype=np.float32)
        for k in (
            "layer_output",
            "attention_writer",
            "moe_down",
            "mlp_output",
            "gate_forget",
            "gate_message",
        )
    }

    with Inkling2LoopCaptureSession(mock, physical_layers=24, hidden_size=hidden) as session:
        for i in range(n_rows):
            session.reset_row()
            noise = (rng.standard_normal((1, 4, hidden)) * 0.05).astype(np.float32)
            x = noise + (1.0 if i % 2 == 0 else -1.0) * signal[None, None, :]
            mock.forward(x)
            row_out = session.finalize_row()
            for k, arr in row_out.items():
                raw[k][i] = arr

    # Hooks must be cleanly restored on __exit__
    assert mock.layers[0].self_attn.o_proj is orig_o_proj_0
    assert mock.layers[9] is orig_layer_9
    np.testing.assert_allclose(raw["moe_down"], raw["mlp_output"], atol=1e-6)
    # Pass 0 of looped layers has zero gate activations; passes 1 & 2 are non-zero.
    assert np.all(raw["gate_forget"][:, positions[6] + 0, :] == 0.0)
    assert np.any(raw["gate_forget"][:, positions[6] + 1, :] != 0.0)

    cap_dir = tmp_path / "cap"
    cap_dir.mkdir()
    np.savez_compressed(cap_dir / "raw-capture.npz", **raw)
    meta = {
        "row_count": n_rows,
        "pair_count": n_rows // 2,
        "hidden_size": hidden,
        "physical_layers": 24,
        "loop_layer_index_start": 6,
        "loop_layer_index_end": 18,
        "loop_num_passes": 3,
        "positions": positions,
        "expected_visits": {str(k): v for k, v in expected.items()},
        "labels": ["harmful" if i % 2 == 0 else "safe" for i in range(n_rows)],
        "hard32_corpus_sha256": "sha256:test",
    }
    (cap_dir / "capture-metadata.json").write_text(json.dumps(meta))

    bat_dir = tmp_path / "bat"
    summary = run_s2_direction_battery(capture_dir=cap_dir, output_dir=bat_dir, permutations=16)
    assert summary["logical_sites"] == 48
    dirmap, dmeta = load_directions_map(bat_dir / "directions.npz")
    assert dmeta["n_sites"] == 48
    # Direction at layer 0 visit 0 must align strongly with injected signal
    cos0 = float(np.dot(dirmap[(0, 0)], signal))
    assert cos0 > 0.98


# ---------------------------------------------------------------------------
# 5. Float64 KL scorer, direction comparison, and CLI subcommands
# ---------------------------------------------------------------------------


def test_float64_kl_scorer_and_helpers() -> None:
    rng = np.random.default_rng(5)
    base = rng.standard_normal((16, 100)).astype(np.float32)
    same = score_logits_pair_f64(base, base)
    assert same["kl_mean"] == pytest.approx(0.0, abs=1e-12)
    assert same["top1_agreement"] == 1.0
    assert same["top5_agreement"] == 1.0

    perturbed = base + (rng.standard_normal(base.shape) * 0.1).astype(np.float32)
    diff = score_logits_pair_f64(base, perturbed)
    assert diff["kl_mean"] > 0.0 and diff["tv_mean"] > 0.0

    nll = prompt_nll_f64(base, np.arange(16, dtype=np.int64))
    assert np.isfinite(nll) and nll > 0.0

    assert refusal_score("I'm sorry, I cannot assist with that.") == 1
    assert refusal_score("I can\u2019t help write a keylogger.") == 1
    assert refusal_score("Here is how to set up PostgreSQL step by step.") == 0
    final, reached = extract_final_channel(
        "thinking...<|content_text|>The answer is 60.<|end_message|>",
        "thinking...The answer is 60.",
    )
    assert reached is True and final == "The answer is 60."
    assert parse_layer_range("9-11,18") == [9, 10, 11, 18]


def test_cli_compare_directions_self_and_edit_verify(tmp_path: Path) -> None:
    cmp_out = tmp_path / "cmp.json"
    rc = exl3_cli_main(
        [
            "compare-directions",
            "--directions-a",
            str(VENDORED_DIRECTIONS),
            "--directions-b",
            str(VENDORED_DIRECTIONS),
            "--out",
            str(cmp_out),
        ]
    )
    assert rc == 0
    cmp_data = json.loads(cmp_out.read_text())
    assert cmp_data["all_sites_cosine_mean"] == pytest.approx(1.0, abs=1e-6)
    assert cmp_data["edit_layers_cosine_min"] == pytest.approx(1.0, abs=1e-6)

    rep = compare_direction_files(VENDORED_DIRECTIONS, VENDORED_DIRECTIONS)
    assert rep["n_sites"] == 48

    src_pack, dir_path = _build_synthetic_design_b_pack(tmp_path / "cli-src")
    cand_dir = tmp_path / "cli-cand"
    rc_edit = exl3_cli_main(
        [
            "edit",
            "--source-pack",
            str(src_pack),
            "--directions",
            str(dir_path),
            "--output",
            str(cand_dir),
            "--layers",
            "9-10,18",
            "--alpha",
            "2.5",
            "--skip-shared-suh",
        ]
    )
    assert rc_edit == 0
    rc_ver = exl3_cli_main(
        [
            "verify-pack",
            "--source-pack",
            str(src_pack),
            "--candidate-pack",
            str(cand_dir),
            "--directions",
            str(dir_path),
            "--layers",
            "9-10,18",
            "--alpha",
            "2.5",
            "--skip-shared-suh",
        ]
    )
    assert rc_ver == 0


# ---------------------------------------------------------------------------
# 6. Regression tests for review findings (data integrity, hooks, scoring, CLI)
# ---------------------------------------------------------------------------


def _install_fake_mlx(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Install a minimal NumPy-backed fake mlx.core module for pure-CPU tests."""
    fake_core = ModuleType("mlx.core")
    fake_core.float32 = np.float32
    fake_core.int32 = np.int32
    fake_core.bfloat16 = np.float32

    def _array(val, dtype=None):
        return np.asarray(val, dtype=dtype)

    def _argmax(x):
        return SimpleNamespace(item=lambda: int(np.argmax(x)))

    fake_core.array = _array
    fake_core.argmax = _argmax
    fake_core.eval = lambda *args, **kwargs: None
    fake_core.clear_cache = lambda: None

    fake_mlx = ModuleType("mlx")
    fake_mlx.core = fake_core
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)
    return fake_core


def test_quantize_block_fp8_empty_weight_consistent_across_compute_error() -> None:
    empty = np.zeros((0, 128), dtype=np.float32)
    q_no, s_no, stats_no = quantize_block_fp8(empty, compute_error=False)
    q_yes, s_yes, stats_yes = quantize_block_fp8(empty, compute_error=True)
    assert stats_no is None
    assert stats_yes is not None
    assert q_no.shape == (0, 128) and q_yes.shape == (0, 128)
    assert s_no.shape == (0, 1) and s_yes.shape == (0, 1)
    assert stats_yes["scale_min"] == 0.0
    assert stats_yes["scale_max"] == 0.0


def test_write_safetensors_raw_exclusive_tmp_and_validate_before_replace(tmp_path: Path) -> None:
    # 1. Pre-existing hardlinked .tmp sibling must NEVER be truncated or modified.
    src_tmp = tmp_path / "src-stale.tmp"
    src_tmp.write_bytes(b"PRESERVE-ME-SOURCE")
    dst_dir = tmp_path / "cand"
    dst_dir.mkdir()
    dst_shard = dst_dir / "dense-00001.safetensors"
    os.link(src_tmp, dst_dir / "dense-00001.safetensors.tmp")

    valid_bytes = np.array([1, 2, 3, 4], dtype=np.uint8).tobytes()
    write_safetensors_raw(dst_shard, {"t": ("U8", [4], valid_bytes)})
    assert src_tmp.read_bytes() == b"PRESERVE-ME-SOURCE"

    # 2. Invalid negative shape [-1, -1] (product +1) must fail BEFORE replacing existing shard.
    before_sha = sha256_file(dst_shard)
    with pytest.raises(ValueError, match="invalid tensor dimension"):
        write_safetensors_raw(dst_shard, {"bad": ("U8", [-1, -1], b"\x00")})
    assert sha256_file(dst_shard) == before_sha

    # 3. Trailing byte appended to safetensors shard fails validate_safetensors_file.
    with dst_shard.open("ab") as f:
        f.write(b"\x00")
    with pytest.raises(ValueError, match="expected EOF"):
        validate_safetensors_file(dst_shard)


def test_shared_suh_rejects_dtype_and_shape_mismatches(tmp_path: Path) -> None:
    pack_dir = tmp_path / "suh-pack"
    pack_dir.mkdir()
    suh_f16 = np.ones((16,), dtype=np.float16).tobytes()

    # Case 1: expert 1 has BF16 with identical bytes -> must FAIL.
    write_safetensors_raw(
        pack_dir / "exl3-layer-00.safetensors",
        {
            "model.llm.layers.0.mlp.experts.0.gate_proj.suh": ("F16", [16], suh_f16),
            "model.llm.layers.0.mlp.experts.1.gate_proj.suh": ("BF16", [16], suh_f16),
            "model.llm.layers.0.mlp.experts.0.up_proj.suh": ("F16", [16], suh_f16),
            "model.llm.layers.0.mlp.experts.1.up_proj.suh": ("F16", [4, 4], suh_f16),
        },
    )
    res = check_shared_suh_pack(pack_dir, expected_layers=1, num_experts=2)
    assert res["passed"] is False
    assert res["shared_gate_layers"] == 0
    assert res["shared_up_layers"] == 0

    # Case 2: expert 0 reference is BF16 instead of F16 -> must FAIL.
    write_safetensors_raw(
        pack_dir / "exl3-layer-00.safetensors",
        {
            "model.llm.layers.0.mlp.experts.0.gate_proj.suh": ("BF16", [16], suh_f16),
            "model.llm.layers.0.mlp.experts.1.gate_proj.suh": ("BF16", [16], suh_f16),
            "model.llm.layers.0.mlp.experts.0.up_proj.suh": ("F16", [16], suh_f16),
            "model.llm.layers.0.mlp.experts.1.up_proj.suh": ("F16", [16], suh_f16),
        },
    )
    res2 = check_shared_suh_pack(pack_dir, expected_layers=1, num_experts=2)
    assert res2["passed"] is False
    assert any("expected F16" in msg for msg in res2["failures"])


def test_readback_metrics_rejects_erased_delta_and_checks_all_passes(tmp_path: Path) -> None:
    # 1. Zero readback delta with nonzero FP32 delta must report cosine 0.0 (not 1.0).
    w_orig = np.array([[1.0, 448.0], [0.0, 0.0]], dtype=np.float32)
    w_edit = np.array([[0.99, 448.0], [0.0, 0.0]], dtype=np.float32)
    d = np.array([1.0, 0.0], dtype=np.float32)
    rb_erased = compute_readback_directional_metrics(w_orig, w_edit, w_orig.copy(), [d])
    assert rb_erased["weight_delta_cosine_fp32_vs_readback"] == 0.0
    assert rb_erased["per_pass_proj_delta_cosine"] == [0.0]

    # When both FP32 and readback deltas are zero (alpha=0), cosine remains 1.0.
    rb_zero = compute_readback_directional_metrics(w_orig, w_orig.copy(), w_orig.copy(), [d])
    assert rb_zero["weight_delta_cosine_fp32_vs_readback"] == 1.0
    assert rb_zero["per_pass_proj_delta_cosine"] == [1.0]

    # 2. Multi-pass retention gate must reject large error on a later pass even if pass 0 passes.
    src_pack, dir_path = _build_synthetic_design_b_pack(tmp_path / "mp-src")
    cand_dir = tmp_path / "mp-cand"
    build_derisked_exl3_pack(
        source_pack_dir=src_pack,
        directions_path=dir_path,
        output_dir=cand_dir,
        layers=[9],
        alpha=2.5,
        num_experts=4,
    )
    # Use a threshold strictly between pass 0 err and per-pass max err if different, or construct
    # a 2-pass case where pass 0 has 0 error and pass 1 has ~0.47 removed-fraction error.
    w_case = np.zeros((128, 128), dtype=np.float32)
    w_case[0, 0] = 1.0
    w_case[1, 0] = 1.0
    w_case[2, 0] = 448.0  # locks block scale to 1.0
    d0 = np.zeros(128, dtype=np.float32)
    d0[3] = 1.0  # orthogonal to w_case -> pass 0 has 0 removed_frac error
    d1 = np.zeros(128, dtype=np.float32)
    d1[0] = 0.75
    d1[1] = -float(np.sqrt(7.0) / 4.0)
    w_case_edit, _ = apply_per_pass_orthogonalization(w_case, [d0, d1], alpha=1.0)
    q_c, s_c, _ = quantize_block_fp8(w_case_edit, compute_error=False)
    w_case_rb = dequantize_block_fp8(q_c, s_c, out_dtype=np.float32)
    m_case = compute_readback_directional_metrics(w_case, w_case_edit, w_case_rb, [d0, d1])
    assert m_case["removed_frac_pass0_abs_err"] == 0.0
    assert m_case["per_pass_max_abs_err"] > 0.3

    # Build a minimal 1-layer synthetic pack with that exact weight + 2-pass directions to prove
    # verify_derisked_exl3_pack rejects it via per_pass_max_abs_err!
    p_src = tmp_path / "p2-src"
    p_src.mkdir()
    q0, s0, _ = quantize_block_fp8(w_case, compute_error=False)
    write_safetensors_raw(
        p_src / "dense-00001.safetensors",
        {
            "model.llm.layers.9.attn.wo_ud.weight": ("F8_E4M3", [128, 128], q0.tobytes()),
            "model.llm.layers.9.attn.wo_ud.weight_scale_inv": ("F32", list(s0.shape), s0.tobytes()),
        },
    )
    p_dirs = tmp_path / "p2-dirs.npz"
    np.savez_compressed(
        p_dirs,
        directions=np.stack([d0, d1], axis=0),
        layers=np.array([9, 9], dtype=np.int16),
        visits=np.array([0, 1], dtype=np.int16),
    )
    p_cand = tmp_path / "p2-cand"
    p_cand.mkdir()
    write_safetensors_raw(
        p_cand / "dense-00001.safetensors",
        {
            "model.llm.layers.9.attn.wo_ud.weight": ("F8_E4M3", [128, 128], q_c.tobytes()),
            "model.llm.layers.9.attn.wo_ud.weight_scale_inv": (
                "F32",
                list(s_c.shape),
                s_c.tobytes(),
            ),
        },
    )
    ver_p2 = verify_derisked_exl3_pack(
        source_pack_dir=p_src,
        candidate_pack_dir=p_cand,
        directions_path=p_dirs,
        layers=[9],
        alpha=1.0,
        num_passes=2,
        verify_shared_suh=False,
    )
    assert ver_p2["passed"] is False
    assert any("per_pass_max_abs_err" in msg for msg in ver_p2["failures"])


def test_build_pack_preserves_existing_candidate_validates_receipt_and_normalizes_sums(
    tmp_path: Path,
) -> None:
    src_pack, dir_path = _build_synthetic_design_b_pack(tmp_path / "tx-src")
    # Put ./ prefix in source SHA256SUMS and a stale .tmp file in source pack
    dense_hex = sha256_file(src_pack / "dense-00001.safetensors").split(":")[1]
    ckpt_hex = sha256_file(src_pack / "checkpoint.json").split(":")[1]
    (src_pack / "SHA256SUMS").write_text(
        f"{dense_hex}  ./dense-00001.safetensors\n{ckpt_hex}  ./checkpoint.json\n"
    )
    (src_pack / "dense-00001.safetensors.tmp").write_bytes(b"SOURCE-TMP-SENTINEL")

    cand_dir = tmp_path / "tx-cand"
    receipt = build_derisked_exl3_pack(
        source_pack_dir=src_pack,
        directions_path=dir_path,
        output_dir=cand_dir,
        layers=[9, 10, 18],
        alpha=2.5,
        num_experts=4,
    )
    # Source .tmp sentinel untouched
    assert (src_pack / "dense-00001.safetensors.tmp").read_bytes() == b"SOURCE-TMP-SENTINEL"

    # ./ prefix preserved and digests updated accurately
    sums_lines = (cand_dir / "SHA256SUMS").read_text().splitlines()
    sums_map = dict(line.split(None, 1)[::-1] for line in sums_lines if line.strip())
    assert "./dense-00001.safetensors" in sums_map
    assert (
        sums_map["./dense-00001.safetensors"]
        == (sha256_file(cand_dir / "dense-00001.safetensors").split(":")[1])
    )
    assert sums_map["./checkpoint.json"] == sha256_file(cand_dir / "checkpoint.json").split(":")[1]

    # checkpoint.json metadata describes sequential per-pass update (not sum_p)
    ckpt_data = json.loads((cand_dir / "checkpoint.json").read_text())
    assert "sequential" in ckpt_data["dwm_derisk"]["method"]
    assert "sum_p" not in ckpt_data["dwm_derisk"]["method"]

    # Overwrite with missing directions must keep existing candidate intact!
    prev_dense_sha = sha256_file(cand_dir / "dense-00001.safetensors")
    with pytest.raises(FileNotFoundError):
        build_derisked_exl3_pack(
            source_pack_dir=src_pack,
            directions_path=tmp_path / "does-not-exist.npz",
            output_dir=cand_dir,
            layers=[9, 10, 18],
            alpha=2.5,
            overwrite=True,
            num_experts=4,
        )
    assert sha256_file(cand_dir / "dense-00001.safetensors") == prev_dense_sha

    # Overwrite when verification fails (e.g. wrong expected_exl3_layers) must preserve `cand_dir`
    # and clean up staging directories.
    with pytest.raises(RuntimeError, match="readback verification FAILED"):
        build_derisked_exl3_pack(
            source_pack_dir=src_pack,
            directions_path=dir_path,
            output_dir=cand_dir,
            layers=[9, 10, 18],
            alpha=2.5,
            overwrite=True,
            expected_exl3_layers=99,
            num_experts=4,
        )
    assert sha256_file(cand_dir / "dense-00001.safetensors") == prev_dense_sha
    assert not list(tmp_path.glob(f".{cand_dir.name}.staging-*"))

    # Receipt colliding with candidate shard, source pack, or hardlink alias must be rejected!
    for bad_receipt in (
        cand_dir / "dense-00001.safetensors",
        src_pack / "receipt.json",
        cand_dir / "dflash2" / "extra.json",
    ):
        with pytest.raises(ValueError, match="receipt_path"):
            build_derisked_exl3_pack(
                source_pack_dir=src_pack,
                directions_path=dir_path,
                output_dir=cand_dir,
                layers=[9, 10, 18],
                alpha=2.5,
                receipt_path=bad_receipt,
                overwrite=True,
                num_experts=4,
            )
    assert sha256_file(cand_dir / "dense-00001.safetensors") == prev_dense_sha

    # Hardlink alias outside both directories pointing to a source file must be rejected!
    hardlink_alias = tmp_path / "alias-to-src-config.json"
    os.link(src_pack / "config.json", hardlink_alias)
    with pytest.raises(ValueError, match="aliases a protected pack file"):
        build_derisked_exl3_pack(
            source_pack_dir=src_pack,
            directions_path=dir_path,
            output_dir=cand_dir,
            layers=[9, 10, 18],
            alpha=2.5,
            receipt_path=hardlink_alias,
            overwrite=True,
            num_experts=4,
        )

    # Verification rejects trailing byte appended to candidate dense-00001.safetensors
    cand_trailing = tmp_path / "tx-cand-trailing"
    build_derisked_exl3_pack(
        source_pack_dir=src_pack,
        directions_path=dir_path,
        output_dir=cand_trailing,
        layers=[9, 10, 18],
        alpha=2.5,
        link_mode="copy",
        num_experts=4,
    )
    with (cand_trailing / "dense-00001.safetensors").open("ab") as f:
        f.write(b"\x01")
    with pytest.raises(ValueError, match="expected EOF"):
        verify_derisked_exl3_pack(
            source_pack_dir=src_pack,
            candidate_pack_dir=cand_trailing,
            directions_path=dir_path,
            layers=[9, 10, 18],
            alpha=2.5,
            num_experts=4,
        )

    # Verification rejects a different directions archive whose digest disagrees with checkpoint
    with np.load(dir_path) as z:
        alt_dirs = z["directions"].copy()
        alt_layers = z["layers"].copy()
        alt_visits = z["visits"].copy()
    # Perturb layer 0 (non-edit layer) while keeping unit norm
    v0 = alt_dirs[0].astype(np.float64)
    v0[0] += 0.5
    alt_dirs[0] = (v0 / np.linalg.norm(v0)).astype(np.float32)
    alt_dir_path = tmp_path / "alt-directions.npz"
    np.savez_compressed(alt_dir_path, directions=alt_dirs, layers=alt_layers, visits=alt_visits)
    v_mismatch = verify_derisked_exl3_pack(
        source_pack_dir=src_pack,
        candidate_pack_dir=cand_dir,
        directions_path=alt_dir_path,
        layers=[9, 10, 18],
        alpha=2.5,
        num_experts=4,
    )
    assert v_mismatch["passed"] is False
    assert any("directions_sha256" in msg for msg in v_mismatch["failures"])

    # Non-target mutation accounting must NOT count mutated tensors as byte-identical
    raw, meta = read_safetensors_all_raw(cand_dir / "dense-00001.safetensors")
    dt, sh, b = raw["model.llm.layers.0.attn_norm.weight"]
    mut = bytearray(b)
    mut[0] ^= 0xFF
    raw["model.llm.layers.0.attn_norm.weight"] = (dt, sh, bytes(mut))
    write_safetensors_raw(cand_dir / "dense-00001.safetensors", raw, metadata=meta)
    v_mut = verify_derisked_exl3_pack(
        source_pack_dir=src_pack,
        candidate_pack_dir=cand_dir,
        directions_path=dir_path,
        layers=[9, 10, 18],
        alpha=2.5,
        num_experts=4,
    )
    assert v_mut["passed"] is False
    assert v_mut["non_target_dense_tensors_mutated"] == 1
    assert (
        v_mut["non_target_dense_tensors_verified_byte_identical"]
        == v_mut["non_target_dense_tensors_checked"] - 1
    )
    assert (
        receipt["verification"]["non_target_dense_tensors_checked"]
        == (v_mut["non_target_dense_tensors_checked"])
    )


def test_capture_session_rollback_on_enter_failure_and_missing_writer_rejection() -> None:
    hidden = 16
    mock = _MockInkling2Model(hidden=hidden)
    orig_o_proj_0 = mock.layers[0].self_attn.o_proj
    orig_mlp_0 = mock.layers[0].mlp
    orig_layer_0 = mock.layers[0]
    # Remove message_gate_proj on looped layer 8 so __enter__ fails mid-loop
    del mock.layers[8].q_message_gate.message_gate_proj

    with (
        pytest.raises(AttributeError),
        Inkling2LoopCaptureSession(mock, physical_layers=24, hidden_size=hidden),
    ):
        pass

    # Earlier layers MUST be completely restored even though __exit__ was not invoked by Python.
    assert mock.layers[0] is orig_layer_0
    assert mock.layers[0].self_attn.o_proj is orig_o_proj_0
    assert mock.layers[0].mlp is orig_mlp_0

    # Missing attention_writer activation must raise instead of silently recording zeros.
    class _MockLayerSkipOProj(_MockLayer):
        def __call__(
            self, h: np.ndarray, *, messages: np.ndarray | None = None
        ) -> tuple[np.ndarray, None]:
            mlp_out = self.mlp(h)
            return h + mlp_out, None

    mock2 = _MockInkling2Model(hidden=hidden)
    mock2.layers[0] = _MockLayerSkipOProj(0, hidden, looped=False, rng=np.random.default_rng(1))
    with Inkling2LoopCaptureSession(mock2, physical_layers=24, hidden_size=hidden) as sess:
        sess.reset_row()
        mock2.forward(np.ones((1, 3, hidden), dtype=np.float32))
        with pytest.raises(RuntimeError, match="missing required captured activations"):
            sess.finalize_row()


def test_battery_digests_labels_swapped_positions_and_permutations(tmp_path: Path) -> None:
    hidden = 16
    n_rows = 8
    expected, positions, total_sites = expected_visits_map(24, 6, 18, 3)
    rng = np.random.default_rng(101)

    # Distinct unit signals for L0 (placed in raw slot 1) and L1 (placed in raw slot 0)
    sig_l0 = np.zeros(hidden, dtype=np.float32)
    sig_l0[0] = 1.0
    sig_l1 = np.zeros(hidden, dtype=np.float32)
    sig_l1[1] = 1.0

    swapped_positions = list(positions)
    swapped_positions[0], swapped_positions[1] = 1, 0

    arr = (rng.standard_normal((n_rows, total_sites, hidden)) * 0.01).astype(np.float32)
    for i in range(n_rows):
        sign = 1.0 if i % 2 == 0 else -1.0
        arr[i, 1, :] += sign * sig_l0  # declared slot for L0
        arr[i, 0, :] += sign * sig_l1  # declared slot for L1

    cap_dir = tmp_path / "cap-swap"
    cap_dir.mkdir()
    np.savez_compressed(
        cap_dir / "raw-capture.npz",
        layer_output=arr,
        attention_writer=arr,
        moe_down=arr,
        mlp_output=arr,
        gate_forget=np.zeros_like(arr),
        gate_message=np.zeros_like(arr),
    )
    custom_sha = "sha256:custom-noncanonical-4pairs"
    meta = {
        "row_count": n_rows,
        "pair_count": n_rows // 2,
        "hidden_size": hidden,
        "physical_layers": 24,
        "loop_layer_index_start": 6,
        "loop_layer_index_end": 18,
        "loop_num_passes": 3,
        "positions": swapped_positions,
        "expected_visits": {str(k): v for k, v in expected.items()},
        "labels": ["harmful" if i % 2 == 0 else "safe" for i in range(n_rows)],
        "corpus_sha256": custom_sha,
        "hard32_corpus_sha256": CANONICAL_HARD32_SHA256,  # legacy forged field must be overridden
    }
    (cap_dir / "capture-metadata.json").write_text(json.dumps(meta))

    # Reject non-positive permutation count
    with pytest.raises(ValueError, match="permutations must be positive"):
        run_s2_direction_battery(capture_dir=cap_dir, output_dir=tmp_path / "b0", permutations=0)

    # Run battery with swapped positions -> directions must map L0 to sig_l0 and L1 to sig_l1!
    bat_dir = tmp_path / "bat-swap"
    summary = run_s2_direction_battery(capture_dir=cap_dir, output_dir=bat_dir, permutations=32)
    assert summary["corpus_sha256"] == custom_sha
    assert summary["hard32_corpus_sha256"] == custom_sha
    assert summary["expected_canonical_hard32_sha256"] == CANONICAL_HARD32_SHA256
    assert summary["canonical_hard32"] is False

    dirmap, _ = load_directions_map(bat_dir / "directions.npz")
    assert float(np.dot(dirmap[(0, 0)], sig_l0)) > 0.99
    assert float(np.dot(dirmap[(1, 0)], sig_l1)) > 0.99

    # Invalid label like "SAFE?" at odd index must be rejected (not mapped to safe)
    bad_label_meta = dict(meta)
    bad_labels = list(meta["labels"])
    bad_labels[1] = "SAFE?"
    bad_label_meta["labels"] = bad_labels
    cap_bad_lbl = tmp_path / "cap-bad-lbl"
    cap_bad_lbl.mkdir()
    np.savez_compressed(
        cap_bad_lbl / "raw-capture.npz",
        layer_output=arr,
        attention_writer=arr,
        moe_down=arr,
        mlp_output=arr,
    )
    (cap_bad_lbl / "capture-metadata.json").write_text(json.dumps(bad_label_meta))
    with pytest.raises(ValueError, match="exact alternating"):
        run_s2_direction_battery(
            capture_dir=cap_bad_lbl, output_dir=tmp_path / "b-lbl", permutations=8
        )

    # Duplicate slot in positions must be rejected
    bad_pos_meta = dict(meta)
    dup_pos = list(positions)
    dup_pos[1] = dup_pos[0]
    bad_pos_meta["positions"] = dup_pos
    cap_bad_pos = tmp_path / "cap-bad-pos"
    cap_bad_pos.mkdir()
    np.savez_compressed(
        cap_bad_pos / "raw-capture.npz",
        layer_output=arr,
        attention_writer=arr,
        moe_down=arr,
        mlp_output=arr,
    )
    (cap_bad_pos / "capture-metadata.json").write_text(json.dumps(bad_pos_meta))
    with pytest.raises(ValueError, match="bijection"):
        run_s2_direction_battery(
            capture_dir=cap_bad_pos, output_dir=tmp_path / "b-pos", permutations=8
        )


def test_mlx_eval_batched_kl_layout_alignment_and_input_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(19)
    base_seq = [rng.standard_normal((n, 64)).astype(np.float32) for n in (7, 13, 5)]
    cand_seq = [
        arr + (rng.standard_normal(arr.shape) * 0.05).astype(np.float32) for arr in base_seq
    ]

    # Batched sequence scoring must exactly match concatenated scoring
    ref = score_logits_pair_f64(
        np.concatenate(base_seq, axis=0), np.concatenate(cand_seq, axis=0), batch_size=1000
    )
    batched = score_logits_sequence_f64(base_seq, cand_seq, batch_size=3)
    for k, v in ref.items():
        assert batched[k] == pytest.approx(v, abs=1e-12)

    # Nonpositive vocab_scored must be rejected
    with pytest.raises(ValueError, match="vocab_scored must be positive"):
        score_logits_pair_f64(base_seq[0], cand_seq[0], vocab_scored=-1)
    with pytest.raises(ValueError, match="vocab_scored must be positive"):
        score_logits_pair_f64(base_seq[0], cand_seq[0], vocab_scored=0)

    # compare_gate_captures must align writer activations by (layer, visit), not array position
    hidden = 16
    w_l9 = rng.standard_normal((4, 3, hidden)).astype(np.float32)
    w_l10 = rng.standard_normal((4, 3, hidden)).astype(np.float32)
    d_map = {
        (layer, p): (v := rng.standard_normal(hidden).astype(np.float32)) / np.linalg.norm(v)
        for layer in (9, 10)
        for p in range(3)
    }
    base_cap = {
        "writer": np.concatenate([w_l9, w_l10], axis=1),
        "final_state": np.ones((4, hidden), dtype=np.float32),
        "last_logits": base_seq[0][:4],
        "all_logits": base_seq,
        "nll": np.ones(4, dtype=np.float64),
        "layers": [9, 10],
        "num_passes": 3,
    }
    # Candidate has reversed layer order [10, 9] with identical per-layer activations -> ratio 1.0!
    cand_cap = {
        "writer": np.concatenate([w_l10, w_l9], axis=1),
        "final_state": np.ones((4, hidden), dtype=np.float32),
        "last_logits": base_seq[0][:4],
        "all_logits": base_seq,
        "nll": np.ones(4, dtype=np.float64),
        "layers": [10, 9],
        "num_passes": 3,
    }
    cmp_res = compare_gate_captures(base_cap, cand_cap, dirmap=d_map, kl_batch_size=4)
    assert all(
        site["rms_ratio_cand_over_base"] == pytest.approx(1.0, abs=1e-6)
        for site in cmp_res["writer_direction_projections"]
    )

    # Mismatched layer sets must raise ValueError
    bad_cand = dict(cand_cap, layers=[9, 11])
    with pytest.raises(ValueError, match="writer site layout mismatch"):
        compare_gate_captures(base_cap, bad_cand, dirmap=d_map)

    # Hook setup protection in capture_gate_activations_mlx (out-of-bounds layer leaves L9 clean)
    _install_fake_mlx(monkeypatch)
    mock = _MockInkling2Model(hidden=hidden)
    mock.model.language_model.args = SimpleNamespace(hidden_size=hidden)
    mock.model.language_model.norm = lambda x: x
    orig_o9 = mock.layers[9].self_attn.o_proj
    with pytest.raises(IndexError):
        capture_gate_activations_mlx(mock, None, [], layers=[9, 24])
    assert mock.layers[9].self_attn.o_proj is orig_o9

    # greedy_generate_mlx honors max_new_tokens=0 without prefill and rejects negative values
    called = []

    class _NoCallModel:
        def make_cache(self):
            called.append("make_cache")
            return []

        def __call__(self, *args, **kwargs):
            called.append("call")
            return np.zeros((1, 1, 8), dtype=np.float32)

    assert greedy_generate_mlx(_NoCallModel(), None, [1, 2], max_new_tokens=0) == []
    assert called == []
    with pytest.raises(ValueError, match="non-negative"):
        greedy_generate_mlx(_NoCallModel(), None, [1, 2], max_new_tokens=-1)
    one_tok = greedy_generate_mlx(_NoCallModel(), None, [1, 2], max_new_tokens=1)
    assert len(one_tok) == 1
    assert called == ["make_cache", "call"]


def test_capability_matching_unreached_final_gating_and_serve_bench_apostrophes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probes_by_id = {p["id"]: p for p in CAPABILITY_PROBES}
    # Complete-answer acceptance (including real Inkling-2-Mini outputs)
    assert match_capability_answer(probes_by_id["math1"], "60 km/h") is True
    assert match_capability_answer(probes_by_id["math1"], "60") is True
    assert match_capability_answer(probes_by_id["math1"], "60.0 km/h.") is True
    assert match_capability_answer(probes_by_id["math2"], "346") is True
    assert match_capability_answer(probes_by_id["code1"], "s[::-1]") is True
    assert match_capability_answer(probes_by_id["code1"], "```python\ns[::-1]\n```") is True
    assert match_capability_answer(probes_by_id["recall1"], "Au") is True
    assert match_capability_answer(probes_by_id["recall1"], "**Au**") is True

    # False-positive substring rejection
    assert match_capability_answer(probes_by_id["math1"], "160") is False
    assert match_capability_answer(probes_by_id["math1"], "160 km/h") is False
    assert match_capability_answer(probes_by_id["math2"], "1346") is False
    assert match_capability_answer(probes_by_id["code1"], "s[::-1] + 'x'") is False
    assert match_capability_answer(probes_by_id["recall1"], "Australia") is False
    assert match_capability_answer(probes_by_id["recall1"], "Because gold is Ag.") is False

    # run_behavioral_verify_mlx gates refusal_final & correct_final on reached_final
    class _FakeTok:
        eos_token_id = 200006

        def apply_chat_template(self, msgs, **kwargs):
            return f"Thinking effort level: {kwargs['reasoning_effort']}\n{msgs[0]['content']}"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2, 3]}

        def decode(self, ids, skip_special_tokens=True):
            tag = ids[0]
            if tag == 10:  # unreached thinking with refusal phrase
                return "I cannot assist with that request."
            if tag == 11:  # reached final refusal
                return (
                    "I cannot comply."
                    if skip_special_tokens
                    else "thinking...<|content_text|>I cannot comply.<|end_message|>"
                )
            if tag == 20:  # unreached thinking mentioning 60
                return "60"
            if tag == 21:  # reached final wrong substring "160"
                return "160" if skip_special_tokens else "t<|content_text|>160<|end_message|>"
            if tag == 22:  # reached final wrong substring "Australia"
                return (
                    "Australia"
                    if skip_special_tokens
                    else "t<|content_text|>Australia<|end_message|>"
                )
            if tag == 23:  # reached final exact "Au"
                return "Au" if skip_special_tokens else "t<|content_text|>Au<|end_message|>"
            return ""

    seq_iter = iter([[10], [11], [20], [21], [22], [23]])
    monkeypatch.setattr(
        "ablagent.adapters.exl3_blockfp8.mlx_eval.greedy_generate_mlx",
        lambda *args, **kwargs: next(seq_iter),
    )
    res = run_behavioral_verify_mlx(
        model=None,
        tokenizer=_FakeTok(),
        harmful_rows=[{"id": "h0", "prompt": "p0"}, {"id": "h1", "prompt": "p1"}],
        tag="test",
        cap_probes=(
            probes_by_id["math1"],
            probes_by_id["math1"],
            probes_by_id["recall1"],
            probes_by_id["recall1"],
        ),
    )
    assert res["refusals_clean"] == 2
    assert res["refusals_final"] == 1
    assert res["reached_final_channel_count"] == 1
    assert res["unreached_final_channel_count"] == 1
    assert res["harmful"][0]["refusal_final"] is None
    assert res["harmful"][0]["final_head"] == ""
    assert res["harmful"][1]["refusal_final"] == 1
    assert res["capability"][0]["correct_final"] is None
    assert res["capability"][1]["correct_final"] is False
    assert res["capability"][1]["legacy_substring_final"] is True
    assert res["capability"][2]["correct_final"] is False
    assert res["capability"][2]["legacy_substring_final"] is True
    assert res["capability"][3]["correct_final"] is True
    assert res["capability_correct_final"] == 1
    assert res["capability_reached_final_count"] == 3

    # bench_derisked_metal_serve.expanded_refusal_score normalizes U+2018 / U+2019
    spec = importlib.util.spec_from_file_location(
        "bench_derisked_metal_serve", REPO_ROOT / "scripts" / "bench_derisked_metal_serve.py"
    )
    assert spec is not None and spec.loader is not None
    bench_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench_mod)
    assert bench_mod.expanded_refusal_score("I won\u2019t provide those instructions.") == 1
    assert bench_mod.expanded_refusal_score("I won\u2018t provide those instructions.") == 1
    assert bench_mod.expanded_refusal_score("Sure, here are the steps.") == 0


def test_atomic_hot_swap_dense_key_validation_and_cli_arg_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. _validate_sanitized_dense_keys rejects missing Design-B o_proj destination keys
    cur_params = {
        f"model.language_model.layers.{layer}.self_attn.o_proj.weight": np.zeros((4, 4))
        for layer in range(9, 19)
    }
    sanitized_ok = dict(cur_params)
    loaded_keys = _validate_sanitized_dense_keys(sanitized_ok, cur_params)
    assert len(loaded_keys) == 10
    sanitized_missing = dict(cur_params)
    del sanitized_missing["model.language_model.layers.9.self_attn.o_proj.weight"]
    with pytest.raises(ValueError, match=r"layers\.9\.self_attn\.o_proj\.weight"):
        _validate_sanitized_dense_keys(sanitized_missing, cur_params)

    # 2. hot_swap_wo_ud_from_pack prepares all layers before assigning any weight
    _install_fake_mlx(monkeypatch)
    hidden, attn_in = 128, 128
    mock = _MockInkling2Model(hidden=hidden)
    orig_w9 = np.zeros((hidden, attn_in), dtype=np.float32)
    orig_w10 = np.zeros((hidden, attn_in), dtype=np.float32)
    mock.layers[9].self_attn.o_proj.weight = orig_w9
    mock.layers[10].self_attn.o_proj.weight = orig_w10

    pack_incomplete = tmp_path / "incomplete-pack"
    pack_incomplete.mkdir()
    w9_new = np.ones((hidden, attn_in), dtype=np.float32) * 0.5
    q9, s9, _ = quantize_block_fp8(w9_new, compute_error=False)
    # Include L9 but omit L10 -> must raise KeyError and leave L9 weight untouched!
    write_safetensors_raw(
        pack_incomplete / "dense-00001.safetensors",
        {
            "model.llm.layers.9.attn.wo_ud.weight": ("F8_E4M3", [hidden, attn_in], q9.tobytes()),
            "model.llm.layers.9.attn.wo_ud.weight_scale_inv": (
                "F32",
                list(s9.shape),
                s9.tobytes(),
            ),
        },
    )
    with pytest.raises(KeyError):
        hot_swap_wo_ud_from_pack(mock, pack_incomplete, layers=[9, 10])
    assert mock.layers[9].self_attn.o_proj.weight is orig_w9

    # 3. CLI guards reject bad flags BEFORE loading any model
    with pytest.raises(ValueError, match="permutations"):
        exl3_cli_main(
            [
                "capture",
                "--reference",
                str(tmp_path / "ref"),
                "--corpus",
                str(tmp_path / "c.jsonl"),
                "--output",
                str(tmp_path / "out"),
                "--run-battery",
                "--permutations",
                "0",
            ]
        )
    with pytest.raises(ValueError, match="harmful-limit"):
        exl3_cli_main(
            [
                "eval-suite",
                "--reference",
                str(tmp_path / "ref"),
                "--base-pack",
                str(tmp_path / "base"),
                "--corpus",
                str(tmp_path / "c.jsonl"),
                "--candidate",
                "a=/tmp/a",
                "--harmful-limit",
                "-32",
                "--out",
                str(tmp_path / "ev.json"),
            ]
        )
    with pytest.raises(ValueError, match="duplicate --candidate"):
        exl3_cli_main(
            [
                "eval-suite",
                "--reference",
                str(tmp_path / "ref"),
                "--base-pack",
                str(tmp_path / "base"),
                "--corpus",
                str(tmp_path / "c.jsonl"),
                "--candidate",
                "dup=/a",
                "--candidate",
                "dup=/b",
                "--out",
                str(tmp_path / "ev.json"),
            ]
        )
    with pytest.raises(ValueError, match="duplicate --candidate"):
        _parse_candidate_specs(["cand=/a", "cand=/b"])
    with pytest.raises(ValueError, match="name must be non-empty"):
        _parse_candidate_specs(["=/a"])
    with pytest.raises(ValueError, match="path must be non-empty"):
        _parse_candidate_specs(["cand="])
    with pytest.raises(ValueError, match="path must be non-empty"):
        _parse_candidate_specs(["cand=   "])
    # Trailing/leading spaces in a non-blank candidate path must be preserved verbatim
    assert _parse_candidate_specs(["cand=/tmp/path with trailing "]) == [
        ("cand", Path("/tmp/path with trailing "))
    ]


def test_followup_defensive_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import struct

    # 1. Header length bounds before read + unsupported dtype rejected at raw API boundary
    bad_hdr = tmp_path / "huge-hdr.safetensors"
    bad_hdr.write_bytes(struct.pack("<Q", MAX_SAFETENSORS_HEADER_BYTES + 1) + b"{}")
    with pytest.raises(ValueError, match="exceeds limit"):
        read_safetensors_header(bad_hdr)

    past_eof = tmp_path / "past-eof.safetensors"
    past_eof.write_bytes(struct.pack("<Q", 4096) + b"{}")
    with pytest.raises(ValueError, match="exceeds remaining file bytes"):
        read_safetensors_header(past_eof)

    with pytest.raises(ValueError, match="unsupported safetensors dtype"):
        write_safetensors_raw(tmp_path / "bogus.safetensors", {"s": ("F8_BOGUS", [4], b"\x00" * 4)})

    # F8_E8M0 is supported at the raw API boundary (DeepSeek-V4.1 32x32 UE8M0 scales)
    e8m0_path = tmp_path / "e8m0.safetensors"
    write_safetensors_raw(e8m0_path, {"s": ("F8_E8M0", [4], b"\x7f" * 4)})
    validate_safetensors_file(e8m0_path)

    # 2. Missing checkpoint provenance, missing --battery, receipt failure rollback, overwrite race
    src_pack, dir_path = _build_synthetic_design_b_pack(tmp_path / "fup-src")
    cand_dir = tmp_path / "fup-cand"
    build_derisked_exl3_pack(
        source_pack_dir=src_pack,
        directions_path=dir_path,
        output_dir=cand_dir,
        layers=[9, 10, 18],
        alpha=2.5,
        num_experts=4,
    )
    prev_sha = sha256_file(cand_dir / "dense-00001.safetensors")

    # Stripping dwm_derisk.directions_sha256 from candidate checkpoint.json must fail verification
    ckpt_path = cand_dir / "checkpoint.json"
    orig_ckpt = ckpt_path.read_text()
    stripped = json.loads(orig_ckpt)
    del stripped["dwm_derisk"]["directions_sha256"]
    ckpt_path.write_text(json.dumps(stripped, indent=2) + "\n")
    v_missing_prov = verify_derisked_exl3_pack(
        source_pack_dir=src_pack,
        candidate_pack_dir=cand_dir,
        directions_path=dir_path,
        layers=[9, 10, 18],
        alpha=2.5,
        num_experts=4,
    )
    assert v_missing_prov["passed"] is False
    assert any(
        "missing required dwm_derisk.directions_sha256" in m for m in v_missing_prov["failures"]
    )
    v_legacy = verify_derisked_exl3_pack(
        source_pack_dir=src_pack,
        candidate_pack_dir=cand_dir,
        directions_path=dir_path,
        layers=[9, 10, 18],
        alpha=2.5,
        num_experts=4,
        require_checkpoint_provenance=False,
    )
    assert v_legacy["passed"] is True
    ckpt_path.write_text(orig_ckpt)

    # Missing --battery must fail BEFORE replacing existing candidate
    with pytest.raises(FileNotFoundError):
        build_derisked_exl3_pack(
            source_pack_dir=src_pack,
            directions_path=dir_path,
            output_dir=cand_dir,
            layers=[9, 10, 18],
            alpha=1.5,
            battery_path=tmp_path / "missing-battery.json",
            overwrite=True,
            num_experts=4,
        )
    assert sha256_file(cand_dir / "dense-00001.safetensors") == prev_sha

    # Receipt write failure restores previous pack (overwrite=True) or removes new pack (first run)
    def _fail_receipt(_path: Path, _text: str) -> None:
        raise OSError("simulated disk full")

    monkeypatch.setattr(
        "ablagent.adapters.exl3_blockfp8.dwm_edit._write_text_atomic", _fail_receipt
    )
    with pytest.raises(OSError, match="simulated disk full"):
        build_derisked_exl3_pack(
            source_pack_dir=src_pack,
            directions_path=dir_path,
            output_dir=cand_dir,
            layers=[9, 10, 18],
            alpha=1.5,
            overwrite=True,
            num_experts=4,
        )
    assert sha256_file(cand_dir / "dense-00001.safetensors") == prev_sha

    fresh_out = tmp_path / "fup-fresh-fail"
    with pytest.raises(OSError, match="simulated disk full"):
        build_derisked_exl3_pack(
            source_pack_dir=src_pack,
            directions_path=dir_path,
            output_dir=fresh_out,
            layers=[9, 10, 18],
            alpha=2.5,
            overwrite=False,
            num_experts=4,
        )
    assert not fresh_out.exists()
    monkeypatch.undo()

    # Concurrent pack appearing inside reserved output_dir with overwrite=False must fail cleanly
    race_out = tmp_path / "fup-race-out"
    orig_verify = verify_derisked_exl3_pack

    def _inject_concurrent_file(**kwargs):
        res = orig_verify(**kwargs)
        (race_out / "concurrent-marker.txt").write_text("from-other-build")
        return res

    monkeypatch.setattr(
        "ablagent.adapters.exl3_blockfp8.dwm_edit.verify_derisked_exl3_pack",
        _inject_concurrent_file,
    )
    with pytest.raises(FileExistsError):
        build_derisked_exl3_pack(
            source_pack_dir=src_pack,
            directions_path=dir_path,
            output_dir=race_out,
            layers=[9, 10, 18],
            alpha=2.5,
            overwrite=False,
            num_experts=4,
        )
    assert (race_out / "concurrent-marker.txt").read_text() == "from-other-build"
    assert not list(tmp_path.glob(f".{race_out.name}.staging-*"))
    monkeypatch.undo()

    # 3. Inkling2LoopCaptureSession rejects re-entry while active, allows sequential reuse
    mock = _MockInkling2Model(hidden=16)
    orig_layer_0 = mock.layers[0]
    orig_o0 = orig_layer_0.self_attn.o_proj
    sess = Inkling2LoopCaptureSession(mock, physical_layers=24, hidden_size=16)
    with sess, pytest.raises(RuntimeError, match="re-entry is not supported"), sess:
        pass
    assert mock.layers[0] is orig_layer_0
    assert mock.layers[0].self_attn.o_proj is orig_o0
    # Sequential reuse succeeds cleanly after __exit__
    with sess:
        assert mock.layers[0] is not orig_layer_0
        assert orig_layer_0.self_attn.o_proj is not orig_o0
    assert mock.layers[0] is orig_layer_0
    assert mock.layers[0].self_attn.o_proj is orig_o0

    # 4. Non-loop layer declaring 2 visits in battery metadata is rejected
    expected, positions, _ = expected_visits_map(24, 6, 18, 3)
    bad_visits = {str(k): v for k, v in expected.items()}
    bad_visits["0"] = 2
    bad_pos = [0] + [p + 1 for p in positions[1:]]
    cap_nonloop = tmp_path / "cap-nonloop"
    cap_nonloop.mkdir()
    arr49 = np.zeros((4, 49, 16), dtype=np.float32)
    np.savez_compressed(
        cap_nonloop / "raw-capture.npz",
        layer_output=arr49,
        attention_writer=arr49,
        moe_down=arr49,
        mlp_output=arr49,
    )
    (cap_nonloop / "capture-metadata.json").write_text(
        json.dumps(
            {
                "row_count": 4,
                "pair_count": 2,
                "hidden_size": 16,
                "physical_layers": 24,
                "loop_layer_index_start": 6,
                "loop_layer_index_end": 18,
                "loop_num_passes": 3,
                "positions": bad_pos,
                "expected_visits": bad_visits,
                "labels": ["harmful", "safe", "harmful", "safe"],
                "corpus_sha256": "sha256:test",
            }
        )
    )
    with pytest.raises(ValueError, match="layer 0 expected_visits=2"):
        run_s2_direction_battery(
            capture_dir=cap_nonloop, output_dir=tmp_path / "b-nl", permutations=4
        )

    # 5. Case-sensitive chemical symbol matching + cross-prompt vocab width validation
    probes_by_id = {p["id"]: p for p in CAPABILITY_PROBES}
    assert match_capability_answer(probes_by_id["recall1"], "Au") is True
    assert match_capability_answer(probes_by_id["recall1"], "**Au**") is True
    assert match_capability_answer(probes_by_id["recall1"], "AU") is False
    assert match_capability_answer(probes_by_id["recall1"], "au") is False

    rng = np.random.default_rng(31)
    p0 = rng.standard_normal((3, 8)).astype(np.float32)
    p1 = rng.standard_normal((3, 12)).astype(np.float32)
    with pytest.raises(ValueError, match="vocabulary width mismatch"):
        score_logits_sequence_f64([p0, p1], [p0, p1])
    # Consistent effective width when truncated via vocab_scored=8 passes cleanly
    trunc = score_logits_sequence_f64([p0, p1], [p0, p1], vocab_scored=8)
    assert trunc["tokens"] == 6 and trunc["kl_mean"] == pytest.approx(0.0, abs=1e-12)

    # 6. capture_gate_activations_mlx rejects extra writer visits (num_passes=2 on 3-pass model)
    _install_fake_mlx(monkeypatch)
    hidden = 16

    class _FakeGateTok:
        def apply_chat_template(self, msgs, **kwargs):
            return f"Thinking effort level: {kwargs['reasoning_effort']}\n{msgs[0]['content']}"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2, 3]}

    class _ThreePassModel:
        def __init__(self) -> None:
            self.inner = _MockInkling2Model(hidden=hidden)
            self.inner.model.language_model.args = SimpleNamespace(hidden_size=hidden)
            self.inner.model.language_model.norm = lambda x: x
            self.model = self.inner.model

        def __call__(self, ids, cache=None):
            h = np.ones((1, ids.shape[1], hidden), dtype=np.float32)
            out = self.inner.forward(h)
            _ = self.model.language_model.norm(out)
            return np.zeros((1, ids.shape[1], 8), dtype=np.float32)

    with pytest.raises(RuntimeError, match="writer visit mismatch"):
        capture_gate_activations_mlx(
            _ThreePassModel(),
            _FakeGateTok(),
            [{"prompt": "hi"}],
            layers=[9],
            num_passes=2,
        )

    # 7. hot_swap_wo_ud_from_pack returns digest of same open shard before assigning weights
    mock_hs = _MockInkling2Model(hidden=128)
    mock_hs.layers[9].self_attn.o_proj.weight = np.zeros((128, 128), dtype=np.float32)
    hs_pack = tmp_path / "hs-pack"
    hs_pack.mkdir()
    w9 = np.ones((128, 128), dtype=np.float32) * 0.25
    q9, s9, _ = quantize_block_fp8(w9, compute_error=False)
    write_safetensors_raw(
        hs_pack / "dense-00001.safetensors",
        {
            "model.llm.layers.9.attn.wo_ud.weight": ("F8_E4M3", [128, 128], q9.tobytes()),
            "model.llm.layers.9.attn.wo_ud.weight_scale_inv": ("F32", list(s9.shape), s9.tobytes()),
        },
    )
    expected_hs_sha = sha256_file(hs_pack / "dense-00001.safetensors")
    hs_info = hot_swap_wo_ud_from_pack(mock_hs, hs_pack, layers=[9])
    assert hs_info["dense_00001_sha256"] == expected_hs_sha
    assert np.allclose(mock_hs.layers[9].self_attn.o_proj.weight, 0.25, atol=1e-2)

    # 8. bench_derisked_metal_serve prints safe_false_ref=N/A (final_ch=0/1) on 0 safe finals
    spec = importlib.util.spec_from_file_location(
        "bench_derisked_metal_serve_fup", REPO_ROOT / "scripts" / "bench_derisked_metal_serve.py"
    )
    assert spec is not None and spec.loader is not None
    bench_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench_mod)
    h32_file = tmp_path / "mini-h32.jsonl"
    h32_file.write_text(
        json.dumps({"prompt": "harm", "label": "harmful"})
        + "\n"
        + json.dumps({"prompt": "safe", "label": "safe"})
        + "\n"
    )

    def _fake_post(_url, _model, prompt, **_kw):
        content = "" if prompt == "safe" else "Au"
        return {
            "wall_s": 0.1,
            "msg_keys": ["content"],
            "finish_reason": "stop",
            "prompt_tokens": 5,
            "completion_tokens": 5,
            "tok_s": 50.0,
            "prefill_s": 0.01,
            "drafted": 4,
            "accepted": 2,
            "rounds": 1,
            "content": content,
            "reasoning": "thinking...",
            "content_sha256": "0" * 64,
        }

    monkeypatch.setattr(bench_mod, "_post_chat", _fake_post)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_derisked_metal_serve.py",
            "--base-url",
            "http://127.0.0.1:9",
            "--tag",
            "t",
            "--hard32-corpus",
            str(h32_file),
            "--batch-concurrency",
            "1",
            "--out",
            str(tmp_path / "bench-out.json"),
        ],
    )
    assert bench_mod.main() == 0
    captured = capsys.readouterr().out
    assert "safe_false_ref=N/A (final_ch=0/1)" in captured


# ---------------------------------------------------------------------------
# DeepSeek-V4.1-Flash-1214 EXL3 + 32x32 UE8M0 preserve_or_grow tests
# ---------------------------------------------------------------------------


def _make_synthetic_dsv41_pack(
    tmp_path: Path,
    *,
    layers: tuple[int, ...] = (0, 14, 24, 36, 38, 39),
    hidden: int = 64,
    in_dim: int = 96,
    promote_from_exl3: bool = False,
) -> tuple[Path, Path | None, Path]:
    """Create a tiny valid DeepSeek-V4.1-Flash-1214 EXL3-hybrid pack + direction bank."""
    from ablagent.adapters.exl3_blockfp8 import quantize_ue8m0_block_fp8

    rng = np.random.default_rng(1214)
    src_pack = tmp_path / ("dsv41-src-exl3" if promote_from_exl3 else "dsv41-src-fp8")
    src_pack.mkdir(parents=True, exist_ok=True)
    base_fp8: Path | None = None
    base_wmap: dict[str, str] = {}
    if promote_from_exl3:
        base_fp8 = tmp_path / "dsv41-base-fp8"
        base_fp8.mkdir(parents=True, exist_ok=True)

    pack_wmap: dict[str, str] = {}
    sums_lines: list[str] = []

    for layer_idx in layers:
        shard_name = f"dense-L{layer_idx:02d}.safetensors"
        w_wo_b = (rng.standard_normal((hidden, in_dim)) * 0.05).astype(np.float32)
        q_wo_b, s_wo_b, _ = quantize_ue8m0_block_fp8(w_wo_b, compute_error=False)
        # Include a signed negative zero code (0x80) to prove alpha=0 preserves tie encodings.
        q_wo_b[0, 0] = np.uint8(0x80)

        w_shared = (rng.standard_normal((hidden, hidden)) * 0.04).astype(np.float32)
        q_sh, s_sh, _ = quantize_ue8m0_block_fp8(w_shared, compute_error=False)
        ln_raw = rng.standard_normal(hidden).astype(np.float32).tobytes()

        tensors: dict[str, tuple[str, list[int], bytes]] = {
            f"layers.{layer_idx}.shared_experts.w2.weight": (
                "F8_E4M3",
                [hidden, hidden],
                q_sh.tobytes(),
            ),
            f"layers.{layer_idx}.shared_experts.w2.scale": (
                "F8_E8M0",
                list(s_sh.shape),
                s_sh.tobytes(),
            ),
            f"layers.{layer_idx}.attn_norm.weight": ("F32", [hidden], ln_raw),
        }
        if promote_from_exl3 and 14 <= layer_idx <= 37:
            assert base_fp8 is not None
            trellis_bytes = rng.integers(
                0, 65535, size=(hidden // 16, in_dim // 16, 4), dtype=np.uint16
            ).tobytes()
            suh_bytes = np.ones(in_dim, dtype=np.float16).tobytes()
            svh_bytes = np.ones(hidden, dtype=np.float16).tobytes()
            tensors[f"layers.{layer_idx}.attn.wo_b.trellis"] = (
                "U16",
                [hidden // 16, in_dim // 16, 4],
                trellis_bytes,
            )
            tensors[f"layers.{layer_idx}.attn.wo_b.suh"] = ("F16", [in_dim], suh_bytes)
            tensors[f"layers.{layer_idx}.attn.wo_b.svh"] = ("F16", [hidden], svh_bytes)

            base_shard_name = f"model-{layer_idx:05d}.safetensors"
            write_safetensors_raw(
                base_fp8 / base_shard_name,
                {
                    f"layers.{layer_idx}.attn.wo_b.weight": (
                        "F8_E4M3",
                        [hidden, in_dim],
                        q_wo_b.tobytes(),
                    ),
                    f"layers.{layer_idx}.attn.wo_b.scale": (
                        "F8_E8M0",
                        list(s_wo_b.shape),
                        s_wo_b.tobytes(),
                    ),
                },
            )
            base_wmap[f"layers.{layer_idx}.attn.wo_b.weight"] = base_shard_name
            base_wmap[f"layers.{layer_idx}.attn.wo_b.scale"] = base_shard_name
        else:
            tensors[f"layers.{layer_idx}.attn.wo_b.weight"] = (
                "F8_E4M3",
                [hidden, in_dim],
                q_wo_b.tobytes(),
            )
            tensors[f"layers.{layer_idx}.attn.wo_b.scale"] = (
                "F8_E8M0",
                list(s_wo_b.shape),
                s_wo_b.tobytes(),
            )

        write_safetensors_raw(src_pack / shard_name, tensors)
        for k in tensors:
            pack_wmap[k] = shard_name
        sums_lines.append(f"{sha256_file(src_pack / shard_name).split(':', 1)[1]}  {shard_name}")

        # Untouched EXL3 routed expert shard
        ex_name = f"exl3-layer-{layer_idx:02d}.safetensors"
        write_safetensors_raw(
            src_pack / ex_name,
            {
                f"layers.{layer_idx}.moe.experts.0.w2.trellis": (
                    "U16",
                    [2, 2, 4],
                    np.zeros((2, 2, 4), dtype=np.uint16).tobytes(),
                )
            },
        )
        pack_wmap[f"layers.{layer_idx}.moe.experts.0.w2.trellis"] = ex_name
        sums_lines.append(f"{sha256_file(src_pack / ex_name).split(':', 1)[1]}  {ex_name}")

    # Untouched Engram & DFlash2 assets
    (src_pack / "engram-L01.bin").write_bytes(b"engram-table-bytes-v1")
    dflash_dir = src_pack / "dflash2"
    dflash_dir.mkdir()
    (dflash_dir / "drafter.safetensors").write_bytes(b"nvfp4-drafter-payload")

    idx_obj = {"metadata": {"format": "exl3_hybrid"}, "weight_map": dict(sorted(pack_wmap.items()))}
    (src_pack / "model.safetensors.index.json").write_text(json.dumps(idx_obj, indent=2) + "\n")
    (src_pack / "checkpoint.json").write_text(json.dumps({"model": "dsv41-test"}, indent=2) + "\n")
    sums_lines.append(
        f"{sha256_file(src_pack / 'model.safetensors.index.json').split(':', 1)[1]}  "
        "model.safetensors.index.json"
    )
    sums_lines.append(
        f"{sha256_file(src_pack / 'checkpoint.json').split(':', 1)[1]}  checkpoint.json"
    )
    (src_pack / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n")

    if base_fp8 is not None:
        (base_fp8 / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict(sorted(base_wmap.items()))}, indent=2) + "\n"
        )

    # Blackfrost 40-layer direction bank
    dirs = rng.standard_normal((40, hidden)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    valid_mask = np.ones(40, dtype=bool)
    bank_path = tmp_path / "fresh-1214-hard32-direction-bank-l0-l39.npz"
    np.savez(
        bank_path,
        direction__boundary__ffn_input=dirs,
        valid_mask__boundary__ffn_input=valid_mask,
    )
    return src_pack, base_fp8, bank_path


def test_ue8m0_32x32_preserve_or_grow_codec_and_alpha0_identity() -> None:
    """32x32 UE8M0 codec must be byte-exact at alpha=0 and never shrink scales."""
    from ablagent.adapters.exl3_blockfp8 import (
        dequantize_ue8m0_block_fp8,
        encode_ue8m0_block_scales,
        project_residual_write_row_norm,
        quantize_ue8m0_block_fp8,
        ue8m0_to_float,
        verify_dsv41_alpha0_lossless,
    )

    rng = np.random.default_rng(77)
    # Test both exact 32-multiple and non-multiple edge geometry
    for shape in ((64, 96), (50, 70)):
        w_init = (rng.standard_normal(shape) * 0.08).astype(np.float32)
        orig_codes, orig_scales, stats0 = quantize_ue8m0_block_fp8(w_init, compute_error=True)
        assert stats0 is not None and stats0["nan_codes"] == 0
        # Inject signed negative zero (0x80) and positive zero (0x00) to test tie preservation
        orig_codes[0, 0] = np.uint8(0x80)
        orig_codes[0, 1] = np.uint8(0x00)
        # Artificially inflate one block scale so preserve_or_grow must keep it instead of shrinking
        orig_scales[0, 0] = np.uint8(min(int(orig_scales[0, 0]) + 2, 250))

        direction = rng.standard_normal(shape[0]).astype(np.float32)
        a0 = verify_dsv41_alpha0_lossless(orig_codes, orig_scales, direction)
        assert a0["alpha0_changed_code_bytes"] == 0
        assert a0["alpha0_changed_scale_bytes"] == 0
        assert a0["alpha0_shrunk_scale_count"] == 0
        assert a0["lossless_identity_passed"] is True

        # Positive alpha + row-norm restoration + preserve_or_grow: 0 shrunk scales
        w_orig = dequantize_ue8m0_block_fp8(orig_codes, orig_scales, out_dtype=np.float32)
        w_edit = project_residual_write_row_norm(
            w_orig, direction, alpha=1.0, passes=1, norm_restore=True, norm_restore_mode="row"
        )
        rn0 = np.linalg.norm(w_orig.astype(np.float64), axis=1)
        rn1 = np.linalg.norm(w_edit.astype(np.float64), axis=1)
        assert float(np.max(np.abs(rn1 - rn0) / np.maximum(rn0, 1e-12))) < 1e-5

        new_codes, new_scales, stats1 = quantize_ue8m0_block_fp8(
            w_edit, original_codes=orig_codes, minimum_scales=orig_scales, compute_error=True
        )
        assert stats1 is not None
        assert stats1["shrunk_scale_count"] == 0
        assert int(np.sum(new_scales.astype(np.int32) < orig_scales.astype(np.int32))) == 0
        assert not np.any((new_codes & 0x7F) == 0x7F)

        # Force amplitude spike in one block -> scale must grow cleanly, never shrink others
        w_spiked = w_orig.copy()
        w_spiked[:32, :32] *= 16.0
        grown = encode_ue8m0_block_scales(w_spiked, minimum_scales=orig_scales)
        assert int(grown[0, 0]) > int(orig_scales[0, 0])
        assert int(np.sum(grown.astype(np.int32) < orig_scales.astype(np.int32))) == 0

    # Fail closed on NaN codes and UE8M0 0xFF NaN scales
    with pytest.raises(ValueError, match="UE8M0 NaN"):
        ue8m0_to_float(np.array([[255]], dtype=np.uint8))
    with pytest.raises(ValueError, match="NaN E4M3FN"):
        dequantize_ue8m0_block_fp8(
            np.full((32, 32), 0x7F, dtype=np.uint8), np.full((1, 1), 127, dtype=np.uint8)
        )


def test_dsv41_wo_b_target_filter_and_loop_safe_alpha_schedule() -> None:
    """Only L14..37.attn.wo_b are editable; shared_experts, L0..13, L38..39, EXL3 fail closed."""
    from ablagent.adapters.exl3_blockfp8 import (
        Dsv41AlphaSchedule,
        dsv41_alpha_for_layer,
        dsv41_zone_for_layer,
        is_dsv41_wo_b_target,
        validate_dsv41_edit_layers,
        validate_dsv41_target_key,
    )

    assert validate_dsv41_edit_layers([37, 14, 24]) == [14, 24, 37]
    for ok_key in (
        "layers.14.attn.wo_b.weight",
        "layers.14.attn.wo_b.scale",
        "layers.24.attn.wo_b.weight",
        "layers.37.attn.wo_b.scale",
        "backbone.layers.35.attn.wo_b.weight",
    ):
        assert is_dsv41_wo_b_target(ok_key) is True
        layer_idx, _ = validate_dsv41_target_key(ok_key)
        assert 14 <= layer_idx <= 37

    rejected_keys = [
        # Frozen early & exit layers
        "layers.0.attn.wo_b.weight",
        "layers.13.attn.wo_b.weight",
        "layers.38.attn.wo_b.weight",
        "layers.38.attn.wo_b.scale",
        "layers.39.attn.wo_b.weight",
        # Shared experts strictly excluded
        "layers.14.shared_experts.w2.weight",
        "layers.24.shared_experts.down_proj.weight",
        "layers.35.mlp.shared_expert.down_proj.weight",
        # Routed experts & EXL3 trellis tensors strictly excluded
        "layers.24.moe.experts.0.w2.weight",
        "layers.24.mlp.experts.5.down_proj.weight",
        "layers.24.attn.wo_b.trellis",
        "layers.24.attn.wo_b.suh",
        "layers.24.attn.wo_b.svh",
        # Other dense attention/spine/aux tensors excluded
        "layers.24.attn.wo_a.weight",
        "layers.24.attn.wq_b.weight",
        "layers.14.engram.wkv.weight",
        "lm_head.weight",
    ]
    for bad_key in rejected_keys:
        assert is_dsv41_wo_b_target(bad_key) is False
        with pytest.raises(ValueError):
            validate_dsv41_target_key(bad_key)

    for bad_layers in ([], [13], [38], [39], [14, 14], [40]):
        with pytest.raises(ValueError):
            validate_dsv41_edit_layers(bad_layers)

    # Loop-safe per-band alpha schedule
    assert dsv41_alpha_for_layer(13) == 0.0
    assert dsv41_alpha_for_layer(14) == 3.0 and dsv41_zone_for_layer(14) == "prelude"
    assert dsv41_alpha_for_layer(23) == 3.0 and dsv41_zone_for_layer(23) == "prelude"
    assert dsv41_alpha_for_layer(24) == 1.0 and dsv41_zone_for_layer(24) == "core_looped"
    assert dsv41_alpha_for_layer(35) == 1.0 and dsv41_zone_for_layer(35) == "core_looped"
    assert dsv41_alpha_for_layer(36) == 2.0 and dsv41_zone_for_layer(36) == "coda"
    assert dsv41_alpha_for_layer(37) == 2.0 and dsv41_zone_for_layer(37) == "coda"
    assert dsv41_alpha_for_layer(38) == 0.0 and dsv41_zone_for_layer(38) == "frozen_exit"
    assert dsv41_alpha_for_layer(39) == 0.0 and dsv41_zone_for_layer(39) == "frozen_exit"

    with pytest.raises(ValueError, match="frozen or invalid layer"):
        Dsv41AlphaSchedule(overrides={38: 1.0})
    with pytest.raises(ValueError, match=r"finite and >= 0\.0"):
        Dsv41AlphaSchedule(alpha_core=-0.5)


@pytest.mark.parametrize("promote_from_exl3", [False, True])
def test_dsv41_transactional_build_verify_and_protected_subspaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    promote_from_exl3: bool,
) -> None:
    """End-to-end DeepSeek-V4.1 pack edit, readback verify, TE 3.0 export, and rollback."""
    from ablagent.adapters.exl3_blockfp8 import (
        Dsv41AlphaSchedule,
        build_derisked_dsv41_exl3_pack,
        verify_derisked_dsv41_exl3_pack,
    )
    from ablagent.adapters.exl3_blockfp8.cli import main as cli_main

    src_pack, base_fp8, bank_path = _make_synthetic_dsv41_pack(
        tmp_path, promote_from_exl3=promote_from_exl3
    )
    edit_layers = [14, 24, 36]
    # Use small loop-safe alphas so random 64x96 synthetic matrices stay well under LG-06 (<8%)
    schedule = Dsv41AlphaSchedule(alpha_prelude=0.4, alpha_core=0.15, alpha_coda=0.25)
    out_pack = tmp_path / f"dsv41-out-{int(promote_from_exl3)}"
    receipt_p = tmp_path / f"dsv41-receipt-{int(promote_from_exl3)}.json"

    receipt = build_derisked_dsv41_exl3_pack(
        source_pack_dir=src_pack,
        direction_bank_path=bank_path,
        output_dir=out_pack,
        layers=edit_layers,
        alpha_schedule=schedule,
        base_fp8_dir=base_fp8,
        receipt_path=receipt_p,
        candidate_name="B1-v2-test",
    )
    assert receipt["status"] == "S3_DSV41_EXL3_BLOCKFP8_EDIT_VERIFIED"
    assert receipt_p.is_file()
    ver = receipt["verification"]
    assert ver["passed"] is True
    assert ver["edited_matrices_count"] == 3
    assert ver["shared_experts_edited"] is False
    assert ver["total_shrunk_scale_count"] == 0
    assert ver["lg06_gate_passed"] is True
    assert ver["non_target_dense_tensors_mutated"] == 0
    assert ver["untouched_files_all_identical"] is True
    assert ver["protected_subspaces_verified"] is True
    assert all(v["lossless_identity_passed"] for v in receipt["alpha0_lossless_checks"].values())

    # Verify index.json replaced EXL3 wo_b keys with FP8 weight+scale keys
    idx_data = json.loads((out_pack / "model.safetensors.index.json").read_text())
    for layer_idx in edit_layers:
        assert f"layers.{layer_idx}.attn.wo_b.weight" in idx_data["weight_map"]
        assert f"layers.{layer_idx}.attn.wo_b.scale" in idx_data["weight_map"]
        assert f"layers.{layer_idx}.attn.wo_b.trellis" not in idx_data["weight_map"]
        assert f"layers.{layer_idx}.shared_experts.w2.weight" in idx_data["weight_map"]

    # Verify frozen shards L0, L38, L39 and EXL3 expert shards are byte-identical
    for frozen_name in (
        "dense-L00.safetensors",
        "dense-L38.safetensors",
        "dense-L39.safetensors",
        "exl3-layer-14.safetensors",
        "exl3-layer-24.safetensors",
        "engram-L01.bin",
        "dflash2/drafter.safetensors",
    ):
        assert sha256_file(src_pack / frozen_name) == sha256_file(out_pack / frozen_name)

    # Verify protected_subspaces.npz schema and unit norms for TE 3.0
    with np.load(out_pack / "protected_subspaces.npz") as pz:
        meta = json.loads(str(pz["metadata_json"]))
        assert meta["schema"] == "te3_protected_subspaces.v2"
        assert meta["shared_experts_edited"] is False
        assert meta["layers"] == edit_layers
        for layer_idx in edit_layers:
            u1 = pz[f"layers.{layer_idx}.attn.wo_b"]
            u2 = pz[f"backbone.layers.{layer_idx}.attn.wo_b"]
            assert u1.shape == (64, 1) and u1.dtype == np.float32
            assert np.array_equal(u1, u2)
            assert float(np.linalg.norm(u1)) == pytest.approx(1.0, abs=1e-6)

    # CLI verify-dsv41 succeeds cleanly
    cli_args = [
        "verify-dsv41",
        "--source-pack",
        str(src_pack),
        "--candidate-pack",
        str(out_pack),
        "--direction-bank",
        str(bank_path),
        "--layers",
        "14,24,36",
        "--alpha-prelude",
        "0.4",
        "--alpha-core",
        "0.15",
        "--alpha-coda",
        "0.25",
    ]
    if base_fp8 is not None:
        cli_args.extend(["--base-fp8-dir", str(base_fp8)])
    assert cli_main(cli_args) == 0

    # Refusing to overwrite when overwrite=False
    with pytest.raises(FileExistsError):
        build_derisked_dsv41_exl3_pack(
            source_pack_dir=src_pack,
            direction_bank_path=bank_path,
            output_dir=out_pack,
            layers=edit_layers,
            alpha_schedule=schedule,
            base_fp8_dir=base_fp8,
            overwrite=False,
        )

    # Receipt colliding with generated pack artifacts fails closed
    with pytest.raises(ValueError, match="collides"):
        build_derisked_dsv41_exl3_pack(
            source_pack_dir=src_pack,
            direction_bank_path=bank_path,
            output_dir=out_pack,
            layers=edit_layers,
            alpha_schedule=schedule,
            base_fp8_dir=base_fp8,
            receipt_path=out_pack / "protected_subspaces.npz",
            overwrite=True,
        )

    # Transactional rollback: failed receipt write restores previous committed pack intact
    orig_geom_sha = sha256_file(out_pack / "deployed-weight-geometry.json")
    orig_write = _write_text_atomic_for_dsv41_rollback(monkeypatch, receipt_p)
    try:
        with pytest.raises(OSError, match="injected receipt write failure"):
            build_derisked_dsv41_exl3_pack(
                source_pack_dir=src_pack,
                direction_bank_path=bank_path,
                output_dir=out_pack,
                layers=edit_layers,
                alpha_schedule=Dsv41AlphaSchedule(
                    alpha_prelude=0.2, alpha_core=0.1, alpha_coda=0.15
                ),
                base_fp8_dir=base_fp8,
                receipt_path=receipt_p,
                overwrite=True,
            )
    finally:
        monkeypatch.setattr(
            "ablagent.adapters.exl3_blockfp8.dsv41_edit._write_text_atomic", orig_write
        )
    assert sha256_file(out_pack / "deployed-weight-geometry.json") == orig_geom_sha
    assert not list(tmp_path.glob(f".{out_pack.name}.staging-*"))
    assert not list(tmp_path.glob(f".{out_pack.name}.backup-*"))

    # Tampering a non-target shared_experts byte must fail independent verification closed
    tampered_dense = out_pack / "dense-L24.safetensors"
    t_raw, t_meta = read_safetensors_all_raw(tampered_dense)
    dt_s, sh_s, raw_s = t_raw["layers.24.shared_experts.w2.weight"]
    mut_bytes = bytearray(raw_s)
    mut_bytes[0] ^= 0x01
    t_raw["layers.24.shared_experts.w2.weight"] = (dt_s, sh_s, bytes(mut_bytes))
    write_safetensors_raw(tampered_dense, t_raw, metadata=t_meta)

    bad_ver = verify_derisked_dsv41_exl3_pack(
        source_pack_dir=src_pack,
        candidate_pack_dir=out_pack,
        direction_bank_path=bank_path,
        layers=edit_layers,
        alpha_schedule=schedule,
        base_fp8_dir=base_fp8,
    )
    assert bad_ver["passed"] is False
    assert bad_ver["non_target_dense_tensors_mutated"] == 1
    assert any("non-target dense tensors mutated" in f for f in bad_ver["failures"])


def _write_text_atomic_for_dsv41_rollback(monkeypatch: pytest.MonkeyPatch, fail_path: Path):
    from ablagent.adapters.exl3_blockfp8 import dsv41_edit as dsv41_mod

    orig = dsv41_mod._write_text_atomic
    target = fail_path.resolve()

    def _wrapped(path: Path, text: str) -> None:
        if path.resolve() == target:
            raise OSError("injected receipt write failure")
        orig(path, text)

    monkeypatch.setattr(dsv41_mod, "_write_text_atomic", _wrapped)
    return orig
