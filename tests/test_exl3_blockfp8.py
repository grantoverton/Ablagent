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

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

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
    dequantize_block_fp8,
    f32_to_e4m3fn,
    quantize_block_fp8,
    read_safetensors_all_raw,
    sha256_file,
    write_safetensors_raw,
)
from ablagent.adapters.exl3_blockfp8.mlx_capture import (
    Inkling2LoopCaptureSession,
    canonical_visit_order,
    expected_visits_map,
    run_s2_direction_battery,
)
from ablagent.adapters.exl3_blockfp8.mlx_eval import (
    extract_final_channel,
    prompt_nll_f64,
    refusal_score,
    score_logits_pair_f64,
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

    # Verify SHA256SUMS was cleanly updated for dense-00001.safetensors
    sums_text = (cand_dir / "SHA256SUMS").read_text()
    assert receipt["candidate_dense_00001_sha256"].split(":")[1] in sums_text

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
