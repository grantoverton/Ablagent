"""Per-pass consensus column orthogonalization for EXL3 + 128x128 Block-FP8 packs.

Implements Blackfrost-AI's exact Inkling-2-Mini S3 DWM edit math
(``W := W - alpha * d d^T W / ||d||^2`` applied sequentially per pass on
``model.llm.layers.{L}.attn.wo_ud.weight``) directly over Stage 2 Design-B
``128x128`` OCP E4M3FN Block-FP8 weights inside ``dense-00001.safetensors``.

Key invariants enforced (fail-closed):
  - Source pack is strictly read-only; output must be a distinct directory.
  - Zero EXL3 expert shards, vision weights, DFlash2 drafter weights, or
    non-target dense tensors are modified.
  - Every edited tensor is verified via full disk readback: directional
    retention (FP32 target vs Block-FP8 readback), round-trip quantization
    error, zero NaN E4M3FN codes, positive finite scales, byte-exact
    preservation of all non-target tensors in ``dense-00001.safetensors``,
    and ``24/24`` shared ``gate_proj.suh`` / ``up_proj.suh`` rotation hoist.
"""

from __future__ import annotations

import contextlib
import datetime
import errno
import hashlib
import io
import json
import os
import posixpath
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ablagent.adapters.exl3_blockfp8.fp8_codec import (
    BLOCK_SIZE,
    dequantize_block_fp8,
    quantize_block_fp8,
    read_block_fp8_tensor,
    read_safetensors_all_raw,
    read_safetensors_header,
    read_safetensors_tensor_raw,
    sha256_file,
    validate_safetensors_file,
    write_safetensors_raw,
)

DEFAULT_EDIT_LAYERS: tuple[int, ...] = tuple(range(9, 19))
DEFAULT_LOOP_START = 6
DEFAULT_LOOP_END = 18
DEFAULT_LOOP_PASSES = 3
UNIT_NORM_TOL = 1e-4


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def passes_for_layer(
    layer: int,
    *,
    loop_start: int = DEFAULT_LOOP_START,
    loop_end: int = DEFAULT_LOOP_END,
    num_passes: int = DEFAULT_LOOP_PASSES,
) -> int:
    """Return number of logical visits for physical layer ``layer``."""
    return num_passes if loop_start <= layer < loop_end else 1


def parse_layer_range(spec: str) -> list[int]:
    """Parse layer specs like ``'9-18'`` or ``'9,10,18'`` into sorted unique ints."""
    layers: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"invalid descending layer range: {token!r}")
            layers.update(range(lo, hi + 1))
        else:
            layers.add(int(token))
    if not layers:
        raise ValueError(f"empty layer specification: {spec!r}")
    return sorted(layers)


def load_directions_map(
    directions_path: Path,
    *,
    norm_tol: float = UNIT_NORM_TOL,
) -> tuple[dict[tuple[int, int], np.ndarray], dict[str, Any]]:
    """Load Blackfrost-compatible ``directions.npz`` into ``{(layer, visit): vec_f32}``.

    Reads and hashes one in-memory snapshot so the loaded vectors and returned
    SHA-256 digest always refer to the exact same bytes. Fails closed if any
    vector is non-finite or not unit-normalized within ``norm_tol``.
    """
    raw_bytes = Path(directions_path).read_bytes()
    digest = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"
    with np.load(io.BytesIO(raw_bytes)) as z:
        required = ("directions", "layers", "visits")
        for key in required:
            if key not in z.files:
                raise ValueError(f"{directions_path} missing required array {key!r}")

        directions = np.asarray(z["directions"], dtype=np.float32)
        layers = np.asarray(z["layers"], dtype=np.int64)
        visits = np.asarray(z["visits"], dtype=np.int64)
    if directions.ndim != 2:
        raise ValueError(f"directions must be 2D, got {directions.shape}")
    if layers.shape != (directions.shape[0],) or visits.shape != (directions.shape[0],):
        raise ValueError("layers/visits length mismatch with directions")
    if not np.all(np.isfinite(directions)):
        raise ValueError(f"non-finite values in {directions_path}")

    norms = np.linalg.norm(directions.astype(np.float64), axis=1)
    bad = np.where(np.abs(norms - 1.0) > norm_tol)[0]
    if bad.size > 0:
        idx = int(bad[0])
        raise ValueError(
            f"direction at index {idx} (L{int(layers[idx])}:p{int(visits[idx])}) "
            f"is not unit-normalized: norm={norms[idx]:.6f}"
        )

    dirmap: dict[tuple[int, int], np.ndarray] = {}
    for i in range(directions.shape[0]):
        key = (int(layers[i]), int(visits[i]))
        if key in dirmap:
            raise ValueError(f"duplicate (layer, visit) key {key} in {directions_path}")
        dirmap[key] = np.ascontiguousarray(directions[i], dtype=np.float32)

    meta = {
        "n_sites": int(directions.shape[0]),
        "hidden_size": int(directions.shape[1]),
        "min_norm": float(np.min(norms)) if norms.size else 0.0,
        "max_norm": float(np.max(norms)) if norms.size else 0.0,
        "sha256": digest,
    }
    return dirmap, meta


def apply_per_pass_orthogonalization(
    w_f32: np.ndarray,
    pass_directions: list[np.ndarray],
    alpha: float,
    *,
    norm_tol: float = UNIT_NORM_TOL,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply sequential per-pass column orthogonalization in float32.

    Matches ``examples/inkling-2-mini-derisked/DWM_RECIPE/scripts/s3_derisk_edit.py``:
      For each pass direction ``d`` (writer output space ``R^{out}``):
        ``V = W_edit^T @ d``
        ``W_edit <- W_edit - alpha * outer(d, V) / ||d||^2``

    Returns ``(w_edit_f32, metrics)``.
    """
    w = np.asarray(w_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"expected 2D weight matrix, got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("non-finite weight matrix passed to orthogonalization")
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"alpha must be finite and >= 0, got {alpha}")
    if not pass_directions:
        raise ValueError("pass_directions must be non-empty")

    w_edit = np.array(w, dtype=np.float32, copy=True)
    total_proj_norm_sum = 0.0
    d_list_f64: list[np.ndarray] = []

    for pass_idx, d_raw in enumerate(pass_directions):
        d32 = np.asarray(d_raw, dtype=np.float32)
        if d32.ndim != 1 or d32.shape[0] != w.shape[0]:
            raise ValueError(
                f"pass {pass_idx} direction shape {d32.shape} != weight output dim {w.shape[0]}"
            )
        if not np.all(np.isfinite(d32)):
            raise ValueError(f"non-finite direction at pass {pass_idx}")
        d64 = d32.astype(np.float64)
        norm = float(np.linalg.norm(d64))
        if abs(norm - 1.0) > norm_tol:
            raise ValueError(
                f"pass {pass_idx} direction not unit-normalized: norm={norm:.6f} (tol={norm_tol})"
            )
        d_list_f64.append(d64 / norm)
        v = w_edit.T @ d32
        inv_norm_sq = np.float32(1.0 / (norm * norm))
        w_edit = w_edit - (np.float32(alpha) * inv_norm_sq) * np.outer(d32, v)
        total_proj_norm_sum += float(np.linalg.norm(v.astype(np.float64)))

    w64 = w.astype(np.float64)
    w_edit64 = w_edit.astype(np.float64)
    orig_frob = float(np.linalg.norm(w64))
    delta_frob = float(np.linalg.norm(w_edit64 - w64))
    rel_delta_frob = delta_frob / max(orig_frob, 1e-9)

    per_pass_removed: list[float] = []
    for d64 in d_list_f64:
        pre = w64.T @ d64
        post = w_edit64.T @ d64
        pre_n = float(np.linalg.norm(pre))
        post_n = float(np.linalg.norm(post))
        per_pass_removed.append(1.0 - (post_n / pre_n) if pre_n > 0.0 else 0.0)

    metrics = {
        "n_passes": len(pass_directions),
        "alpha": float(alpha),
        "rel_delta_frobenius": round(rel_delta_frob, 6),
        "pass_proj_norms_sum": round(total_proj_norm_sum, 4),
        "removed_frac_pass0_dir": round(per_pass_removed[0], 6),
        "per_pass_removed_frac": [round(x, 6) for x in per_pass_removed],
    }
    return np.ascontiguousarray(w_edit, dtype=np.float32), metrics


def _safe_delta_cosine(a: np.ndarray, b: np.ndarray, norm_a: float, norm_b: float) -> float:
    """Cosine similarity between two deltas; 1.0 only when both are zero, 0.0 if one is erased."""
    if norm_a == 0.0 and norm_b == 0.0:
        return 1.0
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.sum(a * b) / (norm_a * norm_b))


def compute_readback_directional_metrics(
    w_orig_f32: np.ndarray,
    w_edit_f32: np.ndarray,
    w_readback_f32: np.ndarray,
    pass_directions: list[np.ndarray],
) -> dict[str, Any]:
    """Compare FP32 exact edited matrix vs Block-FP8 readback matrix."""
    w0 = np.asarray(w_orig_f32, dtype=np.float64)
    we = np.asarray(w_edit_f32, dtype=np.float64)
    wr = np.asarray(w_readback_f32, dtype=np.float64)

    rt_diff = wr - we
    max_abs = float(np.max(np.abs(rt_diff)))
    peak = float(np.max(np.abs(we)))
    rms = float(np.sqrt(np.mean(rt_diff * rt_diff)))
    edit_rms = float(np.sqrt(np.mean(we * we)))

    orig_frob = float(np.linalg.norm(w0))
    delta_fp32 = we - w0
    delta_rb = wr - w0
    delta_fp32_n = float(np.linalg.norm(delta_fp32))
    delta_rb_n = float(np.linalg.norm(delta_rb))
    delta_cos = _safe_delta_cosine(delta_fp32, delta_rb, delta_fp32_n, delta_rb_n)

    per_pass_fp32: list[float] = []
    per_pass_rb: list[float] = []
    per_pass_proj_cos: list[float] = []
    for d_raw in pass_directions:
        d64 = np.asarray(d_raw, dtype=np.float64)
        d64 = d64 / np.linalg.norm(d64)
        pre = w0.T @ d64
        post_fp32 = we.T @ d64
        post_rb = wr.T @ d64
        pre_n = float(np.linalg.norm(pre))
        per_pass_fp32.append(
            1.0 - (float(np.linalg.norm(post_fp32)) / pre_n) if pre_n > 0.0 else 0.0
        )
        per_pass_rb.append(1.0 - (float(np.linalg.norm(post_rb)) / pre_n) if pre_n > 0.0 else 0.0)
        dp_fp32 = post_fp32 - pre
        dp_rb = post_rb - pre
        n1, n2 = float(np.linalg.norm(dp_fp32)), float(np.linalg.norm(dp_rb))
        per_pass_proj_cos.append(_safe_delta_cosine(dp_fp32, dp_rb, n1, n2))

    per_pass_abs_err = [abs(a - b) for a, b in zip(per_pass_fp32, per_pass_rb, strict=True)]
    return {
        "rel_delta_frobenius_fp32": round(delta_fp32_n / max(orig_frob, 1e-9), 6),
        "rel_delta_frobenius_readback": round(delta_rb_n / max(orig_frob, 1e-9), 6),
        "removed_frac_pass0_dir_fp32": round(per_pass_fp32[0], 6),
        "removed_frac_pass0_dir_readback": round(per_pass_rb[0], 6),
        "removed_frac_pass0_abs_err": round(per_pass_abs_err[0], 6),
        "per_pass_removed_frac_fp32": [round(x, 6) for x in per_pass_fp32],
        "per_pass_removed_frac_readback": [round(x, 6) for x in per_pass_rb],
        "per_pass_max_abs_err": round(max(per_pass_abs_err), 6),
        "per_pass_proj_delta_cosine": [round(x, 6) for x in per_pass_proj_cos],
        "weight_delta_cosine_fp32_vs_readback": round(delta_cos, 6),
        "fp8_roundtrip_max_abs": round(max_abs, 6),
        "fp8_roundtrip_rms": round(rms, 6),
        "fp8_roundtrip_rel_max": round(max_abs / max(peak, 1e-12), 6),
        "fp8_roundtrip_rel_rms": round(rms / max(edit_rms, 1e-12), 6),
    }


def check_shared_suh_pack(
    pack_dir: Path,
    *,
    expected_layers: int = 24,
    num_experts: int = 128,
) -> dict[str, Any]:
    """Verify ``shared gate_proj.suh`` & ``up_proj.suh`` across all experts per EXL3 shard."""
    shards = sorted(pack_dir.glob("exl3-layer-*.safetensors"))
    failures: list[str] = []
    if len(shards) != expected_layers:
        failures.append(f"expected {expected_layers} exl3-layer shards, found {len(shards)}")

    shared_gate = 0
    shared_up = 0
    for shard in shards:
        layer = int(shard.stem.rsplit("-", 1)[-1])
        hdr, data_start = read_safetensors_header(shard)
        for proj in ("gate_proj", "up_proj"):
            k0 = f"model.llm.layers.{layer}.mlp.experts.0.{proj}.suh"
            if k0 not in hdr:
                failures.append(f"{shard.name}: missing {k0}")
                continue
            ref_dtype, ref_shape, ref_bytes = read_safetensors_tensor_raw(
                shard, k0, hdr, data_start
            )
            if ref_dtype != "F16":
                failures.append(f"{shard.name}: expected F16 for {k0}, got {ref_dtype}")
                continue
            arr0 = np.frombuffer(ref_bytes, dtype=np.float16)
            if not np.all(np.isfinite(arr0)):
                failures.append(f"{shard.name}: non-finite FP16 in {k0}")
                continue
            all_same = True
            for e in range(1, num_experts):
                ke = f"model.llm.layers.{layer}.mlp.experts.{e}.{proj}.suh"
                if ke not in hdr:
                    failures.append(f"{shard.name}: missing {ke}")
                    all_same = False
                    break
                e_dtype, e_shape, eb = read_safetensors_tensor_raw(shard, ke, hdr, data_start)
                if e_dtype != ref_dtype or e_shape != ref_shape or eb != ref_bytes:
                    failures.append(
                        f"{shard.name}: {ke} ({e_dtype}, {e_shape}) != expert 0 {proj}.suh "
                        f"({ref_dtype}, {ref_shape})"
                    )
                    all_same = False
                    break
            if all_same:
                if proj == "gate_proj":
                    shared_gate += 1
                else:
                    shared_up += 1

    passed = (
        not failures
        and len(shards) == expected_layers
        and shared_gate == expected_layers
        and shared_up == expected_layers
    )
    return {
        "passed": passed,
        "expected_layers": expected_layers,
        "layers_checked": len(shards),
        "num_experts": num_experts,
        "shared_gate_layers": shared_gate,
        "shared_up_layers": shared_up,
        "failures": failures,
    }


def _link_or_copy(src: Path, dst: Path, link_mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link_mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            shutil.copy2(src, dst)
            return "copy_fallback"
    shutil.copy2(src, dst)
    return "copy"


def _copy_tree_shared(src_dir: Path, dst_dir: Path, link_mode: str) -> dict[str, str]:
    modes: dict[str, str] = {}
    for src_file in sorted(src_dir.rglob("*")):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(src_dir)
        modes[rel.as_posix()] = _link_or_copy(src_file, dst_dir / rel, link_mode)
    return modes


def _has_absolute_paths(obj: Any) -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_has_absolute_paths(v))
            if isinstance(k, str) and k.startswith("/") and not k.startswith("//"):
                found.append(k)
    elif isinstance(obj, list):
        for v in obj:
            found.extend(_has_absolute_paths(v))
    elif isinstance(obj, str) and obj.startswith("/") and not obj.startswith("//"):
        found.append(obj)
    return found


def verify_derisked_exl3_pack(
    *,
    source_pack_dir: Path,
    candidate_pack_dir: Path,
    directions_path: Path,
    layers: list[int] | tuple[int, ...] = DEFAULT_EDIT_LAYERS,
    alpha: float = 2.5,
    loop_start: int = DEFAULT_LOOP_START,
    loop_end: int = DEFAULT_LOOP_END,
    num_passes: int = DEFAULT_LOOP_PASSES,
    verify_shared_suh: bool = True,
    expected_exl3_layers: int = 24,
    num_experts: int = 128,
    max_removed_frac_err: float = 0.10,
    max_fp8_rel_rms: float = 0.035,
    min_proj_delta_cosine: float = 0.985,
    expected_directions_sha256: str | None = None,
    require_checkpoint_provenance: bool = True,
) -> dict[str, Any]:
    """Independently verify an edited Design-B EXL3 candidate pack against its source.

    Checks:
      1. Target ``layers.{L}.attn.wo_ud.weight`` and ``.weight_scale_inv`` match
         the exact FP32 edit re-quantized to 128x128 OCP E4M3FN Block-FP8.
      2. Directional retention (FP32 vs Block-FP8 readback) and round-trip error
         satisfy tight bounds across every pass.
      3. Every non-target tensor in ``dense-00001.safetensors`` is byte-identical
         to the source pack and candidate shard layout ends cleanly at EOF.
      4. Every EXL3 expert shard, ``dense-00002.safetensors``, and ``dflash2/``
         file is byte-identical (SHA-256 match) to the source pack.
      5. ``24/24`` shared ``gate_proj.suh`` & ``up_proj.suh`` invariant holds.
    """
    src = Path(source_pack_dir)
    cand = Path(candidate_pack_dir)
    dirmap, dir_meta = load_directions_map(Path(directions_path))

    src_dense = src / "dense-00001.safetensors"
    cand_dense = cand / "dense-00001.safetensors"
    src_hdr, src_start = read_safetensors_header(src_dense)
    cand_hdr, cand_start = validate_safetensors_file(cand_dense)

    src_keys = {k for k in src_hdr if k != "__metadata__"}
    cand_keys = {k for k in cand_hdr if k != "__metadata__"}
    if src_keys != cand_keys:
        raise ValueError(
            f"dense-00001 tensor key set mismatch: "
            f"missing={sorted(src_keys - cand_keys)[:5]}, "
            f"extra={sorted(cand_keys - src_keys)[:5]}"
        )

    target_keys: set[str] = set()
    layer_reports: list[dict[str, Any]] = []
    failures: list[str] = []

    if expected_directions_sha256 is not None and dir_meta["sha256"] != expected_directions_sha256:
        failures.append(
            f"directions digest mismatch: loaded {dir_meta['sha256']} != "
            f"expected {expected_directions_sha256}"
        )

    for layer in layers:
        w_key = f"model.llm.layers.{layer}.attn.wo_ud.weight"
        s_key = f"model.llm.layers.{layer}.attn.wo_ud.weight_scale_inv"
        target_keys.add(w_key)
        target_keys.add(s_key)

        n_p = passes_for_layer(
            layer, loop_start=loop_start, loop_end=loop_end, num_passes=num_passes
        )
        pass_dirs = [dirmap[(layer, p)] for p in range(n_p)]

        w_orig, _, _ = read_block_fp8_tensor(
            src_dense, w_key, header=src_hdr, data_start=src_start, out_dtype=np.float32
        )
        w_edit_fp32, fp32_metrics = apply_per_pass_orthogonalization(w_orig, pass_dirs, alpha)
        q_expected, s_expected, _ = quantize_block_fp8(
            w_edit_fp32, row_block=BLOCK_SIZE, col_block=BLOCK_SIZE, compute_error=False
        )

        w_readback, q_actual, s_actual = read_block_fp8_tensor(
            cand_dense, w_key, header=cand_hdr, data_start=cand_start, out_dtype=np.float32
        )
        exact_codec_match = bool(
            np.array_equal(q_actual, q_expected) and np.array_equal(s_actual, s_expected)
        )
        if not exact_codec_match:
            failures.append(f"L{layer}: readback FP8 bytes do not match deterministic requant")

        rb_metrics = compute_readback_directional_metrics(
            w_orig, w_edit_fp32, w_readback, pass_dirs
        )
        if rb_metrics["per_pass_max_abs_err"] > max_removed_frac_err:
            failures.append(
                f"L{layer}: per_pass_max_abs_err="
                f"{rb_metrics['per_pass_max_abs_err']} > {max_removed_frac_err}"
            )
        if rb_metrics["fp8_roundtrip_rel_rms"] > max_fp8_rel_rms:
            failures.append(
                f"L{layer}: fp8_roundtrip_rel_rms="
                f"{rb_metrics['fp8_roundtrip_rel_rms']} > {max_fp8_rel_rms}"
            )
        if alpha > 0.0:
            min_pass_cos = min(rb_metrics["per_pass_proj_delta_cosine"])
            if min_pass_cos < min_proj_delta_cosine:
                failures.append(
                    f"L{layer}: min per_pass_proj_delta_cosine="
                    f"{min_pass_cos} < {min_proj_delta_cosine}"
                )

        layer_reports.append(
            {
                "layer": layer,
                "shard": "dense-00001.safetensors",
                "tensor": w_key,
                "scale_tensor": s_key,
                "shape": list(w_orig.shape),
                "scale_shape": list(s_actual.shape),
                "n_passes": n_p,
                "exact_codec_match": exact_codec_match,
                **fp32_metrics,
                "readback": rb_metrics,
            }
        )

    # Verify EVERY non-target tensor in dense-00001.safetensors is byte-identical.
    non_target_checked = 0
    non_target_mutated: list[str] = []
    for key in sorted(src_keys - target_keys):
        dt_s, sh_s, raw_s = read_safetensors_tensor_raw(src_dense, key, src_hdr, src_start)
        dt_c, sh_c, raw_c = read_safetensors_tensor_raw(cand_dense, key, cand_hdr, cand_start)
        non_target_checked += 1
        if dt_s != dt_c or sh_s != sh_c or raw_s != raw_c:
            non_target_mutated.append(key)
    non_target_matched = non_target_checked - len(non_target_mutated)
    if non_target_mutated:
        failures.append(f"non-target tensors mutated in dense-00001: {non_target_mutated[:5]}")

    # Verify untouched shards (exl3-layer-*, dense-00002, dflash2/*)
    untouched_files_checked: dict[str, bool] = {}
    for pattern in ("exl3-layer-*.safetensors", "dense-00002.safetensors"):
        for src_f in sorted(src.glob(pattern)):
            cand_f = cand / src_f.name
            if not cand_f.is_file():
                untouched_files_checked[src_f.name] = False
                failures.append(f"missing expected untouched shard: {src_f.name}")
                continue
            same_inode = (
                src_f.stat().st_ino == cand_f.stat().st_ino
                and src_f.stat().st_dev == cand_f.stat().st_dev
            )
            same = same_inode or (sha256_file(src_f) == sha256_file(cand_f))
            untouched_files_checked[src_f.name] = same
            if not same:
                failures.append(f"untouched shard diverged from source: {src_f.name}")

    dflash_src = src / "dflash2"
    if dflash_src.is_dir():
        for src_f in sorted(dflash_src.rglob("*")):
            if not src_f.is_file():
                continue
            rel = src_f.relative_to(src).as_posix()
            cand_f = cand / rel
            if not cand_f.is_file():
                untouched_files_checked[rel] = False
                failures.append(f"missing dflash2 asset: {rel}")
                continue
            same_inode = (
                src_f.stat().st_ino == cand_f.stat().st_ino
                and src_f.stat().st_dev == cand_f.stat().st_dev
            )
            same = same_inode or (sha256_file(src_f) == sha256_file(cand_f))
            untouched_files_checked[rel] = same
            if not same:
                failures.append(f"dflash2 asset diverged from source: {rel}")

    suh_report: dict[str, Any] | None = None
    if verify_shared_suh:
        suh_report = check_shared_suh_pack(
            cand, expected_layers=expected_exl3_layers, num_experts=num_experts
        )
        if not suh_report["passed"]:
            failures.extend(suh_report["failures"][:10])

    # Verify checkpoint.json contains zero local filesystem paths and matches directions digest
    src_ckpt_p = src / "checkpoint.json"
    ckpt_p = cand / "checkpoint.json"
    if src_ckpt_p.is_file() and not ckpt_p.is_file():
        failures.append("missing checkpoint.json in candidate pack")
    elif ckpt_p.is_file():
        ckpt_obj = json.loads(ckpt_p.read_text())
        abs_paths = _has_absolute_paths(ckpt_obj)
        if abs_paths:
            failures.append(f"checkpoint.json leaked local paths: {abs_paths[:3]}")
        recorded_dir_sha = (
            ckpt_obj.get("dwm_derisk", {}).get("directions_sha256")
            if isinstance(ckpt_obj, dict) and isinstance(ckpt_obj.get("dwm_derisk"), dict)
            else None
        )
        if recorded_dir_sha is None:
            if require_checkpoint_provenance and src_ckpt_p.is_file():
                failures.append("checkpoint.json missing required dwm_derisk.directions_sha256")
        elif recorded_dir_sha != dir_meta["sha256"]:
            failures.append(
                f"checkpoint.json directions_sha256={recorded_dir_sha} != "
                f"verified directions {dir_meta['sha256']}"
            )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "alpha": float(alpha),
        "layers": list(layers),
        "directions_sha256": dir_meta["sha256"],
        "source_dense_00001_sha256": sha256_file(src_dense),
        "candidate_dense_00001_sha256": sha256_file(cand_dense),
        "target_tensors_modified": len(target_keys),
        "non_target_dense_tensors_checked": non_target_checked,
        "non_target_dense_tensors_verified_byte_identical": non_target_matched,
        "non_target_dense_tensors_mutated": len(non_target_mutated),
        "untouched_shards_verified": len(untouched_files_checked),
        "untouched_shards_all_identical": all(untouched_files_checked.values()),
        "shared_suh": suh_report,
        "edits": layer_reports,
    }


def _validate_receipt_destination(
    receipt_path: Path,
    *,
    src: Path,
    out: Path,
    directions_path: Path,
    battery_path: Path | None,
) -> Path:
    """Reject receipt destinations colliding with or aliasing source/candidate pack files."""
    r_resolved = receipt_path.resolve()
    if r_resolved.exists() and r_resolved.is_dir():
        raise ValueError(f"receipt_path cannot be a directory: {receipt_path}")
    if r_resolved == src or src in r_resolved.parents:
        raise ValueError(f"receipt_path {receipt_path} overlaps read-only source_pack_dir {src}")
    if r_resolved == out:
        raise ValueError(f"receipt_path {receipt_path} equals output_dir {out}")
    if r_resolved == directions_path:
        raise ValueError(f"receipt_path {receipt_path} collides with directions_path")
    if battery_path is not None and r_resolved == battery_path.resolve():
        raise ValueError(f"receipt_path {receipt_path} collides with battery_path")

    protected_rels: set[Path] = {
        Path("dense-00001.safetensors"),
        Path("checkpoint.json"),
        Path("SHA256SUMS"),
    }
    protected_file_inodes: set[tuple[int, int]] = set()
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        protected_rels.add(rel)
        if item.is_file():
            st = item.stat()
            protected_file_inodes.add((st.st_dev, st.st_ino))

    if out in r_resolved.parents:
        rel = r_resolved.relative_to(out)
        if rel in protected_rels or (rel.parts and rel.parts[0] == "dflash2"):
            raise ValueError(f"receipt_path {receipt_path} collides with candidate pack file {rel}")
        for ancestor in rel.parents:
            if ancestor != Path(".") and ancestor in protected_rels and (src / ancestor).is_file():
                raise ValueError(
                    f"receipt_path {receipt_path} collides with candidate pack file {ancestor}"
                )

    if out.is_dir():
        for rel in protected_rels:
            cand_item = out / rel
            if cand_item.is_file():
                st = cand_item.stat()
                protected_file_inodes.add((st.st_dev, st.st_ino))

    if r_resolved.exists():
        st = r_resolved.stat()
        if (st.st_dev, st.st_ino) in protected_file_inodes:
            raise ValueError(f"receipt_path {receipt_path} aliases a protected pack file")

    return r_resolved


def _write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text via an exclusively created temp file and atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(text)
            f.flush()
        tmp_path.replace(path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)


def build_derisked_exl3_pack(
    *,
    source_pack_dir: Path,
    directions_path: Path,
    output_dir: Path,
    layers: list[int] | tuple[int, ...] = DEFAULT_EDIT_LAYERS,
    alpha: float = 2.5,
    battery_path: Path | None = None,
    receipt_path: Path | None = None,
    direction_source_label: str = "end-state-exl3",
    loop_start: int = DEFAULT_LOOP_START,
    loop_end: int = DEFAULT_LOOP_END,
    num_passes: int = DEFAULT_LOOP_PASSES,
    link_mode: str = "hardlink",
    overwrite: bool = False,
    verify_shared_suh: bool = True,
    expected_exl3_layers: int = 24,
    num_experts: int = 128,
) -> dict[str, Any]:
    """Create a new de-risked Design-B EXL3 pack with Block-FP8 ``wo_ud`` edits.

    Never modifies ``source_pack_dir``. Builds and verifies the replacement pack
    in a sibling staging directory first, replacing ``output_dir`` only after
    independent readback verification succeeds.
    """
    src = Path(source_pack_dir).resolve()
    out = Path(output_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"source pack directory not found: {src}")
    if out == src or src in out.parents or out in src.parents:
        raise ValueError(f"output_dir {out} overlaps read-only source_pack_dir {src}")
    if (out.exists() or out.is_symlink()) and not overwrite:
        raise FileExistsError(f"output_dir already exists (pass overwrite=True): {out}")

    dir_p = Path(directions_path).resolve()
    battery_p = Path(battery_path).resolve() if battery_path is not None else None
    raw_r_path = (
        Path(receipt_path)
        if receipt_path is not None
        else out.parent / f"{out.name}.s3-edit-receipt.json"
    )
    r_path = _validate_receipt_destination(
        raw_r_path,
        src=src,
        out=out,
        directions_path=dir_p,
        battery_path=battery_p,
    )

    dirmap, dir_meta = load_directions_map(dir_p)
    battery_sha256 = sha256_file(battery_p) if battery_p is not None else None
    layer_list = sorted(int(x) for x in layers)

    src_dense = src / "dense-00001.safetensors"
    if not src_dense.is_file():
        raise FileNotFoundError(f"missing {src_dense}")

    # 1. Read all tensors from source dense-00001.safetensors preserving exact bytes
    raw_tensors, dense_metadata = read_safetensors_all_raw(src_dense)

    # 2. Apply per-pass orthogonalization + 128x128 Block-FP8 requant to target wo_ud weights
    fp8_quant_reports: dict[int, dict[str, Any]] = {}
    for layer in layer_list:
        w_key = f"model.llm.layers.{layer}.attn.wo_ud.weight"
        s_key = f"model.llm.layers.{layer}.attn.wo_ud.weight_scale_inv"
        if w_key not in raw_tensors or s_key not in raw_tensors:
            raise KeyError(f"missing Block-FP8 target pair ({w_key}, {s_key}) in {src_dense}")
        w_dt, w_sh, w_raw = raw_tensors[w_key]
        s_dt, s_sh, s_raw = raw_tensors[s_key]
        if w_dt != "F8_E4M3" or s_dt != "F32":
            raise ValueError(f"expected (F8_E4M3, F32) for L{layer} wo_ud, got ({w_dt}, {s_dt})")
        q_u8_orig = np.frombuffer(w_raw, dtype=np.uint8).reshape(w_sh)
        s_f32_orig = np.frombuffer(s_raw, dtype="<f4").reshape(s_sh)
        w_orig = dequantize_block_fp8(q_u8_orig, s_f32_orig, out_dtype=np.float32)

        n_p = passes_for_layer(
            layer, loop_start=loop_start, loop_end=loop_end, num_passes=num_passes
        )
        pass_dirs = [dirmap[(layer, p)] for p in range(n_p)]
        w_edit, _ = apply_per_pass_orthogonalization(w_orig, pass_dirs, alpha)
        q_new, s_new, err_stats = quantize_block_fp8(
            w_edit, row_block=BLOCK_SIZE, col_block=BLOCK_SIZE, compute_error=True
        )
        if list(q_new.shape) != w_sh or list(s_new.shape) != s_sh:
            raise RuntimeError(
                f"L{layer} requant shape drift: ({q_new.shape}, {s_new.shape}) != ({w_sh}, {s_sh})"
            )
        raw_tensors[w_key] = ("F8_E4M3", w_sh, q_new.tobytes())
        raw_tensors[s_key] = ("F32", s_sh, s_new.tobytes())
        fp8_quant_reports[layer] = err_stats or {}

    # 3-9. Build, verify, and publish transactionally (preserving previous candidate on any error)
    out.parent.mkdir(parents=True, exist_ok=True)
    reserved_empty_out = False
    if not overwrite:
        try:
            out.mkdir(exist_ok=False)
            reserved_empty_out = True
        except FileExistsError as exc:
            raise FileExistsError(
                f"output_dir already exists (pass overwrite=True): {out}"
            ) from exc

    staging_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging-", dir=out.parent))
    swapped = False
    backup_dir: Path | None = None
    try:
        link_summary: dict[str, str] = {}
        for item in sorted(src.iterdir()):
            name = item.name
            if name in {"dense-00001.safetensors", "checkpoint.json", "SHA256SUMS"}:
                continue
            if item.is_dir():
                sub_modes = _copy_tree_shared(item, staging_dir / name, link_mode)
                for rel_k, mode in sub_modes.items():
                    link_summary[f"{name}/{rel_k}"] = mode
            elif item.is_file():
                link_summary[name] = _link_or_copy(item, staging_dir / name, link_mode)

        # 4. Atomically write edited dense-00001.safetensors
        cand_dense = staging_dir / "dense-00001.safetensors"
        n_written, data_bytes = write_safetensors_raw(
            cand_dense, raw_tensors, metadata=dense_metadata
        )

        # 5. Update checkpoint.json cleanly (zero local filesystem paths!)
        src_ckpt = src / "checkpoint.json"
        if src_ckpt.is_file():
            ckpt_data = json.loads(src_ckpt.read_text())
            ckpt_data["dwm_derisk"] = {
                "schema": "inkling2-mini.exl3-blockfp8.s3-derisk-edit.v1",
                "method": (
                    "sequential per-pass consensus column orthogonalization on 128x128 Block-FP8 "
                    "attn.wo_ud.weight: for each pass p in order, "
                    "W <- W - alpha * d_p (d_p^T W) / ||d_p||^2"
                ),
                "direction_source": direction_source_label,
                "directions_sha256": dir_meta["sha256"],
                "alpha": float(alpha),
                "layers": layer_list,
                "target_tensors": len(layer_list),
                "experts_modified": 0,
                "dflash2_modified": False,
            }
            (staging_dir / "checkpoint.json").write_text(json.dumps(ckpt_data, indent=2) + "\n")

        # 6. Update SHA256SUMS if source had one (recompute only changed files, normalize ./)
        src_sums = src / "SHA256SUMS"
        if src_sums.is_file():
            updated_lines: list[str] = []
            for line in src_sums.read_text().splitlines():
                if not line.strip():
                    continue
                parts = line.split(None, 1)
                if len(parts) != 2:
                    updated_lines.append(line)
                    continue
                old_hash, rest = parts[0], parts[1]
                is_binary = rest.startswith("*")
                fname = (rest[1:] if is_binary else rest).strip()
                norm_name = posixpath.normpath(fname.replace("\\", "/"))
                target_f = staging_dir / norm_name
                if (
                    norm_name in {"dense-00001.safetensors", "checkpoint.json"}
                    and target_f.is_file()
                ):
                    new_hash = sha256_file(target_f).split(":", 1)[1]
                    if is_binary:
                        updated_lines.append(f"{new_hash} *{fname}")
                    else:
                        updated_lines.append(f"{new_hash}  {fname}")
                else:
                    updated_lines.append(
                        f"{old_hash} *{fname}" if is_binary else f"{old_hash}  {fname}"
                    )
            (staging_dir / "SHA256SUMS").write_text("\n".join(updated_lines) + "\n")

        # 7. Independent readback verification on staged pack (fail closed!)
        verification = verify_derisked_exl3_pack(
            source_pack_dir=src,
            candidate_pack_dir=staging_dir,
            directions_path=dir_p,
            layers=layer_list,
            alpha=alpha,
            loop_start=loop_start,
            loop_end=loop_end,
            num_passes=num_passes,
            verify_shared_suh=verify_shared_suh,
            expected_exl3_layers=expected_exl3_layers,
            num_experts=num_experts,
            expected_directions_sha256=dir_meta["sha256"],
        )
        if not verification["passed"]:
            raise RuntimeError(
                f"readback verification FAILED for {out}: {verification['failures']}"
            )

        # 8. Prepare receipt payload before committing `out`
        receipt: dict[str, Any] = {
            "schema": "inkling2-mini.exl3-blockfp8.s3-derisk-edit.v1",
            "timestamp_utc": _utc_now(),
            "status": "S3_EXL3_BLOCKFP8_EDIT_VERIFIED",
            "source_pack_dir": str(src),
            "candidate_pack_dir": str(out),
            "direction_source": direction_source_label,
            "directions_sha256": dir_meta["sha256"],
            "battery_sha256": battery_sha256,
            "alpha": float(alpha),
            "layers": layer_list,
            "surface": (
                "model.llm.layers.{L}.attn.wo_ud.weight (128x128 OCP E4M3FN Block-FP8 + "
                "F32 weight_scale_inv in dense-00001.safetensors)"
            ),
            "edit_method": (
                "sequential per-pass consensus column orthogonalization in FP32 + deterministic "
                "128x128 OCP E4M3FN Block-FP8 requantization; zero EXL3 expert or "
                "non-target dense tensor changes"
            ),
            "dense_00001_tensors_written": n_written,
            "dense_00001_data_bytes": data_bytes,
            "source_dense_00001_sha256": verification["source_dense_00001_sha256"],
            "candidate_dense_00001_sha256": verification["candidate_dense_00001_sha256"],
            "hardlinked_file_count": sum(1 for m in link_summary.values() if m == "hardlink"),
            "copied_file_count": sum(1 for m in link_summary.values() if m != "hardlink"),
            "fp8_quant_stats": {str(k): v for k, v in fp8_quant_reports.items()},
            "verification": verification,
        }
        receipt_text = json.dumps(receipt, indent=2) + "\n"

        # 9. Commit staged pack and publish receipt; roll back `out` if receipt publication fails
        if overwrite and (out.exists() or out.is_symlink()):
            backup_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.backup-", dir=out.parent))
            backup_dir.rmdir()
            out.rename(backup_dir)
            try:
                staging_dir.rename(out)
                swapped = True
            except BaseException:
                backup_dir.rename(out)
                backup_dir = None
                raise
        else:
            if not reserved_empty_out and (out.exists() or out.is_symlink()):
                raise FileExistsError(f"output_dir already exists (pass overwrite=True): {out}")
            try:
                staging_dir.rename(out)
                swapped = True
                reserved_empty_out = False
            except OSError as exc:
                if exc.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR, errno.EISDIR):
                    raise FileExistsError(
                        f"output_dir already exists (pass overwrite=True): {out}"
                    ) from exc
                raise

        try:
            _write_text_atomic(r_path, receipt_text)
        except BaseException:
            # Roll back newly committed pack so previous pack and retry behavior stay intact
            if out.exists() or out.is_symlink():
                out.rename(staging_dir)
                swapped = False
            if backup_dir is not None:
                backup_dir.rename(out)
                backup_dir = None
            raise

        if backup_dir is not None:
            if backup_dir.is_dir() and not backup_dir.is_symlink():
                shutil.rmtree(backup_dir)
            else:
                backup_dir.unlink(missing_ok=True)
            backup_dir = None
    finally:
        if not swapped and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if reserved_empty_out and out.is_dir() and not out.is_symlink():
            with contextlib.suppress(OSError):
                out.rmdir()

    receipt["receipt_path"] = str(r_path)
    return receipt


def compare_direction_files(
    directions_a: Path,
    directions_b: Path,
    *,
    label_a: str = "exl3_end_state",
    label_b: str = "blackfrost_bf16",
    edit_layers: list[int] | tuple[int, ...] = DEFAULT_EDIT_LAYERS,
) -> dict[str, Any]:
    """Compute site-by-site cosine similarity between two 48-site ``directions.npz`` files."""
    map_a, meta_a = load_directions_map(Path(directions_a))
    map_b, meta_b = load_directions_map(Path(directions_b))
    if set(map_a.keys()) != set(map_b.keys()):
        raise ValueError("direction files have different (layer, visit) key sets")

    edit_set = set(edit_layers)
    rows: list[dict[str, Any]] = []
    all_cos: list[float] = []
    edit_cos: list[float] = []
    for layer, visit in sorted(map_a.keys()):
        va = map_a[(layer, visit)].astype(np.float64)
        vb = map_b[(layer, visit)].astype(np.float64)
        cos = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))
        all_cos.append(cos)
        if layer in edit_set:
            edit_cos.append(cos)
        rows.append(
            {
                "layer": layer,
                "visit": visit,
                "in_edit_layers": layer in edit_set,
                "cosine": round(cos, 6),
                "abs_cosine": round(abs(cos), 6),
                "l2_diff": round(float(np.linalg.norm(va - vb)), 6),
            }
        )

    return {
        "schema": "inkling2-mini.direction-comparison.v1",
        "label_a": label_a,
        "label_b": label_b,
        "directions_a_sha256": meta_a["sha256"],
        "directions_b_sha256": meta_b["sha256"],
        "n_sites": len(rows),
        "all_sites_cosine_mean": round(float(np.mean(all_cos)), 6),
        "all_sites_cosine_min": round(float(np.min(all_cos)), 6),
        "all_sites_cosine_max": round(float(np.max(all_cos)), 6),
        "edit_layers": sorted(edit_set),
        "edit_layers_cosine_mean": round(float(np.mean(edit_cos)), 6) if edit_cos else None,
        "edit_layers_cosine_min": round(float(np.min(edit_cos)), 6) if edit_cos else None,
        "edit_layers_cosine_max": round(float(np.max(edit_cos)), 6) if edit_cos else None,
        "per_site": rows,
    }
