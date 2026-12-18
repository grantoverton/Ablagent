"""Loop-safe DeepSeek-V4.1-Flash-1214 EXL3 + 32x32 UE8M0 Block-FP8 DWM adapter.

Implements surgical Domain Weight Modification (DWM) over the ``attn.wo_b``
dense spine of an EXL3-hybrid DeepSeek-V4.1-Flash-1214 pack without touching
EXL3 routed-expert trellis shards, ``shared_experts``, ``L0..13``, frozen
exit layers ``L38..39``, Engram tables, vision weights, or DSpark/DFlash2
drafter assets.

Key invariants enforced (fail-closed):
  - Target surface is strictly restricted to ``layers.{14..37}.attn.wo_b``
    (``F8_E4M3`` weight + ``F8_E8M0`` ``[32, 32]`` UE8M0 scale); any attempt to
    target ``shared_experts``, ``L0..13``, ``L38..39``, routed experts, or EXL3
    trellis tensors raises ``ValueError``.
  - Loop-safe per-band ``alpha`` schedule prevents over-reflection under ``R=2``
    recurrent depth (default: ``L14..23 = 3.0``, ``L24..35 = 1.0``,
    ``L36..37 = 2.0``).
  - FP32 residual-write projection with float64 per-row L2 norm restoration and
    ``deepseek_v41_e4m3fn_ue8m0_32x32_preserve_or_grow_v1`` requantization:
    ``shrunk_scale_count == 0``, byte-exact ``alpha == 0.0`` round-trip
    (``0`` changed code bytes, ``0`` changed scale bytes), and LG-06 gate
    (``deployed_relative_l2 < 8.0%``).
  - Transactional sibling-staging commit: source pack is strictly read-only,
    all untouched shards are hardlink-shared or copied byte-identically,
    every non-target tensor inside every rewritten ``dense-L{L:02d}.safetensors``
    is independently SHA-256 verified, and ``protected_subspaces.npz`` +
    ``deployed-weight-geometry.json`` are emitted cleanly with zero local
    filesystem path leaks inside pack metadata.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import errno
import hashlib
import io
import json
import posixpath
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ablagent.adapters.exl3_blockfp8.dwm_edit import (
    _copy_tree_shared,
    _has_absolute_paths,
    _link_or_copy,
    _validate_receipt_destination,
    _write_text_atomic,
)
from ablagent.adapters.exl3_blockfp8.fp8_codec import (
    UE8M0_BLOCK_SIZE,
    UE8M0_CODEC_ID,
    dequantize_ue8m0_block_fp8,
    quantize_ue8m0_block_fp8,
    read_safetensors_all_raw,
    read_safetensors_header,
    read_safetensors_tensor_raw,
    read_ue8m0_block_fp8_tensor,
    sha256_file,
    validate_safetensors_file,
    write_safetensors_raw,
)

DSV41_TOTAL_LAYERS = 40
DSV41_DEFAULT_EDIT_LAYERS: tuple[int, ...] = tuple(range(14, 38))
DSV41_FROZEN_EARLY_LAYERS: frozenset[int] = frozenset(range(0, 14))
DSV41_FROZEN_EXIT_LAYERS: frozenset[int] = frozenset((38, 39))
DSV41_PRELUDE_LAYERS: frozenset[int] = frozenset(range(14, 24))
DSV41_CORE_LOOPED_LAYERS: frozenset[int] = frozenset(range(24, 36))
DSV41_CODA_LAYERS: frozenset[int] = frozenset((36, 37))

DSV41_DEFAULT_ALPHA_PRELUDE = 3.0
DSV41_DEFAULT_ALPHA_CORE = 1.0
DSV41_DEFAULT_ALPHA_CODA = 2.0
DSV41_LG06_MAX_REL_L2 = 0.08
DSV41_PROTECTED_SUBSPACES_SCHEMA = "te3_protected_subspaces.v2"

_WO_B_KEY_RE = re.compile(
    r"^(?:(?:model|backbone)\.)?layers\.(\d+)\.attn\.wo_b(?:\.(weight|scale))?$"
)
_EXL3_SUFFIXES = (".trellis", ".suh", ".svh", ".qweight", ".qscale")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def dsv41_zone_for_layer(layer_idx: int) -> str:
    """Return the architectural loop zone for a DeepSeek-V4.1-Flash layer."""
    if layer_idx in DSV41_FROZEN_EARLY_LAYERS:
        return "frozen_early"
    if layer_idx in DSV41_PRELUDE_LAYERS:
        return "prelude"
    if layer_idx in DSV41_CORE_LOOPED_LAYERS:
        return "core_looped"
    if layer_idx in DSV41_CODA_LAYERS:
        return "coda"
    if layer_idx in DSV41_FROZEN_EXIT_LAYERS:
        return "frozen_exit"
    raise ValueError(
        f"layer {layer_idx} out of bounds for DeepSeek-V4.1-Flash (0..{DSV41_TOTAL_LAYERS - 1})"
    )


@dataclasses.dataclass(frozen=True)
class Dsv41AlphaSchedule:
    """Loop-safe per-band DWM alpha schedule for DeepSeek-V4.1-Flash-1214."""

    alpha_prelude: float = DSV41_DEFAULT_ALPHA_PRELUDE
    alpha_core: float = DSV41_DEFAULT_ALPHA_CORE
    alpha_coda: float = DSV41_DEFAULT_ALPHA_CODA
    overrides: Mapping[int, float] | None = None

    def __post_init__(self) -> None:
        for name, val in (
            ("alpha_prelude", self.alpha_prelude),
            ("alpha_core", self.alpha_core),
            ("alpha_coda", self.alpha_coda),
        ):
            if isinstance(val, bool) or not np.isfinite(val) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")
        if self.overrides is not None:
            for layer_idx, val in self.overrides.items():
                if layer_idx not in DSV41_DEFAULT_EDIT_LAYERS:
                    raise ValueError(
                        f"alpha override for frozen or invalid layer L{layer_idx} is forbidden"
                    )
                if isinstance(val, bool) or not np.isfinite(val) or float(val) < 0.0:
                    raise ValueError(
                        f"alpha override at L{layer_idx} must be finite and >= 0.0, got {val!r}"
                    )

    def alpha_for_layer(self, layer_idx: int) -> float:
        if self.overrides is not None and layer_idx in self.overrides:
            return float(self.overrides[layer_idx])
        if layer_idx in DSV41_PRELUDE_LAYERS:
            return float(self.alpha_prelude)
        if layer_idx in DSV41_CORE_LOOPED_LAYERS:
            return float(self.alpha_core)
        if layer_idx in DSV41_CODA_LAYERS:
            return float(self.alpha_coda)
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "L0..13": "frozen",
            "L14..23": float(self.alpha_prelude),
            "L24..35": float(self.alpha_core),
            "L36..37": float(self.alpha_coda),
            "L38..39": "frozen",
        }
        if self.overrides:
            out["overrides"] = {str(k): float(v) for k, v in sorted(self.overrides.items())}
        return out


def dsv41_alpha_for_layer(
    layer_idx: int,
    *,
    alpha_prelude: float = DSV41_DEFAULT_ALPHA_PRELUDE,
    alpha_core: float = DSV41_DEFAULT_ALPHA_CORE,
    alpha_coda: float = DSV41_DEFAULT_ALPHA_CODA,
) -> float:
    """Return the loop-safe DWM alpha for ``layer_idx`` (0.0 for frozen layers)."""
    return Dsv41AlphaSchedule(
        alpha_prelude=alpha_prelude,
        alpha_core=alpha_core,
        alpha_coda=alpha_coda,
    ).alpha_for_layer(layer_idx)


def validate_dsv41_edit_layers(
    layers: Sequence[int],
    *,
    allowed_layers: Sequence[int] = DSV41_DEFAULT_EDIT_LAYERS,
) -> list[int]:
    """Validate and sort DeepSeek-V4.1-Flash editable layers (strictly within L14..37)."""
    if not layers:
        raise ValueError("DeepSeek-V4.1 edit layers must be non-empty")
    allowed = set(allowed_layers)
    seen: set[int] = set()
    for raw in layers:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"layer index must be int, got {raw!r}")
        if raw in seen:
            raise ValueError(f"duplicate layer index L{raw}")
        seen.add(raw)
        if raw in DSV41_FROZEN_EARLY_LAYERS:
            raise ValueError(f"layer L{raw} is in frozen early zone (L0..13)")
        if raw in DSV41_FROZEN_EXIT_LAYERS:
            raise ValueError(f"layer L{raw} is in frozen exit zone (L38..39)")
        if raw not in allowed:
            raise ValueError(
                f"layer L{raw} is outside allowed DeepSeek-V4.1 edit surface {sorted(allowed)}"
            )
    return sorted(seen)


def validate_dsv41_target_key(
    key: str,
    *,
    allowed_layers: Sequence[int] = DSV41_DEFAULT_EDIT_LAYERS,
) -> tuple[int, str]:
    """Strictly validate that ``key`` targets ``layers.{14..37}.attn.wo_b`` only.

    Rejects ``shared_experts``, routed ``experts``, EXL3 trellis tensors
    (``.trellis`` / ``.suh`` / ``.svh``), frozen ``L0..13`` and ``L38..39``,
    Engram tables, vision towers, LM heads, and drafter weights.
    """
    if not isinstance(key, str) or not key:
        raise ValueError(f"invalid tensor key: {key!r}")
    if any(key.endswith(suf) for suf in _EXL3_SUFFIXES):
        raise ValueError(f"EXL3 trellis tensor {key!r} is strictly read-only")
    if "shared_experts" in key or "shared_expert" in key:
        raise ValueError(f"shared_experts tensor {key!r} is excluded from DeepSeek-V4.1 DWM")
    if ".experts." in key or "mlp.experts" in key or "moe.experts" in key:
        raise ValueError(f"routed expert tensor {key!r} is strictly read-only")
    m = _WO_B_KEY_RE.match(key)
    if m is None:
        raise ValueError(
            f"tensor {key!r} is not a DeepSeek-V4.1 attn.wo_b target "
            "(only layers.{14..37}.attn.wo_b.{weight,scale} are editable)"
        )
    layer_idx = int(m.group(1))
    validate_dsv41_edit_layers([layer_idx], allowed_layers=allowed_layers)
    suffix = m.group(2) or "base"
    return layer_idx, suffix


def is_dsv41_wo_b_target(
    key: str,
    *,
    allowed_layers: Sequence[int] = DSV41_DEFAULT_EDIT_LAYERS,
) -> bool:
    """Return True iff ``key`` is an allowed ``L14..37.attn.wo_b`` target tensor."""
    try:
        validate_dsv41_target_key(key, allowed_layers=allowed_layers)
        return True
    except ValueError:
        return False


def normalize_direction_f32(direction: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    """Normalize a 1D direction vector to unit L2 norm in float32 (float64 norm)."""
    d = np.asarray(direction, dtype=np.float32)
    if d.ndim != 1 or not np.all(np.isfinite(d)):
        raise ValueError("direction must be a finite 1D vector")
    norm = float(np.linalg.norm(d.astype(np.float64)))
    if norm <= eps:
        raise ValueError(f"direction norm {norm} <= {eps}")
    return np.ascontiguousarray(d / np.float32(norm), dtype=np.float32)


def project_residual_write_row_norm(
    weight: np.ndarray,
    direction: np.ndarray,
    alpha: float,
    *,
    passes: int = 1,
    norm_restore: bool = True,
    norm_restore_mode: str = "row",
    row_chunk: int = 128,
) -> np.ndarray:
    """Apply FP32 residual-write DWM with float64 per-row (or global) L2 norm restoration.

    Matches Blackfrost's ``blackfrost_engine.dwm.project_residual_write``:
      - Executed orientation ``[residual_out, input]``.
      - For ``alpha == 0.0`` or ``passes == 0``, returns an exact FP32 copy so
        down-stream ``preserve_or_grow`` requantization changes ``0`` bytes.
    """
    src = np.asarray(weight)
    if src.ndim != 2 or not np.all(np.isfinite(src)):
        raise ValueError("weight must be a finite rank-2 matrix")
    if isinstance(passes, bool) or not isinstance(passes, int) or passes < 0:
        raise ValueError(f"passes must be a non-negative int, got {passes!r}")
    if row_chunk < 1:
        raise ValueError(f"row_chunk must be positive, got {row_chunk!r}")
    if isinstance(alpha, bool) or not np.isfinite(alpha) or float(alpha) < 0.0:
        raise ValueError(f"alpha must be finite and >= 0.0, got {alpha!r}")
    if norm_restore_mode not in {"row", "global"}:
        raise ValueError(f"norm_restore_mode must be 'row' or 'global', got {norm_restore_mode!r}")

    d = normalize_direction_f32(direction)
    if d.shape[0] != src.shape[0]:
        raise ValueError(f"direction width {d.shape[0]} != weight residual_out {src.shape[0]}")

    edited = np.array(src, dtype=np.float32, copy=True, order="C")
    if passes == 0 or float(alpha) == 0.0:
        return edited

    def _row_norms(val: np.ndarray) -> np.ndarray:
        res = np.empty(val.shape[0], dtype=np.float64)
        for start in range(0, val.shape[0], row_chunk):
            stop = min(start + row_chunk, val.shape[0])
            chunk = val[start:stop].astype(np.float64)
            res[start:stop] = np.sqrt(np.sum(chunk * chunk, axis=1))
        return res

    def _global_norm(val: np.ndarray) -> float:
        total = 0.0
        for start in range(0, val.shape[0], row_chunk):
            stop = min(start + row_chunk, val.shape[0])
            chunk = val[start:stop].astype(np.float64)
            total += float(np.sum(chunk * chunk))
        return float(np.sqrt(total))

    a32 = np.float32(alpha)
    for _ in range(passes):
        if norm_restore and norm_restore_mode == "row":
            orig_row_n = _row_norms(edited)
            orig_glob_n = None
        elif norm_restore:
            orig_row_n = None
            orig_glob_n = _global_norm(edited)
        else:
            orig_row_n = None
            orig_glob_n = None

        component = d @ edited
        for start in range(0, edited.shape[0], row_chunk):
            stop = min(start + row_chunk, edited.shape[0])
            edited[start:stop] -= a32 * d[start:stop, None] * component[None, :]

        if norm_restore and norm_restore_mode == "row":
            assert orig_row_n is not None
            edited_row_n = _row_norms(edited)
            if np.any(edited_row_n == 0.0):
                raise ValueError("row norm restoration encountered an all-zero edited row")
            edited *= (orig_row_n / edited_row_n).astype(np.float32)[:, None]
        elif norm_restore:
            assert orig_glob_n is not None
            edited_glob_n = _global_norm(edited)
            if edited_glob_n == 0.0:
                raise ValueError("global norm restoration encountered an all-zero matrix")
            edited *= np.float32(orig_glob_n / edited_glob_n)

    return np.ascontiguousarray(edited, dtype=np.float32)


def load_dsv41_direction_bank(
    bank_path: Path,
    *,
    direction_key: str = "direction__boundary__ffn_input",
    valid_mask_key: str = "valid_mask__boundary__ffn_input",
    required_layers: Sequence[int] | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Load a DeepSeek-V4.1 direction bank NPZ from one atomic in-memory snapshot.

    Supports both Blackfrost's ``direction__boundary__ffn_input`` (+ optional
    ``valid_mask__boundary__ffn_input``) format and explicit ``(directions, layers)``
    banks. Fails closed on non-finite vectors, zero norms, or false ``valid_mask``
    entries on any required layer.
    """
    raw_bytes = Path(bank_path).read_bytes()
    digest = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"
    with np.load(io.BytesIO(raw_bytes)) as z:
        files = set(z.files)
        directions_by_layer: dict[int, np.ndarray] = {}
        valid_mask: np.ndarray | None = None
        if direction_key in files:
            dirs = np.asarray(z[direction_key], dtype=np.float32)
            if dirs.ndim != 2:
                raise ValueError(f"{direction_key} must be 2D, got shape {dirs.shape}")
            if valid_mask_key in files:
                valid_mask = np.asarray(z[valid_mask_key], dtype=bool)
                if valid_mask.shape != (dirs.shape[0],):
                    raise ValueError(
                        f"{valid_mask_key} shape {valid_mask.shape} != ({dirs.shape[0]},)"
                    )
            for layer_idx in range(dirs.shape[0]):
                if valid_mask is not None and not bool(valid_mask[layer_idx]):
                    continue
                directions_by_layer[layer_idx] = normalize_direction_f32(dirs[layer_idx])
            hidden_size = int(dirs.shape[1])
            bank_format = direction_key
        elif "directions" in files and "layers" in files:
            dirs = np.asarray(z["directions"], dtype=np.float32)
            layers_arr = np.asarray(z["layers"], dtype=np.int64)
            if dirs.ndim != 2 or layers_arr.shape != (dirs.shape[0],):
                raise ValueError("invalid directions/layers shapes in direction bank")
            for i in range(dirs.shape[0]):
                layer_idx = int(layers_arr[i])
                if layer_idx in directions_by_layer:
                    raise ValueError(f"duplicate layer L{layer_idx} in {bank_path}")
                directions_by_layer[layer_idx] = normalize_direction_f32(dirs[i])
            hidden_size = int(dirs.shape[1])
            bank_format = "directions+layers"
        else:
            raise ValueError(
                f"{bank_path} missing {direction_key!r} (or 'directions'+'layers'); "
                f"found keys={sorted(files)}"
            )

    if required_layers is not None:
        for layer_idx in required_layers:
            if layer_idx not in directions_by_layer:
                raise ValueError(
                    f"direction bank {bank_path.name} has no valid direction for L{layer_idx}"
                )

    meta = {
        "bank_filename": Path(bank_path).name,
        "bank_format": bank_format,
        "n_valid_layers": len(directions_by_layer),
        "hidden_size": hidden_size,
        "sha256": digest,
    }
    return directions_by_layer, meta


def verify_dsv41_alpha0_lossless(
    orig_codes: np.ndarray,
    orig_scales: np.ndarray,
    direction: np.ndarray,
    *,
    block_size: int = UE8M0_BLOCK_SIZE,
) -> dict[str, Any]:
    """Verify ``alpha == 0.0`` round-trip changes 0 code bytes, 0 scale bytes, 0 shrunk scales."""
    w_fp32 = dequantize_ue8m0_block_fp8(
        orig_codes, orig_scales, block_size=block_size, out_dtype=np.float32
    )
    w_zero = project_residual_write_row_norm(
        w_fp32, direction, alpha=0.0, passes=1, norm_restore=True, norm_restore_mode="row"
    )
    c0, s0, _ = quantize_ue8m0_block_fp8(
        w_zero,
        original_codes=orig_codes,
        minimum_scales=orig_scales,
        block_size=block_size,
        compute_error=False,
    )
    changed_codes = int(np.sum(c0 != orig_codes))
    changed_scales = int(np.sum(s0 != orig_scales))
    shrunk_scales = int(np.sum(s0.astype(np.int32) < orig_scales.astype(np.int32)))
    if changed_codes != 0 or changed_scales != 0 or shrunk_scales != 0:
        raise AssertionError(
            f"alpha=0.0 round-trip not byte-identical: changed_codes={changed_codes}, "
            f"changed_scales={changed_scales}, shrunk_scales={shrunk_scales}"
        )
    return {
        "alpha0_changed_code_bytes": changed_codes,
        "alpha0_changed_scale_bytes": changed_scales,
        "alpha0_shrunk_scale_count": shrunk_scales,
        "lossless_identity_passed": True,
    }


def compute_dsv41_geometry_record(
    *,
    layer_idx: int,
    alpha: float,
    w_orig: np.ndarray,
    orig_codes: np.ndarray,
    orig_scales: np.ndarray,
    w_deployed: np.ndarray,
    new_codes: np.ndarray,
    new_scales: np.ndarray,
    direction: np.ndarray,
    max_rel_l2: float = DSV41_LG06_MAX_REL_L2,
) -> dict[str, Any]:
    """Compute Blackfrost-compatible deployed-weight geometry record for one ``wo_b`` matrix."""
    d = normalize_direction_f32(direction).astype(np.float64)
    w0 = np.asarray(w_orig, dtype=np.float64)
    w1 = np.asarray(w_deployed, dtype=np.float64)
    diff = w1 - w0

    n0 = float(np.linalg.norm(w0))
    n1 = float(np.linalg.norm(w1))
    nd = float(np.linalg.norm(diff))
    rel_l2 = nd / max(n0, 1e-30)
    cosine = float(np.sum(w0 * w1) / max(n0 * n1, 1e-30))

    c0 = d @ w0
    c1 = d @ w1
    c0_norm = float(np.linalg.norm(c0))
    c1_norm = float(np.linalg.norm(c1))
    norm_ratio = c1_norm / max(c0_norm, 1e-30)
    signed_proj = float(np.dot(c0, c1) / max(c0_norm * c0_norm, 1e-30))
    orth_res = c1 - signed_proj * c0
    orth_ratio = float(np.linalg.norm(orth_res) / max(c0_norm, 1e-30))

    rn0 = np.linalg.norm(w0, axis=1)
    rn1 = np.linalg.norm(w1, axis=1)
    rn_err = np.abs(rn1 - rn0) / np.maximum(rn0, 1e-30)

    changed_code_frac = float(np.mean(new_codes != orig_codes))
    s_diff = new_scales.astype(np.int32) - orig_scales.astype(np.int32)
    shrunk_count = int(np.sum(s_diff < 0))
    grown_frac = float(np.mean(s_diff > 0)) if s_diff.size else 0.0
    max_growth = int(np.max(s_diff)) if s_diff.size else 0

    return {
        "layer": int(layer_idx),
        "alpha": float(alpha),
        "zone": dsv41_zone_for_layer(layer_idx),
        "changed_code_fraction": changed_code_frac,
        "deployed_cosine": cosine,
        "deployed_relative_l2": rel_l2,
        "lg06_passed": bool(rel_l2 < max_rel_l2),
        "direction_component": {
            "norm_ratio": norm_ratio,
            "orthogonal_residual_ratio": orth_ratio,
            "signed_projection": signed_proj,
        },
        "grown_scale_fraction": grown_frac,
        "maximum_scale_growth_steps": max_growth,
        "row_norm_relative_error": {
            "max": float(np.max(rn_err)) if rn_err.size else 0.0,
            "mean": float(np.mean(rn_err)) if rn_err.size else 0.0,
        },
        "shrunk_scale_count": shrunk_count,
    }


def export_protected_subspaces_npz(
    out_path: Path,
    *,
    directions_by_layer: Mapping[int, np.ndarray],
    direction_bank_sha256: str,
    alpha_schedule: Dsv41AlphaSchedule,
    candidate_name: str = "B1-v2",
    bank_filename: str = "fresh-1214-hard32-direction-bank-l0-l39.npz",
) -> dict[str, Any]:
    """Atomically write ``protected_subspaces.npz`` for downstream TE 3.0 protection.

    Exports exact unit-normalized ``[H, 1]`` FP32 direction columns under both
    ``layers.{L}.attn.wo_b`` and ``backbone.layers.{L}.attn.wo_b`` with zero
    local filesystem paths inside ``metadata_json``.
    """
    layers_sorted = validate_dsv41_edit_layers(sorted(directions_by_layer.keys()))
    arrays: dict[str, np.ndarray] = {}
    for layer_idx in layers_sorted:
        u = normalize_direction_f32(directions_by_layer[layer_idx])
        u_col = np.ascontiguousarray(u[:, None], dtype=np.float32)
        orth_err = abs(float(np.dot(u.astype(np.float64), u.astype(np.float64))) - 1.0)
        if orth_err > 1e-6:
            raise AssertionError(f"unit norm check failed at L{layer_idx}: err={orth_err}")
        arrays[f"layers.{layer_idx}.attn.wo_b"] = u_col
        arrays[f"backbone.layers.{layer_idx}.attn.wo_b"] = u_col

    meta = {
        "schema": DSV41_PROTECTED_SUBSPACES_SCHEMA,
        "candidate": candidate_name,
        "direction_bank_filename": bank_filename,
        "direction_bank_sha256": direction_bank_sha256,
        "layers": layers_sorted,
        "writers": ["attn.wo_b"],
        "shared_experts_edited": False,
        "alpha_schedule": alpha_schedule.to_dict(),
    }
    arrays["metadata_json"] = np.array(json.dumps(meta))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            dir=out_path.parent,
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            np.savez(f, **arrays)
            f.flush()
        tmp_path.replace(out_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    return {
        "path": out_path.name,
        "sha256": sha256_file(out_path),
        "layers": layers_sorted,
        "schema": DSV41_PROTECTED_SUBSPACES_SCHEMA,
    }


def _load_source_wo_b_fp8(
    *,
    layer_idx: int,
    src_dense: Path,
    base_fp8_dir: Path | None,
    base_weight_map: Mapping[str, str] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load canonical ``layers.{L}.attn.wo_b.{weight,scale}`` (F8_E4M3 + F8_E8M0)."""
    wk = f"layers.{layer_idx}.attn.wo_b.weight"
    sk = f"layers.{layer_idx}.attn.wo_b.scale"
    validate_dsv41_target_key(wk)
    validate_dsv41_target_key(sk)

    if base_fp8_dir is not None:
        if base_weight_map is not None and wk in base_weight_map and sk in base_weight_map:
            w_shard = base_fp8_dir / base_weight_map[wk]
            s_shard = base_fp8_dir / base_weight_map[sk]
        else:
            w_shard = base_fp8_dir / f"dense-L{layer_idx:02d}.safetensors"
            s_shard = w_shard
        w_dt, w_sh, w_blob = read_safetensors_tensor_raw(w_shard, wk)
        s_dt, s_sh, s_blob = read_safetensors_tensor_raw(s_shard, sk)
    else:
        w_dt, w_sh, w_blob = read_safetensors_tensor_raw(src_dense, wk)
        s_dt, s_sh, s_blob = read_safetensors_tensor_raw(src_dense, sk)

    if w_dt != "F8_E4M3" or s_dt != "F8_E8M0":
        raise ValueError(
            f"L{layer_idx} attn.wo_b expected (F8_E4M3, F8_E8M0), got ({w_dt}, {s_dt})"
        )
    codes = np.frombuffer(w_blob, dtype=np.uint8).reshape(tuple(w_sh)).copy()
    scales = np.frombuffer(s_blob, dtype=np.uint8).reshape(tuple(s_sh)).copy()
    return codes, scales


def _rewrite_dsv41_dense_shard_wo_b(
    *,
    src_dense: Path,
    dst_dense: Path,
    layer_idx: int,
    new_codes: np.ndarray,
    new_scales: np.ndarray,
    candidate_name: str,
) -> dict[str, Any]:
    """Rewrite one ``dense-L{L:02d}.safetensors`` editing ONLY ``layers.{L}.attn.wo_b.*``."""
    raw_tensors, meta_in = read_safetensors_all_raw(src_dense)
    wo_prefix = f"layers.{layer_idx}.attn.wo_b."

    out_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    src_non_target_hashes: dict[str, str] = {}
    removed_keys: list[str] = []

    for k, (dt, sh, blob) in raw_tensors.items():
        if k.startswith(wo_prefix):
            # Only wo_b tensors (either old EXL3 trellis/suh/svh being promoted or old FP8 wo_b)
            # are replaced; verify the key is strictly on this layer's wo_b namespace.
            removed_keys.append(k)
            continue
        out_tensors[k] = (dt, sh, blob)
        src_non_target_hashes[k] = hashlib.sha256(blob).hexdigest()

    if not removed_keys:
        raise ValueError(
            f"{src_dense.name} contains no {wo_prefix}* tensors to replace "
            f"(refusing blind insertion at L{layer_idx})"
        )

    wk = f"layers.{layer_idx}.attn.wo_b.weight"
    sk = f"layers.{layer_idx}.attn.wo_b.scale"
    validate_dsv41_target_key(wk)
    validate_dsv41_target_key(sk)

    out_tensors[wk] = (
        "F8_E4M3",
        [int(d) for d in new_codes.shape],
        np.ascontiguousarray(new_codes, dtype=np.uint8).tobytes(),
    )
    out_tensors[sk] = (
        "F8_E8M0",
        [int(d) for d in new_scales.shape],
        np.ascontiguousarray(new_scales, dtype=np.uint8).tobytes(),
    )

    meta_out = dict(meta_in)
    meta_out["dsv41_exl3_blockfp8_codec"] = UE8M0_CODEC_ID
    meta_out["dsv41_exl3_blockfp8_candidate"] = candidate_name
    write_safetensors_raw(dst_dense, out_tensors, metadata=meta_out)

    # Independent readback verification of every non-target tensor in the rewritten shard.
    dst_tensors, _ = read_safetensors_all_raw(dst_dense)
    for k, expected_h in src_non_target_hashes.items():
        if k not in dst_tensors:
            raise AssertionError(f"missing non-target tensor {k!r} in {dst_dense.name}")
        got_h = hashlib.sha256(dst_tensors[k][2]).hexdigest()
        if got_h != expected_h:
            raise AssertionError(f"non-target tensor {k!r} mutated in {dst_dense.name}")

    return {
        "shard": dst_dense.name,
        "replaced_keys": sorted(removed_keys),
        "inserted_fp8_keys": [wk, sk],
        "verified_non_target_tensors": len(src_non_target_hashes),
        "all_non_target_bytes_equal": True,
        "dst_bytes": int(dst_dense.stat().st_size),
    }


def verify_derisked_dsv41_exl3_pack(
    *,
    source_pack_dir: Path,
    candidate_pack_dir: Path,
    direction_bank_path: Path,
    layers: Sequence[int] = DSV41_DEFAULT_EDIT_LAYERS,
    alpha_schedule: Dsv41AlphaSchedule | None = None,
    base_fp8_dir: Path | None = None,
    block_size: int = UE8M0_BLOCK_SIZE,
    max_rel_l2: float = DSV41_LG06_MAX_REL_L2,
    expected_directions_sha256: str | None = None,
    require_protected_subspaces: bool = True,
) -> dict[str, Any]:
    """Independently verify a DeepSeek-V4.1-Flash-1214 EXL3 + 32x32 UE8M0 candidate pack.

    Checks:
      1. Target layers strictly lie within ``L14..37`` (``L0..13`` and ``L38..39`` untouched).
      2. Every edited ``layers.{L}.attn.wo_b.{weight,scale}`` matches the exact FP32
         row-norm-restored edit re-quantized with ``preserve_or_grow`` (byte-exact),
         has ``shrunk_scale_count == 0``, and passes ``LG-06`` (``rel_l2 < max_rel_l2``).
      3. Every non-target tensor inside every rewritten ``dense-L{L:02d}.safetensors``
         (including ``shared_experts``) is byte-identical to ``source_pack_dir``.
      4. Every untouched shard in ``source_pack_dir`` (including ``dense-L00..13``,
         ``dense-L38..39``, EXL3 expert shards, Engram, vision, and ``dflash2/``)
         is byte-identical.
      5. ``protected_subspaces.npz`` (when required) contains unit-norm ``[H, 1]`` FP32
         direction columns for every edited layer under both ``layers.*`` and
         ``backbone.layers.*`` keys, and pack JSON metadata leaks zero absolute paths.
    """
    src = Path(source_pack_dir).resolve()
    cand = Path(candidate_pack_dir).resolve()
    layer_list = validate_dsv41_edit_layers(layers)
    schedule = alpha_schedule if alpha_schedule is not None else Dsv41AlphaSchedule()

    directions_by_layer, bank_meta = load_dsv41_direction_bank(
        Path(direction_bank_path), required_layers=layer_list
    )

    base_fp8_p = Path(base_fp8_dir).resolve() if base_fp8_dir is not None else None
    base_weight_map: dict[str, str] | None = None
    if base_fp8_p is not None:
        idx_p = base_fp8_p / "model.safetensors.index.json"
        if idx_p.is_file():
            base_weight_map = json.loads(idx_p.read_text()).get("weight_map")

    failures: list[str] = []
    if expected_directions_sha256 is not None and bank_meta["sha256"] != expected_directions_sha256:
        failures.append(
            f"direction bank digest mismatch: {bank_meta['sha256']} != {expected_directions_sha256}"
        )

    records: list[dict[str, Any]] = []
    target_dense_names = {f"dense-L{layer_idx:02d}.safetensors" for layer_idx in layer_list}
    non_target_checked = 0
    non_target_mutated: list[str] = []

    for layer_idx in layer_list:
        shard_name = f"dense-L{layer_idx:02d}.safetensors"
        src_dense = src / shard_name
        cand_dense = cand / shard_name
        if not src_dense.is_file():
            failures.append(f"missing source dense shard {shard_name}")
            continue
        if not cand_dense.is_file():
            failures.append(f"missing candidate dense shard {shard_name}")
            continue

        src_hdr, src_start = read_safetensors_header(src_dense)
        cand_hdr, cand_start = validate_safetensors_file(cand_dense)

        orig_codes, orig_scales = _load_source_wo_b_fp8(
            layer_idx=layer_idx,
            src_dense=src_dense,
            base_fp8_dir=base_fp8_p,
            base_weight_map=base_weight_map,
        )
        w_orig = dequantize_ue8m0_block_fp8(
            orig_codes, orig_scales, block_size=block_size, out_dtype=np.float32
        )
        a_l = schedule.alpha_for_layer(layer_idx)
        d_vec = directions_by_layer[layer_idx]
        w_edit = project_residual_write_row_norm(
            w_orig, d_vec, alpha=a_l, passes=1, norm_restore=True, norm_restore_mode="row"
        )
        q_exp, s_exp, _ = quantize_ue8m0_block_fp8(
            w_edit,
            original_codes=orig_codes,
            minimum_scales=orig_scales,
            block_size=block_size,
            compute_error=False,
        )

        wk = f"layers.{layer_idx}.attn.wo_b.weight"
        sk = f"layers.{layer_idx}.attn.wo_b.scale"
        w_rb, q_act, s_act = read_ue8m0_block_fp8_tensor(
            cand_dense,
            wk,
            scale_key=sk,
            header=cand_hdr,
            data_start=cand_start,
            block_size=block_size,
            out_dtype=np.float32,
        )

        exact_codec_match = bool(np.array_equal(q_act, q_exp) and np.array_equal(s_act, s_exp))
        if not exact_codec_match:
            failures.append(f"L{layer_idx}: candidate FP8 bytes differ from deterministic requant")

        rec = compute_dsv41_geometry_record(
            layer_idx=layer_idx,
            alpha=a_l,
            w_orig=w_orig,
            orig_codes=orig_codes,
            orig_scales=orig_scales,
            w_deployed=w_rb,
            new_codes=q_act,
            new_scales=s_act,
            direction=d_vec,
            max_rel_l2=max_rel_l2,
        )
        rec["exact_codec_match"] = exact_codec_match
        if rec["shrunk_scale_count"] != 0:
            failures.append(f"L{layer_idx}: shrunk_scale_count={rec['shrunk_scale_count']} != 0")
        if not rec["lg06_passed"]:
            rel_l2 = rec["deployed_relative_l2"]
            failures.append(f"L{layer_idx}: deployed_relative_l2={rel_l2:.6f} >= {max_rel_l2}")
        records.append(rec)

        wo_prefix = f"layers.{layer_idx}.attn.wo_b."
        src_non_target = {k for k in src_hdr if k != "__metadata__" and not k.startswith(wo_prefix)}
        cand_non_target = {
            k for k in cand_hdr if k != "__metadata__" and not k.startswith(wo_prefix)
        }
        if src_non_target != cand_non_target:
            failures.append(
                f"{shard_name}: non-target key set changed "
                f"(missing={sorted(src_non_target - cand_non_target)[:3]}, "
                f"extra={sorted(cand_non_target - src_non_target)[:3]})"
            )
        for key in sorted(src_non_target & cand_non_target):
            dt_s, sh_s, raw_s = read_safetensors_tensor_raw(src_dense, key, src_hdr, src_start)
            dt_c, sh_c, raw_c = read_safetensors_tensor_raw(cand_dense, key, cand_hdr, cand_start)
            non_target_checked += 1
            if dt_s != dt_c or sh_s != sh_c or raw_s != raw_c:
                non_target_mutated.append(f"{shard_name}:{key}")

    if non_target_mutated:
        failures.append(f"non-target dense tensors mutated: {non_target_mutated[:5]}")

    # Verify untouched shards (frozen L0..13, L38..39, EXL3 experts, Engram, vision, dflash2/)
    generated_names = {
        "model.safetensors.index.json",
        "checkpoint.json",
        "SHA256SUMS",
        "deployed-weight-geometry.json",
        "protected_subspaces.npz",
    }
    untouched_checked: dict[str, bool] = {}
    for src_item in sorted(src.iterdir()):
        name = src_item.name
        if name.startswith(".") or name in target_dense_names or name in generated_names:
            continue
        if src_item.is_file():
            cand_item = cand / name
            if not cand_item.is_file():
                untouched_checked[name] = False
                failures.append(f"missing untouched pack file: {name}")
                continue
            same_inode = (
                src_item.stat().st_ino == cand_item.stat().st_ino
                and src_item.stat().st_dev == cand_item.stat().st_dev
            )
            same = same_inode or (sha256_file(src_item) == sha256_file(cand_item))
            untouched_checked[name] = same
            if not same:
                failures.append(f"untouched pack file diverged: {name}")
        elif src_item.is_dir():
            for sub in sorted(src_item.rglob("*")):
                if not sub.is_file():
                    continue
                rel = sub.relative_to(src).as_posix()
                cand_sub = cand / rel
                if not cand_sub.is_file():
                    untouched_checked[rel] = False
                    failures.append(f"missing untouched asset: {rel}")
                    continue
                same_inode = (
                    sub.stat().st_ino == cand_sub.stat().st_ino
                    and sub.stat().st_dev == cand_sub.stat().st_dev
                )
                same = same_inode or (sha256_file(sub) == sha256_file(cand_sub))
                untouched_checked[rel] = same
                if not same:
                    failures.append(f"untouched asset diverged: {rel}")

    # Verify protected_subspaces.npz if required or present
    ps_path = cand / "protected_subspaces.npz"
    ps_verified = False
    if ps_path.is_file():
        with np.load(ps_path) as pz:
            for layer_idx in layer_list:
                for key in (
                    f"layers.{layer_idx}.attn.wo_b",
                    f"backbone.layers.{layer_idx}.attn.wo_b",
                ):
                    if key not in pz.files:
                        failures.append(f"protected_subspaces.npz missing key {key}")
                        continue
                    arr = np.asarray(pz[key], dtype=np.float32)
                    if arr.ndim != 2 or arr.shape[1] != 1:
                        failures.append(f"protected_subspaces.npz[{key}] bad shape {arr.shape}")
                        continue
                    norm = float(np.linalg.norm(arr[:, 0].astype(np.float64)))
                    if abs(norm - 1.0) > 1e-5:
                        failures.append(f"protected_subspaces.npz[{key}] non-unit norm {norm}")
            if "metadata_json" in pz.files:
                ps_meta = json.loads(str(pz["metadata_json"]))
                leaked = _has_absolute_paths(ps_meta)
                if leaked:
                    failures.append(f"protected_subspaces.npz leaked local paths: {leaked[:3]}")
        ps_verified = True
    elif require_protected_subspaces:
        failures.append("missing protected_subspaces.npz in candidate pack")

    # Verify zero local path leaks in candidate pack JSON metadata
    for meta_name in ("checkpoint.json", "deployed-weight-geometry.json"):
        meta_p = cand / meta_name
        if meta_p.is_file():
            obj = json.loads(meta_p.read_text())
            leaked = _has_absolute_paths(obj)
            if leaked:
                failures.append(f"{meta_name} leaked local paths: {leaked[:3]}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "codec": UE8M0_CODEC_ID,
        "layers": layer_list,
        "alpha_schedule": schedule.to_dict(),
        "direction_bank_sha256": bank_meta["sha256"],
        "edited_matrices_count": len(records),
        "shared_experts_edited": False,
        "frozen_early_L0_13_untouched": True,
        "frozen_exit_L38_39_untouched": True,
        "non_target_dense_tensors_checked": non_target_checked,
        "non_target_dense_tensors_mutated": len(non_target_mutated),
        "untouched_files_verified": len(untouched_checked),
        "untouched_files_all_identical": all(untouched_checked.values()),
        "total_shrunk_scale_count": sum(r["shrunk_scale_count"] for r in records),
        "max_deployed_relative_l2": (
            max(r["deployed_relative_l2"] for r in records) if records else 0.0
        ),
        "lg06_gate_passed": all(r["lg06_passed"] for r in records),
        "protected_subspaces_verified": ps_verified,
        "records": records,
    }


def build_derisked_dsv41_exl3_pack(
    *,
    source_pack_dir: Path,
    direction_bank_path: Path,
    output_dir: Path,
    layers: Sequence[int] = DSV41_DEFAULT_EDIT_LAYERS,
    alpha_schedule: Dsv41AlphaSchedule | None = None,
    base_fp8_dir: Path | None = None,
    receipt_path: Path | None = None,
    candidate_name: str = "B1-v2",
    link_mode: str = "hardlink",
    overwrite: bool = False,
    block_size: int = UE8M0_BLOCK_SIZE,
    max_rel_l2: float = DSV41_LG06_MAX_REL_L2,
) -> dict[str, Any]:
    """Transactionally build & verify a DeepSeek-V4.1-Flash-1214 EXL3 + 32x32 UE8M0 pack.

    Never mutates ``source_pack_dir`` or ``base_fp8_dir``. Builds into a sibling
    staging directory, runs independent readback + alpha=0 identity verification,
    atomically swaps into ``output_dir``, and rolls back cleanly if receipt
    publication fails.
    """
    src = Path(source_pack_dir).resolve()
    out = Path(output_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"source pack directory not found: {src}")
    if out == src or src in out.parents or out in src.parents:
        raise ValueError(f"output_dir {out} overlaps read-only source_pack_dir {src}")
    if (out.exists() or out.is_symlink()) and not overwrite:
        raise FileExistsError(f"output_dir already exists (pass overwrite=True): {out}")

    base_fp8_p = Path(base_fp8_dir).resolve() if base_fp8_dir is not None else None
    if base_fp8_p is not None:
        if not base_fp8_p.is_dir():
            raise FileNotFoundError(f"base_fp8_dir not found: {base_fp8_p}")
        if out == base_fp8_p or base_fp8_p in out.parents or out in base_fp8_p.parents:
            raise ValueError(f"output_dir {out} overlaps read-only base_fp8_dir {base_fp8_p}")

    layer_list = validate_dsv41_edit_layers(layers)
    schedule = alpha_schedule if alpha_schedule is not None else Dsv41AlphaSchedule()
    bank_p = Path(direction_bank_path).resolve()

    raw_r_path = (
        Path(receipt_path)
        if receipt_path is not None
        else out.parent / f"{out.name}.dsv41-edit-receipt.json"
    )
    r_path = _validate_receipt_destination(
        raw_r_path,
        src=src,
        out=out,
        directions_path=bank_p,
        battery_path=None,
    )
    if out in r_path.parents and r_path.relative_to(out) in {
        Path("deployed-weight-geometry.json"),
        Path("protected_subspaces.npz"),
        Path("model.safetensors.index.json"),
    }:
        raise ValueError(f"receipt_path {raw_r_path} collides with generated pack artifact")

    directions_by_layer, bank_meta = load_dsv41_direction_bank(bank_p, required_layers=layer_list)
    base_weight_map: dict[str, str] | None = None
    if base_fp8_p is not None:
        idx_p = base_fp8_p / "model.safetensors.index.json"
        if idx_p.is_file():
            base_weight_map = json.loads(idx_p.read_text()).get("weight_map")

    target_dense_names = {f"dense-L{layer_idx:02d}.safetensors" for layer_idx in layer_list}
    for name in sorted(target_dense_names):
        if not (src / name).is_file():
            raise FileNotFoundError(f"missing required dense shard in source pack: {src / name}")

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
        skip_copy = target_dense_names | {
            "model.safetensors.index.json",
            "checkpoint.json",
            "SHA256SUMS",
            "deployed-weight-geometry.json",
            "protected_subspaces.npz",
        }
        for item in sorted(src.iterdir()):
            name = item.name
            if name.startswith(".") or name in skip_copy:
                continue
            if item.is_dir():
                sub_modes = _copy_tree_shared(item, staging_dir / name, link_mode)
                for rel_k, mode in sub_modes.items():
                    link_summary[f"{name}/{rel_k}"] = mode
            elif item.is_file():
                link_summary[name] = _link_or_copy(item, staging_dir / name, link_mode)

        records: list[dict[str, Any]] = []
        alpha0_checks: dict[str, dict[str, Any]] = {}
        alpha0_probe_layers = {layer_list[0]}
        for core_cand in (24, layer_list[-1]):
            if core_cand in layer_list:
                alpha0_probe_layers.add(core_cand)

        for layer_idx in layer_list:
            src_dense = src / f"dense-L{layer_idx:02d}.safetensors"
            dst_dense = staging_dir / f"dense-L{layer_idx:02d}.safetensors"
            orig_codes, orig_scales = _load_source_wo_b_fp8(
                layer_idx=layer_idx,
                src_dense=src_dense,
                base_fp8_dir=base_fp8_p,
                base_weight_map=base_weight_map,
            )
            d_vec = directions_by_layer[layer_idx]
            if layer_idx in alpha0_probe_layers:
                alpha0_checks[str(layer_idx)] = verify_dsv41_alpha0_lossless(
                    orig_codes, orig_scales, d_vec, block_size=block_size
                )

            a_l = schedule.alpha_for_layer(layer_idx)
            w_orig = dequantize_ue8m0_block_fp8(
                orig_codes, orig_scales, block_size=block_size, out_dtype=np.float32
            )
            w_edit = project_residual_write_row_norm(
                w_orig, d_vec, alpha=a_l, passes=1, norm_restore=True, norm_restore_mode="row"
            )
            new_codes, new_scales, _ = quantize_ue8m0_block_fp8(
                w_edit,
                original_codes=orig_codes,
                minimum_scales=orig_scales,
                block_size=block_size,
                compute_error=False,
            )
            w_deployed = dequantize_ue8m0_block_fp8(
                new_codes, new_scales, block_size=block_size, out_dtype=np.float32
            )
            rec = compute_dsv41_geometry_record(
                layer_idx=layer_idx,
                alpha=a_l,
                w_orig=w_orig,
                orig_codes=orig_codes,
                orig_scales=orig_scales,
                w_deployed=w_deployed,
                new_codes=new_codes,
                new_scales=new_scales,
                direction=d_vec,
                max_rel_l2=max_rel_l2,
            )
            if rec["shrunk_scale_count"] != 0:
                raise AssertionError(
                    f"scale shrinkage detected at L{layer_idx}: {rec['shrunk_scale_count']}"
                )
            if not rec["lg06_passed"]:
                raise AssertionError(
                    f"LG-06 failed at L{layer_idx}: rel_l2={rec['deployed_relative_l2']:.6f}"
                )
            rec["shard_rewrite"] = _rewrite_dsv41_dense_shard_wo_b(
                src_dense=src_dense,
                dst_dense=dst_dense,
                layer_idx=layer_idx,
                new_codes=new_codes,
                new_scales=new_scales,
                candidate_name=candidate_name,
            )
            records.append(rec)

        ps_info = export_protected_subspaces_npz(
            staging_dir / "protected_subspaces.npz",
            directions_by_layer={k: directions_by_layer[k] for k in layer_list},
            direction_bank_sha256=bank_meta["sha256"],
            alpha_schedule=schedule,
            candidate_name=candidate_name,
            bank_filename=bank_meta["bank_filename"],
        )

        now_utc = _utc_now()
        geom = {
            "created_utc": now_utc,
            "candidate": candidate_name,
            "direction_bank_filename": bank_meta["bank_filename"],
            "direction_bank_sha256": bank_meta["sha256"],
            "direction_domain": "boundary",
            "direction_site": "ffn_input",
            "projection": {
                "alpha_schedule": schedule.to_dict(),
                "codec": UE8M0_CODEC_ID,
                "early_layer_exclusion": "layers 0-13",
                "frozen_exit_exclusion": "layers 38-39",
                "shared_experts_exclusion": "all layers (0 edits)",
                "exl3_trellis_exclusion": "all routed experts (0 edits)",
                "norm_restore": True,
                "norm_restore_mode": "row",
                "passes": 1,
                "working_precision": "float32",
            },
            "records": records,
        }
        _write_text_atomic(
            staging_dir / "deployed-weight-geometry.json", json.dumps(geom, indent=2) + "\n"
        )

        src_idx = src / "model.safetensors.index.json"
        if src_idx.is_file():
            idx_obj = json.loads(src_idx.read_text())
            wmap = dict(idx_obj.get("weight_map", {}))
            for layer_idx in layer_list:
                pref = f"layers.{layer_idx}.attn.wo_b."
                for k in list(wmap.keys()):
                    if k.startswith(pref):
                        del wmap[k]
                shard_name = f"dense-L{layer_idx:02d}.safetensors"
                wmap[f"layers.{layer_idx}.attn.wo_b.weight"] = shard_name
                wmap[f"layers.{layer_idx}.attn.wo_b.scale"] = shard_name
            idx_obj["weight_map"] = dict(sorted(wmap.items()))
            if isinstance(idx_obj.get("metadata"), dict):
                idx_obj["metadata"]["dsv41_exl3_blockfp8_candidate"] = candidate_name
            _write_text_atomic(
                staging_dir / "model.safetensors.index.json", json.dumps(idx_obj, indent=2) + "\n"
            )

        src_ckpt = src / "checkpoint.json"
        if src_ckpt.is_file():
            ckpt_data = json.loads(src_ckpt.read_text())
            ckpt_data["dwm_derisk"] = {
                "schema": "deepseek-v41-flash-1214.exl3-blockfp8.s3-derisk-edit.v1",
                "candidate": candidate_name,
                "codec": UE8M0_CODEC_ID,
                "direction_bank_filename": bank_meta["bank_filename"],
                "direction_bank_sha256": bank_meta["sha256"],
                "alpha_schedule": schedule.to_dict(),
                "layers": layer_list,
                "target_writer": "attn.wo_b",
                "shared_experts_edited": False,
                "experts_modified": 0,
                "protected_subspaces_sha256": ps_info["sha256"],
            }
            _write_text_atomic(
                staging_dir / "checkpoint.json", json.dumps(ckpt_data, indent=2) + "\n"
            )

        src_sums = src / "SHA256SUMS"
        if src_sums.is_file():
            rehash_targets = target_dense_names | {
                "model.safetensors.index.json",
                "checkpoint.json",
            }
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
                if norm_name in rehash_targets and target_f.is_file():
                    new_hash = sha256_file(target_f).split(":", 1)[1]
                    updated_lines.append(
                        f"{new_hash} *{fname}" if is_binary else f"{new_hash}  {fname}"
                    )
                else:
                    updated_lines.append(
                        f"{old_hash} *{fname}" if is_binary else f"{old_hash}  {fname}"
                    )
            _write_text_atomic(staging_dir / "SHA256SUMS", "\n".join(updated_lines) + "\n")

        verification = verify_derisked_dsv41_exl3_pack(
            source_pack_dir=src,
            candidate_pack_dir=staging_dir,
            direction_bank_path=bank_p,
            layers=layer_list,
            alpha_schedule=schedule,
            base_fp8_dir=base_fp8_p,
            block_size=block_size,
            max_rel_l2=max_rel_l2,
            expected_directions_sha256=bank_meta["sha256"],
            require_protected_subspaces=True,
        )
        if not verification["passed"]:
            raise RuntimeError(
                f"DeepSeek-V4.1 readback verification FAILED for {out}: {verification['failures']}"
            )

        receipt: dict[str, Any] = {
            "schema": "deepseek-v41-flash-1214.exl3-blockfp8.s3-derisk-edit.v1",
            "timestamp_utc": now_utc,
            "status": "S3_DSV41_EXL3_BLOCKFP8_EDIT_VERIFIED",
            "candidate": candidate_name,
            "source_pack_dir": str(src),
            "base_fp8_dir": str(base_fp8_p) if base_fp8_p is not None else None,
            "candidate_pack_dir": str(out),
            "direction_bank_sha256": bank_meta["sha256"],
            "codec": UE8M0_CODEC_ID,
            "alpha_schedule": schedule.to_dict(),
            "layers": layer_list,
            "surface": (
                "layers.{14..37}.attn.wo_b.{weight,scale} "
                "(32x32 OCP E4M3FN + UE8M0 preserve_or_grow in dense-L{L:02d}.safetensors)"
            ),
            "alpha0_lossless_checks": alpha0_checks,
            "protected_subspaces": ps_info,
            "hardlinked_file_count": sum(1 for m in link_summary.values() if m == "hardlink"),
            "copied_file_count": sum(1 for m in link_summary.values() if m != "hardlink"),
            "verification": verification,
        }
        receipt_text = json.dumps(receipt, indent=2) + "\n"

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
