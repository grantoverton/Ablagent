"""Exact OCP FP8 E4M3FN 128x128 Block-FP8 codec and raw safetensors I/O.

Matches TensorFold's ``core/quant/fp8.zig:e4m3`` and Inkling-2-Mini-EXL3 Stage 2
Design-B encoding bit-for-bit:
  - OCP FP8 E4M3FN (no infinities; 0x7F and 0xFF are NaN and never emitted).
  - Round-to-nearest-even saturation at +/- 448.0.
  - 128x128 Block-FP8 (and 1x128 row-wise FP8 for embeddings) with F32
    ``weight_scale_inv`` blocks clamped at ``SCALE_MIN = 1e-12``.
  - Raw safetensors reader/writer preserving exact bytes, dtype tags, shapes,
    and ``__metadata__`` without requiring PyTorch or MLX.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

BLOCK_SIZE = 128
FP8_E4M3_MAX = 448.0
SCALE_MIN = 1e-12
# Matches huggingface/safetensors MAX_HEADER_SIZE (100 MB).
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000

DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


def _build_e4m3fn_table() -> np.ndarray:
    """Exact 256-entry OCP FP8 E4M3FN decode table in float64."""
    table = np.zeros(256, dtype=np.float64)
    for byte in range(256):
        if (byte & 0x7F) == 0x7F:
            table[byte] = np.nan
        else:
            sign = -1.0 if (byte & 0x80) else 1.0
            exp = (byte >> 3) & 0xF
            mant = byte & 0x7
            val = (mant / 8.0) * (2.0**-6) if exp == 0 else (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
            table[byte] = sign * val
    return table


E4M3_F64: np.ndarray = _build_e4m3fn_table()
E4M3_F32: np.ndarray = E4M3_F64.astype(np.float32)


def sha256_file(path: Path) -> str:
    """Return ``sha256:<hex>`` digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def f32_to_e4m3fn(x: np.ndarray) -> np.ndarray:
    """Exact vectorized OCP FP8 E4M3FN round-to-nearest-even.

    Saturates at +/- 448.0, canonicalizes +/-0.0 to 0x00, and never emits NaN
    codes (0x7F / 0xFF). Raises ValueError on non-finite inputs.
    """
    x32 = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(x32)):
        raise ValueError("non-finite value passed to f32_to_e4m3fn")
    u = x32.view(np.uint32)
    sign = ((u >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    ax = np.minimum(np.abs(x32), np.float32(FP8_E4M3_MAX))
    au = ax.view(np.uint32)

    is_sub = au < np.uint32(0x3C800000)  # < 2^-6
    au_norm = np.where(is_sub, np.uint32(0x3C800000), au)
    lsb = (au_norm >> np.uint32(20)) & np.uint32(1)
    norm_code = (
        (au_norm - np.uint32(120 << 23) + np.uint32(0x7FFFF) + lsb) >> np.uint32(20)
    ).astype(np.uint8)
    sub_code = np.rint(np.where(is_sub, ax, np.float32(0.0)) * np.float32(512.0)).astype(np.uint8)

    mag = np.where(is_sub, sub_code, norm_code)
    mag = np.minimum(mag, np.uint8(0x7E))
    return np.where(mag == 0, np.uint8(0), sign | mag)


def dequantize_block_fp8(
    q_u8: np.ndarray,
    scale_inv_f32: np.ndarray,
    *,
    block_size: int = BLOCK_SIZE,
    out_dtype: Any = np.float32,
) -> np.ndarray:
    """Dequantize 2D OCP E4M3FN ``[N, K]`` + F32 ``weight_scale_inv``.

    Supports both 128x128 block-wise (``[ceil(N/128), ceil(K/128)]``) and
    1x128 row-wise (``[N, ceil(K/128)]``) scales.
    """
    q = np.asarray(q_u8, dtype=np.uint8)
    s = np.asarray(scale_inv_f32, dtype=np.float32)
    if q.ndim != 2:
        raise ValueError(f"expected 2D FP8 weight tensor, got shape {q.shape}")
    if s.ndim != 2:
        raise ValueError(f"expected 2D scale_inv tensor, got shape {s.shape}")
    if np.any((q & 0x7F) == 0x7F):
        raise ValueError("NaN E4M3FN code (0x7F/0xFF) detected in FP8 weight tensor")
    if not (np.all(np.isfinite(s)) and np.all(s > 0.0)):
        raise ValueError("non-finite or non-positive scale_inv detected")

    n, k = q.shape
    nb = (n + block_size - 1) // block_size
    kb = (k + block_size - 1) // block_size
    pad_k = kb * block_size - k

    f = E4M3_F64[q] if out_dtype == np.float64 else E4M3_F32[q]
    s_cast = s.astype(np.float64 if out_dtype == np.float64 else np.float32)

    if s.shape == (n, kb):
        if pad_k > 0:
            f = np.pad(f, ((0, 0), (0, pad_k)), mode="constant", constant_values=0.0)
        dq = (f.reshape(n, kb, block_size) * s_cast[:, :, None]).reshape(n, kb * block_size)[:, :k]
        return np.ascontiguousarray(dq, dtype=out_dtype)

    if s.shape != (nb, kb):
        raise ValueError(
            f"incompatible scale_inv shape {s.shape} for weight {q.shape} "
            f"(expected {(nb, kb)} or {(n, kb)})"
        )
    pad_n = nb * block_size - n
    if pad_n > 0 or pad_k > 0:
        f = np.pad(f, ((0, pad_n), (0, pad_k)), mode="constant", constant_values=0.0)
    dq = (f.reshape(nb, block_size, kb, block_size) * s_cast[:, None, :, None]).reshape(
        nb * block_size, kb * block_size
    )[:n, :k]
    return np.ascontiguousarray(dq, dtype=out_dtype)


def quantize_block_fp8(
    w_f32: np.ndarray,
    *,
    row_block: int = BLOCK_SIZE,
    col_block: int = BLOCK_SIZE,
    compute_error: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
    """Quantize 2D float32 ``[N, K]`` to OCP E4M3FN ``uint8`` + F32 ``scale_inv``.

    Returns ``(q_u8, scale_inv_f32, error_stats)``.
    """
    w = np.asarray(w_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"expected 2D weight matrix, got shape {w.shape}")
    if row_block not in (1, BLOCK_SIZE) or col_block != BLOCK_SIZE:
        raise ValueError(f"unsupported block geometry ({row_block}, {col_block})")
    if not np.all(np.isfinite(w)):
        raise ValueError("non-finite value passed to quantize_block_fp8")

    n, k = w.shape
    nb = (n + row_block - 1) // row_block
    kb = (k + col_block - 1) // col_block
    pad_n = nb * row_block - n
    pad_k = kb * col_block - k

    w_pad = (
        np.pad(w, ((0, pad_n), (0, pad_k)), mode="constant", constant_values=0.0)
        if (pad_n > 0 or pad_k > 0)
        else w
    )

    if row_block == 1:
        blocks = w_pad.reshape(n, kb, col_block)
        amax = np.max(np.abs(blocks), axis=2)
        scale_inv = np.maximum(amax / np.float32(FP8_E4M3_MAX), np.float32(SCALE_MIN)).astype("<f4")
        scaled = blocks / scale_inv[:, :, None]
        q_u8 = np.ascontiguousarray(f32_to_e4m3fn(scaled).reshape(n, kb * col_block)[:, :k])
    else:
        blocks = w_pad.reshape(nb, row_block, kb, col_block)
        amax = np.max(np.abs(blocks), axis=(1, 3))
        scale_inv = np.maximum(amax / np.float32(FP8_E4M3_MAX), np.float32(SCALE_MIN)).astype("<f4")
        scaled = blocks / scale_inv[:, None, :, None]
        q_pad = f32_to_e4m3fn(scaled)
        q_u8 = np.ascontiguousarray(q_pad.reshape(nb * row_block, kb * col_block)[:n, :k])

    if np.any((q_u8 & 0x7F) == 0x7F):
        raise RuntimeError("NaN E4M3FN code produced during quantization")
    if not (np.all(np.isfinite(scale_inv)) and np.all(scale_inv > 0.0)):
        raise RuntimeError("invalid scale_inv produced during quantization")

    err_stats: dict[str, Any] | None = None
    if compute_error:
        dq = dequantize_block_fp8(q_u8, scale_inv, block_size=col_block, out_dtype=np.float64)
        w64 = w.astype(np.float64)
        diff = dq - w64
        max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
        peak = float(np.max(np.abs(w64))) if w64.size else 0.0
        rms = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
        orig_rms = float(np.sqrt(np.mean(w64 * w64))) if w64.size else 0.0
        err_stats = {
            "shape": [n, k],
            "block_size": [row_block, col_block],
            "scale_shape": [nb, kb],
            "max_abs": max_abs,
            "peak": peak,
            "rel_max": max_abs / max(peak, 1e-12),
            "rms": rms,
            "orig_rms": orig_rms,
            "rel_rms": rms / max(orig_rms, 1e-12),
            "nan_codes": 0,
            "scale_min": float(np.min(scale_inv)) if scale_inv.size else 0.0,
            "scale_max": float(np.max(scale_inv)) if scale_inv.size else 0.0,
        }

    return q_u8, np.ascontiguousarray(scale_inv, dtype="<f4"), err_stats


def _validate_shape_and_expected_bytes(dtype: str, shape: Any, label: str) -> int:
    """Validate safetensors dtype and non-negative integer shape; return expected byte size."""
    if dtype not in DTYPE_SIZES:
        raise ValueError(f"{label}: unsupported safetensors dtype {dtype!r}")
    if not isinstance(shape, (list, tuple)):
        raise ValueError(f"{label}: invalid tensor shape {shape!r}")
    expected = DTYPE_SIZES[dtype]
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"{label}: invalid tensor dimension {dim!r} in shape {shape!r}")
        expected *= dim
    return expected


def read_safetensors_header_from_file(
    f: Any, label: str = "<stream>"
) -> tuple[dict[str, Any], int]:
    """Read raw safetensors JSON header and data offset from an already-open binary file."""
    file_size = os.fstat(f.fileno()).st_size
    f.seek(0)
    raw_len = f.read(8)
    if len(raw_len) != 8:
        raise ValueError(f"{label}: truncated safetensors header length")
    header_len = struct.unpack("<Q", raw_len)[0]
    if header_len > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(
            f"{label}: safetensors header length {header_len} exceeds limit "
            f"{MAX_SAFETENSORS_HEADER_BYTES}"
        )
    remaining = file_size - 8
    if header_len > remaining:
        raise ValueError(
            f"{label}: safetensors header length {header_len} exceeds remaining file bytes "
            f"({remaining})"
        )
    raw_hdr = f.read(header_len)
    if len(raw_hdr) != header_len:
        raise ValueError(f"{label}: truncated safetensors header ({len(raw_hdr)} < {header_len})")
    header = json.loads(raw_hdr)
    if not isinstance(header, dict):
        raise ValueError(f"{label}: safetensors header must be a JSON object")
    return header, 8 + header_len


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Read raw safetensors JSON header and byte offset of data section."""
    with path.open("rb") as f:
        return read_safetensors_header_from_file(f, str(path))


def validate_safetensors_file(path: Path) -> tuple[dict[str, Any], int]:
    """Validate complete safetensors framing, offsets, EOF boundary, and ``safe_open`` parsing."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{path}: file too small ({file_size} bytes) to be safetensors")
    header, data_start = read_safetensors_header(path)
    if data_start > file_size:
        raise ValueError(
            f"{path}: header extends past EOF (data_start={data_start}, file_size={file_size})"
        )
    data_len = file_size - data_start

    intervals: list[tuple[int, int, str]] = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"{path}:{name}: invalid header entry")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(dtype, str):
            raise ValueError(f"{path}:{name}: missing or non-string dtype")
        expected = _validate_shape_and_expected_bytes(dtype, shape, f"{path}:{name}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in offsets)
        ):
            raise ValueError(f"{path}:{name}: invalid data_offsets {offsets!r}")
        start, end = offsets
        if start < 0 or end < start or end > data_len:
            raise ValueError(
                f"{path}:{name}: data_offsets [{start}, {end}] out of bounds for {data_len} bytes"
            )
        if end - start != expected:
            raise ValueError(f"{path}:{name} byte length mismatch: {end - start} vs {expected}")
        intervals.append((start, end, name))

    intervals.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, name in intervals:
        if start != cursor:
            raise ValueError(
                f"{path}:{name}: non-contiguous or overlapping data_offsets "
                f"(expected start {cursor}, got {start})"
            )
        cursor = end
    if cursor != data_len:
        raise ValueError(
            f"{path}: safetensors data buffer ends at {cursor}, expected EOF at {data_len}"
        )

    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="numpy") as sf:
            sf_keys = list(sf.keys())
    except Exception as exc:
        raise ValueError(f"safetensors validation failed for {path}: {exc}") from exc

    if len(sf_keys) != len(intervals):
        raise ValueError(
            f"safe_open key count mismatch on {path}: {len(sf_keys)} vs {len(intervals)}"
        )
    return header, data_start


def read_safetensors_tensor_raw_from_file(
    f: Any,
    key: str,
    header: dict[str, Any],
    data_start: int,
    *,
    label: str = "<stream>",
) -> tuple[str, list[int], bytes]:
    """Read one tensor's ``(dtype_tag, shape, raw_bytes)`` from an open binary file."""
    if key not in header or key == "__metadata__":
        raise KeyError(f"tensor {key!r} not found in {label}")
    entry = header[key]
    dtype = entry["dtype"]
    shape = list(entry["shape"])
    start, end = entry["data_offsets"]
    expected = _validate_shape_and_expected_bytes(dtype, shape, f"{label}:{key}")
    if end - start != expected:
        raise ValueError(f"{label}:{key} byte length mismatch: {end - start} vs {expected}")
    f.seek(data_start + start)
    raw = f.read(end - start)
    if len(raw) != expected:
        raise ValueError(f"{label}:{key} truncated read: {len(raw)} vs {expected}")
    return dtype, shape, raw


def read_safetensors_tensor_raw(
    path: Path, key: str, header: dict[str, Any] | None = None, data_start: int | None = None
) -> tuple[str, list[int], bytes]:
    """Read one tensor's ``(dtype_tag, shape, raw_bytes)`` without decoding."""
    with path.open("rb") as f:
        if header is None or data_start is None:
            header, data_start = read_safetensors_header_from_file(f, str(path))
        return read_safetensors_tensor_raw_from_file(f, key, header, data_start, label=str(path))


def read_safetensors_all_raw(
    path: Path,
) -> tuple[dict[str, tuple[str, list[int], bytes]], dict[str, str]]:
    """Read every tensor in a safetensors file preserving exact raw bytes and metadata."""
    header, data_start = read_safetensors_header(path)
    metadata = dict(header.get("__metadata__", {}))
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    with path.open("rb") as f:
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            dtype = entry["dtype"]
            shape = list(entry["shape"])
            start, end = entry["data_offsets"]
            expected = _validate_shape_and_expected_bytes(dtype, shape, f"{path}:{name}")
            if end - start != expected:
                raise ValueError(f"{path}:{name} byte length mismatch: {end - start} vs {expected}")
            f.seek(data_start + start)
            raw = f.read(end - start)
            if len(raw) != expected:
                raise ValueError(f"{path}:{name} truncated read: {len(raw)} vs {expected}")
            tensors[name] = (dtype, shape, raw)
    return tensors, metadata


def write_safetensors_raw(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> tuple[int, int]:
    """Atomically write a safetensors shard from raw byte tuples and validate before swap."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    ordered_names = sorted(tensors.keys())
    offset = 0
    for name in ordered_names:
        dtype, shape, raw = tensors[name]
        expected = _validate_shape_and_expected_bytes(dtype, shape, name)
        if len(raw) != expected:
            raise ValueError(f"{name}: len(raw)={len(raw)} != expected={expected}")
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for name in ordered_names:
                f.write(tensors[name][2])
            f.flush()
        validate_safetensors_file(tmp_path)
        tmp_path.replace(path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    return len(ordered_names), offset


def read_block_fp8_tensor_from_file(
    f: Any,
    weight_key: str,
    header: dict[str, Any],
    data_start: int,
    *,
    label: str = "<stream>",
    out_dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read and dequantize one Block-FP8 tensor pair from an open safetensors file."""
    w_dtype, w_shape, w_raw = read_safetensors_tensor_raw_from_file(
        f, weight_key, header, data_start, label=label
    )
    if w_dtype != "F8_E4M3":
        raise ValueError(f"expected F8_E4M3 for {weight_key}, got {w_dtype}")
    scale_key = (
        f"{weight_key[:-7]}.weight_scale_inv"
        if weight_key.endswith(".weight")
        else f"{weight_key}_scale_inv"
    )
    s_dtype, s_shape, s_raw = read_safetensors_tensor_raw_from_file(
        f, scale_key, header, data_start, label=label
    )
    if s_dtype != "F32":
        raise ValueError(f"expected F32 for {scale_key}, got {s_dtype}")
    q_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(w_shape).copy()
    scale_inv = np.frombuffer(s_raw, dtype="<f4").reshape(s_shape).copy()
    deq = dequantize_block_fp8(q_u8, scale_inv, out_dtype=out_dtype)
    return deq, q_u8, scale_inv


def read_block_fp8_tensor(
    path: Path,
    weight_key: str,
    *,
    header: dict[str, Any] | None = None,
    data_start: int | None = None,
    out_dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read and dequantize one Block-FP8 tensor pair from a safetensors shard.

    Returns ``(dequant_weight, q_u8, scale_inv_f32)``.
    """
    with path.open("rb") as f:
        if header is None or data_start is None:
            header, data_start = read_safetensors_header_from_file(f, str(path))
        return read_block_fp8_tensor_from_file(
            f, weight_key, header, data_start, label=str(path), out_dtype=out_dtype
        )
