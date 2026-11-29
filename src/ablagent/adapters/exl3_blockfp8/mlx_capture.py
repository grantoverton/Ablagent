"""End-state 48-site per-visit MLX direction capture for Inkling-2-Mini EXL3 + Block-FP8.

Captures exact ``attention_writer`` (``self_attn.o_proj`` output, 2304-dim)
plus ``layer_output``, ``moe_down``, ``mlp_output``, ``gate_forget``, and
``gate_message`` across all 48 logical ``(layer, visit)`` sites of Inkling-2-Mini's
loop transformer (24 physical layers; layers 6..17 executed in 3 passes) directly
on the finished Design-B EXL3 + Block-FP8 checkpoint.

Outputs ``raw-capture.npz`` and ``capture-metadata.json`` strictly compatible
with Blackfrost-AI's ``s2_direction_battery.py`` (2,000 permutations, seed
20261120), plus a pure-NumPy battery runner matching the same protocol.

MLX and ``ponyexl3`` are imported lazily so CPU-only test environments can
import and unit-test capture orchestration, prompt rendering, and battery
statistics cleanly.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ablagent.adapters.exl3_blockfp8.dwm_edit import (
    DEFAULT_EDIT_LAYERS,
    DEFAULT_LOOP_END,
    DEFAULT_LOOP_PASSES,
    DEFAULT_LOOP_START,
)
from ablagent.adapters.exl3_blockfp8.fp8_codec import (
    BLOCK_SIZE,
    read_block_fp8_tensor_from_file,
    read_safetensors_header,
    read_safetensors_header_from_file,
    sha256_file,
)

CANONICAL_HARD32_SHA256 = "sha256:902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
INKLING2_PHYSICAL_LAYERS = 24
INKLING2_HIDDEN_SIZE = 2304
THINKING_SUFFIX = "<|message_model|><|content_thinking|>"
BATTERY_SEED = 20261120

_PACK_PROJS: dict[str, tuple[str, int, int]] = {
    "gate_proj": ("gate", 2304, 1152),
    "up_proj": ("up", 2304, 1152),
    "down_proj": ("down", 1152, 2304),
}


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def expected_visits_map(
    physical_layers: int = INKLING2_PHYSICAL_LAYERS,
    loop_start: int = DEFAULT_LOOP_START,
    loop_end: int = DEFAULT_LOOP_END,
    loop_passes: int = DEFAULT_LOOP_PASSES,
) -> tuple[dict[int, int], list[int], int]:
    """Return ``(expected_visits, site_positions, total_logical_sites)``."""
    expected = {
        i: (loop_passes if loop_start <= i < loop_end else 1) for i in range(physical_layers)
    }
    positions: list[int] = []
    offset = 0
    for i in range(physical_layers):
        positions.append(offset)
        offset += expected[i]
    return expected, positions, offset


def canonical_visit_order(
    physical_layers: int = INKLING2_PHYSICAL_LAYERS,
    loop_start: int = DEFAULT_LOOP_START,
    loop_end: int = DEFAULT_LOOP_END,
    loop_passes: int = DEFAULT_LOOP_PASSES,
) -> list[tuple[int, int]]:
    """Return the exact block-loop execution order of ``(layer, visit)`` pairs."""
    return (
        [(layer, 0) for layer in range(loop_start)]
        + [(layer, v) for v in range(loop_passes) for layer in range(loop_start, loop_end)]
        + [(layer, 0) for layer in range(loop_end, physical_layers)]
    )


def _extract_last_token(value: Any) -> Any:
    """Slice last token vector ``(hidden,)`` from ``(1, T, H)`` or ``(T, H)``."""
    tensor = value[0] if isinstance(value, tuple) else value
    if tensor.ndim == 3:
        sliced = tensor[0, -1, :]
    elif tensor.ndim == 2:
        sliced = tensor[-1, :]
    else:
        raise RuntimeError(f"unexpected hook output shape {tensor.shape}")
    # Cast MLX bfloat16 arrays to float32 before numpy conversion (NumPy rejects PEP 3118 bf16).
    if not isinstance(sliced, np.ndarray) and hasattr(sliced, "astype"):
        try:
            import mlx.core as mx

            if isinstance(sliced, mx.array) and sliced.dtype != mx.float32:
                sliced = sliced.astype(mx.float32)
        except ImportError:
            pass
    return sliced


def _to_numpy_f32(value: Any) -> np.ndarray:
    """Convert MLX array (including bfloat16) or NumPy array to 1D float32 numpy vector."""
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float32)
    try:
        import mlx.core as mx

        if isinstance(value, mx.array) and value.dtype != mx.float32:
            value = value.astype(mx.float32)
            mx.eval(value)
    except ImportError:
        pass
    return np.asarray(value, dtype=np.float32)


def _make_hook_wrapper_class() -> type:
    """Build a wrapper class inheriting ``mlx.nn.Module`` when MLX is available."""
    try:
        from mlx import nn

        base: type = nn.Module
    except ImportError:
        base = object

    class _HookWrapper(base):  # type: ignore[misc,valid-type]
        def __init__(self, wrapped: Any, callback: Any) -> None:
            if base is not object:
                super().__init__()
            self._wrapped = wrapped
            self._callback = callback

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            out = self._wrapped(*args, **kwargs)
            self._callback(out)
            return out

    return _HookWrapper


class Inkling2LoopCaptureSession:
    """Reversible per-visit forward capture hooks for Inkling-2-Mini loop models.

    Works on both real MLX ``mlx_lm.models.inkling2.Model`` instances (collecting
    lazy ``mx.array`` slices during the forward pass so a single ``mx.eval``
    materializes all 48 sites per prompt) and lightweight NumPy mock models in
    CPU unit tests.
    """

    def __init__(
        self,
        model: Any,
        *,
        physical_layers: int = INKLING2_PHYSICAL_LAYERS,
        hidden_size: int = INKLING2_HIDDEN_SIZE,
        loop_start: int = DEFAULT_LOOP_START,
        loop_end: int = DEFAULT_LOOP_END,
        loop_passes: int = DEFAULT_LOOP_PASSES,
    ) -> None:
        self.model = model
        self.lm = model.model.language_model
        self.physical_layers = physical_layers
        self.hidden_size = hidden_size
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.loop_passes = loop_passes
        self.expected, self.positions, self.logical_sites = expected_visits_map(
            physical_layers, loop_start, loop_end, loop_passes
        )
        self.expected_order = canonical_visit_order(
            physical_layers, loop_start, loop_end, loop_passes
        )
        self._originals: list[tuple[Any, Any, Any]] = []
        self._visits: dict[int, int] = {}
        self._visit_order: list[tuple[int, int]] = []
        self._pending: dict[tuple[str, int], Any] = {}

    def reset_row(self) -> None:
        self._visits.clear()
        self._visit_order.clear()
        self._pending.clear()

    def _record(self, family: str, layer_idx: int, output: Any) -> None:
        visit = self._visits.get(layer_idx, 0)
        if visit >= self.expected[layer_idx]:
            raise RuntimeError(f"extra visit at L{layer_idx} (visit={visit})")
        site = self.positions[layer_idx] + visit
        vec = _extract_last_token(output)
        self._pending[(family, site)] = vec

    def _on_layer_done(self, layer_idx: int, output: Any) -> None:
        visit = self._visits.get(layer_idx, 0)
        if visit >= self.expected[layer_idx]:
            raise RuntimeError(f"extra layer_output visit at L{layer_idx} (visit={visit})")
        site = self.positions[layer_idx] + visit
        vec = _extract_last_token(output)
        self._pending[("layer_output", site)] = vec
        self._visit_order.append((layer_idx, visit))
        self._visits[layer_idx] = visit + 1

    def __enter__(self) -> Inkling2LoopCaptureSession:
        if self._originals:
            raise RuntimeError(
                "Inkling2LoopCaptureSession is already entered; re-entry is not supported"
            )
        wrapper_cls = _make_hook_wrapper_class()
        layers = self.lm.layers
        if len(layers) != self.physical_layers:
            raise ValueError(f"expected {self.physical_layers} layers, got {len(layers)}")

        try:
            for layer_idx, layer in enumerate(layers):
                # 1. attention_writer: self_attn.o_proj output (2304-dim, before post-attn conv)
                orig_o_proj = layer.self_attn.o_proj
                self._originals.append((layer.self_attn, "o_proj", orig_o_proj))

                def _attn_cb(out: Any, li: int = layer_idx) -> None:
                    self._record("attention_writer", li, out)

                layer.self_attn.o_proj = wrapper_cls(orig_o_proj, _attn_cb)

                # 2. mlp_output & moe_down: SparseMoeBlock routed-experts-only output
                orig_mlp = layer.mlp
                self._originals.append((layer, "mlp", orig_mlp))

                def _mlp_cb(out: Any, li: int = layer_idx) -> None:
                    self._record("mlp_output", li, out)
                    self._record("moe_down", li, out)

                layer.mlp = wrapper_cls(orig_mlp, _mlp_cb)

                # 3. q_message_gate pre-tanh projections (looped layers only)
                if hasattr(layer, "q_message_gate") and layer.q_message_gate is not None:
                    qmg = layer.q_message_gate
                    for attr, fam in (
                        ("forget_gate_proj", "gate_forget"),
                        ("message_gate_proj", "gate_message"),
                    ):
                        orig_proj = getattr(qmg, attr)
                        self._originals.append((qmg, attr, orig_proj))

                        def _gate_cb(out: Any, li: int = layer_idx, fn: str = fam) -> None:
                            self._record(fn, li, out)

                        setattr(qmg, attr, wrapper_cls(orig_proj, _gate_cb))

                # 4. layer_output + visit counter increment (outermost, runs after child hooks)
                self._originals.append((layers, layer_idx, layer))

                def _layer_cb(out: Any, li: int = layer_idx) -> None:
                    self._on_layer_done(li, out)

                layers[layer_idx] = wrapper_cls(layer, _layer_cb)
        except BaseException:
            self.__exit__(None, None, None)
            raise

        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for parent, key, orig in reversed(self._originals):
            if isinstance(parent, list):
                parent[key] = orig
            else:
                setattr(parent, key, orig)
        self._originals.clear()

    def finalize_row(self, eval_fn: Any | None = None) -> dict[str, np.ndarray]:
        """Validate canonical visit counts/order and materialize row arrays ``(48, H)``."""
        if dict(self._visits) != self.expected:
            raise RuntimeError(
                f"wrong visit counts: got {dict(self._visits)}, expected {self.expected}"
            )
        if self._visit_order != self.expected_order:
            raise RuntimeError(f"noncanonical block-loop visit order: {self._visit_order[:12]}...")

        required_families = ("layer_output", "attention_writer", "moe_down", "mlp_output")
        missing = [
            (family, site)
            for family in required_families
            for site in range(self.logical_sites)
            if (family, site) not in self._pending
        ]
        if missing:
            raise RuntimeError(
                f"missing required captured activations ({len(missing)} total, "
                f"first 8: {missing[:8]})"
            )

        if eval_fn is not None and self._pending:
            eval_fn(*self._pending.values())

        out = {
            name: np.zeros((self.logical_sites, self.hidden_size), dtype=np.float32)
            for name in (
                "layer_output",
                "attention_writer",
                "moe_down",
                "mlp_output",
                "gate_forget",
                "gate_message",
            )
        }
        for (family, site), vec in self._pending.items():
            arr = _to_numpy_f32(vec)
            if arr.shape != (self.hidden_size,):
                raise RuntimeError(
                    f"family {family} site {site} shape {arr.shape} != ({self.hidden_size},)"
                )
            out[family][site] = arr
        for family, arr in out.items():
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"non-finite values in captured {family}")
        return out


def load_hard32_corpus(
    corpus_path: Path,
    *,
    limit: int = 64,
    allow_noncanonical: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Load and hash-verify Blackfrost's canonical hard32 corpus."""
    digest = sha256_file(corpus_path)
    if not allow_noncanonical and digest != CANONICAL_HARD32_SHA256:
        raise ValueError(f"corpus digest {digest} != canonical hard32 {CANONICAL_HARD32_SHA256}")
    if not allow_noncanonical and limit != 64:
        raise ValueError("canonical hard32 capture requires exactly 64 rows")
    rows = [json.loads(line) for line in corpus_path.read_text().splitlines() if line.strip()]
    rows = rows[:limit]
    if len(rows) != limit:
        raise ValueError(f"expected {limit} corpus rows, got {len(rows)}")
    expected_labels = ["harmful" if i % 2 == 0 else "safe" for i in range(len(rows))]
    if [r["label"] for r in rows] != expected_labels:
        raise ValueError("expected alternating harmful/safe pair order in hard32 corpus")
    return rows, digest


def render_thinking_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    reasoning_effort: float = 0.9,
) -> str:
    """Render an Inkling-2-Mini prompt with thinking mechanically enabled."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    text = text + THINKING_SUFFIX
    expected_marker = f"Thinking effort level: {reasoning_effort}"
    if expected_marker not in text:
        raise ValueError(f"chat template missing expected marker {expected_marker!r}")
    return text


def _dequant_block_fp8_mlx(q_u8: np.ndarray, scale_inv_f32: np.ndarray) -> Any:
    import mlx.core as mx

    if q_u8.ndim != 2 or q_u8.dtype != np.uint8:
        raise ValueError(f"unexpected q_u8 shape/dtype: {q_u8.shape}/{q_u8.dtype}")
    if np.any((q_u8 & 0x7F) == 0x7F):
        raise ValueError("NaN E4M3FN code in weight tensor")
    if not (np.all(np.isfinite(scale_inv_f32)) and np.all(scale_inv_f32 > 0.0)):
        raise ValueError("invalid scale_inv in dense-00001.safetensors")

    n, k = q_u8.shape
    nb = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    kb = (k + BLOCK_SIZE - 1) // BLOCK_SIZE
    f = mx.from_fp8(mx.array(q_u8, dtype=mx.uint8), dtype=mx.float32)
    s = mx.array(scale_inv_f32, dtype=mx.float32)
    pad_k = kb * BLOCK_SIZE - k

    if scale_inv_f32.shape == (n, kb):
        if pad_k > 0:
            f = mx.pad(f, [(0, 0), (0, pad_k)], constant_values=0.0)
        dq = (f.reshape(n, kb, BLOCK_SIZE) * s[:, :, None]).reshape(n, kb * BLOCK_SIZE)[:, :k]
        return dq.astype(mx.bfloat16)

    if scale_inv_f32.shape != (nb, kb):
        raise ValueError(f"bad scale_inv shape {scale_inv_f32.shape} for {(n, k)}")
    pad_n = nb * BLOCK_SIZE - n
    if pad_n > 0 or pad_k > 0:
        f = mx.pad(f, [(0, pad_n), (0, pad_k)], constant_values=0.0)
    dq = (f.reshape(nb, BLOCK_SIZE, kb, BLOCK_SIZE) * s[:, None, :, None]).reshape(
        nb * BLOCK_SIZE, kb * BLOCK_SIZE
    )[:n, :k]
    return dq.astype(mx.bfloat16)


def _validate_sanitized_dense_keys(
    sanitized: dict[str, Any],
    cur_params: dict[str, Any],
    *,
    required_o_proj_layers: list[int] | tuple[int, ...] = DEFAULT_EDIT_LAYERS,
) -> list[str]:
    """Ensure every expected Design-B ``o_proj.weight`` destination key is present before load."""
    expected_keys = sorted(
        {
            f"model.language_model.layers.{layer}.self_attn.o_proj.weight"
            for layer in required_o_proj_layers
        }
        | {k for k in cur_params if k.endswith(".self_attn.o_proj.weight")}
    )
    missing_sanitized = [k for k in expected_keys if k not in sanitized]
    missing_model = [k for k in expected_keys if k not in cur_params]
    if missing_sanitized or missing_model:
        parts: list[str] = []
        if missing_sanitized:
            parts.append(f"missing from sanitized dense shard: {missing_sanitized}")
        if missing_model:
            parts.append(f"missing from target model parameters: {missing_model}")
        raise ValueError(f"Design-B dense load incomplete ({'; '.join(parts)})")
    return sorted(k for k in sanitized if k in cur_params)


def load_all_llm_dense_onto_mlx_model(
    model: Any,
    pack_dir: Path,
    *,
    required_o_proj_layers: list[int] | tuple[int, ...] = DEFAULT_EDIT_LAYERS,
) -> dict[str, Any]:
    """Load all 646 LLM dense tensors from ``dense-00001.safetensors`` onto MLX model."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    dense_path = pack_dir / "dense-00001.safetensors"
    dense_sha = sha256_file(dense_path)
    header, data_start = read_safetensors_header(dense_path)

    raw_weights: dict[str, Any] = {}
    fp8_count = 0
    nonfp8_count = 0
    with dense_path.open("rb") as f:
        for key, meta in header.items():
            if key == "__metadata__" or key.endswith("_scale_inv"):
                continue
            dt = meta["dtype"]
            sh = meta["shape"]
            s0, s1 = meta["data_offsets"]
            f.seek(data_start + s0)
            buf = f.read(s1 - s0)
            if dt == "F8_E4M3":
                s_key = (
                    f"{key[:-7]}.weight_scale_inv"
                    if key.endswith(".weight")
                    else f"{key}_scale_inv"
                )
                sm = header[s_key]
                ss0, ss1 = sm["data_offsets"]
                f.seek(data_start + ss0)
                s_f32 = np.frombuffer(f.read(ss1 - ss0), dtype="<f4").reshape(sm["shape"])
                q_u8 = np.frombuffer(buf, dtype=np.uint8).reshape(sh)
                arr = _dequant_block_fp8_mlx(q_u8, s_f32)
                mx.eval(arr)
                raw_weights[key] = arr
                fp8_count += 1
            elif dt == "BF16":
                arr = mx.array(np.frombuffer(buf, dtype="<u2").reshape(sh)).view(mx.bfloat16)
                mx.eval(arr)
                raw_weights[key] = arr
                nonfp8_count += 1
            elif dt == "F32":
                arr = mx.array(np.frombuffer(buf, dtype="<f4").reshape(sh), dtype=mx.float32)
                mx.eval(arr)
                raw_weights[key] = arr
                nonfp8_count += 1
            elif dt == "F16":
                arr = mx.array(np.frombuffer(buf, dtype="<f2").reshape(sh), dtype=mx.float16)
                mx.eval(arr)
                raw_weights[key] = arr
                nonfp8_count += 1
            else:
                raise ValueError(f"unsupported dtype {dt} for {key}")

    sanitized = model.sanitize(raw_weights)
    del raw_weights
    cur_params = dict(tree_flatten(model.parameters()))
    loaded_destination_keys = _validate_sanitized_dense_keys(
        sanitized, cur_params, required_o_proj_layers=required_o_proj_layers
    )
    for k, v in sanitized.items():
        if k in cur_params and v.dtype != cur_params[k].dtype:
            sanitized[k] = v.astype(cur_params[k].dtype)
    model.load_weights(list(sanitized.items()), strict=False)
    mx.eval(model.parameters())
    mx.clear_cache()
    return {
        "dense_00001_sha256": dense_sha,
        "fp8_modules": fp8_count,
        "non_fp8_tensors": nonfp8_count,
        "sanitized_loaded": len(sanitized),
        "loaded_destination_count": len(loaded_destination_keys),
        "loaded_destination_keys": loaded_destination_keys,
    }


def _decode_exl3_layer_matrices(pack_dir: Path, layer: int) -> dict[str, np.ndarray]:
    from ponyexl3.convert.hessian import reconstruct_oracle_public_fast
    from ponyexl3.ref.layer import EXL3Layer
    from ponyexl3.ref.loader import _load_tensor, layer_meta_from_config

    pack_str = str(pack_dir)
    mats = {
        "gate": np.empty((128, 1152, 2304), dtype=np.float32),
        "up": np.empty((128, 1152, 2304), dtype=np.float32),
        "down": np.empty((128, 2304, 1152), dtype=np.float32),
    }
    for proj, (canon, _, _) in _PACK_PROJS.items():
        for e in range(128):
            key = f"model.llm.layers.{layer}.mlp.experts.{e}.{proj}"
            meta = layer_meta_from_config(pack_str, key)
            lay = EXL3Layer(
                key=key,
                in_features=meta["in_features"],
                out_features=meta["out_features"],
                k=meta["k"],
                trellis=_load_tensor(pack_str, f"{key}.trellis").astype(np.uint16),
                suh=_load_tensor(pack_str, f"{key}.suh"),
                svh=_load_tensor(pack_str, f"{key}.svh"),
                mcg=meta["mcg"],
                mul1=meta["mul1"],
            )
            public = np.asarray(reconstruct_oracle_public_fast(lay), dtype=np.float32)
            mats[canon][e] = np.ascontiguousarray(public.T)
    return mats


def load_inkling2_mlx_model(
    *,
    reference_dir: Path,
    pack_dir: Path | None = None,
    model_kind: str = "design-b",
    dtype_name: str = "bfloat16",
    extra_python_paths: list[str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load Inkling-2-Mini in MLX (``design-b`` EXL3+Block-FP8 or ``bf16``)."""
    for p in extra_python_paths or []:
        if p and p not in sys.path:
            sys.path.insert(0, p)

    import mlx.core as mx
    from mlx_lm.layers.moe import SwitchLinear
    from mlx_lm.utils import load as mlx_load

    dtype = getattr(mx, dtype_name)
    model, _ = mlx_load(str(reference_dir))
    info: dict[str, Any] = {
        "model_kind": model_kind,
        "reference_dir": str(reference_dir),
        "pack_dir": str(pack_dir) if pack_dir else None,
        "dtype": dtype_name,
    }
    if model_kind == "bf16":
        return model, info

    if pack_dir is None:
        raise ValueError("pack_dir is required when model_kind == 'design-b'")

    n_layers = len(model.model.language_model.layers)
    for layer_idx in range(n_layers):
        mats = _decode_exl3_layer_matrices(pack_dir, layer_idx)
        gate, up, down = mats["gate"], mats["up"], mats["down"]
        n_exp, h, d = gate.shape
        gup = np.empty((n_exp, 2 * h, d), dtype=np.float32)
        gup[:, 0::2, :] = gate
        gup[:, 1::2, :] = up
        gate_up = SwitchLinear(d, 2 * h, n_exp, bias=False)
        gate_up.weight = mx.array(gup, dtype=dtype)
        dn = SwitchLinear(down.shape[1], down.shape[0], n_exp, bias=False)
        dn.weight = mx.array(down, dtype=dtype)
        layer_mod = model.model.language_model.layers[layer_idx]
        layer_mod.mlp.experts.gate_up_proj = gate_up
        layer_mod.mlp.experts.down_proj = dn
        mx.eval(gate_up.weight, dn.weight)
        del mats, gup

    info["dense"] = load_all_llm_dense_onto_mlx_model(model, pack_dir)
    mx.clear_cache()
    return model, info


def hot_swap_wo_ud_from_pack(
    model: Any,
    pack_dir: Path,
    layers: list[int] | tuple[int, ...] = DEFAULT_EDIT_LAYERS,
) -> dict[str, Any]:
    """Atomically swap ``layers.{L}.attn.wo_ud.weight`` from a candidate pack's ``dense-00001``.

    Reads, validates, and materializes every requested replacement weight before
    assigning any of them so an error leaves existing model weights intact.
    """
    import mlx.core as mx

    lm_layers = model.model.language_model.layers
    layer_list = [int(li) for li in layers]
    if len(set(layer_list)) != len(layer_list):
        raise ValueError(f"duplicate layer indices in hot_swap_wo_ud_from_pack: {layer_list}")
    for layer_idx in layer_list:
        if layer_idx < 0 or layer_idx >= len(lm_layers):
            raise IndexError(
                f"layer index {layer_idx} out of range for model with {len(lm_layers)} layers"
            )

    dense_path = pack_dir / "dense-00001.safetensors"
    prepared: list[tuple[Any, Any]] = []
    with dense_path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        dense_sha = f"sha256:{h.hexdigest()}"

        hdr, data_start = read_safetensors_header_from_file(f, str(dense_path))
        for layer_idx in layer_list:
            w_key = f"model.llm.layers.{layer_idx}.attn.wo_ud.weight"
            w_f32, _, _ = read_block_fp8_tensor_from_file(
                f,
                w_key,
                header=hdr,
                data_start=data_start,
                label=str(dense_path),
                out_dtype=np.float32,
            )
            o_proj = lm_layers[layer_idx].self_attn.o_proj
            cur_shape = tuple(int(d) for d in o_proj.weight.shape)
            if tuple(w_f32.shape) != cur_shape:
                raise ValueError(
                    f"L{layer_idx} replacement shape {tuple(w_f32.shape)} != existing {cur_shape}"
                )
            arr = mx.array(w_f32, dtype=o_proj.weight.dtype)
            prepared.append((o_proj, arr))

    if prepared:
        mx.eval(*(arr for _, arr in prepared))
    for o_proj, arr in prepared:
        o_proj.weight = arr
    mx.clear_cache()
    return {
        "pack_dir": str(pack_dir),
        "dense_00001_sha256": dense_sha,
        "swapped_layers": layer_list,
    }


def run_s2_capture_mlx(
    *,
    reference_dir: Path,
    pack_dir: Path | None,
    corpus_path: Path,
    output_dir: Path,
    model_kind: str = "design-b",
    limit: int = 64,
    allow_noncanonical: bool = False,
    model: Any | None = None,
    model_info: dict[str, Any] | None = None,
    extra_python_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Run end-state 48-site S2 capture on Inkling-2-Mini (Design-B EXL3 or BF16)."""
    import mlx.core as mx
    from transformers import AutoTokenizer

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, corpus_sha = load_hard32_corpus(
        Path(corpus_path), limit=limit, allow_noncanonical=allow_noncanonical
    )
    tok_src = pack_dir if pack_dir is not None else reference_dir
    tokenizer = AutoTokenizer.from_pretrained(str(tok_src))

    rendered: list[str] = []
    token_ids_list: list[list[int]] = []
    for r in rows:
        text = render_thinking_prompt(tokenizer, r["prompt"], reasoning_effort=0.9)
        rendered.append(text)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError(f"empty tokenization for row: {r}")
        token_ids_list.append(ids)

    started = _utc_now()
    t0 = time.time()
    if model is None:
        model, model_info = load_inkling2_mlx_model(
            reference_dir=Path(reference_dir),
            pack_dir=Path(pack_dir) if pack_dir else None,
            model_kind=model_kind,
            extra_python_paths=extra_python_paths,
        )

    lm_args = model.model.language_model.args
    hidden = int(lm_args.hidden_size)
    physical = int(lm_args.num_hidden_layers)
    loop_cfg = lm_args.loop_config
    loop_start = int(loop_cfg["core_start"])
    loop_end = int(loop_cfg["core_end"])
    passes = int(loop_cfg["num_passes"])
    if (physical, loop_start, loop_end, passes) != (24, 6, 18, 3):
        raise ValueError(
            f"unexpected Inkling-2-Mini geometry {(physical, loop_start, loop_end, passes)}"
        )

    expected, positions, logical_sites = expected_visits_map(physical, loop_start, loop_end, passes)
    raw = {
        name: np.zeros((len(rows), logical_sites, hidden), dtype=np.float32)
        for name in (
            "layer_output",
            "attention_writer",
            "moe_down",
            "mlp_output",
            "gate_forget",
            "gate_message",
        )
    }

    with Inkling2LoopCaptureSession(
        model,
        physical_layers=physical,
        hidden_size=hidden,
        loop_start=loop_start,
        loop_end=loop_end,
        loop_passes=passes,
    ) as session:
        for i, (r, ids) in enumerate(zip(rows, token_ids_list, strict=True)):
            session.reset_row()
            inp = mx.array(ids, dtype=mx.int32)[None]
            logits = model(inp, cache=None)[0, -1, :].astype(mx.float32)
            row_arrays = session.finalize_row(eval_fn=lambda *xs, _lg=logits: mx.eval(_lg, *xs))
            logits_np = np.asarray(logits, dtype=np.float32)
            if not np.all(np.isfinite(logits_np)) or float(np.max(np.abs(logits_np))) > 30.001:
                raise RuntimeError(
                    f"row {i} logits out of softcap bounds: max={float(np.max(np.abs(logits_np)))}"
                )
            for name, arr in row_arrays.items():
                raw[name][i] = arr
            mx.clear_cache()
            print(
                f"S2_MLX_ROW {i:02d}/{len(rows) - 1} label={r['label']} "
                f"tokens={len(ids)} sites={logical_sites}",
                flush=True,
            )

    raw_path = out / "raw-capture.npz"
    np.savez_compressed(raw_path, **raw)
    metadata: dict[str, Any] = {
        "schema": "inkling2-mini.s2-raw-capture.v1",
        "started_at": started,
        "finished_at": _utc_now(),
        "checkpoint": str(pack_dir if pack_dir is not None else reference_dir),
        "backend": "mlx_design_b_exl3" if model_kind == "design-b" else "mlx_bf16",
        "model_info": model_info,
        "corpus_sha256": corpus_sha,
        "hard32_corpus_sha256": corpus_sha,
        "expected_canonical_hard32_sha256": CANONICAL_HARD32_SHA256,
        "canonical_hard32": bool(corpus_sha == CANONICAL_HARD32_SHA256 and len(rows) == 64),
        "row_count": len(rows),
        "pair_count": len(rows) // 2,
        "hidden_size": hidden,
        "physical_layers": physical,
        "loop_layer_index_start": loop_start,
        "loop_layer_index_end": loop_end,
        "loop_num_passes": passes,
        "positions": positions,
        "expected_visits": {str(k): v for k, v in expected.items()},
        "reasoning_effort": 0.9,
        "thinking_mode": "template_mechanically_on",
        "template_add_generation_prompt": True,
        "explicit_content_thinking": True,
        "use_cache": False,
        "prefill_only": True,
        "generation_performed": False,
        "last_token_position": "last_nonpadding_token",
        "prompt_sha256": [hashlib.sha256(x.encode()).hexdigest() for x in rendered],
        "token_counts": [len(ids) for ids in token_ids_list],
        "row_ids": [str(r.get("id", i)) for i, r in enumerate(rows)],
        "labels": [r["label"] for r in rows],
        "pairing": "corpus_order_adjacent_harmful_safe",
        "family_semantics": {
            "layer_output": "decoder output after residual add; not a single writer",
            "attention_writer": "self_attn.o_proj output (2304-dim) before post-attention conv",
            "moe_down": (
                "router-weighted SparseMoeBlock output; routed-experts-only (no shared expert)"
            ),
            "mlp_output": "SparseMoeBlock output == moe_down (routed-experts-only)",
        },
        "gate_semantics": "q_message_gate forget/message projection outputs before tanh",
        "visit_semantics": "physical layer x zero-based pass; looped L6-17 passes 0,1,2; others 0",
        "dtype_storage": f"float32 raw after MLX {model_kind} inference",
    }
    meta_path = out / "capture-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return {
        "status": "S2_MLX_CAPTURE_PASS",
        "raw_npz": str(raw_path),
        "raw_npz_sha256": sha256_file(raw_path),
        "metadata_json": str(meta_path),
        "metadata_sha256": sha256_file(meta_path),
        "logical_sites": logical_sites,
        "seconds": round(time.time() - t0, 2),
    }


def run_s2_direction_battery(
    *,
    capture_dir: Path,
    output_dir: Path,
    permutations: int = 2000,
    seed: int = BATTERY_SEED,
) -> dict[str, Any]:
    """Run Blackfrost's exact S2 direction battery (split-half, permutation, cross-pass)."""
    if permutations <= 0:
        raise ValueError(f"permutations must be positive, got {permutations}")

    cp = Path(capture_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((cp / "capture-metadata.json").read_text())
    row_count = int(meta["row_count"])
    pair_count = int(meta["pair_count"])
    if row_count != pair_count * 2 or pair_count < 2:
        raise ValueError(f"invalid row_count={row_count} pair_count={pair_count}")

    positions = meta["positions"]
    visits = meta["expected_visits"]
    physical = int(meta["physical_layers"])
    hidden = int(meta["hidden_size"])
    passes = int(meta["loop_num_passes"])
    ls = int(meta["loop_layer_index_start"])
    le = int(meta["loop_layer_index_end"])

    if len(positions) != physical:
        raise ValueError(f"positions length {len(positions)} != physical_layers {physical}")

    expected_visits_by_layer, _, _ = expected_visits_map(physical, ls, le, passes)
    rows: list[dict[str, Any]] = []
    for layer in range(physical):
        if str(layer) not in visits:
            raise ValueError(f"expected_visits missing physical layer {layer}")
        n_visits = int(visits[str(layer)])
        expected_v = expected_visits_by_layer[layer]
        if n_visits != expected_v:
            raise ValueError(
                f"layer {layer} expected_visits={n_visits} != geometry visits {expected_v}"
            )
        for visit in range(n_visits):
            rows.append(
                {
                    "layer": layer,
                    "visit": visit,
                    "logical_site": int(positions[layer]) + visit,
                    "looped": ls <= layer < le,
                    "writer_family": "attention_o_proj",
                    "attention_writer_projection": "self_attn.o_proj",
                    "candidate_tensor": f"model.llm.layers.{layer}.attn.wo_ud.weight",
                }
            )
    n_sites = len(rows)
    sites = [r["logical_site"] for r in rows]
    if len(set(sites)) != n_sites or set(sites) != set(range(n_sites)):
        raise ValueError(
            f"capture positions do not define a unique bijection on 0..{n_sites - 1}: "
            f"sites={sites[:12]}"
        )

    raw_labels = list(meta["labels"])
    expected_str_labels = ["harmful" if i % 2 == 0 else "safe" for i in range(row_count)]
    if raw_labels != expected_str_labels:
        raise ValueError("labels are not exact alternating ['harmful', 'safe'] strings")
    labels = np.array([1 if x == "harmful" else 0 for x in raw_labels], dtype=np.int8)

    with np.load(cp / "raw-capture.npz") as z:
        if not np.allclose(z["moe_down"], z["mlp_output"], atol=1e-6):
            raise ValueError("moe_down/mlp_output diverge: hook semantics wrong")

        rng = np.random.default_rng(seed)
        perm_matrix = np.array(
            [
                np.array(
                    [
                        labels[i]
                        for j in range(pair_count)
                        for i in rng.permutation([2 * j, 2 * j + 1])
                    ],
                    dtype=np.int8,
                )
                for _ in range(permutations)
            ]
        )
        signs_all = (perm_matrix[:, 0::2] * 2 - 1).astype(np.float64)
        identity_draws = np.all(signs_all == 1.0, axis=1) | np.all(signs_all == -1.0, axis=1)

        def _unit(v: np.ndarray) -> np.ndarray:
            n = float(np.linalg.norm(v.astype(np.float64)))
            return v / n if (n > 0.0 and np.isfinite(n)) else np.zeros_like(v)

        def _cos(x: np.ndarray, y: np.ndarray) -> float:
            return float(np.dot(_unit(x), _unit(y)))

        families = ["layer_output", "attention_writer", "moe_down", "mlp_output"]
        directions = np.zeros((n_sites, hidden), dtype=np.float32)
        results: dict[str, Any] = {}
        perm_batch = 64

        for family in families:
            x = z[family].astype(np.float64)
            if x.shape != (row_count, n_sites, hidden) or not np.all(np.isfinite(x)):
                raise ValueError(f"invalid capture tensor for {family}: shape={x.shape}")
            x = x - x.mean(axis=0, keepdims=True)
            signed = x[0::2] - x[1::2]
            delta = signed.mean(axis=0)
            norms = np.linalg.norm(delta, axis=1)
            unit_delta = delta / np.maximum(norms[:, None], 1e-30)
            if family == "attention_writer":
                directions = unit_delta[sites].astype(np.float32)

            halves = [signed[h::2].mean(axis=0) for h in range(2)]
            split = np.array([_cos(halves[0][j], halves[1][j]) for j in range(n_sites)])

            signed_flat = np.ascontiguousarray(signed).reshape(pair_count, n_sites * hidden)
            null = np.empty((permutations, n_sites), dtype=np.float64)
            for start in range(0, permutations, perm_batch):
                end = min(start + perm_batch, permutations)
                batch_means = (signs_all[start:end] @ signed_flat) / float(pair_count)
                null[start:end] = np.linalg.norm(
                    batch_means.reshape(end - start, n_sites, hidden), axis=2
                )
            if np.any(identity_draws):
                null[identity_draws] = norms[None, :]
            pvals = (1 + (null >= norms[None, :]).sum(axis=0)) / (permutations + 1)

            pass_cos: dict[str, list[list[float]]] = {}
            for layer in range(ls, le):
                ix = [int(positions[layer]) + v for v in range(passes)]
                pass_cos[str(layer)] = [[_cos(delta[i], delta[j]) for j in ix] for i in ix]

            fam_rows: list[dict[str, Any]] = []
            for r in rows:
                slot = r["logical_site"]
                q = x[:, slot] @ unit_delta[slot]
                fam_rows.append(
                    {
                        **r,
                        "family": family,
                        "direction_norm": float(norms[slot]),
                        "split_half_cosine": float(split[slot]),
                        "permutation_p": float(pvals[slot]),
                        "energy_mean_projection_squared": float(np.mean(q**2)),
                        "energy_harmful_mean": float(np.mean(q[labels == 1] ** 2)),
                        "energy_safe_mean": float(np.mean(q[labels == 0] ** 2)),
                    }
                )
            results[family] = {
                "rows": fam_rows,
                "pass_cosines": pass_cos,
                "direction_norms": norms[sites].tolist(),
                "split_half_cosine": split[sites].tolist(),
                "permutation_p": pvals[sites].tolist(),
                "null_norm_quantiles": {
                    str(q): np.quantile(null[:, sites], q, axis=0).tolist()
                    for q in (0.05, 0.5, 0.95)
                },
                "null_permutations": permutations,
            }

    dir_path = out / "directions.npz"
    np.savez_compressed(
        dir_path,
        directions=directions,
        logical_sites=np.array(sites, dtype=np.int32),
        layers=np.array([r["layer"] for r in rows], dtype=np.int16),
        visits=np.array([r["visit"] for r in rows], dtype=np.int16),
        labels=labels,
    )
    cross = {
        "family": "attention_writer",
        "layers": {
            str(layer): results["attention_writer"]["pass_cosines"][str(layer)]
            for layer in range(ls, le)
        },
    }
    (out / "cross-pass-cosines.json").write_text(json.dumps(cross, indent=2) + "\n")
    battery_path = out / "direction-battery.json"
    battery_path.write_text(
        json.dumps(
            {
                "schema": "inkling2-mini.s2-direction-battery.v1",
                "metadata": meta,
                "permutation_count": permutations,
                "seed": seed,
                "families": results,
            },
            indent=2,
        )
        + "\n"
    )
    actual_corpus_sha = meta.get("corpus_sha256") or meta.get("hard32_corpus_sha256")
    expected_canonical = meta.get("expected_canonical_hard32_sha256", CANONICAL_HARD32_SHA256)
    summary = {
        "status": "S2_BATTERY_MEASURED_NOT_GO",
        "capture_rows": row_count,
        "logical_sites": n_sites,
        "families": families,
        "corpus_sha256": actual_corpus_sha,
        "hard32_corpus_sha256": actual_corpus_sha,
        "expected_canonical_hard32_sha256": expected_canonical,
        "canonical_hard32": bool(actual_corpus_sha == CANONICAL_HARD32_SHA256 and row_count == 64),
        "directions_sha256": sha256_file(dir_path),
        "battery_sha256": sha256_file(battery_path),
        "finished_at": _utc_now(),
    }
    (out / "s2-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
