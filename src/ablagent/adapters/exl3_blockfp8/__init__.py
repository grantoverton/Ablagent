"""EXL3 + 128x128 Block-FP8 end-state DWM adapter for Inkling-2-Mini.

Supports:
  - Exact OCP FP8 E4M3FN 128x128 Block-FP8 dequantize/edit/requantize + readback
    verification of ``model.llm.layers.{L}.attn.wo_ud.weight`` inside
    ``dense-00001.safetensors`` without mutating any EXL3 expert shards, vision
    weights, DFlash2 drafter weights, or non-target dense tensors.
  - End-state 48-site per-visit MLX direction capture directly on Design-B
    Inkling-2-Mini-EXL3 checkpoints (lazy MLX imports so CPU tests run cleanly).
  - Float64 safe-row KL parity, writer directional retention, and behavioral
    smoke verification on Apple Silicon (MLX).
"""

from ablagent.adapters.exl3_blockfp8.dwm_edit import (
    DEFAULT_EDIT_LAYERS,
    apply_per_pass_orthogonalization,
    build_derisked_exl3_pack,
    check_shared_suh_pack,
    compare_direction_files,
    load_directions_map,
    passes_for_layer,
    verify_derisked_exl3_pack,
)
from ablagent.adapters.exl3_blockfp8.fp8_codec import (
    BLOCK_SIZE,
    E4M3_F32,
    E4M3_F64,
    FP8_E4M3_MAX,
    SCALE_MIN,
    dequantize_block_fp8,
    f32_to_e4m3fn,
    quantize_block_fp8,
    read_block_fp8_tensor,
    read_safetensors_all_raw,
    read_safetensors_header,
    read_safetensors_tensor_raw,
    sha256_file,
    validate_safetensors_file,
    write_safetensors_raw,
)

__all__ = [
    "BLOCK_SIZE",
    "DEFAULT_EDIT_LAYERS",
    "E4M3_F32",
    "E4M3_F64",
    "FP8_E4M3_MAX",
    "SCALE_MIN",
    "apply_per_pass_orthogonalization",
    "build_derisked_exl3_pack",
    "check_shared_suh_pack",
    "compare_direction_files",
    "dequantize_block_fp8",
    "f32_to_e4m3fn",
    "load_directions_map",
    "passes_for_layer",
    "quantize_block_fp8",
    "read_block_fp8_tensor",
    "read_safetensors_all_raw",
    "read_safetensors_header",
    "read_safetensors_tensor_raw",
    "sha256_file",
    "validate_safetensors_file",
    "verify_derisked_exl3_pack",
    "write_safetensors_raw",
]
