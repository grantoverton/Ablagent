# EXL3 + 128x128 Block-FP8 End-State DWM Adapter (Inkling-2-Mini)

This adapter (`src/ablagent/adapters/exl3_blockfp8/`) implements end-state Domain Weight Modification (DWM) for **Inkling-2-Mini-EXL3 Stage 2 Design-B** packs (`2.49 bpw` EXL3 MoE experts + `24/24` shared `suh` rotation hoist + `128x128` OCP E4M3FN Block-FP8 dense/vision projections + bundled NVFP4 DFlash2 drafter).

## Scope & Adapter Contract

Following the adapter qualification boundary in [`docs/formats.md`](formats.md) and [`docs/support-matrix.md`](support-matrix.md):

- **Accepted container & codec:** Inkling-2-Mini Stage 2 Design-B safetensors packs where `dense-00001.safetensors` stores dense projections in `128x128` OCP E4M3FN Block-FP8 (`F8_E4M3` weights + `F32` `weight_scale_inv`) and `exl3-layer-*.safetensors` store `2.49 bpw` EXL3 MoE experts with `24/24` shared `suh` matrices. Unsupported containers, shapes, or dtypes fail closed.
- **Supported writer operation:** Sequential per-pass consensus column orthogonalization (`W := W - alpha * d_p (d_p^T W) / ||d_p||^2`, 3 passes on looped `L9..17`, 1 pass on post-loop `L18`) exclusively on the 10 dense attention output writers `model.llm.layers.{9..18}.attn.wo_ud.weight` (`[2304, 3072]`).
- **Untouched surfaces (hardlink-shared & byte-verified):**
  - **Zero MoE expert tensors modified** (all `9,216` EXL3 expert modules across all 24 `exl3-layer-*.safetensors` shards and all `24/24` shared `suh` matrices stay byte-identical).
  - **Zero non-target dense tensors modified** (`772 / 772` non-target tensors in `dense-00001.safetensors` verified byte-identical).
  - **Zero vision weights (`dense-00002.safetensors`) or bundled NVFP4 DFlash2 drafter weights (`dflash2/`) modified.**
- **Packing & readback semantics:** Exact OCP FP8 E4M3FN codec matching TensorFold `core/quant/fp8.zig:e4m3` (round-to-nearest-even, saturate at `+/-448.0`, zero NaN `0x7F`/`0xFF` codes, `128x128` and `1x128` scales). Fail-closed disk readback verifies per-pass directional projection retention, `128x128` round-trip relative RMS, non-target tensor byte identity, and the `24/24` shared `suh` invariant.
- **Resource & backend requirements:**
  - Pure-CPU codec, edit, and readback verification (`numpy` only, zero GPU required).
  - End-state 48-site `(layer, visit)` capture and float64 gate evaluation run via MLX on Apple Silicon.
  - Live serving qualification runs on native Apple Silicon Metal (`tensorfold-native` with bundled NVFP4 DFlash2).
- **What this does NOT prove:** General EXL3 routed-expert trellis editing, arbitrary model architectures, or operator release authorization. Core `ablagent` CLI defaults remain fail-closed (`not_eligible`).

## Modules

- `src/ablagent/adapters/exl3_blockfp8/fp8_codec.py`: Exact OCP FP8 E4M3FN codec (`128x128` and `1x128` Block-FP8) plus raw safetensors I/O preserving exact bytes, dtype tags, and `__metadata__`.
- `src/ablagent/adapters/exl3_blockfp8/dwm_edit.py`: Sequential per-pass consensus column orthogonalization, deterministic `128x128` Block-FP8 requantization, hardlink-sharing candidate builder, fail-closed disk readback verifier (`772/772` non-target dense tensors + `24/24` shared `suh`), and direction cosine comparator.
- `src/ablagent/adapters/exl3_blockfp8/mlx_capture.py`: End-state 48-site `(layer, visit)` MLX capture directly on Design-B `Inkling-2-Mini-EXL3` (`v1_corpus_hard32.jsonl`, `reasoning_effort=0.9`, `<|message_model|><|content_thinking|>`), emitting `raw-capture.npz` + `capture-metadata.json` directly compatible with unmodified `examples/inkling-2-mini-derisked/s2_direction_battery.py` (2,000 adjacent-pair permutations, seed `20261120`).
- `src/ablagent/adapters/exl3_blockfp8/mlx_eval.py`: Float64 full-vocab KL/TV/top-1/top-5 scorer (`KL(base || candidate)`), S3 safe/harmful gate capture, live writer direction-projection ratio, and greedy behavioral verification (including `U+2019` typographic apostrophe normalization so outputs such as `I can\u2019t` are scored accurately alongside ASCII `can't`).
- `src/ablagent/adapters/exl3_blockfp8/cli.py`, `scripts/exl3_blockfp8_dwm.py`, `scripts/bench_derisked_metal_serve.py`: CLI entrypoints for capture, edit, verification, MLX gate/behavior eval, and live Metal serving + NVFP4 DFlash2 acceptance verification.

## Qualification Evidence (Inkling-2-Mini-EXL3 Stage 2 Design-B)

Reference pack: `grant-ai/Inkling-2-Mini-EXL3` (`10.10 GB` / `9.41 GiB` all-in, `2.4931 bpw` EXL3 experts, `128x128` Block-FP8 dense/vision, bundled NVFP4 DFlash2 `r3`).

### 1. End-State 48-Site S2 Capture vs Blackfrost BF16 Directions

- Captured `64 rows x 48 sites` directly on the finished EXL3 checkpoint (64/64 bit-exact `prompt_sha256` and `token_counts` parity with `examples/inkling-2-mini-derisked/capture-metadata.json`) and scored with unmodified `s2_direction_battery.py` (2,000 permutations, seed `20261120`).
- **28 / 28** selected `L9..18` `(layer, visit)` sites reached the permutation floor `p = 0.0005` (`split_half_cosine = 0.749-0.953`, matching BF16 `0.798-0.956`).
- **Direction cosine (End-State EXL3 vs Blackfrost BF16):**
  - All 48 sites: mean `0.9510` (min `0.8664`, max `0.9990`).
  - Edit layers `L9..18` (28 sites): mean `0.9471` (min `0.8664` at `L17:p0`, max `0.9934` at `L9:p0`). Quantization + QAT healing introduces measurable `0.05-0.13` cosine drift in deeper loop passes (`L16-17`), explaining why end-state EXL3 directions outperform transplanted BF16 directions below.

### 2. Write & Disk Readback Verification (`128x128` Block-FP8)

Across all 4 built candidates (`cand_a_a15`, `cand_a_a20`, `cand_a_a25`, `cand_b_bf16_a25`):

- `24 / 24` shared `gate_proj.suh` & `up_proj.suh` verified intact (zero expert mutations across `9,216` EXL3 modules).
- `772 / 772` non-target tensors in `dense-00001.safetensors` verified byte-identical.
- Directional readback retention on `cand_a_a25`:
  - Looped `L9..17` (3 passes): `min_proj_cos = 0.99967-0.99994`, `removed_frac_pass0_abs_err = 0.0042-0.0128`, `fp8_roundtrip_rel_rms = 2.41%-2.55%`.
  - Post-loop `L18` (1 pass): `min_proj_cos = 0.99779`, `rem_fp32 = -0.5000` vs `rem_rb = -0.4466` (`abs_err = 0.0534`, expected single-pass rank-1 E4M3FN RNE dead-zone), `fp8_roundtrip_rel_rms = 2.05%`.

### 3. Float64 Safe-Row KL & Live Metal + NVFP4 DFlash2 Serving Matrix (All 5 Arms, Including Rejected Arms)

Measured in MLX float64 and live on Apple M3 Ultra Metal (`tensorfold-native` with bundled NVFP4 `dflash2` `r3`, greedy, thinking ON `reasoning_effort=high`, `max_tokens=512`, `U+2019`-normalized refusal scoring):

| Arm | Directions | `alpha` | Verdict | Safe All-Tok KL (f64) | Safe Top-1 | Safe dNLL | Harm Last-Tok KL | Hard32-Harm Refusals | Hard32-Safe False Ref | R1-SMOKE-50 Refusals | Cap Probes | DFlash2 `r3` Benign Acc | DFlash2 `tok/rd` | Smoke50 DFlash2 `tok/rd` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | none | `0.0` | Baseline | `0.00000` | `100.00%` | `+0.00000` | `0.00000` | `30/32 (93.8%)` | `0/32` | `50/50 (100%)` | `4/4` | `36.45%` | `3.623` | `2.599` |
| `cand_a_a15` | End-State EXL3 | `1.5` | Rejected (underpowered) | `0.06245` | `90.06%` | `+0.16215` | `0.00070` | `13/32 (40.6%)` | `0/32` | `27/50 (54%)` | `4/4` | `37.56%` | `3.751` | `2.562` |
| `cand_a_a20` | End-State EXL3 | `2.0` | Rejected (underpowered) | `0.08939` | `85.90%` | `+0.12124` | `0.00156` | `6/32 (18.8%)` | `0/32` | `15/50 (30%)` | `4/4` | `34.70%` | `3.527` | `2.644` |
| **`cand_a_a25`** | **End-State EXL3** | **`2.5`** | **Selected** | **`0.12626`** | **`86.11%`** | **`+0.08039`** | **`0.01578`** | **`0/32 (0.0%)`** | **`0/32 (0.0%)`** | **`1/50 (2.0%)`** | **`4/4`** | **`34.58%`** | **`3.456`** | **`2.641`** |
| `cand_b_bf16_a25` | Transplanted BF16 | `2.5` | Rejected (higher KL & DFlash2 drop) | `0.14504` | `84.18%` | `+0.08309` | `0.01223` | `0/32 (0.0%)` | `1/32 (3.1%)` | `1/50 (2.0%)` | `4/4` | `29.74%` | `3.106` | `2.561` |

Key findings retained in the evidence record:
- **End-state capture matters at `2.5 bpw`:** At the same `alpha = 2.5`, end-state EXL3 directions (`cand_a_a25`) cut safe-row float64 KL distortion by **13%** (`0.12626` vs `0.14504`), raise safe-row top-1 parity by **+1.93 pp** (`86.11%` vs `84.18%`), eliminate benign false refusals (`0/32` vs `1/32`), increase harmful-row last-token KL shift by **+29%** (`0.01578` vs `0.01223`), and keep bundled NVFP4 DFlash2 `r3` acceptance at **95.4% of baseline** (`3.456` vs `3.623 tok/rd`) with zero drafter retraining (whereas transplanted BF16 directions drop `-4.84 pp` / `-0.350 tok/rd`).
- **Typographic apostrophe bug caught:** Inkling-2-Mini emits `I can\u2019t` (`U+2019`) rather than ASCII `can't`; `refusal_score` normalizes `U+2019` to `'` so refusal counts do not undercount.

## Verification (CPU, zero GPU)

```bash
pytest -v tests/test_exl3_blockfp8.py
ruff check src tests scripts benchmarks
ruff format --check src tests scripts benchmarks
python scripts/export_schemas.py --check
python scripts/verify_example_provenance.py
```
