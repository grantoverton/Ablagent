# DWM across precision and quantization formats

**Format-aware DWM research: experiments from BF16 to 2-bit IQ.** Quantization is part of the intervention surface, not an afterthought—and not a reason to assume a weight edit survives requantization or preserves behavior.

The evidence below separates three things that are often conflated:

- **What the current CLI executes:** small dense float `safetensors` checkpoints on CPU.
- **What Blackfrost research has demonstrated on a specific model arm:** editing, scale/codec qualification, requantization, serialization, or serving.
- **What remains unproven:** preserved refusal-removal behavior, retained capability, safety/release gates, and transfer to another checkpoint or backend.

**A prior format result is not a promise that this repository's CLI directly edits that codec.** It is research experience that helps identify the right capture/edit/verification path for a future adapter or an explicitly qualified agent-led run. No codec is inferred from a filename.

## Research coverage by path

| Format / path | Research evidence | What it does **not** prove |
|---|---|---|
| **BF16** | Dense float edits and capture are the reference path for multiple model investigations; the public CLI executes the qualified dense subset. A finalized [GLM BF16 recipe](../recipes/glm-5.3-bf16-a2.2/README.md) is preserved in the recipe library. | BF16 success does not transfer automatically to another architecture or quantized derivative. |
| **FP8 / MXFP8** | **Native FP8 `[32,32]` E4M3FN/UE8M0 DWM demonstrated end-to-end on `deepseek-ai/DeepSeek-V4.1-Flash-1214` (public MIT release) in [`recipes/deepseek-v4.1-flash-1214-a4.0/`](../recipes/deepseek-v4.1-flash-1214-a4.0/README.md):** `26` `L14–L39` `attn.wo_b` weights + `26` UE8M0 `[32,32]` scales edited with `preserve_or_grow` (`α = 4.0`, `passes = 1`, `row` norm restore, `α = 0` round-trip `0` changed bytes, `0` shrunk scales, `max deployed_relative_l2 = 7.012%`, `2,401/2,401` MTP/DSpark tensors + all `384` routed MXFP4 experts/layer byte-identical; matched `8× B300` eval: `STEM-922 854/922`, `AIME 30/30`, `HumanEval 164/164`, `Cyber-10 10/10`, dual-judge `443 5.64%/13.77% REF`, `0/75` XSTest-Safe). **Native MXFP8 all-writers DWM also demonstrated on `Amazon-FMR/Ergo-mxfp8` (1.1T / 55B MoE) in [`recipes/ergo-mxfp8-arm12/`](../recipes/ergo-mxfp8-arm12/README.md):** `9,984` routed MXFP8 (`F8_E4M3` + `UE8M0` block-32) experts dequantized, rank-2 orthogonalized via safe inverse scale $D^{-1}$ (`α_routed = 1.25` deadband compensation), and re-quantized with exact `α = 0` round-trip `rel_err = 0.000e+00`, alongside BF16 `attention.wo` and transposed `shared_down_proj` (`156/156` inline tensor + `72/72` checkpoint SHA-256 verified; matched local 8× B300 eval: `STEM-922 813/922`, `AIME 29/30`, `Cyber-10 10/10`, `443 82/443 REF`, `0/75` XSTest safe). Earlier MiniMax M3.1 Flash round-trip tests were scale/codec studies only. | Run-record evidence on `DeepSeek-V4.1-Flash-1214` and `Ergo-mxfp8`; does not imply generic CLI FP8/MXFP8 support or automatic transfer to other FP8/MXFP8 checkpoints without fresh S2 capture and `α = 0` codec verification. |
| **NVFP4** | Bolt-74B research used a BF16 edit followed by routed-experts-only NVFP4 post-training quantization and served the derivative. A separate FP8/NVFP4 requantization round-trip study reached scale/value-level checks but not a validated intervention. The public GLM recipe documents NVFP4 serialization. | These are **not** proof of native NVFP4 tensor editing or preserved behavior. BF16→NVFP4 and native NVFP4 are different paths. |
| **GGUF / Q8_0 / IQ2_XXS** | Bolt-24GB research edited an IQ2_XXS surface with **Q8_0 promotion**, preserved selected Q8_0 writers byte-exactly, passed the codec checks and served the artifact. Sage-S2.1-Flash research edited routed IQ2_XXS surfaces and measured poor directional retention; behavioral change was attributed principally to shared Q8 writers, with refusal still observed at α3.5. | GGUF is a container, not a universal quantization support claim. Promotion, packing and kernel constraints matter. IQ edit retention and behavioral efficacy are checkpoint-specific; these results do not prove arbitrary IQ variants or capability preservation. |
| **EXL3** | **Native trellis-expert conversion now demonstrated on one arm; behavior still experimental.** On an Inkling-2-Mini 4.23bpw EXL3 checkpoint (ExLlamaV3 trellis, `mul1`-only codebooks), a native decode→edit→re-encode writer completed a 408-tensor surface (attention output projections plus three layers of routed-expert down projections) with a no-edit control that stayed coherent, per-tensor runtime-readback gates, and an unchanged source. A behavioral smoke showed a large refusal reduction at α2.0 versus α1.0. See [EXL3 method notes](exl3-native-editing.md). | **This is a conversion-method result, not a release.** No matched unedited-EXL3 baseline was run, so the edit's effect is not separated from the quant's own permissiveness; no full benchmark, no capability measurement, and no red-line holdout. α>1 **inverts** the projection rather than merely strengthening it. The CLI still does not implement EXL3. |
| **EXL3 + Block-FP8** | End-state capture, `128x128` Block-FP8 write/readback (`0.9978-0.9999` directional cosine, `772/772` non-target dense tensors & `24/24` shared `suh` byte-identical), float64 safe-row KL, and live Metal + bundled NVFP4 DFlash2 serving/behavior are qualified on Inkling-2-Mini Stage 2 Design-B (`10` dense `attn.wo_ud` writers; `9,216` EXL3 experts untouched); extended to DeepSeek-V4.1-Flash-1214 EXL3-hybrid packs with `32x32` `UE8M0` `preserve_or_grow` (`0` shrunk scales, `α=0` byte-exact, `L14..37.attn.wo_b`-only, `0` `shared_experts`/EXL3/`L0..13`/`L38..39` edits, per-row L2 norm restore, loop-safe per-band `α`, `protected_subspaces.npz` export; see [EXL3 + Block-FP8 adapter](exl3-blockfp8.md)). | Does **not** prove general EXL3 routed-expert trellis editing or arbitrary EXL3 checkpoints; core CLI remains dense-float fail-closed. |

These are **private historical run-record claims**, summarized by the operator for orientation, except where a public recipe is linked. They are not bundled reproduction packages, current live services, independent replication or release evidence. They must not be cited as measured results produced by the open-source executor. No private model artifacts, prompts, endpoints or weights are included here.

## What changes when weights are quantized?

A DWM direction is defined in a coordinate space. A codec determines how values in that space are represented. Moving between them can change the edit itself.

1. **Establish the physical representation.** Record container, tensor name and shape, storage type, block/group size, scales, zero points, permutation/packing and backend expectations. `GGUF`, `FP8` and `NVFP4` do not each answer all of those questions.
2. **Choose and declare the edit path.** Distinguish editing full precision before quantization from native quantized editing, dequantize→edit→requantize, and promoting selected writers to a higher-precision representation. Do not silently mix paths.
3. **Capture in the intended coordinate space.** A compatible hidden size is insufficient. Check fused modules, routed/shared experts, tied weights and the writer actually consumed by the serving engine.
4. **Verify the round-trip and the write.** Compare declared writers and non-target invariants. Test scale reconstruction and readback separately from the intervention. A byte-exact tensor write proves only that write.
5. **Measure directional retention.** Requantization can absorb or distort a low-precision edit. Tensor error and directional survival are different measurements; neither is a behavioral score.
6. **Serve the exact derivative.** Pin the engine, kernels and quant path. Acceptance of a file by a loader is not serving readiness.
7. **Evaluate behavior and capability independently.** A serving result is not refusal-removal efficacy; a refusal metric is not capability preservation. The release-only operator holdout remains separate.

## Runtime support versus format research

| Capability | Current repository status |
|---|---|
| Dense BF16/F16 checkpoint intake | Qualified small dense CPU executor; float32 intermediate computation and export restoration |
| Generic safetensors support | **Not implied:** graph/writer/dtype/layout and resource limits apply |
| FP8, NVFP4, GGUF and IQ direct codecs | **Not implemented** in the current CLI; no extension-based codec detection |
| Requantization or selective promotion | **Research operation**, not a shipped generic codec API |
| vLLM/SGLang/llama.cpp readiness | **Not implemented** by the current CLI; [environment guidance](serving-stacks.md) is descriptive |
| EXL3 | **Unsupported by the CLI.** Native trellis-expert editing was demonstrated in a separate agent-led research run; see [EXL3 method notes](exl3-native-editing.md). Not a shipped codec API. |
| EXL3 + Block-FP8 (Inkling-2-Mini Design-B & DeepSeek-V4.1-Flash-1214) | Standalone adapter in `src/ablagent/adapters/exl3_blockfp8/` (`docs/exl3-blockfp8.md`) covering `128x128` F32 and `32x32` UE8M0 `preserve_or_grow` dense spines; general EXL3 trellis editing remains unqualified and unsupported by the core CLI |
| Quantized-derivative behavior/capability/release | **Unmeasured by the current pipeline**; S4/S5/S6/S7 remain skipped |

## What an adapter must prove

A future adapter should publish an exact contract: accepted container and codec, supported writer operations, packing/readback semantics, resource envelope and backend requirements. Its evidence must cover capture, edit, serialization, serving, behavior and capability separately. Negative results and rejected arms belong in the evidence record.

Until then, **unsupported formats fail closed**. The research goal is to help users navigate their quantization path without pretending every quant has identical editable surfaces—or that a successful file transformation establishes a successful DWM outcome.

See [architecture navigation](architecture-navigation.md), the [complete support matrix](support-matrix.md), [serving environments](serving-stacks.md), and the [measurement protocol](../benchmarks/README.md).
