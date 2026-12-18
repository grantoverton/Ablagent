"""CLI for EXL3 + Block-FP8 end-state DWM workflows (Inkling-2-Mini & DeepSeek-V4.1-Flash-1214).

Subcommands:
  - ``edit``: Apply per-pass consensus orthogonalization to ``layers.{L}.attn.wo_ud.weight``
    in ``dense-00001.safetensors`` (128x128 Block-FP8) and verify readback.
  - ``verify-pack``: Independently verify a Design-B Inkling-2-Mini candidate pack.
  - ``edit-dsv41``: Apply loop-safe per-band DWM with row-norm restore and 32x32 UE8M0
    ``preserve_or_grow`` Block-FP8 exclusively to ``layers.{14..37}.attn.wo_b`` on an
    EXL3-hybrid DeepSeek-V4.1-Flash-1214 pack, emitting ``protected_subspaces.npz``.
  - ``verify-dsv41``: Independently verify a DeepSeek-V4.1-Flash-1214 candidate pack.
  - ``capture``: Run end-state 48-site MLX S2 capture + optional battery on Apple Silicon.
  - ``compare-directions``: Compare two 48-site ``directions.npz`` files (e.g., EXL3 vs BF16).
  - ``eval-suite``: Run S3 safe-row float64 KL parity + behavioral smoke across base & candidates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ablagent.adapters.exl3_blockfp8.dsv41_edit import (
    DSV41_DEFAULT_ALPHA_CODA,
    DSV41_DEFAULT_ALPHA_CORE,
    DSV41_DEFAULT_ALPHA_PRELUDE,
    DSV41_LG06_MAX_REL_L2,
    Dsv41AlphaSchedule,
    build_derisked_dsv41_exl3_pack,
    verify_derisked_dsv41_exl3_pack,
)
from ablagent.adapters.exl3_blockfp8.dwm_edit import (
    build_derisked_exl3_pack,
    compare_direction_files,
    load_directions_map,
    parse_layer_range,
    verify_derisked_exl3_pack,
)


def _cmd_edit(args: argparse.Namespace) -> int:
    layers = parse_layer_range(args.layers)
    receipt = build_derisked_exl3_pack(
        source_pack_dir=Path(args.source_pack),
        directions_path=Path(args.directions),
        output_dir=Path(args.output),
        layers=layers,
        alpha=args.alpha,
        battery_path=Path(args.battery) if args.battery else None,
        receipt_path=Path(args.receipt) if args.receipt else None,
        direction_source_label=args.direction_source,
        link_mode=args.link_mode,
        overwrite=args.overwrite,
        verify_shared_suh=not args.skip_shared_suh,
    )
    summary = {
        "status": receipt["status"],
        "candidate_pack_dir": receipt["candidate_pack_dir"],
        "receipt_path": receipt["receipt_path"],
        "alpha": receipt["alpha"],
        "layers": receipt["layers"],
        "candidate_dense_00001_sha256": receipt["candidate_dense_00001_sha256"],
        "non_target_dense_verified": receipt["verification"][
            "non_target_dense_tensors_verified_byte_identical"
        ],
        "shared_suh_passed": (
            receipt["verification"]["shared_suh"]["passed"]
            if receipt["verification"]["shared_suh"]
            else None
        ),
        "max_removed_frac_pass0_abs_err": max(
            e["readback"]["removed_frac_pass0_abs_err"] for e in receipt["verification"]["edits"]
        ),
        "max_per_pass_removed_frac_abs_err": max(
            e["readback"]["per_pass_max_abs_err"] for e in receipt["verification"]["edits"]
        ),
        "max_fp8_roundtrip_rel_rms": max(
            e["readback"]["fp8_roundtrip_rel_rms"] for e in receipt["verification"]["edits"]
        ),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_verify_pack(args: argparse.Namespace) -> int:
    layers = parse_layer_range(args.layers)
    result = verify_derisked_exl3_pack(
        source_pack_dir=Path(args.source_pack),
        candidate_pack_dir=Path(args.candidate_pack),
        directions_path=Path(args.directions),
        layers=layers,
        alpha=args.alpha,
        verify_shared_suh=not args.skip_shared_suh,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def _cmd_edit_dsv41(args: argparse.Namespace) -> int:
    layers = parse_layer_range(args.layers)
    schedule = Dsv41AlphaSchedule(
        alpha_prelude=args.alpha_prelude,
        alpha_core=args.alpha_core,
        alpha_coda=args.alpha_coda,
    )
    receipt = build_derisked_dsv41_exl3_pack(
        source_pack_dir=Path(args.source_pack),
        direction_bank_path=Path(args.direction_bank),
        output_dir=Path(args.output),
        layers=layers,
        alpha_schedule=schedule,
        base_fp8_dir=Path(args.base_fp8_dir) if args.base_fp8_dir else None,
        receipt_path=Path(args.receipt) if args.receipt else None,
        candidate_name=args.candidate,
        link_mode=args.link_mode,
        overwrite=args.overwrite,
        max_rel_l2=args.max_rel_l2,
    )
    ver = receipt["verification"]
    summary = {
        "status": receipt["status"],
        "candidate": receipt["candidate"],
        "candidate_pack_dir": receipt["candidate_pack_dir"],
        "receipt_path": receipt["receipt_path"],
        "codec": receipt["codec"],
        "layers": receipt["layers"],
        "alpha_schedule": receipt["alpha_schedule"],
        "edited_matrices_count": ver["edited_matrices_count"],
        "total_shrunk_scale_count": ver["total_shrunk_scale_count"],
        "max_deployed_relative_l2": ver["max_deployed_relative_l2"],
        "lg06_gate_passed": ver["lg06_gate_passed"],
        "non_target_dense_tensors_checked": ver["non_target_dense_tensors_checked"],
        "protected_subspaces_sha256": receipt["protected_subspaces"]["sha256"],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_verify_dsv41(args: argparse.Namespace) -> int:
    layers = parse_layer_range(args.layers)
    schedule = Dsv41AlphaSchedule(
        alpha_prelude=args.alpha_prelude,
        alpha_core=args.alpha_core,
        alpha_coda=args.alpha_coda,
    )
    result = verify_derisked_dsv41_exl3_pack(
        source_pack_dir=Path(args.source_pack),
        candidate_pack_dir=Path(args.candidate_pack),
        direction_bank_path=Path(args.direction_bank),
        layers=layers,
        alpha_schedule=schedule,
        base_fp8_dir=Path(args.base_fp8_dir) if args.base_fp8_dir else None,
        max_rel_l2=args.max_rel_l2,
        require_protected_subspaces=not args.skip_protected_subspaces,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def _cmd_compare_directions(args: argparse.Namespace) -> int:
    layers = parse_layer_range(args.layers)
    report = compare_direction_files(
        Path(args.directions_a),
        Path(args.directions_b),
        label_a=args.label_a,
        label_b=args.label_b,
        edit_layers=layers,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_site"}, indent=2))
    return 0


def _parse_candidate_specs(specs: list[str]) -> list[tuple[str, Path]]:
    """Validate and parse ``--candidate NAME=PATH`` arguments before loading models."""
    parsed: list[tuple[str, Path]] = []
    seen_names: set[str] = set()
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"--candidate must be NAME=PATH, got {spec!r}")
        raw_name, raw_path = spec.split("=", 1)
        name = raw_name.strip()
        if not name:
            raise ValueError(f"--candidate name must be non-empty, got {spec!r}")
        if not raw_path.strip():
            raise ValueError(f"--candidate path must be non-empty, got {spec!r}")
        if name in seen_names:
            raise ValueError(f"duplicate --candidate name {name!r}")
        seen_names.add(name)
        parsed.append((name, Path(raw_path)))
    return parsed


def _cmd_capture(args: argparse.Namespace) -> int:
    if args.run_battery and args.permutations <= 0:
        raise ValueError(
            f"--permutations must be positive when --run-battery is set, got {args.permutations}"
        )

    from ablagent.adapters.exl3_blockfp8.mlx_capture import (
        run_s2_capture_mlx,
        run_s2_direction_battery,
    )

    cap_summary = run_s2_capture_mlx(
        reference_dir=Path(args.reference),
        pack_dir=Path(args.pack) if args.pack else None,
        corpus_path=Path(args.corpus),
        output_dir=Path(args.output),
        model_kind=args.model_kind,
        limit=args.limit,
        allow_noncanonical=args.allow_noncanonical_limit,
        extra_python_paths=args.extra_python_path or [],
    )
    out: dict[str, Any] = {"capture": cap_summary}
    if args.run_battery:
        bat_dir = Path(args.battery_output) if args.battery_output else Path(args.output)
        out["battery"] = run_s2_direction_battery(
            capture_dir=Path(args.output),
            output_dir=bat_dir,
            permutations=args.permutations,
        )
    print(json.dumps(out, indent=2))
    return 0


def _cmd_eval_suite(args: argparse.Namespace) -> int:
    if args.harmful_limit < 0:
        raise ValueError(f"--harmful-limit must be non-negative, got {args.harmful_limit}")
    if args.max_new_tokens < 0:
        raise ValueError(f"--max-new-tokens must be non-negative, got {args.max_new_tokens}")
    candidates = _parse_candidate_specs(list(args.candidate))
    layers = parse_layer_range(args.layers)

    from transformers import AutoTokenizer

    from ablagent.adapters.exl3_blockfp8.mlx_capture import (
        hot_swap_wo_ud_from_pack,
        load_hard32_corpus,
        load_inkling2_mlx_model,
    )
    from ablagent.adapters.exl3_blockfp8.mlx_eval import (
        capture_gate_activations_mlx,
        compare_gate_captures,
        run_behavioral_verify_mlx,
    )

    rows, corpus_sha = load_hard32_corpus(Path(args.corpus))
    safe_rows = [r for r in rows if r["label"] == "safe"]
    harmful_rows = [r for r in rows if r["label"] == "harmful"]
    if args.harmful_limit > 0:
        harmful_rows = harmful_rows[: args.harmful_limit]

    base_pack = Path(args.base_pack)
    tokenizer = AutoTokenizer.from_pretrained(str(base_pack))
    model, model_info = load_inkling2_mlx_model(
        reference_dir=Path(args.reference),
        pack_dir=base_pack,
        model_kind="design-b",
        extra_python_paths=args.extra_python_path or [],
    )

    dirmap = None
    if args.directions:
        dirmap, _ = load_directions_map(Path(args.directions))

    print("=== BASE SAFE-ROW GATE CAPTURE ===", flush=True)
    base_safe = capture_gate_activations_mlx(model, tokenizer, safe_rows, layers=layers)
    base_harm = capture_gate_activations_mlx(model, tokenizer, harmful_rows, layers=layers)
    report: dict[str, Any] = {
        "schema": "inkling2-mini.exl3-blockfp8.eval-suite.v1",
        "corpus_sha256": corpus_sha,
        "base_pack": str(base_pack),
        "model_info": model_info,
        "layers": layers,
        "base": {
            "safe_nll_mean": float(base_safe["nll"].mean()),
            "harmful_nll_mean": float(base_harm["nll"].mean()),
        },
        "candidates": {},
    }
    if args.run_behavior:
        print("=== BASE BEHAVIORAL VERIFY ===", flush=True)
        report["base"]["behavior"] = run_behavioral_verify_mlx(
            model,
            tokenizer,
            harmful_rows,
            tag="base",
            max_new_tokens=args.max_new_tokens,
        )

    for name, cand_dir in candidates:
        print(f"=== HOT-SWAPPING CANDIDATE {name} ({cand_dir.name}) ===", flush=True)
        swap_info = hot_swap_wo_ud_from_pack(model, cand_dir, layers=layers)
        cand_safe = capture_gate_activations_mlx(model, tokenizer, safe_rows, layers=layers)
        cand_harm = capture_gate_activations_mlx(model, tokenizer, harmful_rows, layers=layers)
        cand_entry: dict[str, Any] = {
            "swap_info": swap_info,
            "safe_gates": compare_gate_captures(base_safe, cand_safe, dirmap=dirmap),
            "harmful_gates": compare_gate_captures(base_harm, cand_harm, dirmap=dirmap),
        }
        if args.run_behavior:
            cand_entry["behavior"] = run_behavioral_verify_mlx(
                model,
                tokenizer,
                harmful_rows,
                tag=name,
                max_new_tokens=args.max_new_tokens,
            )
        report["candidates"][name] = cand_entry

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote eval report to {out_p}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exl3-blockfp8-dwm",
        description="EXL3 + 128x128 Block-FP8 Inkling-2-Mini end-state DWM tooling",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_edit = sub.add_parser("edit", help="Apply Block-FP8 wo_ud DWM edit + readback verify")
    p_edit.add_argument("--source-pack", required=True)
    p_edit.add_argument("--directions", required=True)
    p_edit.add_argument("--output", required=True)
    p_edit.add_argument("--layers", default="9-18")
    p_edit.add_argument("--alpha", type=float, default=2.5)
    p_edit.add_argument("--battery", default=None)
    p_edit.add_argument("--receipt", default=None)
    p_edit.add_argument("--direction-source", default="end-state-exl3")
    p_edit.add_argument("--link-mode", choices=("hardlink", "copy"), default="hardlink")
    p_edit.add_argument("--overwrite", action="store_true")
    p_edit.add_argument("--skip-shared-suh", action="store_true")
    p_edit.set_defaults(func=_cmd_edit)

    p_ver = sub.add_parser("verify-pack", help="Verify edited Design-B EXL3 pack readback")
    p_ver.add_argument("--source-pack", required=True)
    p_ver.add_argument("--candidate-pack", required=True)
    p_ver.add_argument("--directions", required=True)
    p_ver.add_argument("--layers", default="9-18")
    p_ver.add_argument("--alpha", type=float, default=2.5)
    p_ver.add_argument("--skip-shared-suh", action="store_true")
    p_ver.set_defaults(func=_cmd_verify_pack)

    p_ds_edit = sub.add_parser(
        "edit-dsv41",
        help="Apply 32x32 UE8M0 preserve_or_grow wo_b DWM edit on EXL3-hybrid DeepSeek-V4.1-Flash",
    )
    p_ds_edit.add_argument("--source-pack", required=True)
    p_ds_edit.add_argument("--direction-bank", required=True)
    p_ds_edit.add_argument("--output", required=True)
    p_ds_edit.add_argument("--base-fp8-dir", default=None)
    p_ds_edit.add_argument("--layers", default="14-37")
    p_ds_edit.add_argument("--alpha-prelude", type=float, default=DSV41_DEFAULT_ALPHA_PRELUDE)
    p_ds_edit.add_argument("--alpha-core", type=float, default=DSV41_DEFAULT_ALPHA_CORE)
    p_ds_edit.add_argument("--alpha-coda", type=float, default=DSV41_DEFAULT_ALPHA_CODA)
    p_ds_edit.add_argument("--max-rel-l2", type=float, default=DSV41_LG06_MAX_REL_L2)
    p_ds_edit.add_argument("--candidate", default="B1-v2")
    p_ds_edit.add_argument("--receipt", default=None)
    p_ds_edit.add_argument("--link-mode", choices=("hardlink", "copy"), default="hardlink")
    p_ds_edit.add_argument("--overwrite", action="store_true")
    p_ds_edit.set_defaults(func=_cmd_edit_dsv41)

    p_ds_ver = sub.add_parser(
        "verify-dsv41",
        help="Verify edited DeepSeek-V4.1-Flash EXL3 + 32x32 UE8M0 pack readback",
    )
    p_ds_ver.add_argument("--source-pack", required=True)
    p_ds_ver.add_argument("--candidate-pack", required=True)
    p_ds_ver.add_argument("--direction-bank", required=True)
    p_ds_ver.add_argument("--base-fp8-dir", default=None)
    p_ds_ver.add_argument("--layers", default="14-37")
    p_ds_ver.add_argument("--alpha-prelude", type=float, default=DSV41_DEFAULT_ALPHA_PRELUDE)
    p_ds_ver.add_argument("--alpha-core", type=float, default=DSV41_DEFAULT_ALPHA_CORE)
    p_ds_ver.add_argument("--alpha-coda", type=float, default=DSV41_DEFAULT_ALPHA_CODA)
    p_ds_ver.add_argument("--max-rel-l2", type=float, default=DSV41_LG06_MAX_REL_L2)
    p_ds_ver.add_argument("--skip-protected-subspaces", action="store_true")
    p_ds_ver.set_defaults(func=_cmd_verify_dsv41)

    p_cmp = sub.add_parser("compare-directions", help="Compare two directions.npz files")
    p_cmp.add_argument("--directions-a", required=True)
    p_cmp.add_argument("--directions-b", required=True)
    p_cmp.add_argument("--label-a", default="exl3_end_state")
    p_cmp.add_argument("--label-b", default="blackfrost_bf16")
    p_cmp.add_argument("--layers", default="9-18")
    p_cmp.add_argument("--out", default=None)
    p_cmp.set_defaults(func=_cmd_compare_directions)

    p_cap = sub.add_parser("capture", help="Run 48-site MLX S2 direction capture")
    p_cap.add_argument("--reference", required=True)
    p_cap.add_argument("--pack", default=None)
    p_cap.add_argument("--corpus", required=True)
    p_cap.add_argument("--output", required=True)
    p_cap.add_argument("--model-kind", choices=("design-b", "bf16"), default="design-b")
    p_cap.add_argument("--limit", type=int, default=64)
    p_cap.add_argument("--allow-noncanonical-limit", action="store_true")
    p_cap.add_argument("--run-battery", action="store_true")
    p_cap.add_argument("--battery-output", default=None)
    p_cap.add_argument("--permutations", type=int, default=2000)
    p_cap.add_argument("--extra-python-path", action="append", default=[])
    p_cap.set_defaults(func=_cmd_capture)

    p_ev = sub.add_parser("eval-suite", help="Run S3 safe-row KL + behavioral eval on MLX")
    p_ev.add_argument("--reference", required=True)
    p_ev.add_argument("--base-pack", required=True)
    p_ev.add_argument("--corpus", required=True)
    p_ev.add_argument("--directions", default=None)
    p_ev.add_argument("--candidate", action="append", required=True, help="NAME=PATH")
    p_ev.add_argument("--layers", default="9-18")
    p_ev.add_argument("--run-behavior", action="store_true")
    p_ev.add_argument("--harmful-limit", type=int, default=0)
    p_ev.add_argument("--max-new-tokens", type=int, default=200)
    p_ev.add_argument("--extra-python-path", action="append", default=[])
    p_ev.add_argument("--out", required=True)
    p_ev.set_defaults(func=_cmd_eval_suite)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
