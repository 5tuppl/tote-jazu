#!/usr/bin/env python3
"""Resumable beta ablation over the controlled 420-word testbed."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import itertools
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import controlled_multiseed as base  # noqa: E402


CONFIG_PATH = ROOT / "configs" / "ablation_beta.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot-only", action="store_true")
    mode.add_argument("--run-all", action="store_true")
    parser.add_argument(
        "--approve-over-two-hours",
        action="store_true",
        help="Required to run the grid when the pilot projection exceeds its limit.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def beta_label(beta: float) -> str:
    text = format(beta, ".12g")
    return text.replace("-", "m").replace(".", "p")


def cell_dir(output_dir: Path, beta: float, seed: int) -> Path:
    return output_dir / f"beta_{beta_label(beta)}" / f"seed_{seed}"


def config_for_beta(config: dict[str, Any], beta: float) -> dict[str, Any]:
    resolved = copy.deepcopy(config)
    resolved["grpo"]["kl_beta"] = beta
    return resolved


def run_cell(config: dict[str, Any], output_dir: Path, beta: float, seed: int):
    directory = cell_dir(output_dir, beta, seed)
    directory.mkdir(parents=True, exist_ok=True)
    complete_path = directory / "cell_complete.json"
    if complete_path.exists():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if list(directory.glob("*.pt")):
            raise RuntimeError(f"completed cell retained checkpoints: {directory}")
        print(
            f"beta={beta:g} seed={seed} COMPLETE: resumed "
            f"phase_wall={complete['phase_wall_clock_s']:.1f}s",
            flush=True,
        )
        return complete

    started = time.perf_counter()
    resolved = config_for_beta(config, beta)
    pairs, vocab_src, vocab_tgt, train, test, corpus_index = base.prepare(seed, resolved)
    manifest = {
        "beta": beta,
        "seed": seed,
        "training_seed": seed,
        "split_seed": seed,
        "corpus_items": len(pairs),
        "train_items": len(train),
        "test_items": len(test),
        "source_vocab": len(vocab_src),
        "target_vocab": len(vocab_tgt),
        "sft_light_steps": resolved["sft"]["light_steps"],
        "sft_learning_rate": resolved["sft"]["learning_rate"],
        "grpo_steps": resolved["grpo"]["steps"],
        "grpo_chunk_steps": resolved["grpo"]["chunk_steps"],
        "grpo_group_size": resolved["grpo"]["group_size"],
        "grpo_learning_rate": resolved["grpo"]["learning_rate"],
        "grpo_kl_beta": beta,
        "test_corpus_indices": [corpus_index[pair] for pair in test],
    }
    base.write_or_validate_json(directory / "cell_manifest.json", manifest)

    light = base.run_sft_light(
        directory,
        seed,
        train,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        resolved,
    )
    grpo = base.run_grpo(
        directory,
        seed,
        train,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        resolved,
    )
    remaining = sorted(path.name for path in directory.glob("*.pt"))
    if remaining:
        raise RuntimeError(f"cell retained checkpoints: {remaining}")
    delta = grpo["cer"] - light["cer"]
    complete = {
        "beta": beta,
        "seed": seed,
        "sft_light_cer": light["cer"],
        "sft_light_exact_match": light["exact_match"],
        "grpo_cer": grpo["cer"],
        "grpo_exact_match": grpo["exact_match"],
        "grpo_minus_sft_light_cer": delta,
        "degenerate": grpo["cer"] > config["evaluation"]["degenerate_cer_threshold"],
        "phase_wall_clock_s": light["wall_clock_s"] + grpo["wall_clock_s"],
        "invocation_wall_clock_s": time.perf_counter() - started,
        "checkpoint_files_remaining": remaining,
    }
    base.atomic_new_json(complete_path, complete)
    print(
        f"beta={beta:g} seed={seed} COMPLETE: sft_cer={light['cer']:.6f} "
        f"grpo_cer={grpo['cer']:.6f} delta={delta:+.6f} "
        f"degenerate={complete['degenerate']} phase_wall={complete['phase_wall_clock_s']:.1f}s",
        flush=True,
    )
    return complete


def mean_std(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        rank = ((start + 1) + stop) / 2.0
        for position in range(start, stop):
            ranks[order[position]] = rank
        start = stop
    return ranks


def exact_wilcoxon(deltas: list[float]) -> dict[str, Any]:
    nonzero = [delta for delta in deltas if delta != 0.0]
    absolute = [abs(delta) for delta in nonzero]
    ranks = average_ranks(absolute)
    total = sum(ranks)
    w_plus = sum(rank for rank, delta in zip(ranks, nonzero) if delta > 0)
    w_minus = total - w_plus
    observed = min(w_plus, w_minus)
    extreme = 0
    assignments = 2 ** len(nonzero)
    for signs in itertools.product((False, True), repeat=len(nonzero)):
        candidate_plus = sum(rank for rank, positive in zip(ranks, signs) if positive)
        candidate = min(candidate_plus, total - candidate_plus)
        if candidate <= observed + 1e-12:
            extreme += 1
    return {
        "alternative": "two-sided",
        "method": "exact enumeration of all sign assignments",
        "zero_method": "discard zero deltas",
        "n_total": len(deltas),
        "n_nonzero": len(nonzero),
        "absolute_rank_ties": len(set(absolute)) != len(absolute),
        "w_plus": w_plus,
        "w_minus": w_minus,
        "statistic": observed,
        "extreme_assignments": extreme,
        "total_assignments": assignments,
        "exact_p_value_fraction": f"{extreme}/{assignments}",
        "exact_p_value": extreme / assignments,
        "significant_at_0_05": extreme / assignments < 0.05,
    }


def lookup_vs_sft_full(config: dict[str, Any]) -> dict[str, Any]:
    source = ROOT / config["lookup_sft_full_metrics"]
    rows = list(csv.DictReader(source.open(encoding="utf-8")))
    by_seed: dict[int, dict[str, float]] = {}
    for row in rows:
        seed = int(row["seed"])
        if row["system"] in ("lookup", "sft_full"):
            by_seed.setdefault(seed, {})[row["system"]] = float(row["cer"])
    if sorted(by_seed) != list(range(10)):
        raise RuntimeError("expected controlled metrics for seeds 0-9")
    paired = []
    for seed in sorted(by_seed):
        lookup = by_seed[seed]["lookup"]
        full = by_seed[seed]["sft_full"]
        paired.append(
            {
                "seed": seed,
                "lookup_cer": lookup,
                "sft_full_cer": full,
                "sft_full_minus_lookup_cer": full - lookup,
                "sft_full_better": full < lookup,
            }
        )
    deltas = [row["sft_full_minus_lookup_cer"] for row in paired]
    test = exact_wilcoxon(deltas)
    return {
        "source": str(source.relative_to(ROOT)),
        "delta_definition": "SFT-full CER minus lookup CER; negative favors SFT-full",
        "paired_results": paired,
        "mean_delta": statistics.mean(deltas),
        "median_delta": statistics.median(deltas),
        "sft_full_better_seeds": sum(row["sft_full_better"] for row in paired),
        "lookup_better_seeds": sum(not row["sft_full_better"] for row in paired),
        "wilcoxon_signed_rank": test,
        "conclusion": (
            "SFT-full has a statistically significant CER advantage over lookup."
            if test["significant_at_0_05"] and statistics.median(deltas) < 0
            else "SFT-full's CER advantage over lookup is not statistically significant."
        ),
    }


def aggregate(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    cells = []
    for beta in config["beta_values"]:
        for seed in config["seeds"]:
            path = cell_dir(output_dir, beta, seed) / "cell_complete.json"
            if not path.exists():
                raise RuntimeError(f"incomplete grid: {path}")
            cells.append(json.loads(path.read_text(encoding="utf-8")))

    fields = [
        "beta",
        "seed",
        "sft_light_cer",
        "sft_light_exact_match",
        "grpo_cer",
        "grpo_exact_match",
        "grpo_minus_sft_light_cer",
        "degenerate",
        "phase_wall_clock_s",
        "invocation_wall_clock_s",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(cells)
    base.write_or_validate_text(output_dir / "cell_metrics.csv", buffer.getvalue())

    per_beta = []
    for beta in config["beta_values"]:
        selected = [cell for cell in cells if cell["beta"] == beta]
        degenerate_count = sum(cell["degenerate"] for cell in selected)
        per_beta.append(
            {
                "beta": beta,
                "is_paper_value": beta == config["paper_beta"],
                "cer": mean_std([cell["grpo_cer"] for cell in selected]),
                "mean_paired_delta": statistics.mean(
                    cell["grpo_minus_sft_light_cer"] for cell in selected
                ),
                "degenerate_count": degenerate_count,
                "total_cells": len(selected),
                "degeneration_rate": degenerate_count / len(selected),
            }
        )
    rates = [row["degeneration_rate"] for row in per_beta]
    summary = {
        "experiment": config["experiment"],
        "beta_values": config["beta_values"],
        "seeds": config["seeds"],
        "std_ddof": 1,
        "degenerate_definition": (
            f"final GRPO CER > {config['evaluation']['degenerate_cer_threshold']}"
        ),
        "cells": cells,
        "per_beta": per_beta,
        "degeneration_rate_varies_with_beta": len(set(rates)) > 1,
    }
    base.write_or_validate_json(output_dir / "summary.json", summary)

    comparison = lookup_vs_sft_full(config)
    base.write_or_validate_json(
        output_dir / "lookup_vs_sft_full_wilcoxon.json", comparison
    )
    return {"ablation": summary, "lookup_vs_sft_full": comparison}


def print_aggregate(result: dict[str, Any]) -> None:
    ablation = result["ablation"]
    print("\nbeta\tseed\tgrpo_cer\tdelta\tdegenerate")
    for cell in ablation["cells"]:
        print(
            f"{cell['beta']:g}\t{cell['seed']}\t{cell['grpo_cer']:.10f}\t"
            f"{cell['grpo_minus_sft_light_cer']:+.10f}\t{cell['degenerate']}"
        )
    print("\nbeta\tcer_mean\tcer_std\tmean_delta\tdegeneration")
    for row in ablation["per_beta"]:
        print(
            f"{row['beta']:g}\t{row['cer']['mean']:.10f}\t{row['cer']['std']:.10f}\t"
            f"{row['mean_paired_delta']:+.10f}\t"
            f"{row['degenerate_count']}/{row['total_cells']}"
        )
    print(
        "degeneration rate varies with beta: "
        f"{ablation['degeneration_rate_varies_with_beta']}"
    )
    comparison = result["lookup_vs_sft_full"]
    test = comparison["wilcoxon_signed_rank"]
    print(
        "lookup vs SFT-full exact Wilcoxon: "
        f"W={test['statistic']:.10g} p={test['exact_p_value']:.10f} "
        f"({test['exact_p_value_fraction']}); {comparison['conclusion']}"
    )


def main() -> None:
    args = parse_args()
    config = base.load_config(CONFIG_PATH)
    output_dir = ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        "config": config,
        "config_path": str(CONFIG_PATH.relative_to(ROOT)),
        "driver": "experiments/ablation_beta.py",
        "driver_sha256": sha256(Path(__file__)),
        "base_driver": "experiments/controlled_multiseed.py",
        "base_driver_sha256": sha256(ROOT / "experiments" / "controlled_multiseed.py"),
        "source_sha256": base.source_sha256(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": "cpu",
    }
    base.write_or_validate_json(output_dir / "resolved_config.json", resolved)

    pilot = config["pilot"]
    pilot_result = run_cell(
        config, output_dir, float(pilot["beta"]), int(pilot["seed"])
    )
    total_cells = len(config["beta_values"]) * len(config["seeds"])
    projected = pilot_result["phase_wall_clock_s"] * total_cells
    projection = {
        "pilot_beta": pilot["beta"],
        "pilot_seed": pilot["seed"],
        "pilot_phase_wall_clock_s": pilot_result["phase_wall_clock_s"],
        "total_cells": total_cells,
        "projected_total_seconds": projected,
        "projection_limit_seconds": pilot["projection_limit_seconds"],
        "exceeds_limit": projected > pilot["projection_limit_seconds"],
    }
    base.write_or_validate_json(output_dir / "pilot_projection.json", projection)
    print(
        f"PILOT beta={pilot['beta']:g} seed={pilot['seed']} "
        f"wall={pilot_result['phase_wall_clock_s']:.1f}s; "
        f"25-cell projection={projected:.1f}s ({projected / 3600:.2f}h); "
        f"exceeds_limit={projection['exceeds_limit']}",
        flush=True,
    )
    if args.pilot_only:
        return
    if projection["exceeds_limit"] and not args.approve_over_two_hours:
        raise SystemExit(
            "Projected runtime exceeds two hours. Stop and obtain approval, then rerun "
            "with --run-all --approve-over-two-hours."
        )

    for beta in config["beta_values"]:
        for seed in config["seeds"]:
            run_cell(config, output_dir, float(beta), int(seed))
    remaining = list(output_dir.rglob("*.pt"))
    if remaining:
        raise RuntimeError(f"ablation retained checkpoints: {remaining}")
    result = aggregate(config, output_dir)
    print_aggregate(result)


if __name__ == "__main__":
    main()
