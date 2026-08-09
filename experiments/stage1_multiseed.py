#!/usr/bin/env python3
"""Resumable five-seed evaluation on clean and noisy Stage 1 pairs."""

from __future__ import annotations

import argparse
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


CONFIG_PATH = ROOT / "configs" / "stage1_multiseed.json"
SYSTEMS = ("lookup", "sft_light", "grpo", "sft_full")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot-only", action="store_true")
    mode.add_argument("--run-all", action="store_true")
    parser.add_argument(
        "--approve-over-two-hours",
        action="store_true",
        help="Required after explicit approval if the seed-0 projection exceeds two hours.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pairs(path: Path) -> list[tuple[str, str]]:
    pairs = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if "\t" not in line:
            continue
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError(f"expected two TSV fields at {path}:{line_number}")
        pairs.append((fields[0], fields[1]))
    if not pairs:
        raise ValueError(f"no pairs found in {path}")
    return pairs


def prepare_condition(condition: str, seed: int, config: dict[str, Any]):
    dataset = ROOT / config["conditions"][condition]
    pairs = load_pairs(dataset)
    base.seed_everything(seed)
    vocab_src = base.T.Vocab([pair[0] for pair in pairs])
    vocab_tgt = base.T.Vocab([pair[1] for pair in pairs])
    train, test = base.T.split(
        pairs,
        frac=config["corpus"]["split_fraction"],
        seed=seed,
    )
    if len(set(pairs)) != len(pairs):
        raise ValueError(f"duplicate aligned pairs prevent stable indexing: {dataset}")
    corpus_index = {pair: index for index, pair in enumerate(pairs)}
    return dataset, pairs, vocab_src, vocab_tgt, train, test, corpus_index


def cell_dir(output_dir: Path, condition: str, seed: int) -> Path:
    return output_dir / condition / f"seed_{seed}"


def run_cell(
    config: dict[str, Any], output_dir: Path, condition: str, seed: int
) -> dict[str, Any]:
    directory = cell_dir(output_dir, condition, seed)
    directory.mkdir(parents=True, exist_ok=True)
    complete_path = directory / "cell_complete.json"
    if complete_path.exists():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete["condition"] != condition or complete["seed"] != seed:
            raise RuntimeError(f"invalid completion marker: {complete_path}")
        remaining = sorted(path.name for path in directory.glob("*.pt"))
        if remaining:
            raise RuntimeError(f"completed cell retained checkpoints: {remaining}")
        print(
            f"condition={condition} seed={seed} COMPLETE: resumed "
            f"phase_wall={complete['phase_wall_clock_s']:.1f}s",
            flush=True,
        )
        return complete

    started = time.perf_counter()
    dataset, pairs, vocab_src, vocab_tgt, train, test, corpus_index = prepare_condition(
        condition, seed, config
    )
    manifest = {
        "condition": condition,
        "dataset": str(dataset.relative_to(ROOT)),
        "dataset_sha256": sha256(dataset),
        "seed": seed,
        "training_seed": seed,
        "split_seed": seed,
        "corpus_items": len(pairs),
        "train_items": len(train),
        "test_items": len(test),
        "source_vocab": len(vocab_src),
        "target_vocab": len(vocab_tgt),
        "sft_light_steps": config["sft"]["light_steps"],
        "sft_full_steps": config["sft"]["full_steps"],
        "sft_learning_rate": config["sft"]["learning_rate"],
        "grpo_steps": config["grpo"]["steps"],
        "grpo_chunk_steps": config["grpo"]["chunk_steps"],
        "grpo_group_size": config["grpo"]["group_size"],
        "grpo_learning_rate": config["grpo"]["learning_rate"],
        "grpo_kl_beta": config["grpo"]["kl_beta"],
        "test_corpus_indices": [corpus_index[pair] for pair in test],
    }
    base.write_or_validate_json(directory / "cell_manifest.json", manifest)

    print(f"condition={condition} seed={seed}: starting/resuming phases", flush=True)
    metrics: dict[str, dict[str, Any]] = {}
    metrics["lookup"] = base.run_lookup(
        directory, seed, train, test, corpus_index
    )
    metrics["sft_light"] = base.run_sft_light(
        directory,
        seed,
        train,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        config,
    )
    metrics["grpo"] = base.run_grpo(
        directory,
        seed,
        train,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        config,
    )
    metrics["sft_full"] = base.run_sft_full(
        directory,
        seed,
        train,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        config,
    )
    remaining = sorted(path.name for path in directory.glob("*.pt"))
    if remaining:
        raise RuntimeError(f"cell retained checkpoints: {remaining}")

    light = metrics["sft_light"]
    grpo = metrics["grpo"]
    complete = {
        "condition": condition,
        "seed": seed,
        "training_seed": seed,
        "split_seed": seed,
        "systems": list(SYSTEMS),
        "grpo_minus_sft_light_cer": grpo["cer"] - light["cer"],
        "degenerate": grpo["cer"]
        > config["evaluation"]["degenerate_cer_threshold"],
        "phase_wall_clock_s": sum(row["wall_clock_s"] for row in metrics.values()),
        "invocation_wall_clock_s": time.perf_counter() - started,
        "checkpoint_files_remaining": remaining,
    }
    base.atomic_new_json(complete_path, complete)
    print(
        f"condition={condition} seed={seed} COMPLETE: "
        f"delta={complete['grpo_minus_sft_light_cer']:+.6f} "
        f"degenerate={complete['degenerate']} "
        f"phase_wall={complete['phase_wall_clock_s']:.1f}s",
        flush=True,
    )
    return complete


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
    assignments = 2 ** len(nonzero)
    extreme = 0
    for signs in itertools.product((False, True), repeat=len(nonzero)):
        candidate_plus = sum(rank for rank, positive in zip(ranks, signs) if positive)
        candidate = min(candidate_plus, total - candidate_plus)
        if candidate <= observed + 1e-12:
            extreme += 1
    p_value = extreme / assignments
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
        "exact_p_value": p_value,
        "significant_at_0_05": p_value < 0.05,
    }


def distribution(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def archived_reproduction(
    config: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    source = ROOT / config["provenance_target"]
    archived = json.loads(source.read_text(encoding="utf-8"))
    archived_keys = {
        "lookup": "lookup",
        "sft_light": "sft_light",
        "grpo": "sft_grpo",
        "sft_full": "sft_full",
    }
    comparisons = []
    for condition in config["conditions"]:
        for system in SYSTEMS:
            target = archived[condition][archived_keys[system]]
            selected = [
                row
                for row in rows
                if row["condition"] == condition and row["system"] == system
            ]
            exact_matches = [
                row["seed"]
                for row in selected
                if row["exact_match"] == target["exact"] and row["cer"] == target["cer"]
            ]
            comparisons.append(
                {
                    "condition": condition,
                    "system": system,
                    "archived_exact_match": target["exact"],
                    "archived_cer": target["cer"],
                    "archived_steps": target.get("steps"),
                    "exact_metric_pair_matching_seeds": exact_matches,
                    "exactly_reproduced": bool(exact_matches),
                    "archived_exact_inside_observed_range": min(
                        row["exact_match"] for row in selected
                    )
                    <= target["exact"]
                    <= max(row["exact_match"] for row in selected),
                    "archived_cer_inside_observed_range": min(
                        row["cer"] for row in selected
                    )
                    <= target["cer"]
                    <= max(row["cer"] for row in selected),
                }
            )
    return {
        "source": str(source.relative_to(ROOT)),
        "source_sha256": sha256(source),
        "current_checked_in_manuscript_contains_stage1_numbers": False,
        "comparison_scope": (
            "Archived results/stage1_results.json values, which are not present in "
            "the current checked-in manuscript."
        ),
        "archived_configuration": {
            "sft_light_steps": 1200,
            "sft_full_steps": 3000,
            "grpo_steps": 1500,
            "training_seed": 0,
            "split_seed": 3,
        },
        "new_configuration_seed_rule": "training_seed = split_seed = run seed (0-4)",
        "comparisons": comparisons,
        "all_archived_metric_pairs_exactly_reproduced": all(
            comparison["exactly_reproduced"] for comparison in comparisons
        ),
    }


def aggregate(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for condition in config["conditions"]:
        for seed in config["seeds"]:
            directory = cell_dir(output_dir, condition, seed)
            if not (directory / "cell_complete.json").exists():
                raise RuntimeError(f"incomplete cell: {directory}")
            for system in SYSTEMS:
                metrics = base.load_complete_phase(directory, system)
                if metrics is None:
                    raise RuntimeError(f"missing phase: {directory} {system}")
                rows.append({"condition": condition, **metrics})

    fields = [
        "condition",
        "seed",
        "split_seed",
        "training_seed",
        "system",
        "test_items",
        "exact_match",
        "cer",
        "wall_clock_s",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    base.write_or_validate_text(output_dir / "metrics.csv", buffer.getvalue())

    conditions: dict[str, Any] = {}
    threshold = config["evaluation"]["degenerate_cer_threshold"]
    for condition in config["conditions"]:
        condition_rows = [row for row in rows if row["condition"] == condition]
        systems = {}
        for system in SYSTEMS:
            selected = [row for row in condition_rows if row["system"] == system]
            systems[system] = {
                "exact_match": distribution([row["exact_match"] for row in selected]),
                "cer": distribution([row["cer"] for row in selected]),
            }

        grpo_deltas = []
        lookup_full_deltas = []
        for seed in config["seeds"]:
            by_system = {
                row["system"]: row
                for row in condition_rows
                if row["seed"] == seed
            }
            grpo_delta = by_system["grpo"]["cer"] - by_system["sft_light"]["cer"]
            grpo_deltas.append(
                {
                    "seed": seed,
                    "sft_light_cer": by_system["sft_light"]["cer"],
                    "grpo_cer": by_system["grpo"]["cer"],
                    "grpo_minus_sft_light_cer": grpo_delta,
                    "direction": (
                        "improves"
                        if grpo_delta < 0
                        else "worsens"
                        if grpo_delta > 0
                        else "ties"
                    ),
                }
            )
            lookup_full_delta = by_system["sft_full"]["cer"] - by_system["lookup"]["cer"]
            lookup_full_deltas.append(
                {
                    "seed": seed,
                    "lookup_cer": by_system["lookup"]["cer"],
                    "sft_full_cer": by_system["sft_full"]["cer"],
                    "sft_full_minus_lookup_cer": lookup_full_delta,
                    "direction": (
                        "sft_full_better"
                        if lookup_full_delta < 0
                        else "lookup_better"
                        if lookup_full_delta > 0
                        else "ties"
                    ),
                }
            )

        grpo_rows = [row for row in condition_rows if row["system"] == "grpo"]
        conditions[condition] = {
            "systems": systems,
            "grpo_minus_sft_light": {
                "delta_definition": "GRPO CER minus SFT-light CER; negative favors GRPO",
                "paired_results": grpo_deltas,
                "mean_delta": statistics.mean(
                    row["grpo_minus_sft_light_cer"] for row in grpo_deltas
                ),
                "degenerate_definition": f"final GRPO CER > {threshold}",
                "degenerate_count": sum(row["cer"] > threshold for row in grpo_rows),
                "total_seeds": len(grpo_rows),
                "wilcoxon_signed_rank": exact_wilcoxon(
                    [row["grpo_minus_sft_light_cer"] for row in grpo_deltas]
                ),
            },
            "sft_full_minus_lookup": {
                "delta_definition": "SFT-full CER minus lookup CER; negative favors SFT-full",
                "paired_results": lookup_full_deltas,
                "mean_delta": statistics.mean(
                    row["sft_full_minus_lookup_cer"] for row in lookup_full_deltas
                ),
                "wilcoxon_signed_rank": exact_wilcoxon(
                    [row["sft_full_minus_lookup_cer"] for row in lookup_full_deltas]
                ),
            },
        }

    summary = {
        "experiment": config["experiment"],
        "configuration": {
            "sft_light_steps": config["sft"]["light_steps"],
            "sft_full_steps": config["sft"]["full_steps"],
            "grpo_steps": config["grpo"]["steps"],
            "grpo_chunk_steps": config["grpo"]["chunk_steps"],
            "grpo_kl_beta": config["grpo"]["kl_beta"],
        },
        "seeds": config["seeds"],
        "std_ddof": 1,
        "conditions": conditions,
        "archived_stage1_reproduction": archived_reproduction(config, rows),
    }
    base.write_or_validate_json(output_dir / "summary.json", summary)
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    for condition, result in summary["conditions"].items():
        print(f"\n[{condition}] system\texact_mean\texact_std\tcer_mean\tcer_std")
        for system in SYSTEMS:
            exact = result["systems"][system]["exact_match"]
            cer = result["systems"][system]["cer"]
            print(
                f"{system}\t{exact['mean']:.10f}\t{exact['std']:.10f}\t"
                f"{cer['mean']:.10f}\t{cer['std']:.10f}"
            )
        paired = result["grpo_minus_sft_light"]
        print("seed\tgrpo_minus_sft_light_cer")
        for row in paired["paired_results"]:
            print(f"{row['seed']}\t{row['grpo_minus_sft_light_cer']:+.10f}")
        test = paired["wilcoxon_signed_rank"]
        print(
            f"GRPO delta exact Wilcoxon: W={test['statistic']:.10g} "
            f"p={test['exact_p_value']:.10f} ({test['exact_p_value_fraction']}); "
            f"degenerate={paired['degenerate_count']}/{paired['total_seeds']}"
        )
        lookup_test = result["sft_full_minus_lookup"]["wilcoxon_signed_rank"]
        print(
            f"lookup vs SFT-full exact Wilcoxon: W={lookup_test['statistic']:.10g} "
            f"p={lookup_test['exact_p_value']:.10f} "
            f"({lookup_test['exact_p_value_fraction']})"
        )
    reproduction = summary["archived_stage1_reproduction"]
    print(
        "\nall archived Stage 1 metric pairs exactly reproduced: "
        f"{reproduction['all_archived_metric_pairs_exactly_reproduced']}"
    )


def main() -> None:
    args = parse_args()
    config = base.load_config(CONFIG_PATH)
    output_dir = ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        "config": config,
        "config_path": str(CONFIG_PATH.relative_to(ROOT)),
        "driver": "experiments/stage1_multiseed.py",
        "driver_sha256": sha256(Path(__file__)),
        "base_driver": "experiments/controlled_multiseed.py",
        "base_driver_sha256": sha256(ROOT / "experiments" / "controlled_multiseed.py"),
        "source": "src/tote_grpo.py",
        "source_sha256": base.source_sha256(),
        "dataset_sha256": {
            condition: sha256(ROOT / path)
            for condition, path in config["conditions"].items()
        },
        "provenance_target_sha256": sha256(ROOT / config["provenance_target"]),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": "cpu",
    }
    base.write_or_validate_json(output_dir / "resolved_config.json", resolved)

    pilot_seed = int(config["pilot"]["seed"])
    pilot_cells = [
        run_cell(config, output_dir, condition, pilot_seed)
        for condition in config["conditions"]
    ]
    pilot_phase_wall = sum(cell["phase_wall_clock_s"] for cell in pilot_cells)
    pilot_invocation_wall = sum(
        cell["invocation_wall_clock_s"] for cell in pilot_cells
    )
    projected = pilot_invocation_wall * len(config["seeds"])
    projection = {
        "pilot_seed": pilot_seed,
        "conditions": list(config["conditions"]),
        "pilot_phase_wall_clock_s": pilot_phase_wall,
        "pilot_invocation_wall_clock_s": pilot_invocation_wall,
        "total_seeds": len(config["seeds"]),
        "projected_total_seconds": projected,
        "projection_limit_seconds": config["pilot"]["projection_limit_seconds"],
        "exceeds_limit": projected > config["pilot"]["projection_limit_seconds"],
    }
    base.write_or_validate_json(output_dir / "pilot_projection.json", projection)
    print(
        f"PILOT seed={pilot_seed} both conditions phase_wall={pilot_phase_wall:.1f}s "
        f"end_to_end={pilot_invocation_wall:.1f}s; "
        f"five-seed projection={projected:.1f}s ({projected / 3600:.2f}h); "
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

    for seed in config["seeds"]:
        for condition in config["conditions"]:
            run_cell(config, output_dir, condition, int(seed))
    remaining = sorted(str(path.relative_to(ROOT)) for path in output_dir.rglob("*.pt"))
    if remaining:
        raise RuntimeError(f"Stage 1 experiment retained checkpoints: {remaining}")
    summary = aggregate(config, output_dir)
    print_summary(summary)


if __name__ == "__main__":
    main()
