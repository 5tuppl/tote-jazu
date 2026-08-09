#!/usr/bin/env python3
"""Extend controlled_multiseed from five to ten seeds without overwrites."""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import math
import platform
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import controlled_multiseed as base  # noqa: E402


CONFIG_PATH = ROOT / "configs" / "controlled_multiseed_10seed.json"
SYSTEMS = base.SYSTEMS
DEGENERATE_CER_THRESHOLD = 0.9


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hashes(paths: list[Path]) -> dict[str, str]:
    result = {}
    for directory in paths:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                result[str(path.relative_to(ROOT))] = sha256(path)
    return result


def mean_std(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def system_summary(rows: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    selected = [row for row in rows if row["seed"] in seeds]
    result = {"seeds": seeds, "n_seeds": len(seeds), "systems": {}}
    for system in SYSTEMS:
        system_rows = [row for row in selected if row["system"] == system]
        if len(system_rows) != len(seeds):
            raise RuntimeError(f"missing {system} rows for selected seeds")
        result["systems"][system] = {
            "exact_match": mean_std([row["exact_match"] for row in system_rows]),
            "cer": mean_std([row["cer"] for row in system_rows]),
        }
    return result


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        average = ((start + 1) + stop) / 2.0
        for position in range(start, stop):
            ranks[order[position]] = average
        start = stop
    return ranks


def exact_wilcoxon_two_sided(deltas: list[float]) -> dict[str, Any]:
    nonzero = [delta for delta in deltas if delta != 0.0]
    absolute = [abs(delta) for delta in nonzero]
    ranks = average_ranks(absolute)
    total_rank = sum(ranks)
    observed_w_plus = sum(rank for rank, delta in zip(ranks, nonzero) if delta > 0)
    observed_w_minus = total_rank - observed_w_plus
    observed_statistic = min(observed_w_plus, observed_w_minus)

    extreme = 0
    assignments = 2 ** len(nonzero)
    for signs in itertools.product((False, True), repeat=len(nonzero)):
        w_plus = sum(rank for rank, positive in zip(ranks, signs) if positive)
        statistic = min(w_plus, total_rank - w_plus)
        if statistic <= observed_statistic + 1e-12:
            extreme += 1
    return {
        "alternative": "two-sided",
        "zero_method": "discard zero deltas",
        "method": "exact enumeration of all sign assignments",
        "n_total": len(deltas),
        "n_nonzero": len(nonzero),
        "absolute_rank_ties": len(set(absolute)) != len(absolute),
        "w_plus": observed_w_plus,
        "w_minus": observed_w_minus,
        "statistic": observed_statistic,
        "extreme_assignments": extreme,
        "total_assignments": assignments,
        "exact_p_value_fraction": f"{extreme}/{assignments}",
        "exact_p_value": extreme / assignments,
    }


def range_overlap(first: list[float], second: list[float]) -> dict[str, Any]:
    first_range = [min(first), max(first)]
    second_range = [min(second), max(second)]
    overlap = not (first_range[1] < second_range[0] or second_range[1] < first_range[0])
    return {
        "definition": "overlap means observed min-max intervals intersect",
        "sft_light": first_range,
        "grpo": second_range,
        "overlap": overlap,
        "separable": not overlap,
    }


def read_rows(config: dict[str, Any], output_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for seed in config["seeds"]:
        seed_dir = output_dir / f"seed_{seed}"
        for system in SYSTEMS:
            metrics = base.load_complete_phase(seed_dir, system)
            if metrics is None:
                raise RuntimeError(f"seed {seed} system {system} is incomplete")
            rows.append(metrics)
    return rows


def write_metrics_csv(rows: list[dict[str, Any]], output_dir: Path) -> None:
    fields = [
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
        buffer,
        fieldnames=fields,
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    base.write_or_validate_text(output_dir / "metrics_10seed.csv", buffer.getvalue())


def build_summary(config: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    deltas = []
    for seed in config["seeds"]:
        light = next(
            row for row in rows if row["seed"] == seed and row["system"] == "sft_light"
        )
        grpo = next(
            row for row in rows if row["seed"] == seed and row["system"] == "grpo"
        )
        delta = grpo["cer"] - light["cer"]
        deltas.append(
            {
                "seed": seed,
                "sft_light_cer": light["cer"],
                "grpo_cer": grpo["cer"],
                "grpo_minus_sft_light_cer": delta,
                "direction": "improves" if delta < 0 else "worsens" if delta > 0 else "ties",
                "degenerate": grpo["cer"] > DEGENERATE_CER_THRESHOLD,
            }
        )

    delta_values = [row["grpo_minus_sft_light_cer"] for row in deltas]
    degenerate_seeds = [row["seed"] for row in deltas if row["degenerate"]]
    nondegenerate_seeds = [seed for seed in config["seeds"] if seed not in degenerate_seeds]
    light_all = [row["sft_light_cer"] for row in deltas]
    grpo_all = [row["grpo_cer"] for row in deltas]
    light_non = [row["sft_light_cer"] for row in deltas if not row["degenerate"]]
    grpo_non = [row["grpo_cer"] for row in deltas if not row["degenerate"]]

    return {
        "experiment": config["experiment"],
        "seeds": config["seeds"],
        "std_ddof": 1,
        "degenerate_definition": f"final GRPO CER > {DEGENERATE_CER_THRESHOLD}",
        "paired_cer_deltas": deltas,
        "delta_summary": {
            "mean": statistics.mean(delta_values),
            "median": statistics.median(delta_values),
            "std": statistics.stdev(delta_values),
            "improves": sum(delta < 0 for delta in delta_values),
            "worsens": sum(delta > 0 for delta in delta_values),
            "ties": sum(delta == 0 for delta in delta_values),
            "degenerates": len(degenerate_seeds),
            "degenerate_seeds": degenerate_seeds,
            "note": "degenerate is a separate flag and may overlap the improves/worsens count",
        },
        "aggregate_including_degenerate": system_summary(rows, config["seeds"]),
        "aggregate_excluding_degenerate": system_summary(rows, nondegenerate_seeds),
        "wilcoxon_signed_rank": exact_wilcoxon_two_sided(delta_values),
        "cer_distribution_overlap": {
            "including_degenerate": range_overlap(light_all, grpo_all),
            "excluding_degenerate": range_overlap(light_non, grpo_non),
        },
    }


def print_summary(summary: dict[str, Any]) -> None:
    print("\nseed\tsft_light_cer\tgrpo_cer\tdelta\tdirection\tdegenerate")
    for row in summary["paired_cer_deltas"]:
        print(
            f"{row['seed']}\t{row['sft_light_cer']:.10f}\t{row['grpo_cer']:.10f}\t"
            f"{row['grpo_minus_sft_light_cer']:+.10f}\t{row['direction']}\t"
            f"{row['degenerate']}"
        )
    delta = summary["delta_summary"]
    print(
        f"\ndelta mean={delta['mean']:+.10f} median={delta['median']:+.10f} "
        f"improves={delta['improves']} worsens={delta['worsens']} "
        f"ties={delta['ties']} degenerates={delta['degenerates']}"
    )
    for label in ("aggregate_including_degenerate", "aggregate_excluding_degenerate"):
        aggregate = summary[label]
        print(f"\n[{label}] n={aggregate['n_seeds']}")
        print("system\texact_mean\texact_std\tcer_mean\tcer_std")
        for system in SYSTEMS:
            exact = aggregate["systems"][system]["exact_match"]
            cer = aggregate["systems"][system]["cer"]
            print(
                f"{system}\t{exact['mean']:.10f}\t{exact['std']:.10f}\t"
                f"{cer['mean']:.10f}\t{cer['std']:.10f}"
            )
    wilcoxon = summary["wilcoxon_signed_rank"]
    print(
        "\nWilcoxon exact two-sided: "
        f"W={wilcoxon['statistic']:.10g} "
        f"p={wilcoxon['exact_p_value']:.10f} "
        f"({wilcoxon['exact_p_value_fraction']})"
    )
    overlap = summary["cer_distribution_overlap"]["including_degenerate"]
    print(
        "CER ranges including degenerates: "
        f"SFT-light={overlap['sft_light']} GRPO={overlap['grpo']} "
        f"overlap={overlap['overlap']}"
    )


def main() -> None:
    config = base.load_config(CONFIG_PATH)
    output_dir = ROOT / config["output_dir"]
    protected_dirs = [output_dir / f"seed_{seed}" for seed in range(5)]
    before = tree_hashes(protected_dirs)
    if not before:
        raise RuntimeError("expected completed seed 0-4 outputs are absent")

    resolved = {
        "config": config,
        "config_path": str(CONFIG_PATH.relative_to(ROOT)),
        "base_driver": "experiments/controlled_multiseed.py",
        "base_driver_sha256": sha256(ROOT / "experiments" / "controlled_multiseed.py"),
        "extension_driver": "experiments/controlled_multiseed_10seed.py",
        "extension_driver_sha256": sha256(Path(__file__)),
        "source_sha256": base.source_sha256(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": "cpu",
    }
    base.write_or_validate_json(output_dir / "resolved_config_10seed.json", resolved)

    for seed in config["seeds"]:
        base.run_seed(seed, config, output_dir)
        if list((output_dir / f"seed_{seed}").glob("*.pt")):
            raise RuntimeError(f"seed {seed} retained a checkpoint")

    after = tree_hashes(protected_dirs)
    if before != after:
        changed = sorted(set(before) | set(after))
        changed = [path for path in changed if before.get(path) != after.get(path)]
        raise RuntimeError(f"seed 0-4 artifacts changed during resume: {changed}")

    rows = read_rows(config, output_dir)
    write_metrics_csv(rows, output_dir)
    summary = build_summary(config, rows)
    base.write_or_validate_json(output_dir / "summary_10seed.json", summary)
    print_summary(summary)


if __name__ == "__main__":
    main()
