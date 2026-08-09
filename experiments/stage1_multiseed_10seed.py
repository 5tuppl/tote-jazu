#!/usr/bin/env python3
"""Extend the Stage 1 clean/noisy study to seeds 0-9 without overwrites."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import stage1_multiseed as stage1  # noqa: E402


CONFIG_PATH = ROOT / "configs" / "stage1_multiseed_10seed.json"
SYSTEMS = stage1.SYSTEMS


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hashes(paths: list[Path]) -> dict[str, str]:
    result = {}
    for directory in paths:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                result[str(path.relative_to(ROOT))] = sha256(path)
    return result


def read_rows(config: dict[str, Any], output_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for condition in config["conditions"]:
        for seed in config["seeds"]:
            directory = stage1.cell_dir(output_dir, condition, seed)
            if not (directory / "cell_complete.json").exists():
                raise RuntimeError(f"incomplete cell: {directory}")
            for system in SYSTEMS:
                metrics = stage1.base.load_complete_phase(directory, system)
                if metrics is None:
                    raise RuntimeError(f"missing phase: {directory} {system}")
                rows.append({"condition": condition, **metrics})
    return rows


def write_metrics(rows: list[dict[str, Any]], output_dir: Path) -> None:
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
    stage1.base.write_or_validate_text(
        output_dir / "metrics_10seed.csv", buffer.getvalue()
    )


def build_summary(
    config: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    threshold = config["evaluation"]["degenerate_cer_threshold"]
    conditions: dict[str, Any] = {}
    for condition in config["conditions"]:
        condition_rows = [row for row in rows if row["condition"] == condition]
        systems = {}
        for system in SYSTEMS:
            selected = [row for row in condition_rows if row["system"] == system]
            if len(selected) != len(config["seeds"]):
                raise RuntimeError(f"missing {condition}/{system} rows")
            systems[system] = {
                "exact_match": stage1.distribution(
                    [row["exact_match"] for row in selected]
                ),
                "cer": stage1.distribution([row["cer"] for row in selected]),
            }

        grpo_deltas = []
        lookup_full_deltas = []
        for seed in config["seeds"]:
            by_system = {
                row["system"]: row
                for row in condition_rows
                if row["seed"] == seed
            }
            if set(by_system) != set(SYSTEMS):
                raise RuntimeError(f"incomplete system set for {condition}/seed {seed}")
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
                    "degenerate": by_system["grpo"]["cer"] > threshold,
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

        grpo_values = [row["grpo_minus_sft_light_cer"] for row in grpo_deltas]
        lookup_values = [row["sft_full_minus_lookup_cer"] for row in lookup_full_deltas]
        degenerate_seeds = [row["seed"] for row in grpo_deltas if row["degenerate"]]
        conditions[condition] = {
            "systems": systems,
            "grpo_minus_sft_light": {
                "delta_definition": "GRPO CER minus SFT-light CER; negative favors GRPO",
                "paired_results": grpo_deltas,
                "mean_delta": statistics.mean(grpo_values),
                "median_delta": statistics.median(grpo_values),
                "improves": sum(value < 0 for value in grpo_values),
                "worsens": sum(value > 0 for value in grpo_values),
                "ties": sum(value == 0 for value in grpo_values),
                "degenerate_definition": f"final GRPO CER > {threshold}",
                "degenerate_count": len(degenerate_seeds),
                "degenerate_seeds": degenerate_seeds,
                "total_seeds": len(grpo_values),
                "wilcoxon_signed_rank": stage1.exact_wilcoxon(grpo_values),
            },
            "sft_full_minus_lookup": {
                "delta_definition": "SFT-full CER minus lookup CER; negative favors SFT-full",
                "paired_results": lookup_full_deltas,
                "mean_delta": statistics.mean(lookup_values),
                "median_delta": statistics.median(lookup_values),
                "sft_full_better": sum(value < 0 for value in lookup_values),
                "lookup_better": sum(value > 0 for value in lookup_values),
                "ties": sum(value == 0 for value in lookup_values),
                "wilcoxon_signed_rank": stage1.exact_wilcoxon(lookup_values),
            },
        }

    return {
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
        "archived_stage1_reproduction": stage1.archived_reproduction(config, rows),
    }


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
        grpo = result["grpo_minus_sft_light"]
        print("seed\tgrpo_minus_sft_light_cer\tdegenerate")
        for row in grpo["paired_results"]:
            print(
                f"{row['seed']}\t{row['grpo_minus_sft_light_cer']:+.10f}\t"
                f"{row['degenerate']}"
            )
        test = grpo["wilcoxon_signed_rank"]
        print(
            f"GRPO delta exact Wilcoxon: W={test['statistic']:.10g} "
            f"p={test['exact_p_value']:.10f} ({test['exact_p_value_fraction']}); "
            f"degenerate={grpo['degenerate_count']}/{grpo['total_seeds']}"
        )
        lookup = result["sft_full_minus_lookup"]
        lookup_test = lookup["wilcoxon_signed_rank"]
        print(
            f"lookup vs SFT-full exact Wilcoxon: W={lookup_test['statistic']:.10g} "
            f"p={lookup_test['exact_p_value']:.10f} "
            f"({lookup_test['exact_p_value_fraction']})"
        )


def validate_completed_cell(
    config: dict[str, Any], output_dir: Path, condition: str, seed: int
) -> None:
    directory = stage1.cell_dir(output_dir, condition, seed)
    manifest_path = directory / "cell_manifest.json"
    complete_path = directory / "cell_complete.json"
    if not manifest_path.exists() or not complete_path.exists():
        raise RuntimeError(f"expected completed seed 0-4 cell: {directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "condition": condition,
        "seed": seed,
        "training_seed": seed,
        "split_seed": seed,
        "sft_light_steps": config["sft"]["light_steps"],
        "sft_full_steps": config["sft"]["full_steps"],
        "grpo_steps": config["grpo"]["steps"],
        "grpo_chunk_steps": config["grpo"]["chunk_steps"],
        "grpo_group_size": config["grpo"]["group_size"],
        "grpo_kl_beta": config["grpo"]["kl_beta"],
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"completed cell configuration mismatch: {directory} {key}")
    if list(directory.glob("*.pt")):
        raise RuntimeError(f"completed cell retained checkpoints: {directory}")


def main() -> None:
    config = stage1.base.load_config(CONFIG_PATH)
    output_dir = ROOT / config["output_dir"]
    protected_dirs = [
        stage1.cell_dir(output_dir, condition, seed)
        for condition in config["conditions"]
        for seed in range(5)
    ]
    for condition in config["conditions"]:
        for seed in range(5):
            validate_completed_cell(config, output_dir, condition, seed)
    before = tree_hashes(protected_dirs)
    if not before:
        raise RuntimeError("completed seed 0-4 trees are empty")

    resolved = {
        "config": config,
        "config_path": str(CONFIG_PATH.relative_to(ROOT)),
        "base_driver": "experiments/stage1_multiseed.py",
        "base_driver_sha256": sha256(ROOT / "experiments" / "stage1_multiseed.py"),
        "phase_driver": "experiments/controlled_multiseed.py",
        "phase_driver_sha256": sha256(ROOT / "experiments" / "controlled_multiseed.py"),
        "extension_driver": "experiments/stage1_multiseed_10seed.py",
        "extension_driver_sha256": sha256(Path(__file__)),
        "source": "src/tote_grpo.py",
        "source_sha256": stage1.base.source_sha256(),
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
    stage1.base.write_or_validate_json(
        output_dir / "resolved_config_10seed.json", resolved
    )

    for seed in config["seeds"]:
        for condition in config["conditions"]:
            stage1.run_cell(config, output_dir, condition, int(seed))
            directory = stage1.cell_dir(output_dir, condition, int(seed))
            if list(directory.glob("*.pt")):
                raise RuntimeError(f"cell retained checkpoints: {directory}")

    after = tree_hashes(protected_dirs)
    if before != after:
        changed = sorted(set(before) | set(after))
        changed = [path for path in changed if before.get(path) != after.get(path)]
        raise RuntimeError(f"seed 0-4 artifacts changed during resume: {changed}")

    remaining = sorted(str(path.relative_to(ROOT)) for path in output_dir.rglob("*.pt"))
    if remaining:
        raise RuntimeError(f"Stage 1 experiment retained checkpoints: {remaining}")
    rows = read_rows(config, output_dir)
    write_metrics(rows, output_dir)
    summary = build_summary(config, rows)
    stage1.base.write_or_validate_json(output_dir / "summary_10seed.json", summary)
    print_summary(summary)


if __name__ == "__main__":
    main()
