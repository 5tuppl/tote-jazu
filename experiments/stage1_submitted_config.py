#!/usr/bin/env python3
"""Ten-seed Stage 1 run matching the configuration submitted in Table II.

The submitted five-seed implementation used 900 SFT-light steps, 2500
SFT-full steps, and two 300-step GRPO chunks.  This driver preserves its
RNG reset before the first GRPO step and extends only the seed range to 0-9.
It writes exclusively beneath results/runs/stage1_submitted_config/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import random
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
import stage1_multiseed as stage1  # noqa: E402


CONFIG_PATH = ROOT / "configs" / "stage1_submitted_config.json"
SYSTEMS = stage1.SYSTEMS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot-only", action="store_true")
    mode.add_argument("--run-all", action="store_true")
    parser.add_argument(
        "--approve-over-two-hours",
        action="store_true",
        help="Use only after explicit approval when the pilot projection exceeds two hours.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def submitted_grpo(
    directory: Path,
    seed: int,
    train,
    test,
    vocab_src,
    vocab_tgt,
    corpus_index,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Run GRPO with the submitted implementation's first-step RNG reset."""

    existing = base.load_complete_phase(directory, "grpo")
    base_checkpoint = directory / "sft_light.pt"
    if existing is not None:
        for path in directory.glob("*.pt"):
            path.unlink()
        print(f"condition cell seed={seed} grpo: resumed", flush=True)
        return existing
    if not base_checkpoint.exists():
        raise RuntimeError(f"missing SFT-light checkpoint: {base_checkpoint}")

    grpo_cfg = config["grpo"]
    model = base.fresh_model(vocab_src, vocab_tgt, config)
    reference = base.fresh_model(vocab_src, vocab_tgt, config)
    base_state = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
    reference.load_state_dict(base_state)
    for parameter in reference.parameters():
        parameter.requires_grad = False
    reference.eval()

    state_path, done = base.latest_grpo_state(directory)
    if state_path is None:
        model.load_state_dict(base_state)
        # This reset is part of the submitted multiseed.py behavior.
        random.seed(seed)
        torch.manual_seed(seed)
    else:
        resume = torch.load(state_path, map_location="cpu", weights_only=False)
        if resume["done"] != done:
            raise RuntimeError(f"GRPO state filename/content mismatch: {state_path}")
        model.load_state_dict(resume["model"])
        torch.set_rng_state(resume["torch_rng"])
        random.setstate(resume["python_rng"])
        print(f"condition cell seed={seed} grpo: resumed at step {done}", flush=True)

    while done < grpo_cfg["steps"]:
        run_steps = min(grpo_cfg["chunk_steps"], grpo_cfg["steps"] - done)
        started = time.perf_counter()
        model, curve = base.T.grpo(
            model,
            train,
            test[: grpo_cfg["monitoring_items"]],
            vocab_src,
            vocab_tgt,
            steps=run_steps,
            G=grpo_cfg["group_size"],
            lr=grpo_cfg["learning_rate"],
            t0=grpo_cfg["temperature_start"],
            t1=grpo_cfg["temperature_end"],
            ref=reference,
            beta=grpo_cfg["kl_beta"],
            log_every=grpo_cfg["log_every"],
        )
        elapsed = time.perf_counter() - started
        next_done = done + run_steps
        next_state = directory / f"grpo_state_step_{next_done:04d}.pt"
        base.atomic_new_torch(
            next_state,
            {
                "model": model.state_dict(),
                "done": next_done,
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
            },
        )
        records = base.model_predictions(
            model,
            test,
            vocab_src,
            vocab_tgt,
            corpus_index,
            seed,
            "grpo",
            config,
        )
        progress = base.metrics_from_predictions(
            records,
            seed,
            "grpo",
            elapsed,
            completed_steps=next_done,
            chunk_steps=run_steps,
            monitoring_curve=[{**point, "step": point["step"] + done} for point in curve],
        )
        base.write_or_validate_json(
            directory / f"grpo_progress_step_{next_done:04d}.json", progress
        )
        if state_path is not None and state_path.exists():
            state_path.unlink()
        state_path = next_state
        done = next_done
        print(
            f"condition cell seed={seed} grpo step {done}/{grpo_cfg['steps']}: "
            f"exact={progress['exact_match']:.6f} cer={progress['cer']:.6f} "
            f"wall={elapsed:.1f}s",
            flush=True,
        )

    records = base.model_predictions(
        model,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        seed,
        "grpo",
        config,
    )
    chunk_times = [
        json.loads(path.read_text(encoding="utf-8"))["wall_clock_s"]
        for path in sorted(directory.glob("grpo_progress_step_*.json"))
    ]
    metrics = base.metrics_from_predictions(
        records,
        seed,
        "grpo",
        sum(chunk_times),
        steps=grpo_cfg["steps"],
        chunk_steps=grpo_cfg["chunk_steps"],
        group_size=grpo_cfg["group_size"],
        learning_rate=grpo_cfg["learning_rate"],
        kl_beta=grpo_cfg["kl_beta"],
        temperature_start=grpo_cfg["temperature_start"],
        temperature_end=grpo_cfg["temperature_end"],
        submitted_rng_reset=True,
    )
    base.persist_phase(directory, "grpo", metrics, records)
    for path in (state_path, base_checkpoint):
        if path is not None and path.exists():
            path.unlink()
    print(
        f"condition cell seed={seed} grpo final: exact={metrics['exact_match']:.6f} "
        f"cer={metrics['cer']:.6f} wall={metrics['wall_clock_s']:.1f}s",
        flush=True,
    )
    return metrics


def run_cell(
    config: dict[str, Any], output_dir: Path, condition: str, seed: int
) -> dict[str, Any]:
    directory = stage1.cell_dir(output_dir, condition, seed)
    directory.mkdir(parents=True, exist_ok=True)
    complete_path = directory / "cell_complete.json"
    if complete_path.exists():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete["condition"] != condition or complete["seed"] != seed:
            raise RuntimeError(f"invalid completion marker: {complete_path}")
        if list(directory.glob("*.pt")):
            raise RuntimeError(f"completed cell retained checkpoints: {directory}")
        print(
            f"condition={condition} seed={seed} COMPLETE: resumed "
            f"phase_wall={complete['phase_wall_clock_s']:.1f}s",
            flush=True,
        )
        return complete

    started = time.perf_counter()
    dataset, pairs, vocab_src, vocab_tgt, train, test, corpus_index = (
        stage1.prepare_condition(condition, seed, config)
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
        "grpo_rng_reset": config["grpo"]["rng_reset"],
        "test_corpus_indices": [corpus_index[pair] for pair in test],
    }
    base.write_or_validate_json(directory / "cell_manifest.json", manifest)

    print(f"condition={condition} seed={seed}: starting/resuming phases", flush=True)
    metrics: dict[str, dict[str, Any]] = {}
    metrics["lookup"] = base.run_lookup(directory, seed, train, test, corpus_index)
    metrics["sft_light"] = base.run_sft_light(
        directory, seed, train, test, vocab_src, vocab_tgt, corpus_index, config
    )
    metrics["grpo"] = submitted_grpo(
        directory, seed, train, test, vocab_src, vocab_tgt, corpus_index, config
    )
    metrics["sft_full"] = base.run_sft_full(
        directory, seed, train, test, vocab_src, vocab_tgt, corpus_index, config
    )
    remaining = sorted(path.name for path in directory.glob("*.pt"))
    if remaining:
        raise RuntimeError(f"cell retained checkpoints: {directory}: {remaining}")

    delta = metrics["grpo"]["cer"] - metrics["sft_light"]["cer"]
    complete = {
        "condition": condition,
        "seed": seed,
        "training_seed": seed,
        "split_seed": seed,
        "systems": list(SYSTEMS),
        "grpo_minus_sft_light_cer": delta,
        "degenerate": metrics["grpo"]["cer"]
        > config["evaluation"]["degenerate_cer_threshold"],
        "phase_wall_clock_s": sum(row["wall_clock_s"] for row in metrics.values()),
        "invocation_wall_clock_s": time.perf_counter() - started,
        "checkpoint_files_remaining": remaining,
    }
    base.atomic_new_json(complete_path, complete)
    print(
        f"condition={condition} seed={seed} COMPLETE: delta={delta:+.6f} "
        f"degenerate={complete['degenerate']} "
        f"phase_wall={complete['phase_wall_clock_s']:.1f}s",
        flush=True,
    )
    return complete


def distribution(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values),
        "std_ddof": 0,
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def read_rows(config: dict[str, Any], output_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for condition in config["conditions"]:
        for seed in config["seeds"]:
            directory = stage1.cell_dir(output_dir, condition, int(seed))
            if not (directory / "cell_complete.json").exists():
                raise RuntimeError(f"incomplete cell: {directory}")
            for system in SYSTEMS:
                metrics = base.load_complete_phase(directory, system)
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
    base.write_or_validate_text(output_dir / "metrics_10seed.csv", buffer.getvalue())


def build_summary(config: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    threshold = config["evaluation"]["degenerate_cer_threshold"]
    conditions: dict[str, Any] = {}
    for condition in config["conditions"]:
        condition_rows = [row for row in rows if row["condition"] == condition]
        systems = {}
        for system in SYSTEMS:
            selected = [row for row in condition_rows if row["system"] == system]
            systems[system] = {
                "exact_match": distribution([row["exact_match"] for row in selected]),
                "cer": distribution([row["cer"] for row in selected]),
            }

        grpo_rows = []
        lookup_rows = []
        for seed in config["seeds"]:
            by_system = {
                row["system"]: row
                for row in condition_rows
                if row["seed"] == seed
            }
            grpo_delta = by_system["grpo"]["cer"] - by_system["sft_light"]["cer"]
            grpo_rows.append(
                {
                    "seed": seed,
                    "sft_light_cer": by_system["sft_light"]["cer"],
                    "grpo_cer": by_system["grpo"]["cer"],
                    "grpo_minus_sft_light_cer": grpo_delta,
                    "direction": "improves" if grpo_delta < 0 else "worsens" if grpo_delta > 0 else "ties",
                    "degenerate": by_system["grpo"]["cer"] > threshold,
                }
            )
            full_delta = by_system["sft_full"]["cer"] - by_system["lookup"]["cer"]
            lookup_rows.append(
                {
                    "seed": seed,
                    "lookup_cer": by_system["lookup"]["cer"],
                    "sft_full_cer": by_system["sft_full"]["cer"],
                    "sft_full_minus_lookup_cer": full_delta,
                    "direction": "sft_full_better" if full_delta < 0 else "lookup_better" if full_delta > 0 else "ties",
                }
            )

        grpo_values = [row["grpo_minus_sft_light_cer"] for row in grpo_rows]
        lookup_values = [row["sft_full_minus_lookup_cer"] for row in lookup_rows]
        degenerate_seeds = [row["seed"] for row in grpo_rows if row["degenerate"]]
        conditions[condition] = {
            "systems": systems,
            "grpo_minus_sft_light": {
                "delta_definition": "GRPO CER minus SFT-light CER; negative favors GRPO",
                "paired_results": grpo_rows,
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
                "paired_results": lookup_rows,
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
            "grpo_group_size": config["grpo"]["group_size"],
            "grpo_rng_reset": config["grpo"]["rng_reset"],
        },
        "seeds": config["seeds"],
        "std_ddof": 0,
        "std_reason": "Population standard deviation matches submitted Table II and its source multiseed.py.",
        "conditions": conditions,
    }


def print_summary(summary: dict[str, Any]) -> None:
    for condition, result in summary["conditions"].items():
        print(f"\n[{condition}] system\texact_mean\texact_std_pop\tcer_mean\tcer_std_pop")
        for system in SYSTEMS:
            exact = result["systems"][system]["exact_match"]
            cer = result["systems"][system]["cer"]
            print(
                f"{system}\t{exact['mean']:.10f}\t{exact['std']:.10f}\t"
                f"{cer['mean']:.10f}\t{cer['std']:.10f}"
            )
        grpo = result["grpo_minus_sft_light"]
        test = grpo["wilcoxon_signed_rank"]
        print(
            f"GRPO delta exact Wilcoxon: W={test['statistic']:.10g} "
            f"p={test['exact_p_value']:.10f} ({test['exact_p_value_fraction']}); "
            f"degenerate={grpo['degenerate_count']}/{grpo['total_seeds']}"
        )
        lookup = result["sft_full_minus_lookup"]["wilcoxon_signed_rank"]
        print(
            f"lookup vs SFT-full exact Wilcoxon: W={lookup['statistic']:.10g} "
            f"p={lookup['exact_p_value']:.10f} ({lookup['exact_p_value_fraction']})"
        )


def main() -> None:
    args = parse_args()
    config = base.load_config(CONFIG_PATH)
    output_dir = ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        "config": config,
        "config_path": str(CONFIG_PATH.relative_to(ROOT)),
        "driver": "experiments/stage1_submitted_config.py",
        "driver_sha256": sha256(Path(__file__)),
        "base_driver": "experiments/controlled_multiseed.py",
        "base_driver_sha256": sha256(ROOT / "experiments" / "controlled_multiseed.py"),
        "stage1_helpers": "experiments/stage1_multiseed.py",
        "stage1_helpers_sha256": sha256(ROOT / "experiments" / "stage1_multiseed.py"),
        "submitted_driver_reference": "src/multiseed.py",
        "submitted_driver_reference_sha256": sha256(ROOT / "src" / "multiseed.py"),
        "source": "src/tote_grpo.py",
        "source_sha256": base.source_sha256(),
        "dataset_sha256": {
            condition: sha256(ROOT / path)
            for condition, path in config["conditions"].items()
        },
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
    pilot_invocation_wall = sum(cell["invocation_wall_clock_s"] for cell in pilot_cells)
    projected = pilot_invocation_wall * len(config["seeds"])
    projection = {
        "pilot_seed": pilot_seed,
        "conditions": list(config["conditions"]),
        "pilot_phase_wall_clock_s": pilot_phase_wall,
        "pilot_invocation_wall_clock_s": pilot_invocation_wall,
        "total_seeds": len(config["seeds"]),
        "projected_total_seconds": projected,
        "projected_total_hours": projected / 3600,
        "projection_limit_seconds": config["pilot"]["projection_limit_seconds"],
        "exceeds_limit": projected > config["pilot"]["projection_limit_seconds"],
    }
    base.write_or_validate_json(output_dir / "pilot_projection.json", projection)
    print(
        f"PILOT seed={pilot_seed} both conditions phase_wall={pilot_phase_wall:.1f}s "
        f"end_to_end={pilot_invocation_wall:.1f}s; ten-seed projection={projected:.1f}s "
        f"({projected / 3600:.2f}h); exceeds_limit={projection['exceeds_limit']}",
        flush=True,
    )
    if args.pilot_only:
        return
    if projection["exceeds_limit"] and not args.approve_over_two_hours:
        raise SystemExit(
            "Projected runtime exceeds two hours. Stop for explicit approval, then rerun "
            "with --run-all --approve-over-two-hours."
        )

    for seed in config["seeds"]:
        for condition in config["conditions"]:
            run_cell(config, output_dir, condition, int(seed))
    remaining = sorted(str(path.relative_to(ROOT)) for path in output_dir.rglob("*.pt"))
    if remaining:
        raise RuntimeError(f"experiment retained checkpoints: {remaining}")
    rows = read_rows(config, output_dir)
    write_metrics(rows, output_dir)
    summary = build_summary(config, rows)
    base.write_or_validate_json(output_dir / "summary_10seed.json", summary)
    print_summary(summary)


if __name__ == "__main__":
    main()
