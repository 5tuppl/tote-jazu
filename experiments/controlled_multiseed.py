#!/usr/bin/env python3
"""Resumable five-seed controlled-testbed evaluation.

This keeps the controlled configuration used by run_all.sh while varying both
the model/training RNG seed and the train/test split seed. Results are persisted
as immutable phase files. Temporary model checkpoints exist only while needed
for a dependent phase and are deleted after metrics and predictions are saved.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import random
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import torch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tote_grpo as T  # noqa: E402


SYSTEMS = ("lookup", "sft_light", "grpo", "sft_full")
DEFAULT_CONFIG = ROOT / "configs" / "controlled_multiseed.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Run only these configured seeds; omitted means every configured seed.",
    )
    return parser.parse_args()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def atomic_new_bytes(path: Path, data: bytes) -> None:
    """Publish a new file atomically, refusing to replace an existing path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        with tmp.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp, path)  # fails rather than overwriting if path now exists
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_new_json(path: Path, value: Any) -> None:
    atomic_new_bytes(path, canonical_json(value).encode("utf-8"))


def atomic_new_text(path: Path, value: str) -> None:
    atomic_new_bytes(path, value.encode("utf-8"))


def atomic_new_torch(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        if tmp.exists():
            raise FileExistsError(tmp)
        torch.save(value, tmp)
        with tmp.open("rb") as handle:
            os.fsync(handle.fileno())
        os.link(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_or_validate_json(path: Path, value: Any) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != value:
            raise RuntimeError(f"existing file disagrees with resolved value: {path}")
        return
    atomic_new_json(path, value)


def write_or_validate_text(path: Path, value: str) -> None:
    if path.exists():
        # Path.read_text() applies universal-newline conversion. Read bytes so
        # CSV's deliberate CRLF line endings compare exactly on resume.
        existing = path.read_bytes().decode("utf-8")
        if existing != value:
            raise RuntimeError(f"existing file disagrees with resolved value: {path}")
        return
    atomic_new_text(path, value)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def source_sha256() -> str:
    return hashlib.sha256((ROOT / "src" / "tote_grpo.py").read_bytes()).hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["corpus"]["split_seed"] != "run_seed":
        raise ValueError("split_seed must be 'run_seed'")
    if config["sft"]["batch_size"] != 1:
        raise ValueError("the current SFT implementation has effective batch size 1")
    return config


def prepare(seed: int, config: dict[str, Any]):
    seed_everything(seed)
    corpus_cfg = config["corpus"]
    pairs = T.make_corpus(n=corpus_cfg["size"], seed=corpus_cfg["seed"])
    vocab_src = T.Vocab([pair[0] for pair in pairs])
    vocab_tgt = T.Vocab([pair[1] for pair in pairs])
    train, test = T.split(
        pairs,
        frac=corpus_cfg["split_fraction"],
        seed=seed,
    )
    corpus_index = {pair: index for index, pair in enumerate(pairs)}
    return pairs, vocab_src, vocab_tgt, train, test, corpus_index


def fresh_model(vocab_src, vocab_tgt, config: dict[str, Any]):
    model_cfg = config["model"]
    return T.Seq2Seq(
        len(vocab_src),
        len(vocab_tgt),
        emb=model_cfg["embedding_dim"],
        hid=model_cfg["hidden_dim"],
    )


def model_predictions(
    model,
    test,
    vocab_src,
    vocab_tgt,
    corpus_index,
    seed: int,
    system: str,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    records = []
    model.eval()
    with torch.no_grad():
        for test_index, (source, gold) in enumerate(test):
            source_tensor = torch.tensor([vocab_src.enc(source)], dtype=torch.long)
            ids, _ = T.run_decode(
                model,
                source_tensor,
                vocab_tgt,
                max_len=config["evaluation"]["max_output_length"],
                sample=False,
            )
            prediction = vocab_tgt.dec(ids[0])
            distance = T.edit_distance(prediction, gold)
            records.append(
                {
                    "seed": seed,
                    "split_seed": seed,
                    "training_seed": seed,
                    "system": system,
                    "test_index": test_index,
                    "corpus_index": corpus_index[(source, gold)],
                    "source": source,
                    "gold": gold,
                    "prediction": prediction,
                    "exact": prediction == gold,
                    "edit_distance": distance,
                    "gold_characters": len(gold),
                    "cer": distance / len(gold) if gold else float(bool(prediction)),
                }
            )
    return records


def lookup_predictions(
    train,
    test,
    corpus_index,
    seed: int,
) -> list[dict[str, Any]]:
    counts = defaultdict(Counter)
    for source, gold in train:
        if len(source) == len(gold):
            for source_char, gold_char in zip(source, gold):
                counts[source_char][gold_char] += 1
    inverse = {
        source_char: readings.most_common(1)[0][0]
        for source_char, readings in counts.items()
    }
    records = []
    for test_index, (source, gold) in enumerate(test):
        prediction = "".join(inverse.get(char, char) for char in source)
        distance = T.edit_distance(prediction, gold)
        records.append(
            {
                "seed": seed,
                "split_seed": seed,
                "training_seed": None,
                "system": "lookup",
                "test_index": test_index,
                "corpus_index": corpus_index[(source, gold)],
                "source": source,
                "gold": gold,
                "prediction": prediction,
                "exact": prediction == gold,
                "edit_distance": distance,
                "gold_characters": len(gold),
                "cer": distance / len(gold) if gold else float(bool(prediction)),
            }
        )
    return records


def metrics_from_predictions(
    records: list[dict[str, Any]],
    seed: int,
    system: str,
    wall_clock_s: float,
    **extra: Any,
) -> dict[str, Any]:
    result = {
        "seed": seed,
        "split_seed": seed,
        "training_seed": None if system == "lookup" else seed,
        "system": system,
        "test_items": len(records),
        "exact_match": sum(record["exact"] for record in records) / len(records),
        "cer": sum(record["cer"] for record in records) / len(records),
        "wall_clock_s": wall_clock_s,
    }
    result.update(extra)
    return result


def prediction_text(records: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)


def phase_paths(seed_dir: Path, system: str) -> tuple[Path, Path]:
    return seed_dir / f"{system}_metrics.json", seed_dir / f"{system}_predictions.jsonl"


def load_complete_phase(seed_dir: Path, system: str):
    metrics_path, predictions_path = phase_paths(seed_dir, system)
    if metrics_path.exists() and predictions_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics_path.exists() != predictions_path.exists():
        raise RuntimeError(f"incomplete immutable phase output for {system} in {seed_dir}")
    return None


def persist_phase(
    seed_dir: Path,
    system: str,
    metrics: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    metrics_path, predictions_path = phase_paths(seed_dir, system)
    write_or_validate_text(predictions_path, prediction_text(records))
    write_or_validate_json(metrics_path, metrics)


def run_lookup(seed_dir, seed, train, test, corpus_index):
    existing = load_complete_phase(seed_dir, "lookup")
    if existing is not None:
        print(f"seed {seed} lookup: resumed", flush=True)
        return existing
    started = time.perf_counter()
    records = lookup_predictions(train, test, corpus_index, seed)
    metrics = metrics_from_predictions(
        records, seed, "lookup", time.perf_counter() - started
    )
    persist_phase(seed_dir, "lookup", metrics, records)
    print(
        f"seed {seed} lookup: exact={metrics['exact_match']:.6f} "
        f"cer={metrics['cer']:.6f}",
        flush=True,
    )
    return metrics


def train_sft_model(seed, train, vocab_src, vocab_tgt, steps, config):
    seed_everything(seed)
    model = fresh_model(vocab_src, vocab_tgt, config)
    return T.sft(
        model,
        train,
        vocab_src,
        vocab_tgt,
        steps=steps,
        lr=config["sft"]["learning_rate"],
    )


def run_sft_light(
    seed_dir,
    seed,
    train,
    test,
    vocab_src,
    vocab_tgt,
    corpus_index,
    config,
):
    existing = load_complete_phase(seed_dir, "sft_light")
    checkpoint = seed_dir / "sft_light.pt"
    grpo_done = load_complete_phase(seed_dir, "grpo") is not None
    if existing is not None and (checkpoint.exists() or grpo_done):
        print(f"seed {seed} sft_light: resumed", flush=True)
        return existing

    started = time.perf_counter()
    model = train_sft_model(
        seed,
        train,
        vocab_src,
        vocab_tgt,
        config["sft"]["light_steps"],
        config,
    )
    elapsed = time.perf_counter() - started
    records = model_predictions(
        model,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        seed,
        "sft_light",
        config,
    )
    metrics = metrics_from_predictions(
        records,
        seed,
        "sft_light",
        elapsed,
        steps=config["sft"]["light_steps"],
        learning_rate=config["sft"]["learning_rate"],
    )
    if existing is not None:
        comparable = {key: existing[key] for key in ("exact_match", "cer")}
        fresh = {key: metrics[key] for key in ("exact_match", "cer")}
        if comparable != fresh:
            raise RuntimeError("reconstructed SFT-light differs from persisted metrics")
    else:
        persist_phase(seed_dir, "sft_light", metrics, records)
    if not checkpoint.exists() and not grpo_done:
        atomic_new_torch(checkpoint, model.state_dict())
    print(
        f"seed {seed} sft_light: exact={metrics['exact_match']:.6f} "
        f"cer={metrics['cer']:.6f} wall={elapsed:.1f}s",
        flush=True,
    )
    return existing or metrics


def latest_grpo_state(seed_dir: Path):
    candidates = sorted(seed_dir.glob("grpo_state_step_*.pt"))
    if not candidates:
        return None, 0
    path = candidates[-1]
    step = int(path.stem.rsplit("_", 1)[1])
    return path, step


def run_grpo(
    seed_dir,
    seed,
    train,
    test,
    vocab_src,
    vocab_tgt,
    corpus_index,
    config,
):
    existing = load_complete_phase(seed_dir, "grpo")
    base_checkpoint = seed_dir / "sft_light.pt"
    if existing is not None:
        for path in list(seed_dir.glob("*.pt")):
            path.unlink()
        print(f"seed {seed} grpo: resumed", flush=True)
        return existing
    if not base_checkpoint.exists():
        raise RuntimeError(f"missing SFT-light resume checkpoint: {base_checkpoint}")

    grpo_cfg = config["grpo"]
    seed_everything(seed)
    model = fresh_model(vocab_src, vocab_tgt, config)
    reference = fresh_model(vocab_src, vocab_tgt, config)
    base_state = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
    reference.load_state_dict(base_state)
    for parameter in reference.parameters():
        parameter.requires_grad = False
    reference.eval()

    state_path, done = latest_grpo_state(seed_dir)
    if state_path is None:
        model.load_state_dict(base_state)
    else:
        resume = torch.load(state_path, map_location="cpu", weights_only=False)
        if resume["done"] != done:
            raise RuntimeError(f"GRPO state filename/content mismatch: {state_path}")
        model.load_state_dict(resume["model"])
        torch.set_rng_state(resume["torch_rng"])
        random.setstate(resume["python_rng"])
        print(f"seed {seed} grpo: resumed at step {done}", flush=True)

    chunk_wall_times = []
    while done < grpo_cfg["steps"]:
        run_steps = min(grpo_cfg["chunk_steps"], grpo_cfg["steps"] - done)
        started = time.perf_counter()
        model, curve = T.grpo(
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
        chunk_wall_times.append(elapsed)
        next_done = done + run_steps
        next_state = seed_dir / f"grpo_state_step_{next_done:04d}.pt"
        atomic_new_torch(
            next_state,
            {
                "model": model.state_dict(),
                "done": next_done,
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
            },
        )
        progress_records = model_predictions(
            model,
            test,
            vocab_src,
            vocab_tgt,
            corpus_index,
            seed,
            "grpo",
            config,
        )
        progress = metrics_from_predictions(
            progress_records,
            seed,
            "grpo",
            elapsed,
            completed_steps=next_done,
            chunk_steps=run_steps,
            monitoring_curve=[
                {**point, "step": point["step"] + done} for point in curve
            ],
        )
        write_or_validate_json(
            seed_dir / f"grpo_progress_step_{next_done:04d}.json", progress
        )
        if state_path is not None and state_path.exists():
            state_path.unlink()
        state_path = next_state
        done = next_done
        print(
            f"seed {seed} grpo step {done}/{grpo_cfg['steps']}: "
            f"exact={progress['exact_match']:.6f} cer={progress['cer']:.6f} "
            f"wall={elapsed:.1f}s",
            flush=True,
        )

    final_checkpoint = seed_dir / "grpo.pt"
    atomic_new_torch(final_checkpoint, model.state_dict())
    records = model_predictions(
        model,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        seed,
        "grpo",
        config,
    )
    previous_chunk_times = [
        json.loads(path.read_text(encoding="utf-8"))["wall_clock_s"]
        for path in sorted(seed_dir.glob("grpo_progress_step_*.json"))
    ]
    metrics = metrics_from_predictions(
        records,
        seed,
        "grpo",
        sum(previous_chunk_times),
        steps=grpo_cfg["steps"],
        chunk_steps=grpo_cfg["chunk_steps"],
        group_size=grpo_cfg["group_size"],
        learning_rate=grpo_cfg["learning_rate"],
        kl_beta=grpo_cfg["kl_beta"],
        temperature_start=grpo_cfg["temperature_start"],
        temperature_end=grpo_cfg["temperature_end"],
    )
    persist_phase(seed_dir, "grpo", metrics, records)
    for path in (final_checkpoint, state_path, base_checkpoint):
        if path is not None and path.exists():
            path.unlink()
    print(
        f"seed {seed} grpo final: exact={metrics['exact_match']:.6f} "
        f"cer={metrics['cer']:.6f} wall={metrics['wall_clock_s']:.1f}s",
        flush=True,
    )
    return metrics


def run_sft_full(
    seed_dir,
    seed,
    train,
    test,
    vocab_src,
    vocab_tgt,
    corpus_index,
    config,
):
    existing = load_complete_phase(seed_dir, "sft_full")
    checkpoint = seed_dir / "sft_full.pt"
    if existing is not None:
        if checkpoint.exists():
            checkpoint.unlink()
        print(f"seed {seed} sft_full: resumed", flush=True)
        return existing
    started = time.perf_counter()
    model = train_sft_model(
        seed,
        train,
        vocab_src,
        vocab_tgt,
        config["sft"]["full_steps"],
        config,
    )
    elapsed = time.perf_counter() - started
    atomic_new_torch(checkpoint, model.state_dict())
    records = model_predictions(
        model,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        seed,
        "sft_full",
        config,
    )
    metrics = metrics_from_predictions(
        records,
        seed,
        "sft_full",
        elapsed,
        steps=config["sft"]["full_steps"],
        learning_rate=config["sft"]["learning_rate"],
    )
    persist_phase(seed_dir, "sft_full", metrics, records)
    checkpoint.unlink()
    print(
        f"seed {seed} sft_full: exact={metrics['exact_match']:.6f} "
        f"cer={metrics['cer']:.6f} wall={elapsed:.1f}s",
        flush=True,
    )
    return metrics


def run_seed(seed: int, config: dict[str, Any], output_dir: Path):
    started = time.perf_counter()
    seed_dir = output_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    pairs, vocab_src, vocab_tgt, train, test, corpus_index = prepare(seed, config)
    split_record = {
        "seed": seed,
        "training_seed": seed,
        "split_seed": seed,
        "corpus_items": len(pairs),
        "train_items": len(train),
        "test_items": len(test),
        "source_vocab": len(vocab_src),
        "target_vocab": len(vocab_tgt),
        "test_corpus_indices": [corpus_index[pair] for pair in test],
    }
    write_or_validate_json(seed_dir / "split.json", split_record)

    metrics = {}
    metrics["lookup"] = run_lookup(seed_dir, seed, train, test, corpus_index)
    metrics["sft_light"] = run_sft_light(
        seed_dir,
        seed,
        train,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        config,
    )
    metrics["grpo"] = run_grpo(
        seed_dir,
        seed,
        train,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        config,
    )
    metrics["sft_full"] = run_sft_full(
        seed_dir,
        seed,
        train,
        test,
        vocab_src,
        vocab_tgt,
        corpus_index,
        config,
    )
    remaining = sorted(str(path.name) for path in seed_dir.glob("*.pt"))
    if remaining:
        raise RuntimeError(f"seed {seed} retained checkpoints: {remaining}")
    completed = {
        "seed": seed,
        "systems": list(SYSTEMS),
        "phase_wall_clock_s": sum(row["wall_clock_s"] for row in metrics.values()),
        "invocation_wall_clock_s": time.perf_counter() - started,
        "checkpoint_files_remaining": remaining,
    }
    complete_path = seed_dir / "complete.json"
    if complete_path.exists():
        completed = json.loads(complete_path.read_text(encoding="utf-8"))
        if completed["seed"] != seed or completed["systems"] != list(SYSTEMS):
            raise RuntimeError(f"invalid completion marker: {complete_path}")
    else:
        atomic_new_json(complete_path, completed)
    print(
        f"seed {seed} COMPLETE: invocation wall={completed['invocation_wall_clock_s']:.1f}s",
        flush=True,
    )
    return metrics, completed


def aggregate(config: dict[str, Any], output_dir: Path):
    rows = []
    for seed in config["seeds"]:
        seed_dir = output_dir / f"seed_{seed}"
        for system in SYSTEMS:
            metrics = load_complete_phase(seed_dir, system)
            if metrics is None:
                return None
            rows.append(metrics)

    csv_buffer = io.StringIO()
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
    writer = csv.DictWriter(csv_buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    write_or_validate_text(output_dir / "metrics.csv", csv_buffer.getvalue())

    summary = {"seeds": config["seeds"], "std_ddof": 1, "systems": {}}
    for system in SYSTEMS:
        system_rows = [row for row in rows if row["system"] == system]
        summary["systems"][system] = {}
        for metric in ("exact_match", "cer"):
            values = [row[metric] for row in system_rows]
            summary["systems"][system][metric] = {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values),
                "min": min(values),
                "max": max(values),
                "values": values,
            }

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
            }
        )
    summary["paired_cer_deltas"] = deltas

    light_range = summary["systems"]["sft_light"]["cer"]
    grpo_range = summary["systems"]["grpo"]["cer"]
    ranges_overlap = not (
        light_range["max"] < grpo_range["min"]
        or grpo_range["max"] < light_range["min"]
    )
    summary["empirical_cer_range_comparison"] = {
        "definition": "separable means non-overlapping observed min-max ranges",
        "sft_light": [light_range["min"], light_range["max"]],
        "grpo": [grpo_range["min"], grpo_range["max"]],
        "ranges_overlap": ranges_overlap,
        "separable": not ranges_overlap,
    }
    write_or_validate_json(output_dir / "summary.json", summary)
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    print("\nsystem\texact_mean\texact_std\tcer_mean\tcer_std")
    for system in SYSTEMS:
        exact = summary["systems"][system]["exact_match"]
        cer = summary["systems"][system]["cer"]
        print(
            f"{system}\t{exact['mean']:.10f}\t{exact['std']:.10f}\t"
            f"{cer['mean']:.10f}\t{cer['std']:.10f}"
        )
    print("\nseed\tsft_light_cer\tgrpo_cer\tgrpo_minus_sft_light")
    for row in summary["paired_cer_deltas"]:
        print(
            f"{row['seed']}\t{row['sft_light_cer']:.10f}\t{row['grpo_cer']:.10f}\t"
            f"{row['grpo_minus_sft_light_cer']:+.10f}"
        )
    comparison = summary["empirical_cer_range_comparison"]
    print(
        "\nempirical CER ranges: "
        f"SFT-light={comparison['sft_light']} GRPO={comparison['grpo']} "
        f"separable={comparison['separable']}"
    )


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    configured_seeds = config["seeds"]
    requested_seeds = configured_seeds if args.seeds is None else args.seeds
    invalid = sorted(set(requested_seeds) - set(configured_seeds))
    if invalid:
        raise ValueError(f"seeds not present in config: {invalid}")
    output_dir = ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        "config": config,
        "config_path": str(config_path.relative_to(ROOT)),
        "source_sha256": source_sha256(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": "cpu",
    }
    write_or_validate_json(output_dir / "resolved_config.json", resolved)

    for seed in requested_seeds:
        run_seed(seed, config, output_dir)
    summary = aggregate(config, output_dir)
    if summary is not None:
        print_summary(summary)
    else:
        print("configured seed set is incomplete; aggregate summary deferred", flush=True)


if __name__ == "__main__":
    main()
