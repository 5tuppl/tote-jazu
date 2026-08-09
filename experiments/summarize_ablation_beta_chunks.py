#!/usr/bin/env python3
"""Consolidate immutable ablation-beta GRPO chunk records into one CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "results" / "runs" / "ablation_beta"
OUTPUT = RUN_DIR / "chunk_wall_clock.csv"


def main() -> None:
    rows: list[dict[str, object]] = []
    for cell_dir in sorted(RUN_DIR.glob("beta_*/seed_*")):
        manifest = json.loads((cell_dir / "cell_manifest.json").read_text())
        for progress_path in sorted(cell_dir.glob("grpo_progress_step_*.json")):
            progress = json.loads(progress_path.read_text())
            rows.append(
                {
                    "beta": manifest["beta"],
                    "seed": manifest["seed"],
                    "training_seed": progress["training_seed"],
                    "split_seed": progress["split_seed"],
                    "completed_steps": progress["completed_steps"],
                    "chunk_steps": progress["chunk_steps"],
                    "wall_clock_s": progress["wall_clock_s"],
                    "exact_match": progress["exact_match"],
                    "cer": progress["cer"],
                    "source_file": progress_path.relative_to(ROOT).as_posix(),
                }
            )

    expected = 5 * 5 * 5
    if len(rows) != expected:
        raise RuntimeError(f"expected {expected} chunk records, found {len(rows)}")

    fieldnames = list(rows[0])
    with OUTPUT.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} records to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
