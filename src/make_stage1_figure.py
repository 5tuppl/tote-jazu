"""Build the submitted Stage 1 results figure as a vector PDF."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    methods = ["Lookup\ntable", "SFT\n(light)", "SFT\n(full)", "SFT→GRPO\n(RLVR)"]
    clean = np.array([0.110, 0.262, 0.144, 0.266])
    clean_std = np.array([0.012, 0.049, 0.031, 0.043])
    noisy = np.array([0.222, 0.383, 0.302, 0.412])
    noisy_std = np.array([0.010, 0.029, 0.015, 0.040])

    x = np.arange(len(methods))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.bar(
        x - width / 2,
        clean,
        width,
        yerr=clean_std,
        capsize=3,
        color="#1f4e79",
        label="Clean input",
    )
    ax.bar(
        x + width / 2,
        noisy,
        width,
        yerr=noisy_std,
        capsize=3,
        color="#c0504d",
        label="Noisy input (~11.5% OCR)",
    )
    ax.set_ylabel("Character Error Rate (CER) ↓")
    ax.set_xticks(x, methods)
    ax.set_ylim(0, 0.475)
    ax.set_title("Stage 1: real Kazakh — CER by method (5 seeds, mean ± std)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
