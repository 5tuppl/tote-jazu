#!/usr/bin/env python3
"""Apply the camera-ready decisions from archived JSON and regenerate Figure 2."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONTROLLED_PATH = ROOT / "results/runs/controlled_multiseed/summary_10seed.json"
CONTROLLED_RUN_DIR = CONTROLLED_PATH.parent
CONTROLLED_CONFIG_PATH = CONTROLLED_RUN_DIR / "resolved_config_10seed.json"
STAGE1_PATH = ROOT / "results/runs/stage1_submitted_config/summary_10seed.json"
ABLATION_PATH = ROOT / "results/runs/ablation_beta/summary.json"
HOLM_PATH = ROOT / "results/runs/holm_reported_family_submitted_config.json"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def tex3(value: float) -> str:
    return f"{value:.3f}".removeprefix("0")


def dec3(value: float) -> str:
    return f"{value:.3f}"


def exact_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.12f}".rstrip("0").rstrip(".")


def sig3(value: float) -> str:
    """Format a probability to three significant figures."""
    return f"{value:.3g}"


def metric_cell(system: dict, metric: str) -> str:
    item = system[metric]
    return rf"{tex3(item['mean'])}$\pm${tex3(item['std'])}"


def replace_once(text: str, before: str, after: str, name: str, changes: list) -> str:
    count = text.count(before)
    if count != 1:
        raise RuntimeError(f"{name}: expected one source passage, found {count}")
    changes.append({"claim": name, "before": before, "after": after})
    return text.replace(before, after, 1)


def holm_adjust(raw_by_id: dict[str, float]) -> dict[str, float]:
    ordered = sorted(raw_by_id.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    family_size = len(ordered)
    for rank, (test_id, raw) in enumerate(ordered, start=1):
        candidate = min(1.0, (family_size - rank + 1) * raw)
        running = max(running, candidate)
        adjusted[test_id] = running
    return adjusted


def transition_once(text: str, before: str, after: str, name: str,
                    changes: list) -> str:
    """Apply an incremental revision once while remaining safe to rerun."""
    if after in text:
        return text
    before_count = text.count(before)
    if before_count == 1:
        changes.append({"claim": name, "before": before, "after": after})
        return text.replace(before, after, 1)
    raise RuntimeError(f"{name}: expected current or revised passage, found {before_count}")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def build_controlled_figure(controlled: dict, monitoring_items: int) -> dict:
    """Regenerate Figure 1 from all committed ten-seed monitoring records."""
    seeds = controlled["seeds"]
    std_ddof = controlled["std_ddof"]
    expected_steps: list[int] | None = None
    cer_by_seed: list[list[float]] = []
    exact_by_seed: list[list[float]] = []

    for seed in seeds:
        progress_paths = sorted(
            (CONTROLLED_RUN_DIR / f"seed_{seed}").glob("grpo_progress_step_*.json")
        )
        if not progress_paths:
            raise RuntimeError(f"seed {seed}: no GRPO monitoring records")
        points: list[dict] = []
        for path in progress_paths:
            record = load(path)
            if record["seed"] != seed:
                raise RuntimeError(f"{path}: seed mismatch")
            points.extend(record["monitoring_curve"])
        steps = [int(point["step"]) for point in points]
        if len(steps) != len(set(steps)):
            raise RuntimeError(f"seed {seed}: duplicate monitoring steps")
        if expected_steps is None:
            expected_steps = steps
        elif steps != expected_steps:
            raise RuntimeError(f"seed {seed}: monitoring steps do not align")
        cer_by_seed.append([float(point["cer"]) for point in points])
        exact_by_seed.append([float(point["exact"]) for point in points])

    if expected_steps is None:
        raise RuntimeError("no controlled monitoring steps")
    cer = np.asarray(cer_by_seed, dtype=float)
    exact = np.asarray(exact_by_seed, dtype=float)

    references: dict[str, dict[str, float | list[float]]] = {}
    for system in ("lookup", "sft_full"):
        per_seed = []
        for seed in seeds:
            path = CONTROLLED_RUN_DIR / f"seed_{seed}" / f"{system}_predictions.jsonl"
            rows = load_jsonl(path)
            subset = [row for row in rows if int(row["test_index"]) < monitoring_items]
            indices = sorted(int(row["test_index"]) for row in subset)
            if indices != list(range(monitoring_items)):
                raise RuntimeError(
                    f"{path}: cannot identify test_index < {monitoring_items} subset"
                )
            per_seed.append({
                "cer": float(np.mean([float(row["cer"]) for row in subset])),
                "exact_match": float(np.mean([float(bool(row["exact"])) for row in subset])),
            })
        references[system] = {
            "cer_mean": float(np.mean([row["cer"] for row in per_seed])),
            "exact_match_mean": float(
                np.mean([row["exact_match"] for row in per_seed])
            ),
            "per_seed": per_seed,
        }

    steps_array = np.asarray(expected_steps, dtype=int)
    panels = (
        ("cer", cer, "Character error rate", "CER $\\downarrow$"),
        ("exact_match", exact, "Exact-match accuracy", "Exact match $\\uparrow$"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharex=True)
    colors = {"grpo": "#1f77b4", "lookup": "#d62728", "sft_full": "#2ca02c"}
    for ax, (metric, values, title, ylabel) in zip(axes, panels):
        mean = values.mean(axis=0)
        std = values.std(axis=0, ddof=std_ddof)
        ax.plot(steps_array, mean, color=colors["grpo"], linewidth=1.5,
                label="GRPO mean")
        ax.fill_between(steps_array, mean - std, mean + std,
                        color=colors["grpo"], alpha=0.22, linewidth=0,
                        label="$\\pm 1$ std")
        ref_key = "cer_mean" if metric == "cer" else "exact_match_mean"
        ax.axhline(references["lookup"][ref_key], color=colors["lookup"],
                   linestyle="--", linewidth=1.2, label="Lookup (subset mean)")
        ax.axhline(references["sft_full"][ref_key], color=colors["sft_full"],
                   linestyle=":", linewidth=1.4, label="SFT-full (subset mean)")
        ax.set_title(title)
        ax.set_xlabel("GRPO step")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.5, loc="best")
    fig.tight_layout()
    fig.savefig(HERE / "curve.pdf", bbox_inches="tight")
    plt.close(fig)

    return {
        "source_glob": "results/runs/controlled_multiseed/seed_*/grpo_progress_step_*.json",
        "reference_sources": [
            "results/runs/controlled_multiseed/seed_*/lookup_predictions.jsonl",
            "results/runs/controlled_multiseed/seed_*/sft_full_predictions.jsonl",
        ],
        "seeds": seeds,
        "std_ddof": std_ddof,
        "monitoring_items": monitoring_items,
        "steps": expected_steps,
        "cer_mean": cer.mean(axis=0).tolist(),
        "cer_std": cer.std(axis=0, ddof=std_ddof).tolist(),
        "exact_match_mean": exact.mean(axis=0).tolist(),
        "exact_match_std": exact.std(axis=0, ddof=std_ddof).tolist(),
        "references": references,
        "includes_degenerate_seeds": True,
        "degenerate_count": controlled["delta_summary"]["degenerates"],
    }


def apply_followup_revision(controlled: dict, stage1: dict, holm: dict) -> None:
    """Apply the follow-up camera-ready changes to an already revised source."""
    paper_path = HERE / "paper.tex"
    text = paper_path.read_text(encoding="utf-8")
    changes: list[dict[str, str]] = []
    n_controlled = len(controlled["seeds"])
    config = load(CONTROLLED_CONFIG_PATH)
    monitoring_items = int(config["config"]["grpo"]["monitoring_items"])
    figure1_values = build_controlled_figure(controlled, monitoring_items)
    degenerate_count = int(figure1_values["degenerate_count"])

    clean_lookup_cer = stage1["conditions"]["clean"]["systems"]["lookup"]["cer"]
    holm5 = {item["id"]: item["holm_adjusted_p_value"] for item in holm["tests"]}
    noisy_lookup_adjusted = holm5["submitted_stage1_noisy_sft_full_vs_lookup"]
    old_abstract = f"""Under
{n_controlled}-seed control, GRPO shows no significant improvement over its
supervised base on either testbed, and on real Kazakh data the deterministic
lookup table remains best under both clean and noisy input. This honest negative,"""
    new_abstract = rf"""Under
{n_controlled}-seed control, GRPO shows no significant improvement over its
supervised base on either testbed, and on real Kazakh data the deterministic
lookup table remains best under both clean and noisy input (clean-input CER
${dec3(clean_lookup_cer['mean'])} \pm {dec3(clean_lookup_cer['std'])}$; noisy
lookup-versus-SFT-full Holm-adjusted $p={sig3(noisy_lookup_adjusted)}$). This
honest negative,"""
    text = transition_once(text, old_abstract, new_abstract,
                           "Follow-up: abstract quantitative context", changes)

    old_caption = rf"""% REVISION-JUDGMENT: The supplied summaries contain no ten-seed learning-curve
% series, so Figure 1 is retained as the submitted single-run curve and its
% caption now distinguishes it from the controlled aggregate in Table I.
\caption{{Originally reported single-run GRPO learning curves on the held-out
monitoring subset. Dashed: deterministic lookup table. Dotted: fully supervised
model. The apparent single-run improvement is not reproduced by the
{n_controlled}-seed comparison in Table~\ref{{tab:main}}.}}"""
    seed_word = "seed" if degenerate_count == 1 else "seeds"
    new_caption = rf"""\caption{{{n_controlled}-seed GRPO monitoring curves on the first
{monitoring_items} held-out items for each seed. Solid lines show across-seed
means and shaded bands show $\pm 1$ sample standard deviation. All
{n_controlled} seeds, including the {degenerate_count} degenerate {seed_word},
are included. Horizontal lines are ten-seed means for lookup and SFT (full),
recomputed from committed item-level predictions restricted to
$\texttt{{test\_index}}<{monitoring_items}$ so that the curves and references use
the same evaluation subset. Mean CER does not improve as training proceeds, and
across-seed variability widens.}}"""
    text = transition_once(text, old_caption, new_caption,
                           "Follow-up: Figure 1 ten-seed regeneration", changes)

    old_beta = """so the sweep does not support
the earlier claim that the KL coefficient is essential at this scale."""
    new_beta = """so the sweep does not support treating
the KL coefficient as essential at this scale."""
    text = transition_once(text, old_beta, new_beta,
                           "Follow-up: standalone beta conclusion", changes)

    raw_stage = {
        "clean_grpo": stage1["conditions"]["clean"]["grpo_minus_sft_light"]
        ["wilcoxon_signed_rank"]["exact_p_value"],
        "noisy_grpo": stage1["conditions"]["noisy"]["grpo_minus_sft_light"]
        ["wilcoxon_signed_rank"]["exact_p_value"],
        "clean_lookup": stage1["conditions"]["clean"]["sft_full_minus_lookup"]
        ["wilcoxon_signed_rank"]["exact_p_value"],
        "noisy_lookup": stage1["conditions"]["noisy"]["sft_full_minus_lookup"]
        ["wilcoxon_signed_rank"]["exact_p_value"],
    }
    holm4 = holm_adjust(raw_stage)
    p_values = {
        "controlled_raw": controlled["wilcoxon_signed_rank"]["exact_p_value"],
        "stage1_clean_grpo_raw": raw_stage["clean_grpo"],
        "stage1_noisy_grpo_raw": raw_stage["noisy_grpo"],
        "stage1_clean_lookup_raw": raw_stage["clean_lookup"],
        "stage1_clean_lookup_holm4": holm4["clean_lookup"],
        "stage1_clean_lookup_holm5": holm5[
            "submitted_stage1_clean_sft_full_vs_lookup"
        ],
        "stage1_noisy_lookup_raw": raw_stage["noisy_lookup"],
        "stage1_noisy_lookup_holm4": holm4["noisy_lookup"],
        "stage1_noisy_lookup_holm5": noisy_lookup_adjusted,
    }
    rounded_pairs = [(exact_number(value), sig3(value)) for value in p_values.values()]
    unique_pairs = list(dict.fromkeys(rounded_pairs))
    applied_pairs = []
    for old_value, new_value in unique_pairs:
        if old_value == new_value:
            continue
        count = text.count(old_value)
        if count:
            text = text.replace(old_value, new_value)
            applied_pairs.append((old_value, new_value, count))
        elif new_value not in text:
            raise RuntimeError(f"p-value {old_value}: neither full nor rounded value found")
    if applied_pairs:
        changes.append({
            "claim": "Follow-up: p-values rounded to three significant figures",
            "before": "; ".join(
                f"{old} ({count} occurrence{'s' if count != 1 else ''})"
                for old, _new, count in applied_pairs
            ),
            "after": "; ".join(
                f"{new} ({count} occurrence{'s' if count != 1 else ''})"
                for _old, new, count in applied_pairs
            ),
        })

    controlled_w = int(controlled["wilcoxon_signed_rank"]["statistic"])
    controlled_sentence = (
        f"significant (exact Wilcoxon $W={controlled_w}$, "
        f"$p={sig3(p_values['controlled_raw'])}$)."
    )
    exact_statement = (
        "All reported raw $p$-values are exact two-sided Wilcoxon signed-rank "
        "values rather than asymptotic approximations; Holm-adjusted values are "
        "computed from these exact values."
    )
    text = transition_once(
        text,
        controlled_sentence,
        controlled_sentence + "\n" + exact_statement,
        "Follow-up: exact Wilcoxon method statement",
        changes,
    )

    related_anchor = r"""model---directly suited to transliteration, where correctness is checkable."""
    related_expansion = r"""model---directly suited to transliteration, where correctness is checkable.

\textbf{Comparative position.} Along the supervision axis, the ICDAR
benchmark frames correction around paired noisy and clean text~\cite{rigaud},
and the character-level ensembles of Ramirez-Orta et al.~\cite{ramirezorta} are
trained by supervised likelihood; here, SFT supplies only the warm-start and a
sequence-level CER-derived reward supplies the RL signal. Along the verifier
axis, the learned preference reward used in RLHF~\cite{instructgpt} differs from
our deterministic string comparator, while verifiable-reward GRPO
in DeepSeekMath~\cite{deepseekmath} is methodologically closer. Along the data
axis, TrOCR~\cite{trocr} and KazakhOCR~\cite{gagnier} address visual recognition,
whereas this study isolates downstream transliteration and still lacks real
recognizer output. Along the baseline axis, our conclusions are explicitly
conditioned on comparison with a per-glyph lookup table as well as learned
models. To our knowledge, the remaining gap is a reproducible multi-seed test of
deterministic-verifier RL for low-resource script transliteration that compares
directly with a rule-based baseline under both clean and OCR-corrupted input."""
    text = transition_once(
        text,
        related_anchor,
        related_expansion,
        "Reviewer expansion: comparative related work",
        changes,
    )

    implications_anchor = r"""This remains an honest negative: the present scale does not show a
reliable GRPO advantage."""
    implications_expansion = r"""This remains an honest negative: the present scale does not show a
reliable GRPO advantage.

\textbf{Practical implications.} Given these results, a verifiable-reward
post-corrector is not the right default for a near-deterministic mapping that a
lookup table already handles, nor when the supervised base is weak and the
verifier mainly restates known conversion rules. An archival Töte jazu
digitisation pipeline built today would combine scan preprocessing and a real
OCR front-end with deterministic orthographic normalization and lookup-based
transliteration, then route ambiguous or low-confidence words to human review;
learned post-correctors should be evaluated alongside, rather than silently
replace, that rule-based path. An RLVR stage would be expected to earn its place
only when genuine recognizer errors create ambiguity that word context can
resolve, the supervised base is sufficiently strong, the deterministic verifier
faithfully represents the correction objective, and controlled evaluation on
authentic OCR output shows a consistent advantage over lookup and SFT."""
    text = transition_once(
        text,
        implications_anchor,
        implications_expansion,
        "Reviewer expansion: practical implications",
        changes,
    )

    limitation_anchor = r"""Second,
the OCR noise is simulated: there is no real recognizer in the loop, so the error
distribution is synthetic. Future work therefore retains a real OCR front-end:"""
    limitation_expansion = r"""Second, the OCR noise is simulated: a uniform-rate channel independently samples
character substitutions, deletions, and insertions rather than receiving errors
from a recognizer. Real OCR confusions instead concentrate on visually similar
glyph pairs, depend on character position, adjacent context, typeface, and scan
degradation, and can be correlated within a word when segmentation or baseline
failures affect several characters together. The simulated channel therefore
tests tolerance to generic character corruption, but it cannot establish
robustness to authentic recognizer errors or guarantee that the method ranking
will persist when a recognizer is placed in the loop. The generality of the
present noisy-input result is limited accordingly. Future work therefore retains
a real OCR front-end:"""
    text = transition_once(
        text,
        limitation_anchor,
        limitation_expansion,
        "Reviewer expansion: synthetic-OCR limitation",
        changes,
    )

    paper_path.write_text(text, encoding="utf-8")

    new_references_path = HERE / "NEW_REFERENCES.md"
    new_references_path.write_text(
        "# New references\n\n"
        "No new references were added. The reviewer-requested expansion uses "
        "only the manuscript's existing eleven references, so no additional "
        "bibliographic verification records are required.\n",
        encoding="utf-8",
    )

    claim_path = HERE / "claim_changes.json"
    existing_changes = load(claim_path)
    if changes:
        changed_claims = {item["claim"] for item in changes}
        existing_changes = [
            item for item in existing_changes
            if item["claim"] not in changed_claims
        ]
        existing_changes.extend(changes)
        claim_path.write_text(
            json.dumps(existing_changes, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    values_path = HERE / "camera_ready_values.json"
    values_manifest = load(values_path)
    config_source = str(CONTROLLED_CONFIG_PATH.relative_to(ROOT))
    if config_source not in values_manifest["sources"]:
        values_manifest["sources"].append(config_source)
    values_manifest["figure1"] = figure1_values
    values_manifest["display_p_values_three_significant_figures"] = {
        key: sig3(value) for key, value in p_values.items()
    }
    values_manifest["abstract_additions"] = {
        "stage1_clean_lookup_cer_mean": clean_lookup_cer["mean"],
        "stage1_clean_lookup_cer_std": clean_lookup_cer["std"],
        "stage1_noisy_lookup_vs_sft_full_holm5": noisy_lookup_adjusted,
    }
    values_path.write_text(
        json.dumps(values_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"updated {paper_path}")
    print(f"wrote {HERE / 'curve.pdf'}")


def main() -> None:
    controlled = load(CONTROLLED_PATH)
    stage1 = load(STAGE1_PATH)
    ablation = load(ABLATION_PATH)
    holm = load(HOLM_PATH)
    if controlled["std_ddof"] != 1 or stage1["std_ddof"] != 0:
        raise RuntimeError("unexpected standard-deviation convention")

    current_text = (HERE / "paper.tex").read_text(encoding="utf-8")
    if "Controlled held-out results over" in current_text:
        apply_followup_revision(controlled, stage1, holm)
        return

    paper_path = HERE / "paper.tex"
    text = paper_path.read_text(encoding="utf-8")
    changes: list[dict[str, str]] = []

    n_controlled = len(controlled["seeds"])
    n_stage1 = len(stage1["seeds"])
    stage_cfg = stage1["configuration"]
    controlled_systems = controlled["aggregate_including_degenerate"]["systems"]
    clean = stage1["conditions"]["clean"]
    noisy = stage1["conditions"]["noisy"]

    old_abstract = r"""\begin{abstract}
Töte jazu, the Arabic-script orthography historically used to write Kazakh, is a
low-resource target for optical character recognition (OCR): no real-scan
benchmark exists, and the script's abjad nature creates systematic many-to-one
ambiguities that a purely visual model cannot resolve. We study \emph{post-OCR
transliteration}---mapping recognized Arabic-script characters to Cyrillic---as
a sequence-level task amenable to reinforcement learning with a \emph{verifiable
reward} (RLVR). We implement Group Relative Policy Optimization (GRPO) with a
deterministic edit-distance verifier, a KL penalty to a supervised reference
policy, and a short supervised warm-start, all trainable on CPU. On a controlled
synthetic testbed with linguistically motivated homographs, GRPO reduces held-out
character error rate (CER) of a lightly supervised base policy from $0.605$ to
$0.418$ ($31\%$ relative) using only the reward signal. We report two strong
baselines---a deterministic lookup table ($0.297$ CER) and a fully supervised
model ($0.277$ CER)---that GRPO does not surpass on this near-deterministic cipher,
and we argue this is the expected outcome: RLVR's value is concentrated in the
ambiguous, noisy regime of real data. We then take that next step (Stage 1): on
$900$ real Kazakh words transliterated by documented Töte jazu rules, a rule-based
lookup table dominates clean-text transliteration (CER $0.110 \pm 0.012$ over five
seeds) and, although OCR noise sharply narrows its lead, no supervised or RL model
reliably surpasses it. GRPO is the weakest and most variable in both regimes---an
honest negative, strengthened by a five-seed variance study, that we report rather
than tune away. This is a work-in-progress feasibility study; all results are
reproducible on CPU.
\end{abstract}"""
    new_abstract = rf"""\begin{{abstract}}
Töte jazu, the Arabic-script orthography historically used to write Kazakh, is a
low-resource target for optical character recognition (OCR): no real-scan
benchmark exists, and the script's abjad nature creates systematic many-to-one
ambiguities that a purely visual model cannot resolve. We study \emph{{post-OCR
transliteration}}---mapping recognized Arabic-script characters to Cyrillic---as
a sequence-level task amenable to reinforcement learning with a \emph{{verifiable
reward}} (RLVR). We implement Group Relative Policy Optimization (GRPO) with a
deterministic edit-distance verifier, a KL penalty to a supervised reference
policy, and a short supervised warm-start, all trainable on CPU. Under
{n_controlled}-seed control, GRPO shows no significant improvement over its
supervised base on either testbed, and on real Kazakh data the deterministic
lookup table remains best under both clean and noisy input. This honest negative,
strengthened by multi-seed variance analysis, is reported rather than tuned away.
This is a work-in-progress feasibility study; all results are reproducible on CPU.
\end{{abstract}}"""
    text = replace_once(text, old_abstract, new_abstract, "Abstract result claim", changes)

    old_contribution = """(ii) On a controlled synthetic testbed we show that GRPO
improves a lightly supervised base policy using the reward signal alone."""
    new_contribution = f"""(ii) On a controlled synthetic testbed we evaluate GRPO
against its lightly supervised base under {n_controlled}-seed control and find no
significant improvement."""
    text = replace_once(text, old_contribution, new_contribution,
                        "Introduction contribution", changes)

    text = replace_once(
        text,
        r"\textbf{Post-OCR correction.} Correcting recognizer output is a established",
        r"\textbf{Post-OCR correction.} Correcting recognizer output is an established",
        "Related Work article correction",
        changes,
    )

    old_kl = r"""with $\beta=0.04$ and the KL estimated on sampled tokens as
$\log\pi_\theta(y)-\log\pi_{\mathrm{ref}}(y)$. The KL term is essential: without
it, RL applied to an already-converged policy drifts and \emph{degrades} held-out
accuracy. Sampling temperature is annealed from $1.1$ to $0.6$. The entire
procedure runs on CPU."""
    temperature_match = re.search(
        r"Sampling temperature is annealed from \$([^$]+)\$ to \$([^$]+)\$",
        old_kl,
    )
    if not temperature_match:
        raise RuntimeError("could not recover the submitted temperature schedule")
    temperature_start, temperature_end = temperature_match.groups()
    beta_paper = next(item["beta"] for item in ablation["per_beta"] if item["is_paper_value"])
    new_kl = rf"""with $\beta={exact_number(beta_paper)}$ and the KL estimated on sampled tokens as
$\log\pi_\theta(y)-\log\pi_{{\mathrm{{ref}}}}(y)$. Sampling temperature is annealed
from ${temperature_start}$ to ${temperature_end}$. The $\beta$ sensitivity
analysis is reported in Section~\ref{{sec:beta}}. The entire procedure runs on
CPU."""
    text = replace_once(text, old_kl, new_kl, "KL-essential claim", changes)

    config_match = re.search(
        r"SFT \(light\), \$(\d+)\$ warm-start steps.*?refined by \$(\d+)\$ GRPO steps;\n"
        r"and \(d\) SFT \(full\), \$(\d+)\$ supervised steps",
        text,
        flags=re.S,
    )
    if not config_match:
        raise RuntimeError("could not recover controlled budgets from Configurations")
    controlled_light, controlled_grpo, controlled_full = map(int, config_match.groups())

    reproducibility = rf"""

% REVISION-JUDGMENT: The controlled summary omits its training budgets; these
% three controlled values are programmatically recovered from Configurations.
\textbf{{Reproducibility.}} The controlled and Stage 1 multi-seed evaluations use
seeds ${min(stage1['seeds'])}$--${max(stage1['seeds'])}$ and run on CPU. The
controlled budgets are SFT-light {controlled_light}, SFT-full {controlled_full},
and GRPO {controlled_grpo} steps; the Stage 1 budgets are SFT-light
{stage_cfg['sft_light_steps']}, SFT-full {stage_cfg['sft_full_steps']}, and GRPO
{stage_cfg['grpo_steps']} steps. All reported results regenerate from the
committed scripts, configurations, and archived JSON summaries."""
    anchor = """subset; the final table reports the full $84$-word held-out set."""
    text = replace_once(text, anchor, anchor + reproducibility,
                        "Reproducibility statement", changes)

    old_table1 = r"""\begin{table}[t]
\caption{Held-out results on the controlled testbed (full $84$-word test set).
Lower CER and higher exact-match are better.}
\label{tab:main}
\centering
\begin{tabular}{lcc}
\toprule
Method & Exact-match $\uparrow$ & CER $\downarrow$ \\
\midrule
Deterministic lookup table & 0.143 & 0.297 \\
SFT (light, $900$) --- RL base & 0.036 & 0.605 \\
\textbf{SFT$\rightarrow$GRPO (RLVR)} & \textbf{0.131} & \textbf{0.418} \\
SFT (full, $2500$) & 0.286 & 0.277 \\
\bottomrule
\end{tabular}
\end{table}"""
    table1 = rf"""\begin{{table}}[t]
\caption{{Controlled held-out results over {n_controlled} seeds (mean $\pm$ sample
std). The previously reported single-run values were not reproducible under seed
control.}}
\label{{tab:main}}
\centering
\begin{{tabular}}{{lcc}}
\toprule
Method & Exact-match $\uparrow$ & CER $\downarrow$ \\
\midrule
Deterministic lookup table & {metric_cell(controlled_systems['lookup'], 'exact_match')} & {metric_cell(controlled_systems['lookup'], 'cer')} \\
SFT (light) --- RL base & {metric_cell(controlled_systems['sft_light'], 'exact_match')} & {metric_cell(controlled_systems['sft_light'], 'cer')} \\
SFT$\rightarrow$GRPO (RLVR) & {metric_cell(controlled_systems['grpo'], 'exact_match')} & {metric_cell(controlled_systems['grpo'], 'cer')} \\
\textbf{{SFT (full)}} & \textbf{{{metric_cell(controlled_systems['sft_full'], 'exact_match')}}} & \textbf{{{metric_cell(controlled_systems['sft_full'], 'cer')}}} \\
\bottomrule
\end{{tabular}}
\end{{table}}"""
    text = replace_once(text, old_table1, table1, "Table I values and interpretation", changes)

    old_fig1_caption = r"""\caption{GRPO learning curves on the held-out monitoring subset (n$=30$).
Dashed: deterministic lookup table. Dotted: fully supervised model. RLVR
steadily reduces CER over its supervised base but does not reach the stronger
baselines on this near-deterministic cipher.}"""
    new_fig1_caption = rf"""\caption{{Originally reported single-run GRPO learning curves on the held-out
monitoring subset. Dashed: deterministic lookup table. Dotted: fully supervised
model. The apparent single-run improvement is not reproduced by the
{n_controlled}-seed comparison in Table~\ref{{tab:main}}.}}"""
    text = replace_once(text, old_fig1_caption, new_fig1_caption,
                        "Figure 1 interpretation", changes)

    controlled_w = int(controlled["wilcoxon_signed_rank"]["statistic"])
    controlled_p = controlled["wilcoxon_signed_rank"]["exact_p_value"]
    deg_count = controlled["delta_summary"]["degenerates"]
    deg_cer = controlled_systems["grpo"]["cer"]["max"]
    old_results_open = r"""\section{Results}
Table~\ref{tab:main} and Fig.~\ref{fig:curve} report the outcome. Using only the
verifiable reward and a KL anchor, GRPO improves the light SFT base from $0.605$
to $0.418$ CER ($31\%$ relative) and from $0.036$ to $0.131$ exact-match. This
confirms that the RLVR machinery learns a real signal on CPU.

We deliberately report the two baselines GRPO does \emph{not} beat. The
deterministic lookup table reaches $0.297$ CER, and full supervised training
$0.277$."""
    new_results_open = rf"""\section{{Results}}
Table~\ref{{tab:main}} and Fig.~\ref{{fig:curve}} report the controlled outcome.
Across {n_controlled} seeds, the paired GRPO$-$SFT-light CER delta is not
significant (exact Wilcoxon $W={controlled_w}$, $p={exact_number(controlled_p)}$).
Training variance across seeds exceeds any effect attributable to GRPO, and
{deg_count} of {n_controlled} seeds degenerates to CER {dec3(deg_cer)}.

We deliberately report the two baselines GRPO does \emph{{not}} beat. The
deterministic lookup table reaches {dec3(controlled_systems['lookup']['cer']['mean'])}
$\pm${dec3(controlled_systems['lookup']['cer']['std'])} CER, and full supervised
training {dec3(controlled_systems['sft_full']['cer']['mean'])}
$\pm${dec3(controlled_systems['sft_full']['cer']['std'])}."""
    text = replace_once(text, old_results_open, new_results_open,
                        "Controlled GRPO result", changes)

    beta_values = ablation["beta_values"]
    beta_cells = ablation["cells"]
    beta_seed_count = len(ablation["seeds"])
    beta_degenerate = sum(int(cell["degenerate"]) for cell in beta_cells)
    beta_total = len(beta_cells)
    beta_text = ", ".join(exact_number(value) for value in beta_values)
    beta_subsection = rf"""

\subsection{{$\beta$ sensitivity}}
\label{{sec:beta}}
The completed $\beta$ sweep covers {len(beta_values)} values
($\beta\in\{{{beta_text}\}}$) over {beta_seed_count} seeds per value. It shows no
measurable effect on CER. Degeneration occurs in {beta_degenerate} of
{beta_total} runs and is non-monotonic in $\beta$, so the sweep does not support
the earlier claim that the KL coefficient is essential at this scale."""
    beta_anchor = """the present testbed provides."""
    text = replace_once(text, beta_anchor, beta_anchor + beta_subsection,
                        "Beta ablation result", changes)

    old_table2_start = text.index(r"\begin{table}[t]", text.index(r"\label{sec:beta}"))
    old_table2_end = text.index(r"\end{table}", old_table2_start) + len(r"\end{table}")
    old_table2 = text[old_table2_start:old_table2_end]
    table2 = rf"""\begin{{table}}[t]
\caption{{Stage 1 held-out results at the submitted training budget over
{n_stage1} seeds (mean $\pm$ population std): SFT-light
{stage_cfg['sft_light_steps']}, SFT-full {stage_cfg['sft_full_steps']}, and GRPO
{stage_cfg['grpo_steps']} steps. Best mean per column in bold.}}
\label{{tab:stage1}}
\centering
\scriptsize
\setlength{{\tabcolsep}}{{2.8pt}}
\begin{{tabular}}{{lcccc}}
\toprule
& \multicolumn{{2}}{{c}}{{Clean input}} & \multicolumn{{2}}{{c}}{{Noisy input ($\sim11.5\%$)}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
Method & Exact $\uparrow$ & CER $\downarrow$ & Exact $\uparrow$ & CER $\downarrow$ \\
\midrule
Lookup table & \textbf{{{metric_cell(clean['systems']['lookup'], 'exact_match')}}} & \textbf{{{metric_cell(clean['systems']['lookup'], 'cer')}}} & \textbf{{{metric_cell(noisy['systems']['lookup'], 'exact_match')}}} & \textbf{{{metric_cell(noisy['systems']['lookup'], 'cer')}}} \\
SFT (light) & {metric_cell(clean['systems']['sft_light'], 'exact_match')} & {metric_cell(clean['systems']['sft_light'], 'cer')} & {metric_cell(noisy['systems']['sft_light'], 'exact_match')} & {metric_cell(noisy['systems']['sft_light'], 'cer')} \\
SFT (full) & {metric_cell(clean['systems']['sft_full'], 'exact_match')} & {metric_cell(clean['systems']['sft_full'], 'cer')} & {metric_cell(noisy['systems']['sft_full'], 'exact_match')} & {metric_cell(noisy['systems']['sft_full'], 'cer')} \\
SFT$\rightarrow$GRPO & {metric_cell(clean['systems']['grpo'], 'exact_match')} & {metric_cell(clean['systems']['grpo'], 'cer')} & {metric_cell(noisy['systems']['grpo'], 'exact_match')} & {metric_cell(noisy['systems']['grpo'], 'cer')} \\
\bottomrule
\end{{tabular}}
\end{{table}}"""
    text = text[:old_table2_start] + table2 + text[old_table2_end:]
    changes.append({
        "claim": "Table II values",
        "before": old_table2,
        "after": table2,
    })

    old_eval = "We evaluate two input conditions over five random seeds: clean transliterations,"
    new_eval = f"We evaluate two input conditions over {n_stage1} random seeds: clean transliterations,"
    text = replace_once(text, old_eval, new_eval, "Stage 1 seed count", changes)

    old_fig2_caption = r"""\caption{Stage 1 CER by method under clean vs. noisy input (5 seeds, mean $\pm$
std error bars). The rule-based lookup table is strongest in both conditions;
OCR noise narrows but does not close its lead, and SFT$\rightarrow$GRPO is the
weakest and most variable.}"""
    new_fig2_caption = rf"""% REVISION-JUDGMENT: src/make_stage1_figure.py is outside this turn's
% write scope; make_camera_ready.py regenerates this JSON-driven equivalent.
\caption{{Stage 1 CER by method under clean vs. noisy input ({n_stage1} seeds,
mean $\pm$ std error bars). The rule-based lookup table is strongest in both
conditions; GRPO is neutral relative to its base on clean input and worse, but
not significantly so, under noisy input.}}"""
    text = replace_once(text, old_fig2_caption, new_fig2_caption,
                        "Figure 2 interpretation", changes)

    clean_grpo = clean["grpo_minus_sft_light"]
    noisy_grpo = noisy["grpo_minus_sft_light"]
    clean_lookup = clean["sft_full_minus_lookup"]
    noisy_lookup = noisy["sft_full_minus_lookup"]
    raw_stage = {
        "clean_lookup": clean_lookup["wilcoxon_signed_rank"]["exact_p_value"],
        "noisy_lookup": noisy_lookup["wilcoxon_signed_rank"]["exact_p_value"],
        "clean_grpo": clean_grpo["wilcoxon_signed_rank"]["exact_p_value"],
        "noisy_grpo": noisy_grpo["wilcoxon_signed_rank"]["exact_p_value"],
    }
    holm4 = holm_adjust(raw_stage)
    holm5 = {item["id"]: item["holm_adjusted_p_value"] for item in holm["tests"]}

    old_findings_start = text.index("Three honest findings follow")
    old_findings_end = text.index(r"\section{Limitations and Future Work}", old_findings_start)
    old_findings = text[old_findings_start:old_findings_end]
    lookup_clean = clean["systems"]["lookup"]
    lookup_noisy = noisy["systems"]["lookup"]
    full_noisy = noisy["systems"]["sft_full"]
    clean_light_sd = clean["systems"]["sft_light"]["cer"]["std"]
    clean_grpo_sd = clean["systems"]["grpo"]["cer"]["std"]
    noisy_light_sd = noisy["systems"]["sft_light"]["cer"]["std"]
    noisy_grpo_sd = noisy["systems"]["grpo"]["cer"]["std"]
    findings = rf"""Three honest findings follow, now averaged over {n_stage1} seeds. (i) Clean-text
transliteration is largely rule-solvable: the lookup table attains the best mean
CER ({dec3(lookup_clean['cer']['mean'])} $\pm$ {dec3(lookup_clean['cer']['std'])})
and is not beaten by any neural or RL variant. Low-resource OCR work that omits
this trivial baseline can overstate the value of learned transliteration.
(ii) Noise narrows the gap but does not close it: the lookup table's exact-match
changes from {dec3(lookup_clean['exact_match']['mean'])} to
{dec3(lookup_noisy['exact_match']['mean'])}, and its CER changes from
{dec3(lookup_clean['cer']['mean'])} to {dec3(lookup_noisy['cer']['mean'])}, while
SFT (full) becomes competitive on noisy exact-match
({dec3(full_noisy['exact_match']['mean'])} $\pm$
{dec3(full_noisy['exact_match']['std'])} vs.
{dec3(lookup_noisy['exact_match']['mean'])} $\pm$
{dec3(lookup_noisy['exact_match']['std'])}). SFT (full) overtakes the clean
lookup table in {clean_lookup['sft_full_better']} of {n_stage1} seeds, but the
average does not support a learned-method advantage.

% REVISION-JUDGMENT: The work order says SFT-light has the larger clean-input
% standard deviation; the JSON shows GRPO is larger on clean input and SFT-light
% is larger on noisy input, so the prose follows the archived measurements.
(iii) On clean input, GRPO is statistically neutral relative to SFT (light)
(exact $p={exact_number(clean_grpo['wilcoxon_signed_rank']['exact_p_value'])}$);
GRPO's CER standard deviation is {dec3(clean_grpo_sd)}, compared with
{dec3(clean_light_sd)} for SFT (light). On noisy input, GRPO has worse mean CER
({dec3(noisy['systems']['grpo']['cer']['mean'])} vs.
{dec3(noisy['systems']['sft_light']['cer']['mean'])}) but not significantly so
(exact $p={exact_number(noisy_grpo['wilcoxon_signed_rank']['exact_p_value'])}$),
and SFT (light) has the larger standard deviation ({dec3(noisy_light_sd)} vs.
{dec3(noisy_grpo_sd)}). For SFT (full) versus lookup, the clean comparison has
raw $p={exact_number(raw_stage['clean_lookup'])}$, adjusted to
{exact_number(holm4['clean_lookup'])} in the four-test Stage 1 family and
{exact_number(holm5['submitted_stage1_clean_sft_full_vs_lookup'])} in the
five-test family including the controlled comparison. The noisy comparison has
raw $p={exact_number(raw_stage['noisy_lookup'])}$, adjusted to
{exact_number(holm4['noisy_lookup'])} and
{exact_number(holm5['submitted_stage1_noisy_sft_full_vs_lookup'])}, respectively.
Only the noisy lookup comparison survives Holm correction under either family
definition. This remains an honest negative: the present scale does not show a
reliable GRPO advantage.

"""
    text = text[:old_findings_start] + findings + text[old_findings_end:]
    changes.append({
        "claim": "Stage 1 findings",
        "before": old_findings.strip(),
        "after": findings.strip(),
    })

    old_future = r"""Two limitations bound the present results. First, although Stage 1 uses real
Kazakh vocabulary, the Arabic-script side is produced by documented
transliteration rules, not human-written or scanned text; it captures real
morphology and harmony ambiguity but not authentic scribal variation. Second,
the OCR noise is simulated: there is no real recognizer in the loop, so the error
distribution is synthetic. The single Stage 2 objective that addresses both is a
real OCR front-end: fine-tune a small TrOCR model~\cite{trocr} on rendered Töte
jazu pages (feasible on a free cloud T4), then feed its genuine, error-bearing
output to the RLVR post-corrector and re-evaluate against the lookup-table and SFT
baselines~\cite{ramirezorta,rigaud}. We additionally plan multi-seed runs with
variance reporting, an ablation of the KL coefficient $\beta$ and group size $G$,
and a higher-capacity policy, since the negative GRPO result at toy scale may not
hold at scale."""
    new_future = r"""Two limitations bound the present results. First, although Stage 1 uses real
Kazakh vocabulary, the Arabic-script side is produced by documented
transliteration rules, not human-written or scanned text; it captures real
morphology and harmony ambiguity but not authentic scribal variation. Second,
the OCR noise is simulated: there is no real recognizer in the loop, so the error
distribution is synthetic. Future work therefore retains a real OCR front-end:
fine-tune a small TrOCR model~\cite{trocr} on rendered Töte jazu pages, then feed
its genuine, error-bearing output to the RLVR post-corrector and re-evaluate
against the lookup-table and SFT baselines~\cite{ramirezorta,rigaud}. Group size
$G$ and sentence-level evaluation also remain to be studied."""
    text = replace_once(text, old_future, new_future, "Future-work status", changes)

    old_conclusion = r"""We presented a CPU-trainable, fully reproducible RLVR pipeline (GRPO with a
deterministic verifier and a KL-anchored reference) for post-OCR transliteration
of Kazakh Arabic script. On the synthetic Stage 0 testbed, RLVR improves a weak
supervised base from the reward signal alone; on real Kazakh data (Stage 1, five
seeds) a rule-based lookup table remains strongest and RLVR does not surpass it,
with OCR noise narrowing but not closing the gap. The contribution is an
end-to-end, verifiable scaffold and an honest map---including the negative
results---of where the work must go next (a real OCR front-end at larger scale),
rather than a premature state-of-the-art claim on a toy task."""
    new_conclusion = rf"""We presented a CPU-trainable, fully reproducible RLVR pipeline (GRPO with a
deterministic verifier and a KL-anchored reference) for post-OCR transliteration
of Kazakh Arabic script. Under {n_controlled}-seed control, GRPO does not
significantly improve its supervised base on the synthetic testbed or on real
Kazakh data, where a rule-based lookup table remains strongest under both clean
and noisy input. The contribution is an end-to-end, verifiable scaffold and an
honest map---including the negative results---of where the work must go next (a
real OCR front-end at larger scale), rather than a premature state-of-the-art
claim on a toy task."""
    text = replace_once(text, old_conclusion, new_conclusion,
                        "Conclusion result claim", changes)

    paper_path.write_text(text, encoding="utf-8")

    systems = ["lookup", "sft_light", "sft_full", "grpo"]
    labels = ["Lookup\ntable", "SFT\n(light)", "SFT\n(full)", "SFT→GRPO\n(RLVR)"]
    clean_mean = np.array([clean["systems"][name]["cer"]["mean"] for name in systems])
    clean_std = np.array([clean["systems"][name]["cer"]["std"] for name in systems])
    noisy_mean = np.array([noisy["systems"][name]["cer"]["mean"] for name in systems])
    noisy_std = np.array([noisy["systems"][name]["cer"]["std"] for name in systems])
    x = np.arange(len(systems))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.bar(x - width / 2, clean_mean, width, yerr=clean_std, capsize=3,
           color="#1f4e79", label="Clean input")
    ax.bar(x + width / 2, noisy_mean, width, yerr=noisy_std, capsize=3,
           color="#c0504d", label="Noisy input (~11.5% OCR)")
    ax.set_ylabel("Character Error Rate (CER) ↓")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, max(noisy_mean + noisy_std) * 1.06)
    ax.set_title(f"Stage 1: real Kazakh — CER by method ({n_stage1} seeds, mean ± std)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "stage1_curve.pdf", bbox_inches="tight")
    plt.close(fig)

    values_manifest = {
        "sources": [str(path.relative_to(ROOT)) for path in
                    (CONTROLLED_PATH, STAGE1_PATH, ABLATION_PATH, HOLM_PATH)],
        "controlled": {"std_ddof": controlled["std_ddof"],
                       "seeds": controlled["seeds"], "systems": controlled_systems},
        "stage1": {"std_ddof": stage1["std_ddof"],
                   "seeds": stage1["seeds"], "configuration": stage_cfg,
                   "conditions": stage1["conditions"]},
        "ablation": {"beta_values": beta_values, "degenerate": beta_degenerate,
                     "total": beta_total},
        "holm_four_stage1": holm4,
        "holm_five_reported": holm5,
    }
    (HERE / "camera_ready_values.json").write_text(
        json.dumps(values_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (HERE / "claim_changes.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"updated {paper_path}")
    print(f"wrote {HERE / 'stage1_curve.pdf'}")


if __name__ == "__main__":
    main()
