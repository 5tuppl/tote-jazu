# Revision plan for the Töte Jazu / RLVR paper

Date of Step 0 audit: 2026-08-08

Status: **blocked before T1**. The from-scratch pipeline does not reproduce the
learned-model numbers in the manuscript. Per `REVIEWS_AND_CODEX_TASKS.md`, no
revision task T1–T9 should begin until the discrepancy described below is
resolved and an authoritative reproducible baseline is chosen.

## Step 0 scope and worktree protection

This audit only mapped the repository, exercised the existing pipeline in an
isolated copy under `/tmp`, and created this plan. No existing repository file
was intentionally modified. The worktree already contained user modifications
and untracked training artifacts before the audit; they must be preserved.

In particular, `run_all.sh` overwrites checkpoints and result files and removes
GRPO state files. It was therefore run against a copy rather than at the
repository root.

## Repository map

### Manuscript and build products

- `paper/paper.tex`: the authoritative manuscript source, in LaTeX using the
  `IEEEtran` conference class. It is a single-file manuscript; it does not use
  `\input` or `\include` for generated tables.
- `paper/paper.pdf`: checked-in compiled manuscript.
- `paper/curve.pdf`: figure included by `paper/paper.tex`.
- `paper/stage1_curve.pdf`: checked-in Stage 1 figure, not referenced by the
  current manuscript.
- `results/curve.pdf` and `results/stage1_curve.pdf`: duplicate result-side
  copies of the figures.

The current paper table and prose contain literal numeric values. The LaTeX
source does not read a generated results file, so consistency currently depends
on manual transcription.

### Primary controlled-testbed pipeline (the pipeline used by the manuscript)

- `run_all.sh`: declared one-command reproduction entry point for the current
  manuscript. It runs the four systems, consolidates metrics, makes the curve,
  and invokes `pdflatex` twice.
- `src/tote_grpo.py`: synthetic 420-word corpus and many-to-one cipher; vocabulary;
  GRU encoder-decoder with attention; CER, exact match, and reward; SFT; GRPO;
  and deterministic train/test splitting.
- `src/driver.py`: trains SFT-light (900 steps) and SFT-full (2,500 steps). It
  also contains non-default monolithic GRPO and pure-RL phases.
- `src/lut_baseline.py`: deterministic inverse lookup-table evaluation.
- `src/grpo_chunk.py`: the path actually used by `run_all.sh` for 1,500 GRPO
  steps in five resumable chunks of 300.
- `src/consolidate.py`: reads root-level `m_*.json` files and writes
  `results/results.json`.
- `src/make_figure.py`: reads the root-level GRPO curve and baseline metrics,
  then writes `paper/curve.pdf` and `results/curve.pdf`.

There is no test suite. There is also no command that validates the manuscript's
literal table values against `results/results.json`.

### Stage 1 and supporting experiments

- `download_words.sh`: downloads the Hermit Dave/FrequencyWords Kazakh list and
  writes `kk_words.txt` at the repository root.
- `src/transliterate_tote.py`: rule-based Cyrillic-to-Töte-Jazu converter.
- `src/validate_transliteration.py`: optional manual cross-check against an
  external converter; it creates a review CSV if no reference TSV is supplied.
- `src/stage1_build.py`: filters the word list, keeps the first 900 eligible
  unique types, transliterates them, and writes `pairs.tsv` at the current
  working directory.
- `src/stage1_noise.py`: applies a seeded 12% synthetic character corruption
  channel and writes `noisy_pairs.tsv`.
- `src/stage1_pipeline.py`: single-seed lookup/SFT/GRPO driver for clean and
  noisy Stage 1 pairs.
- `run_stage1.sh`: Stage 1 shell driver.
- `src/multiseed.py` and `multiseed.py`: identical resumable five-seed Stage 1
  drivers. Their configuration differs from `src/stage1_pipeline.py`.
- `src/scrape_tote_text.py`: unconfigured authentic-text scraper scaffold;
  `SOURCE_URLS` is empty, so it is not presently a data producer.
- `notebooks/stage2_trocr_rlvr.ipynb`: Colab/T4 prototype for rendering and
  fine-tuning TrOCR. It explicitly requires a GPU and is therefore not an
  acceptable execution path under this revision's CPU-only rule.

### Configurations

No `configs/` directory or standalone resolved configuration exists. Parameters
are hard-coded in `src/tote_grpo.py`, `src/driver.py`, `src/grpo_chunk.py`,
`src/stage1_pipeline.py`, and `src/multiseed.py`; Stage 1 selects only `PAIRS`
and `TAG` through environment variables.

There are conflicting definitions of “current Stage 1 configuration”:

- `src/stage1_pipeline.py`: SFT-light 1,200 steps, SFT-full 3,000, GRPO 1,500,
  fixed training RNG seed 0, and the default split seed 3.
- `src/multiseed.py`: SFT-light 900, SFT-full 2,500, GRPO 600, seeds 0–4, with
  the split seed varied with the run seed.

This must be resolved before T1 so an ablation cannot silently mix regimes.

### Datasets

- Controlled testbed: generated in memory by `make_corpus()` in
  `src/tote_grpo.py`; there is no checked-in raw dataset. It has 420 types and a
  deterministic 336/84 split.
- `data/kk_words.txt`: 3,128 unique word-list entries from the stated
  FrequencyWords source (the file has 3,127 newline characters because its last
  line has no trailing newline). Under the current Stage 1 filter, 2,815 unique
  types are eligible, but only the first 900 are used.
- `data/pairs.tsv`: 900 rule-converted clean Töte-Jazu/Cyrillic word pairs.
- `data/noisy_pairs.tsv`: the corresponding 900 pairs with simulated input
  corruption.

There is no sentence corpus, scanned Töte Jazu material, rendered OCR dataset,
or manually aligned real OCR output in the repository. `run_stage1.sh` expects
root-level data and begins with a network download; it does not consume the
checked-in `data/*.tsv` files directly. This is a clean-checkout reproducibility
gap.

### Results and checkpoints

- `results/results.json`: declared authoritative controlled-testbed results.
- `results/metrics/m_*.json`: checked-in raw controlled-testbed phase metrics.
- `results/grpo_curve.json`: checked-in controlled-testbed learning curve.
- `results/stage1_results.json`: assembled single-seed clean/noisy Stage 1
  results. No script in the repository currently creates this aggregate file.
- `results/metrics/s1*.json`, `results/s1_grpo_curve.json`, and
  `results/s1n_grpo_curve.json`: raw Stage 1 metrics and curves.
- `src/ms_runs/multiseed_state.json`: five-seed Stage 1 result state; the
  corresponding checkpoints are under `src/ms_runs/`.
- `checkpoints/`: checked-in controlled, clean Stage 1, and noisy Stage 1 model
  checkpoints.

Several root-level `m_*.json`, `*.pt`, and GRPO state/curve files were already
present as untracked outputs of a later local run. The tracked
`results/results.json`, `results/grpo_curve.json`, and curve PDFs were also
already modified. These are evidence of the discrepancy and must not be
overwritten or deleted.

## Numeric provenance in the current manuscript

| Manuscript value | Producer and data flow |
|---|---|
| Corpus 420; train/test 336/84 | `src/tote_grpo.py::make_corpus` and `split`; repeated as literals by `src/consolidate.py` and manually in `paper/paper.tex` |
| Source/target vocabularies 29/40; five homograph pairs | `Vocab` and `HOMOGRAPHS` in `src/tote_grpo.py`; repeated as literals by `src/consolidate.py` and manually in the paper |
| Lookup exact 0.143, CER 0.297 | `src/lut_baseline.py` → `m_lut.json` → `src/consolidate.py` → `results/results.json` → manual LaTeX transcription |
| SFT-light exact 0.036, CER 0.605 | `src/driver.py sft_light` → `m_sft_light.json` → `src/consolidate.py` → `results/results.json` → manual LaTeX transcription |
| SFT→GRPO exact 0.131, CER 0.418 | five calls to `src/grpo_chunk.py 300` → `m_grpo_final.json` → `src/consolidate.py` → `results/results.json` → manual LaTeX transcription |
| SFT-full exact 0.286, CER 0.277 | `src/driver.py sft_full` → `m_sft_full.json` → `src/consolidate.py` → `results/results.json` → manual LaTeX transcription |
| 31% relative CER reduction | manually derived from the unrounded checked-in values `(0.6051587302 - 0.4175453515) / 0.6051587302`; no script currently emits or checks this claim |
| GRPO curve in Fig. 1 | `src/grpo_chunk.py` → `grpo_curve.json`; `src/make_figure.py` → `paper/curve.pdf` |
| G=6, beta=0.04, temperature 1.1→0.6, reward formula | hard-coded in `src/tote_grpo.py` and/or `src/grpo_chunk.py`, then repeated in `src/consolidate.py` and the manuscript |

`src/consolidate.py` hard-codes the paper-era SFT-light base metrics under
`grpo.base_pre_grpo_full_test` instead of reading the newly generated
`m_sft_light.json`. Consequently, a new `results/results.json` can be internally
inconsistent even when consolidation succeeds.

## Current build procedure

The documented command is:

```text
bash run_all.sh
```

It uses the ambient `python3` rather than an explicitly created virtual
environment, runs Matplotlib to regenerate the curve, and invokes `pdflatex`
twice from `paper/`. It does not use `latexmk`. Python requirements are listed
in `requirements.txt` (`torch==2.12.1`, `matplotlib==3.10.8`), but Python itself
and transitive dependencies are not locked. The checked-in `.venv` has `pip`
but no PyTorch installation.

On this machine, `pdflatex` is installed but `IEEEtran.cls` is not. The numeric
and figure phases run, then the paper phase exits nonzero with:

```text
LaTeX Error: File `IEEEtran.cls' not found.
```

The system has Tesseract 5.3.4 and suitable Arabic fonts, but only `eng` and
`osd` traineddata; Arabic/Persian OCR traineddata must be added before T3.

## Reproduction audit and stop condition

### Evaluation of checked-in checkpoints

Loading the three controlled-testbed checkpoints from `checkpoints/` and
evaluating them with the current source reproduces the checked-in paper-era
metrics exactly:

| Method | Exact match | CER |
|---|---:|---:|
| SFT-light checkpoint | 0.0357142857 | 0.6051587302 |
| GRPO checkpoint | 0.1309523810 | 0.4175453515 |
| SFT-full checkpoint | 0.2857142857 | 0.2765589569 |

This shows that metric evaluation and manual transcription agree with the saved
models. It does **not** establish from-scratch training reproducibility.

### From-scratch `run_all.sh` result

The complete current pipeline was run in an isolated copy on an Intel i5-10300H
CPU with Python 3.12.3, PyTorch 2.11.0, and Matplotlib 3.10.8. Its generated raw
JSON files are byte-for-byte identical to the untracked root-level metrics that
predated this audit.

| Method | Paper exact | Fresh exact | Paper CER | Fresh CER | Reproduced? |
|---|---:|---:|---:|---:|---|
| Lookup table | 0.143 | 0.143 | 0.297 | 0.297 | Yes |
| SFT-light | 0.036 | 0.095 | 0.605 | 0.415 | No |
| SFT→GRPO | 0.131 | 0.107 | 0.418 | 0.456 | No |
| SFT-full | 0.286 | 0.238 | 0.277 | 0.292 | No |

Most importantly, the fresh run reverses the central learned-model claim: GRPO
worsens CER from 0.4146400227 to 0.4564200680 (about 10.1% relative), rather than
improving it from 0.6051587302 to 0.4175453515.

The declared pinned environment was then installed in the isolated copy. With
PyTorch 2.12.1 and Matplotlib 3.10.8, the first learned phase again produced
SFT-light exact 0.0952380952 and CER 0.4146400227. Because this already fails the
paper value, the remaining expensive pinned phases were not rerun. The failure
therefore cannot be explained solely by the difference between local PyTorch
2.11.0 and the declared PyTorch 2.12.1.

The lookup result is deterministic and stable; learned training is seeded but
does not reproduce the models checked into the same repository revision. The
original producing environment and/or source state is not sufficiently captured.
This is the required Step 0 stop condition.

## Mandatory baseline-repair gate before T1

Do not change manuscript claims or start new experiments until all of the
following are complete:

1. Determine whether the checked-in checkpoints came from an older unrecorded
   source/dependency state. Record Python, PyTorch build, CPU thread settings,
   and all training hyperparameters in `results/reproduction_audit.json`.
2. Make initialization/training determinism explicit in `src/tote_grpo.py` and
   the drivers, including deterministic-algorithm and thread settings where
   supported; add a small repeat-run regression check under `tests/`.
3. Choose the authoritative baseline honestly. If the historical environment
   cannot be reconstructed, rerun and replace manuscript claims with results
   from the newly pinned reproducible pipeline; do not preserve the favorable
   31% claim merely because saved checkpoints reproduce it.
4. Remove hard-coded metrics from `src/consolidate.py` and generate a LaTeX
   results fragment so the manuscript cannot silently disagree with JSON.
5. Add the missing LaTeX system dependency or a repository-supported container
   definition, then prove the full build exits successfully.

Likely paths for this gate are `configs/controlled.json`,
`results/reproduction_audit.json`, `tests/test_reproducibility.py`,
`src/tote_grpo.py`, `src/driver.py`, `src/grpo_chunk.py`, `src/consolidate.py`,
`paper/generated_results.tex`, `run_all.sh`, and `requirements.txt`. These are
planned paths only; none was created or edited during Step 0.

## Concrete T1–T9 implementation plan

All outputs will retain per-item predictions and resolved configurations so
every manuscript number can be traced to raw evidence. Existing results will
not be overwritten; before any future run, intended paths will be checked for
collisions and a new run identifier will be used for intermediate artifacts.

### T1 — GRPO group-size and KL ablations

- Establish `configs/stage1.json` as the single resolved Stage 1 default after
  reconciling the 1,200/3,000/1,500 and 900/2,500/600 regimes.
- Add `experiments/ablations.py` to run seeds 0–4 with explicit `--seed`, resume
  safely, and write per-run resolved configs and predictions.
- Prefer the requested full grid only after timing one cell; otherwise use the
  documented one-dimensional sweeps through the fixed default to stay within
  four CPU hours.
- Write `results/ablation_G.csv`, `results/ablation_beta.csv`, and raw run
  details under `results/runs/ablations/`.
- Add `analysis/plot_ablations.py` to produce
  `figures/ablation_G.pdf` and `figures/ablation_beta.pdf` with mean and 95% CI.
- Update only the relevant Experimental Setup, Results, and Discussion passages
  in `paper/paper.tex`; report degeneracy and failure to beat the lookup table
  plainly if observed.

### T2 — Sentence-level evaluation

- Add a provenance-checked Kazakh sentence source at
  `data/kk_sentences.txt` plus source/license details in `data/PROVENANCE.md`.
  The repository currently has no sentences; randomly concatenated word-list
  items will not be described as natural contextual data.
- Add `src/stage1_sentences.py` to perform deterministic sentence segmentation,
  preserve punctuation/spaces, convert targets to Töte Jazu, split without
  leakage, and document any maximum-length truncation.
- Add `configs/sentence.json` and `experiments/sentence_eval.py` for lookup, SFT,
  and GRPO under matched seeds/configuration.
- Write `data/sentence_pairs.tsv`, `results/sentence_level.csv`, raw predictions
  under `results/runs/sentences/`, and a generated LaTeX table fragment under
  `paper/generated/`.
- Update `paper/paper.tex` with side-by-side word/sentence CER, WER, and exact
  match, and explicitly answer whether the RL advantage changes with length.

### T3 — Rendered/degraded text through a real OCR engine

- Use CPU Tesseract rather than the GPU-only TrOCR notebook. Obtain and pin an
  official Arabic or Persian traineddata file, recording its version and source
  in `data/PROVENANCE.md`; do not call this genuinely scanned material.
- Add `configs/ocr_rendered.json` and `experiments/rendered_ocr.py` for seeded
  font selection, blur, JPEG compression, rotation, salt-and-pepper noise, and
  low-DPI rendering. Use the installed Noto Arabic fonts and log exact font files.
- Store OCR text and item-level predictions in
  `results/runs/rendered_ocr/`; avoid committing a large image cache unless
  needed for auditability, since images can be regenerated deterministically.
- Add `analysis/ocr_confusions.py` to emit
  `results/ocr_confusions.csv`, `results/ocr_channel_comparison.json`, and
  `figures/ocr_confusion.pdf`, including a declared mismatch statistic and
  top-k confusion overlap against the synthetic channel.
- Add `experiments/ocr_postcorrection.py` and
  `results/rendered_ocr_systems.csv` for lookup, SFT, and GRPO on identical OCR
  outputs, then update the corresponding experimental condition and limitations
  text in `paper/paper.tex`.
- Tier 2 is presently unavailable because no genuine scanned Töte Jazu material
  exists in the repository.

### T4 — Statistical significance

- Make every experiment retain aligned item-level errors and seed identifiers.
- Add `analysis/significance.py` for 10,000 paired item bootstrap resamples,
  seed-level Wilcoxon signed-rank comparisons, Holm–Bonferroni correction,
  effect sizes, and 95% confidence intervals.
- Write `results/significance.csv` and a machine-readable
  `results/significance.json`; add unit tests using small fixed examples under
  `tests/test_significance.py`.
- Generate significance-aware LaTeX tables under `paper/generated/` and update
  `paper/paper.tex` with mean ± standard deviation, markers, and precise notes.
  Explicitly state nonsignificant comparisons.

### T5 — Dataset scale and learning curves

- Expand Stage 1 from the arbitrary first 900 entries toward all 2,815 currently
  eligible unique types, subject to provenance and leakage checks. Preserve the
  original 900-item condition as a named compatibility condition.
- Add `analysis/corpus_stats.py` to write `results/corpus_stats.csv` with token
  count, type count, character inventory, split sizes, and provenance fields.
- Add `experiments/learning_curve.py` using nested 25/50/75/100% training subsets
  and seeds 0–4 for SFT and GRPO; write `results/learning_curve.csv` plus raw
  resolved runs under `results/runs/learning_curve/`.
- Add `analysis/plot_learning_curve.py` to create
  `figures/learning_curve.pdf` and update the corpus-statistics table,
  learning-curve result, and scarcity discussion in `paper/paper.tex`.

### T6 — Reproducibility and experimental configuration

- Centralize controlled, Stage 1, sentence, OCR, ablation, and learning-curve
  settings under `configs/*.json`; make all drivers save their resolved config,
  seed, environment versions, wall-clock time, and command next to results.
- Refactor `src/tote_grpo.py`, `src/driver.py`, `src/grpo_chunk.py`,
  `src/stage1_pipeline.py`, and `src/multiseed.py` to consume those configs.
  Remove the duplicate root `multiseed.py` only after explicit author approval,
  because deletion is not implied by this plan.
- Update `requirements.txt` to a tested CPU installation strategy with complete
  required packages and add a lock file if the tooling supports one.
- Update `run_all.sh` and `README.md` so one non-destructive command regenerates
  all tables/figures in a fresh output directory and builds the paper. Add a
  manifest comparison that fails when generated metrics and LaTeX differ.
- Validate in a fresh temporary virtual environment and record the environment
  in `results/reproduction_manifest.json`.
- Add a Reproducibility subsection to `paper/paper.tex` covering architecture,
  optimization, decoding, seeds, hardware, and wall-clock totals.

### T7 — Related work

- Search and verify only real publications against primary bibliographic pages,
  DOI records, or arXiv records during T7.
- Add every accepted citation and its verification URL to `NEW_REFERENCES.md`.
- Expand only the Related Work section and bibliography in `paper/paper.tex`,
  organized around post-OCR correction, Arabic/Perso-Arabic OCR and
  transliteration, Kazakh script conversion, and RLVR/GRPO beyond mathematics.
- Add a comparison table with task, script, data regime, supervision, verifier,
  and metric, ending with a precise gap statement. Do not add an unverified
  reference.

### T8 — Limitations, practical implications, and future work

- Update `paper/paper.tex` after T1–T5 results are frozen, referencing the actual
  sentence and OCR mismatch findings rather than anticipated outcomes.
- Cover simulated-versus-real OCR distribution, word-versus-sentence context,
  GRU capacity, CPU search limits, corpus size, and single-language scope.
- Add practical pipeline guidance and plainly retain the lookup table as the
  correct engineering choice wherever results support it.
- Add specific future work on a transformer policy, a genuine scanned corpus,
  verifier variants, and joint OCR/correction training without implying those
  experiments were completed.

### T9 — English-language pass

- Copy-edit `paper/paper.tex` only after all numeric text is generated and
  frozen. Preserve negative findings and every substantive hedge.
- Standardize “Töte Jazu,” “post-OCR,” “lookup table,” and “edit-distance reward”
  across manuscript text, table/figure captions, and generated fragments.
- Create `LANGUAGE_EDITS.md` with each non-trivial before → after change.
- Rebuild the PDF and run a final check that no number in the manuscript lacks a
  raw result and producing command.

## Planned execution order after the gate is cleared

1. Baseline repair and T6 configuration/reproduction foundations.
2. T1 ablations, then T2 sentence evaluation and T3 rendered real-OCR condition.
3. T5 scale/learning curves, with T4 significance applied uniformly once all
   item-level outputs exist.
4. T7 related work, T8 limitations/discussion, and T9 copy-edit.
5. Fresh-environment one-command build and numeric provenance audit.

This ordering keeps expensive experiments on one consistent pipeline and
prevents manuscript work from being based on superseded numbers.
