# Numeric claim audit for `paper/paper-6-2.pdf`

This report compares the submitted four-page PDF with:

- `results/runs/controlled_multiseed/summary_10seed.json`
- `results/runs/stage1_multiseed/summary_10seed.json`

Repeated statements of the same result in the abstract, a table, and the surrounding prose are consolidated into one row, with every location named. Bibliographic years, volume/page numbers, citation numbers, equation numbers, and section numbers are not treated as scientific numeric claims.

For result rows, **delta means fresh ten-seed mean minus submitted value**. Fresh values are mean ± sample standard deviation (`ddof=1`). The controlled comparison uses all ten seeds, including the declared degenerate GRPO seed 1; excluding that seed does not restore the submitted improvement direction (GRPO CER 0.4759 versus SFT-light 0.4723).

## Bottom line

- **REVERSES:** The submitted controlled-testbed claim that GRPO improves SFT-light reverses. Submitted CER changes `0.605 → 0.418` (31% relative improvement); the ten-seed result changes `0.4632 → 0.5283` (14.1% relative worsening). Exact match likewise changes from a submitted improvement (`0.036 → 0.131`) to a ten-seed decline (`0.1083 → 0.0762`).
- **REVERSES:** In Stage 1 noisy exact match, the submitted ranking is lookup `0.287` above SFT-full `0.256`; the ten-seed ranking is SFT-full `0.2994` above lookup `0.2833`. Their one-standard-deviation intervals still overlap.
- Stage 1 CER rankings survive: lookup remains best and GRPO remains worst under both clean and noisy input.
- **UNSUPPORTED/DOES NOT SURVIVE:** The submission says GRPO is the most variable in both Stage 1 regimes. In clean input, SFT-light has the largest submitted and fresh standard deviation; GRPO is most variable only under noisy input.
- **LOSES SIGNIFICANCE:** The ten-seed clean Stage 1 lookup-versus-SFT-full CER test has raw exact `p=0.048828125`, but Holm-adjusted `p=0.439453125` over the full persisted family.
- The only exact Wilcoxon result that remains significant after full-family Holm correction is noisy Stage 1 lookup versus SFT-full CER (`p_adj=0.01953125`), favoring lookup.

## Controlled-testbed result claims

| PDF location | Numeric claim | Submitted | Ten-seed counterpart | Delta | Direction/status |
|---|---|---:|---:|---:|---|
| Table I | Lookup exact match | 0.143 | 0.1452 ± 0.0274 | +0.0022 | Survives: lookup remains above GRPO, below SFT-full. |
| Abstract; Table I; §V | Lookup CER | 0.297 | 0.3108 ± 0.0149 | +0.0138 | Survives: lookup remains better than GRPO but worse than SFT-full. |
| Table I; §V | SFT-light exact match | 0.036 | 0.1083 ± 0.0213 | +0.0723 | **REVERSES associated comparison:** SFT-light is now above GRPO exact match. |
| Abstract; Table I; §V | SFT-light CER | 0.605 | 0.4632 ± 0.0644 | −0.1418 | **REVERSES associated comparison:** SFT-light is now better than GRPO CER. |
| Table I; §V | SFT→GRPO exact match | 0.131 | 0.0762 ± 0.0480 | −0.0548 | **REVERSES:** GRPO no longer improves exact match over SFT-light. |
| Abstract; Table I; §V | SFT→GRPO CER | 0.418 | 0.5283 ± 0.1797 | +0.1103 | **REVERSES:** GRPO no longer improves CER over SFT-light. |
| Table I | SFT-full exact match | 0.286 | 0.2286 ± 0.0807 | −0.0574 | Survives: SFT-full remains best in exact match. |
| Abstract; Table I; §V | SFT-full CER | 0.277 | 0.2927 ± 0.0689 | +0.0157 | Survives: SFT-full remains best in mean CER. |
| Abstract; §V | SFT-light→GRPO CER change | −0.187; 31% relative improvement | +0.0652; 14.1% relative worsening | +0.2522 in absolute change | **REVERSES.** Exact Wilcoxon `p=0.431640625`, Holm `p_adj=1`. |
| §V | SFT-light→GRPO exact-match change | +0.095 | −0.0321 | −0.1271 | **REVERSES.** |

The submitted controlled ranking was SFT-full < lookup < GRPO < SFT-light in CER. The ten-seed ranking is SFT-full < lookup < SFT-light < GRPO. Thus the relative ordering of SFT-light and GRPO reverses.

## Stage 1 Table II result claims

The submitted table is a five-seed run using SFT-light 900, SFT-full 2500, and GRPO 600 steps. The fresh summary is a ten-seed run using 1200, 3000, and 1500 steps respectively. Deltas therefore reflect both more seeds and a changed training budget.

| PDF location | Method/condition/metric | Submitted 5-seed | Fresh 10-seed | Δ mean | Direction/status |
|---|---|---:|---:|---:|---|
| Abstract; Table II; §VI | Lookup, clean exact | 0.632 ± 0.033 | 0.6228 ± 0.0359 | −0.0092 | Rank survives: best clean exact. |
| Abstract; Table II; §VI | Lookup, clean CER | 0.110 ± 0.012 | 0.1090 ± 0.0127 | −0.0010 | Rank survives: best clean CER. |
| Table II; §VI | Lookup, noisy exact | 0.287 ± 0.026 | 0.2833 ± 0.0208 | −0.0037 | **REVERSES ranking:** now below SFT-full exact. |
| Table II; §VI | Lookup, noisy CER | 0.222 ± 0.010 | 0.2185 ± 0.0111 | −0.0035 | Rank survives: best noisy CER. |
| Table II | SFT-light, clean exact | 0.347 ± 0.045 | 0.4078 ± 0.0638 | +0.0608 | Rank survives: third. |
| Table II | SFT-light, clean CER | 0.262 ± 0.049 | 0.2217 ± 0.0487 | −0.0403 | Rank survives: third. |
| Table II | SFT-light, noisy exact | 0.152 ± 0.016 | 0.1794 ± 0.0240 | +0.0274 | Rank survives: third. |
| Table II | SFT-light, noisy CER | 0.383 ± 0.029 | 0.3630 ± 0.0326 | −0.0200 | Rank survives: third. |
| Table II | SFT-full, clean exact | 0.520 ± 0.079 | 0.5678 ± 0.1059 | +0.0478 | Rank survives: second. |
| Table II | SFT-full, clean CER | 0.144 ± 0.031 | 0.1462 ± 0.0448 | +0.0022 | Rank survives: second. |
| Table II; §VI | SFT-full, noisy exact | 0.256 ± 0.031 | 0.2994 ± 0.0215 | +0.0434 | **REVERSES ranking:** now above lookup exact. |
| Table II | SFT-full, noisy CER | 0.302 ± 0.015 | 0.2787 ± 0.0178 | −0.0233 | Rank survives: second. |
| Table II; §VI | SFT→GRPO, clean exact | 0.261 ± 0.061 | 0.2928 ± 0.0663 | +0.0318 | Rank survives: worst clean exact. |
| Table II; §VI | SFT→GRPO, clean CER | 0.266 ± 0.043 | 0.2487 ± 0.0341 | −0.0173 | Rank survives: worst clean CER. |
| Table II; §VI | SFT→GRPO, noisy exact | 0.103 ± 0.031 | 0.1033 ± 0.0500 | +0.0003 | Rank survives: worst noisy exact. |
| Table II; §VI | SFT→GRPO, noisy CER | 0.412 ± 0.040 | 0.4439 ± 0.1991 | +0.0319 | Rank survives: worst noisy CER; fresh variance is much larger because seed 9 is degenerate. |

## Derived and comparative Stage 1 claims

| PDF location | Numeric claim | Submitted | Ten-seed counterpart | Delta | Direction/status |
|---|---|---:|---:|---:|---|
| Abstract; Table II; Fig. 2; §VI | Number of seeds | 5 | 10 | +5 | Updated sampling basis; not a performance direction. |
| Table II | Test examples per seed | n=180 | Not present in fresh summary | — | **Not re-run / not independently recorded.** |
| Table II; Fig. 2; §VI | Simulated OCR corruption | ~11.5% | Not recorded in fresh summary | — | **Not re-run / not independently recorded.** |
| §VI | Lookup exact-match loss under noise | 0.632→0.287, −54.6% | 0.6228→0.2833, −54.5% | +0.1 percentage point | Survives: loss remains more than half. |
| §VI | Lookup CER under noise | 0.110→0.222, 2.018× | 0.1090→0.2185, 2.003× | −0.015× | Survives: CER still approximately doubles. |
| §VI | Noisy exact SFT-full minus lookup | −0.031 | +0.0161 | +0.0471 | **REVERSES:** SFT-full mean now exceeds lookup. |
| §VI | One-standard-deviation overlap, noisy exact | Yes: lookup [0.261,0.313], full [0.225,0.287] | Yes: lookup [0.2625,0.3041], full [0.2779,0.3210] | — | Survives despite the mean-rank reversal. |
| Table II; §VI | Clean GRPO minus SFT-light CER | +0.004 | +0.0271 | +0.0231 | Survives: GRPO is worse, by a larger mean margin. |
| Table II; §VI | Noisy GRPO minus SFT-light CER | +0.029 | +0.0808 | +0.0518 | Survives: GRPO is worse, by a larger mean margin. |
| §VI | SFT-full seeds beating lookup on clean CER | 1 of 5 | 3 of 10 | +2 seeds; +10 percentage points | Some-seed direction survives; lookup still wins in mean. |
| Abstract; Fig. 2; §VI | GRPO is weakest in both CER conditions | Worst mean in both | Worst mean in both | — | Survives. |
| Abstract; Fig. 2; §VI | GRPO is most variable on clean CER | GRPO SD 0.043; SFT-light SD 0.049 | GRPO SD 0.0341; SFT-light SD 0.0487 | — | **DOES NOT SURVIVE and is contradicted by submitted Table II itself.** |
| Abstract; Fig. 2; §VI | GRPO is most variable on noisy CER | GRPO SD 0.040, largest | GRPO SD 0.1991, largest | +0.1591 SD | Survives. |
| Abstract; Fig. 2; §VI | Lookup has best mean CER in both conditions | Clean/noisy 0.110/0.222 | Clean/noisy 0.1090/0.2185 | −0.0010/−0.0035 | Descriptive direction survives. Clean lookup-vs-full significance does not survive Holm; noisy does. |

## Configuration, corpus, and external numeric claims

These are numeric statements in the PDF but are not performance results in the specified ten-seed summaries. They are marked **not re-run** rather than inferred from other files, except where the Stage 1 summary explicitly records a changed configuration.

| PDF location | Numeric claim | Submitted | Fresh counterpart | Delta/status |
|---|---|---:|---:|---|
| §I | Kazakh written in three scripts over the last century | 3; one century | Not in summaries | **Not re-run.** |
| §II | Prior Kazakh handwriting CER | 11.15% | External literature result | **Not re-run.** |
| §II | ICDAR post-OCR task covered nine languages | 9 | External literature result | **Not re-run.** |
| §III-A | Intended pipeline has three stages; stages 1–2 are future and stage 3 is isolated | 3; 1–2; 3 | Not in summaries | **Not re-run.** |
| §III-B | Policy dimensions | embedding 64; hidden 128 | Not in summaries | **Not re-run.** |
| §III-C | GRPO group size | G=6 | Not in summaries | **Not re-run.** |
| §III-C, Eq. 1 | Exact-match reward bonus | 0.5 | Not in summaries | **Not re-run.** |
| §III-C, Eq. 2 | KL coefficient | β=0.04 | Stage 1 fresh configuration β=0.04; controlled summary does not record it | Stage 1 unchanged; controlled **not recorded**. |
| §III-C | Sampling temperature | 1.1→0.6 | Not in summaries | **Not re-run.** |
| §IV-A | Collapsed letter pairs in synthetic cipher | 5 | Not in controlled summary | **Not re-run.** |
| §IV-A | Controlled corpus size | 420 words | Not in controlled summary | **Not re-run.** |
| §IV-A | Controlled train/test split | 336/84 | Not in controlled summary | **Not re-run.** |
| §IV-A | Controlled source/target vocabulary sizes | 29/40 symbols | Not in controlled summary | **Not re-run.** |
| §IV-B | Number of compared systems | 4 | Four systems are present in summary | No change. |
| §IV-B; Table I | Controlled SFT-light steps | 900 | Not in controlled summary | **Not re-run / not recorded.** |
| §IV-B; Fig. 1 | Controlled GRPO steps | 1500 | Not in controlled summary | **Not re-run / not recorded.** |
| §IV-B; Table I | Controlled SFT-full steps | 2500 | Not in controlled summary | **Not re-run / not recorded.** |
| §IV-B; Fig. 1 | Monitoring subset | n=30 | Not in controlled summary | **Not re-run / not recorded.** |
| §IV-B; Table I | Controlled final test set | n=84 | Not in controlled summary | **Not re-run / not recorded.** |
| §VI | Stage 1 corpus size | 900 words | Not in Stage 1 summary | **Not re-run / not independently recorded.** |
| §VI | y/i majority reading | 57% | Not in Stage 1 summary | **Not re-run.** |
| §VI | Front-harmony words | 44% | Not in Stage 1 summary | **Not re-run.** |
| Table II | Stage 1 SFT-light steps | 900 | 1200 | +300; configuration changed. |
| Table II | Stage 1 SFT-full steps | 2500 | 3000 | +500; configuration changed. |
| Table II | Stage 1 GRPO steps | 600 | 1500 | +900; configuration changed. |

## Holm–Bonferroni correction over all persisted exact Wilcoxon tests

The family contains all ten exact Wilcoxon tests found under `results/`, including the superseded five-seed Stage 1 tests and the controlled lookup/SFT-full ablation test. Holm-adjusted values are monotone, capped at 1, and use family size 10.

| Source/test | Raw exact p | Holm-adjusted p | Significant at 0.05? | Status |
|---|---:|---:|---|---|
| Stage 1 10-seed, noisy SFT-full minus lookup CER | 0.001953125 | 0.019531250 | Yes | Survives correction; positive delta favors lookup. |
| Stage 1 10-seed, clean SFT-full minus lookup CER | 0.048828125 | 0.439453125 | No | **LOSES SIGNIFICANCE.** Mean still favors lookup. |
| Stage 1 5-seed, noisy SFT-full minus lookup CER | 0.062500000 | 0.500000000 | No | Not significant. |
| Stage 1 10-seed, clean GRPO minus SFT-light CER | 0.130859375 | 0.916015625 | No | Not significant; mean favors SFT-light. |
| Stage 1 10-seed, noisy GRPO minus SFT-light CER | 0.275390625 | 1.000000000 | No | Not significant; mean favors SFT-light. |
| Stage 1 5-seed, clean GRPO minus SFT-light CER | 0.312500000 | 1.000000000 | No | Not significant. |
| Controlled 10-seed lookup-vs-SFT-full ablation CER | 0.322265625 | 1.000000000 | No | Not significant; mean favors SFT-full. |
| Controlled 10-seed GRPO minus SFT-light CER | 0.431640625 | 1.000000000 | No | Not significant; mean favors SFT-light. |
| Stage 1 5-seed, clean SFT-full minus lookup CER | 0.437500000 | 1.000000000 | No | Not significant. |
| Stage 1 5-seed, noisy GRPO minus SFT-light CER | 0.625000000 | 1.000000000 | No | Not significant. |

## Claims requiring explicit flags

1. **REVERSES:** controlled GRPO CER improvement over SFT-light.
2. **REVERSES:** controlled GRPO exact-match improvement over SFT-light.
3. **REVERSES:** Stage 1 noisy exact-match ordering of lookup and SFT-full.
4. **DOES NOT SURVIVE:** GRPO being the most variable clean Stage 1 system; both the submitted table and fresh data identify SFT-light as more variable.
5. **LOSES SIGNIFICANCE:** fresh clean Stage 1 lookup-versus-SFT-full CER after full-family Holm correction.

