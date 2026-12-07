# CCM Project — de Cothi v1 replication

A reproducible Python port of the human navigation analyses in de Cothi et al. (2022), *Predictive maps in rats and humans for spatial navigation*. The original data and MATLAB source are preserved without byte changes.

**Current result:** data, A*/EPL, and all three likelihood replications pass. A separate **Phase 3.5** now reproduces the original human-conditioned SR behavioral simulator and compares it with archived simulations. Base SR parameter recovery remains **FAIL** under its tested softmax/TD(0) protocol. Phase 05 now extends that original behavior protocol with decay in both simulated and human-history memory. Its new 2,250,000-trial experiment replaces the earlier Phase 05 results; every one of its 450,000 delta=0 paths exactly matches Phase 3.5.

**New Phase 04.5:** jointly estimating alpha, gamma and softmax inverse temperature beta improves held-out human choice prediction for all 18 participants. Its 450-dataset recovery experiment is **PARTIAL**: 26/45 parameter cells pass, with weak recovery retained at generating beta=1. This independent likelihood-model extension does not replace the published parameters or the Phase 05 behavior protocol.

**Phase 06:** [one interpretable hybrid](phase_06_behavior/README.md) now retains only the validation-selected hybrid checkpoint. It evaluates next-action accuracy, whole-path agreement and behavior evolution; all figures are PNG. Earlier phase results are preserved.

**Phase 07:** [Cognitive constraints](phase_07_cognitive_constraints/README.md) compares **Pure SR** with the **no-layout Hybrid** refitted to healthy-human behavior. Both reuse Phase 6 participant α/γ/β, tasks, seeds, and constraint settings. The Hybrid excludes full-layout distances and unobserved neighbor geometry, while retaining known position/goal, an informative SR prior, and its own histories. Its baseline results are **79.10% autonomous success**, **27.36% revisits**, and **82.66% conditional human-action accuracy**; these are different measures. Constraint sweeps, recovery, joint settings, and route figures keep each model's policy fixed. Phase 6 is unchanged. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/run.py --model both`; `--model pure_sr` and `--model hybrid` run one model.

The eight-setting joint study runs with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/explore.py`. Hybrid success is 38.15% with ε=.35 and 40.29% with δ=.5, k=4, ε=.35 together; more constraints do not uniformly worsen behavior. Reduced layout information is a TBI-motivated hypothesis, not a fit to clinical TBI navigation or questionnaires. The healthy-data refit still underperforms observed human autonomous success (97.78%).

The restored [Pure SR results](phase_07_cognitive_constraints/pure_sr/README.md) give 12.73% baseline success, 24.12% with δ=.5, 10.07% with k=4, and 9.19% with ε=.35. Decay toward the informative prior can improve performance. [Model comparison](phase_07_cognitive_constraints/figures/model_comparison.png) shows absolute performance and each policy's paired change from baseline; same strengths do not imply matched impairment. Redraw it with `python phase_07_cognitive_constraints/compare.py`.

A separate [all-memory forgetting study](phase_07_cognitive_constraints/all_memory_forgetting/README.md) preserves the original experiments and compares SR forgetting toward the identity with additional forgetting of the Hybrid's successful routes and maze visits. At δ=.5, success is 75.84% for SR-only forgetting and 66.21% for all three stores, versus the 79.10% baseline. The added scope costs 9.62 percentage points [9.10,10.15] under paired Monte Carlo intervals. Run `python phase_07_cognitive_constraints/all_memory_forgetting/run.py`; six final PNGs are retained. This is a fixed-model manipulation, not clinical validation.

Phase 7 retains a separate historical full-map/frozen-removal/refitted diagnostic through `python phase_07_cognitive_constraints/map_information.py`, reusing the saved local checkpoint. All final figures are PNG-only. In [Hybrid recovery](phase_07_cognitive_constraints/hybrid/figures/recovery.png), A/B identify synthetic generating mechanisms and C/D recover strength within the true family; left panels are individual and right panels pool 18 participants. Individual Hybrid δ-strength recovery remains 18.33%–24.44%, and baseline false positives are 41.11%. Recovery is evaluated separately within each base model; it does not identify which architecture generated a record or validate clinical TBI or joint-mechanism identification.

| Phase | Status | Main evidence |
|---|---|---|
| 01 — Data | PASS | 18 participants × 25 mazes × 10 trials; 4,500 trajectories |
| 02 — A*/EPL | PASS | 2,124 state–goal distance checks; EPL for all 4,500 trials |
| 03 — Replication | PASS | SR, MB and MF match stored action/trial likelihoods |
| 03.5 — Original behavior | PASS within declared agreement tolerances | Original epsilon-greedy, TD(lambda=0.5), human replay; 450,000 simulated trials |
| 04 — Recovery | FAIL | 150 synthetic datasets; α RMSE 0.3490, γ RMSE 0.2088 |
| 04.5 — Free inverse temperature | PARTIAL; numerical PASS | 18 human refits plus chronological prediction; 450 recovery datasets, 26/45 cells pass |
| 05 — Memory decay | PARTIAL / EXPLORATORY; numerical PASS | Original behavior extension; 18 participants × five deltas × 100 seeds; 2,250,000 trials |
| 06 — Hybrid behavior | EXPLORATORY; numerical audit PASS | One model; 84.02% next-action accuracy; 90,000 evaluated trajectories |
| 07 — Cognitive constraints | EXPLORATORY; numerical PASS | Pure SR and no-layout Hybrid; 16 single-constraint conditions and 8 joint settings per model; fixed-anchor recovery retains ambiguity |

## Reproduce

Tested with Python 3.12.7 on Linux. Exact analysis dependencies are in `requirements.txt` and `pyproject.toml`. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/package_results.py restore
python scripts/fetch_original.py
python scripts/run_all.py
```

The download requires internet only if the archive is absent. All subsequent analysis is local. The full runner orders phases 1, 2, 3, 3.5, 4, 4.5, 5, 6. Phase 04.5 diagnoses the likelihood model independently of the original recovery outcome. Phase 05 requires original behavior validation and the explicitly implemented two-memory extension. The user authorized this new exploratory experiment after the recovery limitation was disclosed. Its delta=0 check covers every saved Phase 3.5 trajectory before publishing results. The run replaces generated results and figures only after simulation, validation and rendering succeed. Failed recovery remains visible; successful computation does not imply clinical or parameter-identifiability validation. Runtime and package versions are recorded in `data/processed/execution.json`; Phase 04.5 also records its own execution metadata in its validation report.

The complete 2,250,000-row Phase 05 trial table is published as [memory_decay_simulation.csv.gz](phase_05_memory_decay/results/memory_decay_simulation.csv.gz). Its uncompressed CSV exceeds GitHub's ordinary-file limit and is kept locally, outside Git tracking. `python scripts/package_results.py restore` restores the exact original bytes without rerunning simulations; it checks both compressed and uncompressed SHA-256 hashes in [the archive manifest](config/result_archives.json) and refuses to overwrite a different local CSV. `python scripts/package_results.py verify` checks the archive and any restored table. All trajectory NPZs, summary CSVs, figures, code and extracted original inputs are included normally. After rerunning Phase 05, use `python scripts/package_results.py pack` before publishing updated results.

Run tests independently:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ccm-matplotlib python -m pytest -q
```

The suite before Phase 06 had **115 passing tests**, including 42 additional checks for free-beta likelihoods, gradients, fitting, chronological prediction, recovery controls, original-maze trajectory comparisons, explicit success selection and phase integration. It also checks source likelihood reproduction, original behavior full-matrix equivalence, seed replay, decay equivalence, and prerequisites. All 77 extracted originals are verified against their recorded SHA-256 hashes when the fetch script runs. `data/processed/test_results.xml` preserves the earlier 73-test run; it is not a report of the expanded suite.

For a single phase, use `python scripts/run_all.py --phase 1` (choices: 1, 2, 3, **3.5**, 4, **4.5**, 5, **6**); prior validation files are checked. To reproduce the original behavior comparison, run `python scripts/run_all.py --phase 3.5`; for free-beta estimation and recovery, run `python scripts/run_all.py --phase 4.5`; for the decay experiment, run `python scripts/run_all.py --phase 5`. `python phase_04_recovery/src/run.py --seeds 10` regenerates the existing recovery protocol and its outputs. Recovery computation completes even when its scientific validation is FAIL; inspect `results/validation.json`. Phase 05's gate decision is saved separately as `results/gate_status.json`, so a prerequisite check cannot overwrite a completed experiment's validation report.

## Data provenance and project structure

Source: [Zenodo v1, DOI 10.5281/zenodo.6734981](https://doi.org/10.5281/zenodo.6734981), [GitHub tag v1](https://github.com/willdecothi/Predictive-maps-in-rats-and-humans/tree/v1), archive commit prefix `0d1d4b3`. The archive MD5 is `114cac09a20457d301d568ee91e06a20`, matching the published checksum. `data/raw/manifest.json` records SHA-256 hashes for every extracted file and the archive. Re-running the fetch script verifies existing originals and refuses to overwrite changed files.

```text
CCM_Project/
├── README.md, requirements.txt, pyproject.toml
├── config/                   # Initial specification and authorized decay protocol
├── data/raw/                 # Original archive and .mat files, original subpaths
├── data/processed/           # Normalized human data and execution metadata
├── original_code/            # Original .m/.fig files, original subpaths
├── ccm/                      # Shared loading, A*, and likelihood-model code
├── scripts/                  # Verified acquisition and gated orchestration
├── tests/                    # Source-output, numerical, and gate checks
├── phase_01_data/            # Each phase has README, src, results, figures
├── phase_02_epl/
├── phase_03_replication/
├── phase_03_5_behavior_replication/ # Separate original behavior validation
├── phase_04_recovery/
├── phase_04_5_inverse_temperature/ # Human alpha/gamma/beta fits and matched recovery
├── phase_05_memory_decay/     # Original-behavior decay experiment and its validation
├── phase_06_behavior/         # Original full-map Hybrid; unchanged
└── phase_07_cognitive_constraints/ # Pure SR / no-layout Hybrid constraints and recovery
```

The complete source archive also contains rat data; those original files are retained for provenance but this pipeline analyzes only humans. TBI/Seton, passive navigation, and YJMob100k are outside this project stage and are not used. Original data remain unchanged. Phase 04.5 performs new human-parameter fits in separate outputs; the earlier phases retain the published estimates. The source release does not include a license declaration; provenance is preserved without assigning a new license to third-party files.

## Phase 01

Data loading and validation: [phase README](phase_01_data/README.md), [dataset summary](phase_01_data/results/dataset_summary.csv), [example maze](phase_01_data/figures/example_maze.png).

[Expanded example gallery](phase_01_data/figures/README.md): 35 PNGs covering all 25 maze layouts and individual trajectories, success/failure examples, ten-trial sequences, all 18 participants on one maze/trial, and source discrepancies. Figures use recorded human data and have a panel-level source manifest.

The human data contain 76,875 recorded transitions and 4,272 successful task labels (94.93%). Every recorded transition is legal. The audit retains 36 design/actual-start disagreements and discrepancies between task success and exact grid-goal visits. Labels are never overwritten. The fixed goal is MATLAB state 34; internal Python indices are zero-based. The SR map carries across trials and mazes in likelihood replay.

## Phase 02

A* and EPL computation: [phase README](phase_02_epl/README.md), [human EPL](phase_02_epl/results/human_epl.csv), [distribution](phase_02_epl/figures/epl_distribution.png), [learning curve](phase_02_epl/figures/epl_by_trial.png).

Trial-specific comparisons: [all ten distributions](phase_02_epl/figures/epl_distribution_by_trial.png), [near-zero detail](phase_02_epl/figures/epl_distribution_near_zero_by_trial.png), and [concentration summary](phase_02_epl/figures/epl_concentration_by_trial.png). Ten separate `epl_distribution_trial_01.png`–`10.png` figures use identical axes and bins. The right tail shrinks overall, but exact-zero concentration is not monotonic across trial positions.

EPL is recorded transitions minus shortest-route transitions from the actual start. The original A* returns node counts; subtracting nodes or edges gives identical EPL when used consistently. Source logic is checked against a separate array translation and independent BFS. MATLAB/Octave is unavailable, so direct execution of the MATLAB A* is not claimed. All 4,500 rows are retained, including 244 paths that never reach the grid goal. Their arithmetic EPL is flagged as censored; 21 values are negative and are not interpreted as efficient completed routes.

## Phase 03

SR / MB / MF replication: [phase README](phase_03_replication/README.md), [comparison figure](phase_03_replication/figures/model_replication.png).

| Model | Original total LL | Python total LL |
|---|---:|---:|
| SR | −83,151.16447658 | −83,151.16444458 |
| MB | −83,733.60361680 | −83,733.60361680 |
| MF | −85,081.54189215 | −85,081.54189214 |

All three pass total, participant/trial, and action-level checks at original fitted parameters. Each scores 75,554 actions, stopping at first grid-goal arrival. The original per-action saved outputs supply the MATLAB oracle. The ranking is SR > MB > MF. Source quirks, necessary port corrections, map carry-over, and numerical tolerances are documented in the phase README.

## Phase 3.5

Original human-conditioned behavior: [phase README](phase_03_5_behavior_replication/README.md), [source audit](phase_03_5_behavior_replication/source_audit.md), [validation](phase_03_5_behavior_replication/results/validation.json), [success vs trial](phase_03_5_behavior_replication/figures/success_by_trial.png), [EPL vs trial](phase_03_5_behavior_replication/figures/epl_by_trial.png), [participant comparison](phase_03_5_behavior_replication/figures/participant_success.png).

This protocol is distinct from likelihood evaluation: epsilon-greedy choices with epsilon 0.10→0.01, accumulating traces with lambda=0.5, and a separate SR representation updated from complete real human paths. Simulated learning carries within a maze; each new maze starts from the representation learned from prior human mazes. It therefore tests human-history-conditioned behavior, not fully autonomous learning from an empty map.

The original saved benchmark has **75.66%** overall success and **62.43%→92.80%** success from trial 1 to 10. The Python replication achieves **75.46%** overall and **62.52%→92.42%**, passing all predeclared agreement tolerances. Mean observed EPL is 13.6520 versus 13.4236 in the archive. These remaining differences exceed the narrow Monte Carlo intervals; passing the engineering thresholds does not establish identical distributions. The Python run holds published alpha/gamma estimates fixed and generates 18×100×25×10=450,000 trials. Original RNG seeds are unavailable: numerical source checks and predeclared aggregate agreement criteria replace claims of exact stochastic trajectory reproduction. Inverse rounding can affect exact greedy tie-breaking. Agreement tolerances and conditional Monte Carlo intervals are explicitly recorded.

Likelihood replication, behavior replication and parameter recovery are three different validations. Passing one does not imply passing the others. Phase 3.5 does not overwrite Phase 04's failed recovery; positive decay values are evaluated separately in Phase 05.

## Phase 04

Base SR parameter recovery: [phase README](phase_04_recovery/README.md), [recovery table](phase_04_recovery/results/sr_parameter_recovery.csv), [α plot](phase_04_recovery/figures/alpha_recovery.png), [γ plot](phase_04_recovery/figures/gamma_recovery.png), [likelihood surfaces](phase_04_recovery/figures/likelihood_surfaces.png).

Real-human fitted parameters are displayed separately: [18-participant overview](phase_04_recovery/figures/human_sr_fitted_parameters_by_participant.png), [individual figures](phase_04_recovery/figures/human_participant_fits/README.md), and [source-precision fitted values](phase_04_recovery/results/human_sr_fitted_parameters.csv). These are the published `alpha_hat` and `gamma_hat` estimates from actual behavior, not known human ground truth or the manually specified generating values in synthetic recovery.

Five α values × three γ values × ten seeds generate 150 complete synthetic datasets, each with 250 trials; four optimizer starts yield 600 fits. All selected fits converge and independent gradient/full-matrix checks pass. Nevertheless, 13/15 parameter cells fail declared recovery criteria: pooled α RMSE **0.3490**, γ RMSE **0.2088**. This is failure under the tested finite-sample protocol, not proof of global nonidentifiability.

The likelihood-consistent generator uses softmax inverse temperature 1 and TD(0), matching the fitted objective. It yields only **4.85%** success with the 45-transition cap and is therefore not a validated healthy behavioral baseline. The source's separate behavioral simulator uses epsilon-greedy choices, eligibility traces, and human-history replay; silently substituting it would mismatch generator and fitted likelihood. Original human α estimates also place 6/18 participants near the upper bound. These issues must be resolved before an impairment parameter is interpreted.

## Phase 04.5

Free softmax inverse temperature: [phase README](phase_04_5_inverse_temperature/README.md), [human parameters](phase_04_5_inverse_temperature/figures/human_parameters.png), [model comparison](phase_04_5_inverse_temperature/figures/model_comparison.png), [parameter recovery](phase_04_5_inverse_temperature/figures/parameter_recovery.png).

Both the fixed-beta and free-beta models are refitted to each participant. Full-data log likelihood improves from −83,151.1644 to −71,001.5449. A separate chronological evaluation fits mazes 1–20 and predicts choices in mazes 21–25, preserving learned memory while keeping parameters fixed. All 18 participants improve, with a pooled gain of 0.2074 nats per held-out action. Full-data beta estimates range from 5.839 to 27.579 (median 9.982).

Recovery covers five alpha values, three gamma values, three beta values (1, 5, 20) and ten seeds: 450 complete synthetic datasets. Cell-specific practical criteria pass in 2/15, 12/15 and 12/15 cells respectively. On the same beta=1 data, free-beta alpha/gamma RMSE remains 0.3450/0.2042, versus 0.3490/0.2088 with beta fixed. More decisive generating policies improve recovery; simply fitting a third parameter does not fix the original low-information regime. Four human alpha estimates below 0.01 lie outside the recovery grid, and some recovery solutions occupy a weakly constrained gamma–beta region. Predictive improvement does not establish uniformly reliable individual parameters.

Two original-maze comparisons show recorded human paths beside autonomous simulations from the published Phase 04 parameters and the new three-parameter estimates: [trial 1](phase_04_5_inverse_temperature/figures/trajectories_trial_01.png) and [trial 10](phase_04_5_inverse_temperature/figures/trajectories_trial_10.png). Three cases and seed 0 are fixed before inspecting outcomes; 100-seed goal-reaching frequencies accompany each simulated path. These in-sample illustrations retain navigation failures and distinguish complete route generation from conditional action prediction.

The supplemental [late-trial success gallery, page 1](phase_04_5_inverse_temperature/figures/trajectories_late_successes_01.png) and [page 2](phase_04_5_inverse_temperature/figures/trajectories_late_successes_02.png) show six new-model successes at trials 8–10 in mazes 21–25. Samples use the first successful seed from 0–499; the original model retains the same-seed outcome, and full-seed goal rates remain visible. These examples are explicitly selected for success and do not replace the fixed-seed comparisons.

Four result CSVs, four JSON reports and seven figures are retained, including compact records of the 36 paths shown across both galleries. Seeds and trajectory checksums reproduce the larger synthetic experiments without a new trajectory archive. Numerical checks pass, recovery remains **PARTIAL**, and the previous Phase 04/05 results are preserved.

## Phase 05

Original-behavior SR memory decay: [phase README](phase_05_memory_decay/README.md), [validation](phase_05_memory_decay/results/validation.json), [prerequisite decision](phase_05_memory_decay/results/gate_status.json).

The current experiment replaces the previous Phase 05 data, plots and report. Its baseline is the replicated **epsilon-greedy / TD(lambda=0.5) / human-history replay** protocol from Phase 3.5. Each of the 18 participants keeps their original fitted alpha/gamma. Only delta varies over **0, 0.1, 0.25, 0.5, 0.75**, with **100 matched seed cohorts**, 25 mazes and ten trials: **2,250,000 simulated trial records**.

After each simulated trial, `M ← (1 − delta) M + delta M0`. After its full human replay, the separate `old_M` receives the same operation once. At a maze boundary, simulated memory resets to the resulting human-history memory, as in the source protocol. Applying decay to both representations retains its effect across maze boundaries. The unchanged human paths are external conditioning data; this is not fully autonomous learning under impairment. Only maze 1, trial 1 is identical across delta values before any decay. The plotted trial-1 mean pools all 25 mazes, whose later starts already inherit different decayed histories.

All **450,000 delta=0 trajectories match Phase 3.5 exactly**, including all participant fits, seeds and maze/trial positions. The nonzero extension also passes independent full-matrix oracle tests. Original source files and the Phase 04 validation remain unchanged. The [independent output audit](phase_05_memory_decay/results/artifact_audit.json) verifies all serialized paths and CSV rows, recomputes shortest distances with BFS and slopes with closed-form OLS, and checks summary intervals and provenance. Re-run it with `python phase_05_memory_decay/src/audit_outputs.py`.

For a fresh clone, run `python scripts/package_results.py restore` before this audit so that the full trial CSV is available at its recorded path.

- [Main figure 1: EPL versus trial](phase_05_memory_decay/figures/epl_by_trial_and_decay.png).
- [Main figure 2: Learning slope versus delta](phase_05_memory_decay/figures/learning_slope_vs_decay.png).
- [Success versus trial](phase_05_memory_decay/figures/success_by_trial_and_decay.png).
- [Overall success versus delta](phase_05_memory_decay/figures/success_rate_vs_decay.png).

| Delta | Mean observed EPL | EPL slope | Goal-reaching rate |
|---|---:|---:|---:|
| 0 | 13.6520 | -1.44411 | 75.46% |
| 0.1 | 10.3145 | -0.91740 | 86.10% |
| 0.25 | 10.4381 | -0.54299 | 86.25% |
| 0.5 | 11.8087 | -0.32928 | 82.92% |
| 0.75 | 13.7688 | -0.05452 | 77.47% |

EPL slopes move monotonically toward zero as delta increases, but **overall navigation does not worsen monotonically**. Every positive delta has higher overall success than delta=0, and delta=0.1–0.5 has lower mean EPL. At delta=0.75, EPL is slightly higher than baseline and success remains about two percentage points higher. Curve flattening therefore does not, by itself, establish a general navigation deficit.

The operator returns memory toward an informed pretrained prior rather than erasing it to zero; this can help some aspects of performance while reducing across-trial improvement. Start locations and epsilon also change across trials. The cap-only arithmetic slope remains −0.6635 transitions/trial. Interpret observed EPL alongside success and censoring, and distinguish this conditional simulation from a clinical or population claim. Intervals in the figures and tables quantify Monte Carlo variation over the 100 fixed-design seed cohorts. Phase 04 remains **FAIL** under its separate recovery protocol.


## Phase 06

[Single-model report](phase_06_behavior/README.md), [behavior evolution](phase_06_behavior/figures/learning_curves.png), [action accuracy](phase_06_behavior/figures/prediction_accuracy.png), [metrics](phase_06_behavior/results/test_metrics.json), [validation and audit](phase_06_behavior/results/validation.json).

Phase 06 keeps one interpretable hybrid in `results/model.json`. The primary fitting pipeline retains only hybrid and produces PNG figures. A separate diagnostic heatmap comparison now fits and simulates pure SR, MB and MF without replacing that checkpoint. Shared history/map weights combine with participant-specific SR alpha/gamma/beta; no new dependency is required.

Core parameters are trained on mazes 1–15. On validation mazes 16–20, 34 temperature configurations were screened and the strongest candidates plus the constant reference were reevaluated with 100 independent seed cohorts. The objective compares path distributions and ten-trial evolution while limiting action-NLL degradation. Constant temperature 0.8 remained best; no additional improvement is claimed from the new schedule search.

On the reused evaluation mazes 21–25, next-human-action accuracy is **84.02%** across 13,849 actions, with a participant-cluster bootstrap 95% interval of **82.35–85.61%**. Entire generated state sequences exactly match the corresponding recorded human trial in **7.21%** of simulations. Mean visited-state Jaccard overlap is **54.78%**; it ignores path order and is not an action accuracy. All 90,000 paths contribute without best-seed selection.

Mean EPL is **3.032**, compared with human **2.808**; EPL distribution Wasserstein distance is **2.064 transitions**, and the ten-trial EPL curve RMSE is **1.309 transitions**. Goal-reaching rates are **99.43%** simulated and **97.78%** human; reaching the goal is not prediction accuracy. The agent still misses some human exploration and route variability. Full-map knowledge is an explicit additional information assumption. Because these test mazes were examined in the preceding Phase 06 iteration, this remains exploratory evaluation, not a fresh confirmatory holdout. Phase 04's parameter-recovery failure is unchanged.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_all.py --phase 6`. The audit verifies the single checkpoint, all 90,000 trajectories and prediction metrics recomputed from the model. [Validation](phase_06_behavior/results/validation.json) includes the audit and test summary. Main results retain eight final files; the heatmap comparison retains four. Selection and protocol are embedded in the checkpoint; intermediate search tables and duplicate prediction archives are no longer written.


[Participant heatmap comparison](phase_06_behavior/heatmap_comparison/README.md): 18 PNGs compare human, hybrid, pure SR, model-based and model-free visitation across mazes 21–25, plus a participant-level spatial-similarity summary. Baselines are fitted to mazes 1–15 only and generate their own validation/test histories; all models share starts and stopping rules. The gallery discloses full-map versus locally observed information differences.
