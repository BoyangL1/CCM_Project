# Phase 04.5 — Estimating SR inverse temperature

## Purpose

This phase asks two separate questions: **does estimating inverse temperature improve predictions of human choices, and can all three SR parameters be recovered from simulated choices?** It extends the likelihood model with a free softmax inverse temperature, β, while retaining its original initialization and TD(0) learning rule.

Both experiments are complete. Free β improves held-out prediction for all 18 participants. Parameter recovery is **PARTIAL**: 26 of 45 parameter cells meet the declared practical criteria. The poorly recovered β=1 regime remains poorly recovered when β is estimated. Stronger generating policies provide more informative data, but do not make recovery reliable everywhere.

This phase uses existing human data and newly generated synthetic data. It introduces no new participant experiment. Its fitted parameters are stored separately from the published estimates and are not substituted into Phase 05.

## Model

| Parameter | Meaning | Estimation range |
|---|---|---|
| α | Learning rate: the size of each TD update | [0, 1] |
| γ | Discount factor: the weight given to future states | [0.00001, 0.99999] |
| β | Inverse temperature: preference for higher-valued actions | [0.01, 100] |

For the next state reached by legal action a, the policy is

\[
P(a\mid s)=\frac{\exp\{\beta V(s'_a)\}}{\sum_{b\in\mathcal A(s)}\exp\{\beta V(s'_b)\}}.
\]

Larger β makes choices more concentrated on the highest-valued available action. It does not alter the learning rate or add memory decay. The nested two-parameter model fixes β=1.

The original pretrained transition matrix defines \(M_0=(I-\gamma T)^{-1}\). Reward remains one at the fixed goal and zero elsewhere, so the implementation tracks the goal column \(V=M[:,g]\). After scoring an observed transition, it applies

\[
V(s)\leftarrow V(s)+\alpha\,[\mathbf 1(s=g)+\gamma V(s')-V(s)].
\]

Memory carries across trials and mazes. Scoring stops at the first goal visit in each trial. The numerical implementation evaluates centered logits to avoid overflow. β is estimated in log coordinates with an analytic gradient; β=0 is supported by the model as a uniform policy but excluded from estimation because α and γ cannot be identified under exactly uniform choices. β depends on the fixed reward/value scale and should not be compared across differently scaled models.

This is the **softmax/TD(0) likelihood model**. Phase 3.5 and Phase 05 use a different, epsilon-greedy simulator with eligibility traces and external human-history replay.

## Experiment 1 — Human parameter estimation

### Design

The inputs are the original 18 participants, 25 mazes and 10 trials per maze. All 4,500 trials remain represented; first-goal stopping yields 75,554 scored actions. The fixed-β and free-β models are both refitted separately for each participant, with the same observations, initialization, learning rule and α/γ bounds.

Two fits are performed for each participant:

1. **Full-data estimation:** fit all 25 mazes to obtain the displayed parameter estimates. Compare log likelihood, AIC and BIC, with two parameters for fixed β and three for free β.
2. **Chronological prediction:** fit only mazes 1–20, freeze the estimated parameters, and evaluate mazes 21–25. Replay begins at maze 1 so that held-out choices inherit training memory. Each held-out action is scored before its TD update; earlier observed held-out actions may inform later predictions.

The second comparison is online, one-step prediction conditional on observed history. It does not measure autonomous simulated navigation or generalization to a new participant. Published parameters are allowed as an additional start only for full-data fixed-β fits; they never initialize training-only fits. The free model receives the best fixed-β fit on the same fitting data as an extra start.

Positive ΔAIC and ΔBIC mean **fixed minus free**, favoring free β. Positive held-out Δlog L means **free minus fixed**. AIC is 2k−2log L and BIC is k log n−2log L, where n is the participant's scored action count. These are descriptive conditional-likelihood comparisons; serial action dependence and boundary effects limit a textbook BIC interpretation. The chronological comparison is the primary predictive check. No action-level significance test or population confidence interval is inferred.

### Results

| Quantity | Result |
|---|---:|
| Full-data log likelihood, fixed β=1 | −83,151.1644 |
| Full-data log likelihood, free β | −71,001.5449 |
| Participants favoring free β by AIC / BIC | 18/18 / 18/18 |
| Held-out scored actions | 13,855 |
| Total held-out log-likelihood gain | +2,873.2886 |
| Pooled held-out gain per action | +0.2074 nats |
| Participants with positive held-out gain | 18/18 |
| Full-data β: minimum / median / maximum | 5.839 / 9.982 / 27.579 |

All selected human optimizations converge. None of the human β estimates reaches its estimation bounds. The free-model α estimates are below 0.01 for participants 4, 10, 11 and 16; these small estimates should not be interpreted as established individual learning traits. The recovery grid below starts at α=0.2 and does not directly validate this near-zero regime, or the full empirical γ/β range.

Participant 10's training-only fit also has nearly equal-likelihood optimizer endpoints with α differing by 0.641; their NLLs differ by less than 0.004. Thus good held-out prediction need not imply a unique parameter interpretation. The corresponding full-data fit is stable across the tested starts.

[Parameter estimates](figures/human_parameters.png) compare refitted fixed and free models; connected points belong to the same participant. The β panel uses a logarithmic axis and a β=1 reference. [Model comparison](figures/model_comparison.png) shows full-data ΔBIC and held-out log-likelihood gain per action. Figure points are estimates, not confidence intervals.

## Experiment 2 — Parameter recovery

### Design

Generate complete 250-trial sessions from the same likelihood model, with a 45-transition limit per trial and the original maze-design starts. Simulations use their own evolving memory, without human trajectory replay. Generate and refit all combinations of:

- α ∈ {0.2, 0.4, 0.7, 0.95, 1.0};
- γ ∈ {0.6, 0.8, 0.9};
- β ∈ {1, 5, 20};
- seeds 0–9, shared across parameter cells.

This gives **45 cells, 450 synthetic datasets and 112,500 trials**. Every dataset is fitted with free α, γ and β. The 150 datasets generated with β=1 are also fitted with β fixed to 1, providing a matched comparison with Phase 04. All 37,500 trajectories in this subset exactly match the original β=1 generator. Generating parameters are never supplied as optimizer starts.

L-BFGS-B uses analytic gradients, four fixed starts for the two-parameter model and ten for the three-parameter model. The matched fixed-β optimum adds one free-model start when available. Exact starts, bounds, optimizer tolerances and seed rules are in [protocol.json](results/protocol.json). A converged endpoint replaces a better nonconverged endpoint only within 10⁻⁸ NLL. Multistart endpoint spans within one NLL unit are retained as compact diagnostics; they are not confidence intervals or exhaustive profile likelihoods.

The following practical criteria were declared in code before the experiment: within every parameter cell, α RMSE ≤0.10, γ RMSE ≤0.05, log-β RMSE ≤log(1.5), and all selected fits converged. Log-β error is log(estimated β / generating β), making multiplicative errors comparable across β levels. These thresholds are project diagnostics, not universal identifiability standards. Recovery is PASS if every cell passes, PARTIAL if at least half pass, and FAIL if a majority fail or a selected optimization fails. Ten seeds per cell provide limited information about rare failures.

### Results

| Generating β | α RMSE | γ RMSE | Log-β RMSE | Cells passing | Goal-reaching rate |
|---|---:|---:|---:|---:|---:|
| 1 | 0.3450 | 0.2042 | 0.7297 | 2/15 | 4.85% |
| 5 | 0.0684 | 0.0261 | 0.1027 | 12/15 | 10.89% |
| 20 | 0.0219 | 0.0289 | 0.2094 | 12/15 | 17.51% |

The table pools 150 datasets at each generating β; passing counts apply the stricter cell-specific criteria. [Parameter recovery](figures/parameter_recovery.png) plots all generating/estimated pairs, colored by generating β, with identity lines. Its β axes are logarithmic. Exact cell results are in [recovery_summary.csv](results/recovery_summary.csv).

All selected optimizers report convergence, but two β=1 recovery fits have projected-gradient residuals above 0.01, at γ≈0.99998 and estimated β≈95–99. Another β=1 dataset reaches the β=100 bound. These near-boundary solutions are retained and flagged in the diagnostics; convergence is not a claim that all fits meet a strict stationarity criterion. Estimated values on this weakly constrained γ–β region depend on the fitting range.

On the identical β=1 data, fixed-β recovery gives α RMSE=0.3490 and γ RMSE=0.2088, reproducing Phase 04. Free β changes these to 0.3450 and 0.2042: **adding a fitted parameter does not resolve weak recovery in this regime**. Better recovery at β=5 and 20 concerns data generated by more decisive policies, not merely a different fitting procedure. The remaining failures occur in low-γ cells, and extreme estimates in some β=1 datasets indicate weak constraints on the parameters.

Even at β=20, mean simulated success is only 17.51%. Improved conditional human prediction and recovery in parts of the grid do not establish that this generator reproduces human navigation performance.

## Original-maze trajectory examples

[Trial 1 comparison](figures/trajectories_trial_01.png) and [trial 10 comparison](figures/trajectories_trial_10.png) each show three fixed participant/maze cases in three columns:

| Column | Path and parameter source |
|---|---|
| Recorded human | The participant's actual recorded trajectory |
| Original parameters (β=1) | Published human α and γ displayed in Phase 04; β fixed to 1 |
| New parameters (free β) | The participant's new full-data α, γ and β estimates from this phase |

The examples are P1/M1, P15/M11 and P10/M25, at trials 1 and 10. IDs and the displayed seed (0) are fixed before inspecting simulated outcomes. These cases span the beginning, middle and end of the maze sequence and include participant 10's small fitted learning rate. They are illustrations, not a representative statistical sample. All six actual human starts equal the original design starts, allowing direct spatial comparison.

Trial 1 and trial 10 use different start locations. Comparing the two pages alone therefore does not isolate a learning effect.

Each model generates a **complete autonomous 250-trial session** from its pretrained representation, learning from its own sampled actions across trials and mazes. The plotted path is then taken from the specified maze/trial. There is no replay of the human path, greedy replacement of softmax, best-of-many path selection, or resetting memory immediately before the displayed trial. The original column uses published human parameters, not synthetic recovery estimates or the newly refitted fixed-β estimates. This is an in-sample generative check because the new parameters were fitted using all 25 human mazes; it is not the held-out conditional prediction used in Experiment 1.

Both models use seed 0 for the displayed session. Seed identifiers are matched, but different trajectory lengths change subsequent random-number consumption, so later actions do not necessarily use the same random draw. Each simulated trial ends at the first grid-goal visit or 45 transitions. Human paths are shown through the first goal visit, or through their recorded endpoint if they never reach it; they are not shortened to the simulation cap. For these six examples, the displayed human path equals the complete recorded path. Ground truth means recorded behavior, not an optimal route: P1/M1/trial1 is a genuine recorded failure.

Orange circles mark starts, green stars the goal and open squares endpoints; arrows indicate movement direction. Paths follow their original grid coordinates, so revisited segments may overlap. Under each model panel, the first line describes the single displayed path; the second reports the fraction of 100 complete sessions (seeds 0–99) reaching the goal at that exact participant/maze/trial. These are simulation frequencies for fixed parameters and selected cases, not human population success rates.

| Case | Trial | Human steps / grid goal | Original goal rate | New goal rate |
|---|---:|---|---:|---:|
| P1 / M1 | 1 | 42 / no | 3% | 2% |
| P1 / M1 | 10 | 22 / yes | 0% | 2% |
| P15 / M11 | 1 | 14 / yes | 4% | 13% |
| P15 / M11 | 10 | 16 / yes | 1% | 0% |
| P10 / M25 | 1 | 11 / yes | 5% | 19% |
| P10 / M25 | 10 | 16 / yes | 2% | 24% |

For the displayed seed, all six original-model paths reach the cap. The new model reaches the goal only for P10/M25/trial1 (37 steps versus 11 human steps). These examples visibly retain the gap between improved conditional choice prediction and successful autonomous navigation; a larger fitted β does not guarantee a human-like complete route.

Only the 18 displayed paths are retained in [trajectory_examples.json](results/trajectory_examples.json), together with parameters, selection rules and provenance. [trajectory_comparison.csv](results/trajectory_comparison.csv) contains 18 concise rows with the displayed outcomes and 100-seed summaries. The other generated sessions are discarded. Human task-success labels are stored separately from exact grid-goal attainment. Checks verify legal moves, shared starts, stopping rules, and exact agreement of 750 seed-0 original-model trajectories with the unmodified Phase 04 generator.

### Selected successes at late trials

Two additional pages show six **success-selected examples** from trials 8–10 in mazes 21–25: [page 1](figures/trajectories_late_successes_01.png) and [page 2](figures/trajectories_late_successes_02.png). These supplement the fixed-seed examples above. Columns remain recorded human, published Phase 04 parameters with β=1, and new full-data α/γ/β estimates.

For each case, seeds 0–499 generate complete autonomous sessions. The displayed seed is the **smallest seed at which the new model reaches the goal**; the original model uses that same seed regardless of its outcome. The selection does not minimize path length or maximize resemblance to the human path. All six human records are successful and have matching design starts. Panel goal rates retain the full 500-seed denominator, including failures; selection makes the displayed new-model successes unrepresentative of their overall frequency.

| Case | Seed | Human steps | Original steps / outcome | New steps / outcome |
|---|---:|---:|---|---|
| P1 / M21 / T8 | 20 | 24 | 45 / cap | 40 / goal |
| P15 / M24 / T9 | 11 | 19 | 45 / cap | 21 / goal |
| P10 / M25 / T10 | 1 | 16 | 45 / cap | 36 / goal |
| P1 / M22 / T10 | 5 | 17 | 45 / cap | 45 / goal |
| P15 / M24 / T8 | 40 | 16 | 45 / cap | 44 / goal |
| P10 / M25 / T9 | 0 | 16 | 40 / goal | 44 / goal |

The initial P15/M23/T9 candidate had no new-model successes in 500 seeds. Its declared ordered fallback checks M24 and then M25 at the same trial; M24 is the first eligible case with a success and is used, without choosing the maze with the highest rate. The exhausted candidate and the entire candidate audit are retained in [late_success_examples.json](results/late_success_examples.json). All other slots have a single specified participant/maze/trial. Reaching the goal on transition 45 counts as success; a 45-step path without a goal is capped.

The new-model goal rates for the selected cases range from 1.8% to 33.8%, despite all six displayed samples succeeding. In the final example both models succeed, and the original model's sampled path is shorter. These pages answer the request to inspect successful late-trial routes; they do not establish typical performance, an improvement at every case, or a learning effect across different start locations. The generation and parameter-fitting conventions remain the same as in the fixed-seed gallery.

## Validation and interpretation

**Execution: COMPLETED. Numerical checks: PASS. Parameter recovery: PARTIAL.** These are separate outcomes.

Checks include β=1 objective and gradient identity for all 18 participants, independent full-matrix likelihood tests, finite-difference gradients, seeded generator equivalence, chronological scoring without test-informed fitting, and the matched recovery control. Every selected fit has an objective at least as good as the generating parameters. CSV values are read back with round-trip precision before publication; original input hashes and implementation/output hashes are recorded in [validation.json](results/validation.json). Existing Phase 04/05 validation files are checked for preservation.

The evidence supports estimating β for conditional human choice prediction under this model. It does not yet support equally precise interpretation of every α, γ and β estimate. Neither a higher likelihood nor optimizer convergence alone demonstrates parameter recovery, and these results do not change the existing memory-decay experiment.

## Reproduce

Use the project environment specified in `../requirements.txt`. From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python phase_04_5_inverse_temperature/src/run.py --workers 8
```

The default is ten seeds per cell; `--seeds` accepts at least five. The integrated entry point is `python scripts/run_all.py --phase 4.5`. Both require successful data, shortest-path and likelihood-replication validations; Phase 04 recovery failure does not block this diagnostic extension. The new phase does not require epsilon-greedy behavior validation.

To regenerate only the original-maze examples from the saved estimates, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_04_5_inverse_temperature/src/trajectory_examples.py`. This does not refit parameters or repeat recovery. The full phase runner also generates these examples.

The supplemental selected-success gallery has a separate entry point: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_04_5_inverse_temperature/src/late_success_examples.py`. It uses the saved human fits, changes no fitting/recovery result, and retains only two PNGs and one compact JSON containing the 18 displayed paths and selection provenance.

Run the full test suite with:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ccm-matplotlib \
  python -m pytest -q
```

The protocol is written to temporary staging before fitting. Tables and figures are published only after computation, checks and rendering succeed. Recovery trajectories are regenerated from the recorded parameter/seed combinations; per-dataset hashes verify exact paths. Only the 36 human/model paths displayed across both galleries are retained explicitly. No complete simulation archive or optimizer-history table is retained.

## Files

| File | Contents |
|---|---|
| `results/human_fits.csv` | 36 rows: each participant's full-data and training-only fits, paired model diagnostics and held-out scores |
| `results/recovery_fits.csv` | 450 rows: generating/fitted parameters, seeds, trajectory hashes, convergence and matched β=1 controls |
| `results/recovery_summary.csv` | 45 rows: cell-specific bias, RMSE, boundary rates and practical criteria |
| `results/protocol.json` | Reproduction settings and criteria |
| `results/validation.json` | Numerical checks, result summaries, timing, versions and provenance |
| `results/trajectory_comparison.csv` | 18 rows comparing displayed paths and simulation frequencies |
| `results/trajectory_examples.json` | The 18 displayed paths, parameter sources, protocol and checks |
| `results/late_success_examples.json` | 18 additional success-selected paths, candidate audit, parameters and 500-seed summaries |
| `figures/*.png` | Three estimation/recovery figures, two fixed-seed maze comparisons and two success-selected comparisons |

`../ccm/sr_beta.py` implements the model. `src/fit.py` handles optimization, `src/experiment.py` defines both experiments, and `src/plot_results.py` renders their figures. `src/trajectory_examples.py` generates the fixed-seed comparisons and `src/plot_trajectories.py` draws them. `src/late_success_examples.py` and `src/plot_late_successes.py` provide the supplemental successful late-trial gallery. `src/run.py` orchestrates the main phase. Empty CSV fields denote quantities that do not apply, such as held-out scores for full-data fits or fixed-β controls for β≠1 generators.
