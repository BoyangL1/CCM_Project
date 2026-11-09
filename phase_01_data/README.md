# Phase 01 — Human data and source audit

## Purpose

Establish what the paper-associated v1 release contains before using its trajectories or implementing a model.

## Input

The unmodified [Zenodo v1 release](https://doi.org/10.5281/zenodo.6734981), also identified by [GitHub tag v1](https://github.com/willdecothi/Predictive-maps-in-rats-and-humans/tree/v1). The archive, original MATLAB data, and checksum manifest are in `../data/raw/`; MATLAB source files retain their original relative paths in `../original_code/`.

The inspected human inputs are:

| File under `data/raw/` | Actual variables and meaning |
| --- | --- |
| `Analyses/Humans/humans.mat` | `humans`: 18 × 25 × 10 cell array of grid trajectories. `human_succ`: same-shaped recorded task success labels. `human_diff`, `human_sin_ang`, `human_cos_ang`: diffusion/direction metrics, **not** path length. |
| `Standard Functions (add to path)/humans.mat` | A second copy of `humans` and `human_succ`; trajectories are checked against the analysis copy. |
| `Standard Functions (add to path)/mazes.mat` | `mazes`: 25 cells containing 10 × 10 integer grids. −1 means missing/blocked, 0 means ordinary open floor, and 1–10 mark design starts for each trial. |
| `Modelling/SR/human_params.mat` | `ppt_params`: 18 × 2, columns α, γ. |
| `Modelling/Model-based/human_params.mat` | `ppt_params`: 18 × 1, γ only. |
| `Modelling/Model-free/human_params.mat` | `ppt_params`: 18 × 2, columns α, γ. |
| `Analyses/Humans/likelihoods_individuals.mat` | `SR_llik`, `MB_llik`, `Q_llik`: stored per-action log-likelihood cells; sum within trials and across participants for replication targets. `*_acts` are also present. |
| `Modelling/SR/train_T.mat` | `T`: 100 × 100 pretrained transition matrix used in the SR initializer. |
| `Modelling/Model-free/PreQ.mat` | `PreQ`: 100 × 4 initial Q exponents; missing actions have NaNs. |

Participant IDs 1–18, maze IDs 1–25, and trial IDs 1–10 are array indices, not recovered personal identifiers. No original participant identity mapping is supplied by these variables.

## Methods

Run from the project root:

```bash
python phase_01_data/src/run.py
```

`ccm/data.py` loads the actual MATLAB variables and exports normalized files. MATLAB states 1–100 run west to east, then north to south. Source coordinates are `state = 10*(y-1)+x`; internal Python states subtract one. All CSV/JSONL state identifiers explicitly use source numbering. Actions are north, east, south, west. The fixed goal is MATLAB state **34**, or `(x,y)=(4,4)`, Python state 33. This is established by `action2state.m`, `SR_lik.m`, and the reward initialization, rather than by filenames. `map2allowed.m` actually returns true for allowed destinations; its opening comment is misleading.

Important inspected source locations under `original_code/`:

- `Standard Functions (add to path)/{state2coords,coords2state,state2action,action2state,map2allowed,ASTARPATH}.m` define coordinates, legal actions, rewards, and the original A*.
- `Modelling/SR/{SR_lik,TD_update,SoftmaxLike,SR_TD,TD_trace_update}.m` define likelihood replay and simulation. `SR_lik.m` initializes M once per participant, outside the maze and trial loops, so **learned M carries over between all trials and mazes**. Its initialization is `(I−γT)⁻¹` and reward is one at state 34. Likelihood replay uses one-step TD without eligibility traces. The original simulator uses eligibility traces with λ=0.5 and a different policy. These must not be silently conflated.
- `Modelling/Model-based/{MB_lik,SoftmaxMB,update_bliefs,MB_planning}.m` and `Modelling/Model-free/{Q_lik,Q_update,SoftmaxLikeQ}.m` define the other likelihood targets.
- `Analyses/Humans/SuccessAnalysis_individuals.m` uses the supplied `human_succ` labels; `DiffusionAnalysis.m` establishes the meanings of `human_diff`, `human_sin_ang`, and `human_cos_ang`.

The release's task labels and discretized goal visits differ in some trials. Keep both; do not overwrite labels or drop failures. Likelihood routines stop at the first grid-goal arrival. The data export and observed-path EPL preserve the entire recorded trajectory. These are intentionally different endpoints, documented in Phase 02.

## Outputs

- `results/dataset_summary.csv`: one-row actual dataset counts, anomalies, bound checks, and stored LL totals.
- `results/data_discrepancies.csv`: exact trial IDs for start and goal/label discrepancies.
- `results/validation.json`: machine-readable checks and results.
- `figures/example_maze.png`: real participant 15, maze 11, trial 1, showing maze, actual start, fixed goal, and full human trajectory.
- [Example figure gallery](figures/README.md): **34 additional PNGs**, listed below, alongside the original example (35 PNGs total).
- `results/example_figure_manifest.csv`: panel-level source participant/maze/trial IDs, recorded labels, source state IDs, full/displayed transition counts, and explicit selection rules for the new examples.
- `../data/processed/human_trials.csv`, `human_trajectories.jsonl`, `mazes.npz`, `original_parameters.csv`: normalized data and original fitted parameters. JSONL states remain one-based; the NPZ explicitly names its zero-based goal field.

| Figure | Content |
|---|---|
| `figures/maze_layouts_25.png` | All original layouts with numbered **design** starts 1–10 and fixed goal. |
| `figures/trajectory_atlas_25_mazes.png` | Participant 15, trial 1 across all 25 mazes, without outcome filtering. |
| `figures/maze_examples/maze_XX_p15_trial_01.png` | The same 25 real examples as separate, larger plots with source coordinates. |
| `figures/successful_trajectory_examples.png` | Six successes spanning different recorded lengths, participants, and mazes. |
| `figures/failed_trajectory_examples.png` | Six failure-labeled trials without a grid-goal visit. |
| `figures/trials_01_to_10_p15_maze_11.png` | All ten trials for participant 15 in maze 11. |
| `figures/trials_01_to_10_p01_maze_01.png` | All ten trials for participant 1 in maze 1, including failures. |
| `figures/participants_01_to_18_maze_11_trial_01.png` | All 18 participants on the same maze and trial, with the same actual start. |
| `figures/source_discrepancy_examples.png` | Six documented start/label/goal and post-goal-movement examples. |
| `figures/trajectory_progression_p10_maze14_trial02.png` | First quarter, first half, and full path of one recorded trial. |

Regenerate only the new example figures with `python phase_01_data/src/examples.py`; the full Phase 01 runner also generates them. The atlas fixes participant 15 and trial 1 across mazes, retaining its failure in maze 3. Success and failure galleries intentionally span path lengths, using fixed length targets, distinct participants/mazes, and ID-based tie-breaking; they are illustrative, not a representative statistical sample. Exact panel selections are recorded in the manifest.

Orange circles show actual starts, green stars the fixed grid goal, magenta open squares endpoints, and blue open diamonds design starts when they differ. Trajectory color indicates recorded transition order, **not elapsed time**. Revisited segments can overlap. Paths are neither smoothed nor capped at 45 steps and are kept through their full recorded endpoint; only the explicitly labeled progression panels show prefixes. The ten-trial displays have varying starts and do not, by themselves, establish learning. Source success labels and exact grid-goal visits are displayed separately.

## Validation

**PASS** for dataset loading, provenance inspection, dimensions, legal states/transitions, and faithful preservation of labels. This status does not claim the source has no discrepancies.

Observed: **18 participants × 25 mazes × 10 trials = 4,500 nonempty trials**, with **76,875 recorded transitions**. Success labels report **4,272 successes and 228 failures (94.93%)**. All recorded states are traversable and every transition is cardinal and legal.

Source discrepancies, retained and explicitly reported:

- All 18 participants begin maze 2, trial 8 at state 41; the maze labels instead specify state 96. All 18 begin maze 18, trial 7 at state 92; the maze label specifies state 93. Human EPL uses actual starts. Simulations following the original design use maze-label starts.
- 39 successful trials never visit exact grid-goal state 34. Conversely, 23 failed trials do visit it. There are 69 disagreements between success labels and the final state being the goal. The release does not provide enough continuous position/timing data here to resolve these discrepancies; no correction is invented.
- 239 trajectories continue after their first goal-state visit. Goal visitation is distinct from the experiment's rewarded success (which required waiting at the goal).
- **6/18 SR α values are within 10⁻⁵ of the upper bound 1.** Recovery must examine this boundary.

Stored total log likelihoods: **SR −83,151.1644765794; MB −83,733.6036167973; MF −85,081.5418921462**. Reproduction is tested in Phase 03; these are not yet evidence of a Python match.

The original likelihood MATLAB files contain code defects (for example, `SoftmaxLike.m` declares but does not assign its action output). Originals remain unchanged; necessary port corrections and replication evidence belong in Phase 03.

## Next step

Phase 02: validate the original A* logic and compute EPL for every human trial, retaining failure and censoring flags.
