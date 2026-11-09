# Original SR behavior simulation: source audit

This phase audits and translates the released behavior-generation protocol. It is separate from Phase 3's likelihood check and Phase 4's likelihood-derived softmax generator. The original files remain unmodified. Source links below are relative to this document; line numbers refer to those original files.

## Human inputs and the archived sample layout

[SR_TD.m](../original_code/Modelling/SR/SR_TD.m), lines 1–7, ships with rat inputs active and the human inputs commented out. The human branch uses `human_params.mat` and `humans.mat`; the Python translation selects that branch explicitly. Each participant retains the original fitted alpha and gamma, with no fitting or parameter adjustment to match the simulation archive.

The script's default is ten samples per participant (line 11). However, both [Modelling/SR/human_SR.mat](../data/raw/Modelling/SR/human_SR.mat) and [Analyses/Humans/SR.mat](../data/raw/Analyses/Humans/SR.mat) contain `SR` and `SR_succ` of shape `(1800, 25, 10)`. This is **18 participants × 100 simulated sessions per participant**, with each participant's 100 sessions contiguous along the first axis. This interpretation is explicitly supported by [SuccessAnalysis_individuals.m](../original_code/Analyses/Humans/SuccessAnalysis_individuals.m): line 7 sets 18 participants, line 31 uses `n_ppt*100`, and lines 58–64 construct participant masks using `reshape(repmat(tmp_ppt_id,100,1),1,[])`. The column-major MATLAB reshape creates consecutive blocks of 100.

Using 100 repetitions matches the archived human experiment's sample count; it is an explicit departure from the published script's default of ten. The archive does not supply an identified random seed or enough provenance to promise the same random-number stream.

Independent integrity checks found that the two MAT files have equal success arrays and all 450,000 trajectory cells match exactly. Every archived trajectory uses its maze's designated trial start, every transition is legal, no trajectory visits the goal before its last state, and every failed trial contains exactly 45 transitions.

## States, transitions, and termination

- The source uses a 10 × 10 grid with one-based row-major state numbers. MATLAB goal 34 is Python goal 33. [coords2state.m](../original_code/Standard%20Functions%20(add%20to%20path)/coords2state.m), line 4, maps `(x,y)` to `10*(mod(y-1,10))+x`.
- The action order is north, east, south, west. [action2state.m](../original_code/Standard%20Functions%20(add%20to%20path)/action2state.m), lines 5–16, maps a permitted action to the adjacent state and leaves state unchanged for a blocked action. The behavior policy samples permitted actions only; it does not intentionally sample walls.
- [map2allowed.m](../original_code/Standard%20Functions%20(add%20to%20path)/map2allowed.m) treats destination maze values at least zero as traversable. Its Boolean entries mark permitted actions despite a misleading source comment.
- Starts come from the maze marker equal to the trial index, not from the observed human starting state: `SR_TD.m`, lines 47–48. This preserves the original handling of the two design-versus-observation start discrepancies in the human data.
- The limit is **45 transitions**, therefore at most 46 recorded states, including the start: lines 9, 51, and 72. The SR update occurs before the success test. A goal reached on transition 45 is a success because the goal condition precedes the timeout branch: lines 67–81.

## Initialization and action policy

For each participant, the source initializes

\[
M_0=(I-\gamma T)^{-1},\qquad w_s=\mathbf 1\{s=\mathrm{goal}\}.
\]

`T` is the released `train_T.mat`; `w` is fixed, and alpha/gamma are the participant's released fitted parameters (`SR_TD.m`, lines 21–29). Each independent simulation session starts `old_M=M_0` (lines 31–35).

Action values are the **successor states' values**, with `V=M*w`; this behavior script does not use the likelihood softmax or a fitted inverse temperature. At each maze, epsilon is initialized to 0.11, then reduced by 0.01 before each trial, yielding 0.10, 0.09, …, 0.01 up to floating-point representation (lines 41–59).

At every step, the script draws one uniform random number to choose exploitation versus exploration. Exploitation chooses the legal successor state with maximum `V`. Exploration samples uniformly among legal actions. [GreedyChoose.m](../original_code/Modelling/SR/GreedyChoose.m), lines 12–15, resolves **exactly equal** maximum values by random sampling; near equality is not a tie. A uniquely best exploiting action requires no additional random choice. Exploration and tied exploitation call MATLAB `datasample`; its low-level random-number consumption is not assumed to match NumPy.

## Learning, traces, and human-history replay

Both simulated transitions and human-history transitions use accumulating eligibility traces with lambda fixed at 0.5. The update is

\[
E_s\leftarrow E_s+1,\qquad
M\leftarrow M+\alpha E^\top\left[\mathbf 1_s+\gamma M(s',:)-M(s,:)\right],\qquad
E\leftarrow\gamma\lambda E.
\]

See [TD_trace_update.m](../original_code/Modelling/SR/TD_trace_update.m), line 5, and `SR_TD.m`, lines 15 and 67–69. This is TD(lambda), not the TD(0) update used by the historical likelihood-derived generator.

There are **two separate SR memories**, whose distinction is essential:

1. At the start of each maze, the simulated memory is copied from `old_M`: `M=old_M` (line 39).
2. The agent's simulated experience updates `M`, which persists across that maze's ten simulated trials.
3. After every simulated trial, the source replays that participant's corresponding real human trajectory into the separate `old_M` (lines 87–98).
4. The replay updates do **not** modify `M` during the current maze. The accumulated human-history memory is copied into `M` when the next maze begins. Simulated updates from the previous maze are discarded at this copy.
5. Both `E` and `old_E` reset to zero at every trial (lines 44–45). The memories themselves do not reset each trial.

Human replay includes every recorded transition, including transitions after the first goal visit. It is not capped at 45 steps and is not truncated using the likelihood preprocessing. Empty human trajectories contribute no updates. Post-goal replay can update the goal's own SR row, so the implementation must not force the goal value to remain one.

This is a generative policy with human-history conditioning between mazes. It does not establish that a fully autonomous agent trained solely on its own prior simulated mazes has identical behavior.

## Goal-column projection and exact-tie sensitivity

Because reward is permanently one-hot at the goal and the TD matrix update acts separately on every column, the policy-relevant vector `v=M[:, goal]` has the closed update

\[
v\leftarrow v+(\alpha E)\left[\mathbf 1\{s=\mathrm{goal}\}+\gamma v_{s'}-v_s\right].
\]

Tracking this vector and its separate replay copy is mathematically equivalent to tracking the complete SR matrices for this fixed reward. It does not authorize changing the initialization or the exact-equality tie rule. Full-matrix tests are appropriate for checking the projected implementation.

An independent numerical audit compared `scipy.linalg.inv(I-gamma*T)[:,33]` with the same column from a linear solve and with solving only the goal column. Values differed by roughly 3 × 10⁻¹⁷ to 2 × 10⁻¹⁶, yet the exact maximizing-action sets differed at **61–143 of the 250 design starts per participant** when comparing the inverse and full solve. These comparisons use the initial map at each design start to expose tie sensitivity; they are not counts of decisions made during an actual complete simulation.

Consequently, use a full inverse as the original source does and preserve exact greedy ties. This is still not a guarantee of matching MATLAB's floating-point arithmetic, BLAS/LAPACK implementation, or random stream. Matching equations and protocol is distinct from bitwise trajectory reproduction. The preserved original trajectory archive supplies the behavioral reference for aggregate comparisons.

## Independent archived behavior benchmarks

These values were calculated directly from the archived 450,000 trajectories, using the shared design starts and shortest-path distances in grid transitions:

| Quantity | Archived value |
|---|---:|
| Overall goal-reaching rate | 0.7565777778 |
| Trial 1 goal-reaching rate | 0.6242888889 |
| Trial 10 goal-reaching rate | 0.9279555556 |
| Mean observed path length | 26.0676177778 |
| Mean design optimal path length | 12.6440000000 |
| Mean all-trial observed EPL | 13.4236177778 |
| Mean EPL among successful trials | 7.4492745110 |

All-trial observed EPL includes the capped path arithmetic of failed trials. It is not completed-route efficiency. Success-only EPL is also descriptive: the set of successful trials can change across protocols or trial numbers. Success trajectories must therefore be inspected alongside EPL curves and the cap-only reference.

Before inspecting Python simulation results, the independent audit proposed practical comparison tolerances of 2 percentage points for overall success, 3 points for each trial, 5 points for each participant, and one transition for overall mean observed EPL. The actual run's protocol and validation outputs specify its enforced checks. These practical tolerances are not a statistical equivalence test and must not be relaxed after inspecting results merely to obtain a pass.

Monte Carlo intervals should retain complete repeated simulation sessions as the independent unit, preserving dependence among the 25 mazes and ten trials within a session. They condition on these 18 parameter pairs, their recorded histories, and the fixed maze design; they are not confidence intervals for a wider human population. There is no basis to demand identical random trajectories or equal sample means from independent stochastic runs.

## Figures and the memory-decay extension

[src/plot_results.py](src/plot_results.py) reads saved phase summaries and writes goal-reaching, EPL, and participant-comparison figures as PNG and PDF. It does not resimulate, smooth trajectories, or impose monotonic improvement. The two EPL panels distinguish all observed paths from successful paths only. Supplied Monte Carlo intervals are shown only for summaries with interval columns.

These figures use only Phase 3.5 results: the original archived simulations and the Python translation. [Phase 5](../phase_05_memory_decay/README.md) separately extends this behavior protocol with decay toward the pretrained representation after each trial in both simulated `M` and human-replayed `old_M`. The extension requires exact agreement with this phase's seeded trajectories at delta zero. Its decay results and their interpretation belong to the separate Phase 5 report.
