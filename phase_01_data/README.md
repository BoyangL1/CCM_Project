# Phase 01 — Human data and source audit

Load and validate the public [de Cothi et al. v1 release](https://doi.org/10.5281/zenodo.6734981). This phase prepares the shared data; it fits no models.

## Run

From the repository root, after installing the requirements and verifying the source data:

```bash
python phase_01_data/src/run.py
# Regenerate the trajectory gallery only:
python phase_01_data/src/examples.py
```

## Data conventions

- 18 participants × 25 mazes × 10 trials = **4,500 trials**, containing **76,875 recorded moves**.
- Each maze is a 10 × 10 grid. Source states are numbered 1–100; Python states are 0–99. The fixed goal is source state 34, Python state 33. Actions are north, east, south, west.
- Participant IDs are public dataset row indices, not names or recovered personal identifiers.
- Source success labels and exact grid-goal visits are distinct. Original labels give 4,272 successes (94.93%). Keep failures and discrepancies; do not replace labels with a derived endpoint measure.
- The data export retains complete recorded paths. Likelihood scoring in Phase 03 stops at first goal arrival, leaving 75,554 actions.

The checks pass for dimensions, legal transitions, traversable states, and identical trajectory copies. The retained discrepancies are 36 actual/design-start mismatches, 39 success-labeled paths with no grid-goal visit, 23 failure-labeled paths with a grid-goal visit, and 239 paths continuing after their first goal visit. The release does not resolve these into corrected labels.

## Files

| Location | Purpose |
|---|---|
| `results/dataset_summary.csv` | Counts, source parameter bounds, and stored likelihood totals |
| `results/data_discrepancies.csv` | Exact trial IDs for source inconsistencies |
| `results/validation.json` | Dataset checks; PASS does not mean no source discrepancies |
| `results/example_figure_manifest.csv` | Figure selections, source IDs, and displayed/full path lengths |
| `../data/processed/` | Normalized trials, trajectories, mazes, and published parameters |
| `figures/` | PNG task illustrations and recorded human trajectories |

Start with [one maze](figures/example_maze.png), [all layouts](figures/maze_layouts_25.png), or the [trajectory atlas](figures/trajectory_atlas_25_mazes.png). The 25 individual maze examples use participant 15, trial 1 throughout, without filtering failures. Other panels compare trials, participants, path lengths, or source discrepancies; their rules are in the manifest. They illustrate the data and are not representative-sample estimates.

Orange circles mark actual starts, green stars the goal, magenta squares endpoints, and blue diamonds design starts when different. Trajectory color denotes move order, not time. Paths retain their full recorded endpoint except explicitly labeled prefix panels. Changing starts prevent the ten-trial examples alone from establishing a learning effect.

The original MATLAB files remain unchanged in `original_code/`. In particular, the likelihood model uses softmax/TD(0), while the original behavioral simulator uses epsilon-greedy choices, eligibility traces, and prior-maze human replay. Later phases keep these protocols separate.
