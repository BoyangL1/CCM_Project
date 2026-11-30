# Human and model trajectory heatmaps

18 participant PNGs compare **Human | Hybrid | Pure SR | Model-based | Model-free**. Each row is a separate maze (21–25); each heatmap pools all ten trials in that maze. The trained hybrid remains the only retained primary Phase06 model. The other models are diagnostics in this separate comparison, with fitted baseline parameters and seeds retained for reproducibility.

## Reading the figures

Heat is the **fraction of recorded grid-state visits**, including the start, revisits and first goal arrival. Each participant/model/maze panel sums to one over traversable cells. It is not elapsed dwell time, probability of reaching a cell at least once, or per-trial averaged density: longer paths contribute more visits. Human panels pool 10 observed paths; model panels pool 1,000 paths (100 seeds × ten trials). Model maps consequently average more sampling variation.

Within a maze, all five columns and all 18 participants use the same linear color scale. Different maze rows have separately labelled scales. Walls are masked; the star marks the fixed goal. Success rates and occupancy total variation (TV) are recorded in `results/metrics.csv`: goal-cell intensity depends on both success and path length. TV is half the sum of absolute cell-probability differences from the matched human panel; zero means identical empirical visitation distributions. It is not next-action accuracy or whole-trajectory exact match. With only ten human paths per maze, noisy human sampling limits how closely model distributions can match.

| Model | Mean occupancy TV ↓ | Goal reaching | Mean EPL | Mean steps |
|---|---:|---:|---:|---:|
| human | 0.000 | 97.78% | 2.808 | 15.388 |
| hybrid | 0.243 | 99.43% | 3.032 | 15.612 |
| sr | 0.543 | 12.73% | 30.435 | 43.015 |
| mb | 0.406 | 57.29% | 17.877 | 30.457 |
| mf | 0.528 | 4.87% | 31.803 | 44.383 |

The TV summary averages the 90 participant/maze pairs equally. All unsuccessful trials are retained. EPL is observed transitions minus shortest distance, so failed-path EPL is not completed-route inefficiency.

## Matched protocol and model differences

- Human paths come directly from the raw dataset; hybrid paths are the saved Phase06 evaluation paths: maze21–25, first grid goal or45 transitions, recorded initial cell, 18 participants. The hybrid checkpoint and path hashes are verified against `results/validation.json` in the parent Phase06 directory before analysis.
- **Pure SR** uses each participant's existing training-only alpha/gamma/beta, TD(0), and pretrained goal-value column, without hybrid map/history features or its temperature0.8 scaling.
- **Model-based** fits gamma and beta using human maze1–15 only. Its binary wall beliefs start open and update from the current cell and four neighboring cells. It plans on this learned belief map, preserving source path-node discount and unreachable-path conventions.
- **Model-free** fits alpha/gamma/beta using human maze1–15 only. It retains the source PreQ initialization and source policy that values candidate successor states by maxQ, plus the original Q-learning update.
- All three baselines use a **fitted-beta softmax likelihood policy**, not the release's distinct epsilon-greedy behavioral simulator. Adding beta to MB/MF avoids comparing their fixed-beta1 variants with an adjustable-temperature SR by default; it remains an explicitly documented extension.
- Before free simulation, each baseline replays only human training mazes1–15 to warm its memory. It then generates its own actions and memories through mazes16–25; simulated16–20 experiences precede the evaluated block. No human validation/test path is replayed. All models use seeds1000–1099 and the same externally supplied starting cells; different paths consume different random draws.

**Information assumptions differ:** hybrid can use exact shortest distances from the complete testing map; MB uses locally observed beliefs; SR/MF retain strong source initial priors. The open-maze initialization and known goal do not reproduce an agent learning these from scratch through finite training trials. This comparison matches trial conditions, not model knowledge or parameter counts. Mazes21–25 were previously examined, so this is reused exploratory evaluation, not a new untouched benchmark. The saved figures describe occupancy fidelity, not identification of human cognitive mechanisms.

## Participant figures

- [Participant 01](figures/participant_01_heatmaps.png)
- [Participant 02](figures/participant_02_heatmaps.png)
- [Participant 03](figures/participant_03_heatmaps.png)
- [Participant 04](figures/participant_04_heatmaps.png)
- [Participant 05](figures/participant_05_heatmaps.png)
- [Participant 06](figures/participant_06_heatmaps.png)
- [Participant 07](figures/participant_07_heatmaps.png)
- [Participant 08](figures/participant_08_heatmaps.png)
- [Participant 09](figures/participant_09_heatmaps.png)
- [Participant 10](figures/participant_10_heatmaps.png)
- [Participant 11](figures/participant_11_heatmaps.png)
- [Participant 12](figures/participant_12_heatmaps.png)
- [Participant 13](figures/participant_13_heatmaps.png)
- [Participant 14](figures/participant_14_heatmaps.png)
- [Participant 15](figures/participant_15_heatmaps.png)
- [Participant 16](figures/participant_16_heatmaps.png)
- [Participant 17](figures/participant_17_heatmaps.png)
- [Participant 18](figures/participant_18_heatmaps.png)

[Summary of participant occupancy differences](figures/occupancy_similarity_summary.png).

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/compare_heatmaps.py
# Replot saved probabilities without fitting or simulating:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/compare_heatmaps.py --figures-only
```

Only four files are retained in `results/`:

- `occupancy.npz`: raw visit counts and normalized probabilities.
- `metrics.csv`: every participant/maze/model comparison.
- `baseline_parameters.csv`: training-only parameters and fit diagnostics.
- `validation.json`: checks, test summary, protocol, seeds and source hashes. Original fit provenance is preserved separately from the current rendering provenance.

Baseline paths are checked in memory and can be regenerated with `simulate_baseline` from the saved parameters and seeds; no duplicate trajectory archive is retained. `--figures-only` uses the saved occupancy and metrics without fitting or simulating. All figures are PNG.
