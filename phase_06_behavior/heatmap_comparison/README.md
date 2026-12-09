# Supplementary occupancy comparison

The 18 participant PNGs compare **Human | Full-map Hybrid | Pure SR | MB | MF** on mazes 21–25. Each row pools ten trials from one maze. This diagnostic assesses visited locations, not next-action prediction or identification of a cognitive mechanism.

## Reading the figures

Heat is the fraction of state visits, including starts, repeated visits, and the first goal arrival. Each panel sums to one; longer paths contribute more visits. Human panels contain ten paths; model panels pool 100 seeds × ten paths. Scales are shared across models and participants within each maze, with a separate scale per maze. Walls are masked and the star marks the goal.

Total variation (TV) is half the summed absolute difference from the corresponding human visitation distribution. Zero indicates identical empirical occupancy. Values below average the 90 participant/maze pairs equally; all failures remain included.

| Model | Mean TV | Goal reaching | Mean capped EPL |
|---|---:|---:|---:|
| human | 0.000 | 97.78% | 2.808 |
| hybrid | 0.243 | 99.43% | 3.032 |
| sr | 0.543 | 12.73% | 30.435 |
| mb | 0.406 | 57.29% | 17.877 |
| mf | 0.528 | 4.87% | 31.803 |

EPL is observed moves minus shortest distance. Timeout lengths are capped and do not measure eventual completed-route inefficiency. Ten observed human paths per maze also limit the precision of the human reference.

## Protocol and scope

SR uses the saved Phase 06 participant estimates. MB and MF fit human mazes 1–15 only, adding fitted inverse temperature to the released likelihood policies. All baselines warm memory on these training paths, then act autonomously through mazes 16–25; mazes 21–25 are evaluated. Paths stop at the goal or 45 moves, with seeds 1000–1099 and recorded starts. Human evaluation paths are not replayed. Hybrid uses its saved Phase 06 trajectories.

Information differs: full-map Hybrid receives complete geometry; MB learns wall beliefs from the current cell and its neighbors; SR/MF retain the source initial priors. These fitted-softmax baselines also differ from the original epsilon-greedy behavioral simulator. Earlier inspection of evaluation mazes makes the comparison exploratory. Occupancy similarity alone does not establish a human strategy.

## Reproduce and files

Run from the project root:

```bash
# Redraw saved occupancy; no fitting or simulation.
python phase_06_behavior/src/compare_heatmaps.py --figures-only
# Expensive: fit MB/MF, simulate baselines, audit, and plot.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/compare_heatmaps.py
```

`results/` contains `occupancy.npz` (counts and probabilities), `metrics.csv` (all comparisons), `baseline_parameters.csv` (training fits), and `validation.json` (protocol, checks, and provenance). Baseline paths are checked in memory, then discarded; no duplicate trajectory archive is retained.

`figures/participant_01_heatmaps.png` through `participant_18_heatmaps.png` show each participant. [occupancy_similarity_summary.png](figures/occupancy_similarity_summary.png) summarizes participant/model TV. All figures are PNG.
