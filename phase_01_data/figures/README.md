# Phase 01 example figure gallery

35 PNGs: the original example, nine new overview figures, and 25 individual maze examples. All paths are recorded human data.

- [Original example](example_maze.png): participant 15, maze 11, trial 1.
- [All 25 layouts, numbered design starts, and fixed goal](maze_layouts_25.png)
- [Participant 15, trial 1 across all 25 mazes](trajectory_atlas_25_mazes.png)
- [Six successful trajectories with varied recorded lengths](successful_trajectory_examples.png)
- [Six failed trajectories without an exact grid-goal visit](failed_trajectory_examples.png)
- [All ten trials: participant 15, maze 11](trials_01_to_10_p15_maze_11.png)
- [All ten trials: participant 1, maze 1](trials_01_to_10_p01_maze_01.png)
- [Same maze/trial across all 18 participants](participants_01_to_18_maze_11_trial_01.png)
- [Start mismatches, label/goal discrepancies, post-goal movement](source_discrepancy_examples.png)
- [Quarter, half, and full prefixes of one real trajectory](trajectory_progression_p10_maze14_trial02.png)

## Individual maze examples

Fixed participant 15 and trial 1 for every maze; no outcome filtering. Maze 3 is labeled failure.

[Maze 01](maze_examples/maze_01_p15_trial_01.png) | [Maze 02](maze_examples/maze_02_p15_trial_01.png) | [Maze 03](maze_examples/maze_03_p15_trial_01.png) | [Maze 04](maze_examples/maze_04_p15_trial_01.png) | [Maze 05](maze_examples/maze_05_p15_trial_01.png) | [Maze 06](maze_examples/maze_06_p15_trial_01.png) | [Maze 07](maze_examples/maze_07_p15_trial_01.png) | [Maze 08](maze_examples/maze_08_p15_trial_01.png) | [Maze 09](maze_examples/maze_09_p15_trial_01.png) | [Maze 10](maze_examples/maze_10_p15_trial_01.png) | [Maze 11](maze_examples/maze_11_p15_trial_01.png) | [Maze 12](maze_examples/maze_12_p15_trial_01.png) | [Maze 13](maze_examples/maze_13_p15_trial_01.png) | [Maze 14](maze_examples/maze_14_p15_trial_01.png) | [Maze 15](maze_examples/maze_15_p15_trial_01.png) | [Maze 16](maze_examples/maze_16_p15_trial_01.png) | [Maze 17](maze_examples/maze_17_p15_trial_01.png) | [Maze 18](maze_examples/maze_18_p15_trial_01.png) | [Maze 19](maze_examples/maze_19_p15_trial_01.png) | [Maze 20](maze_examples/maze_20_p15_trial_01.png) | [Maze 21](maze_examples/maze_21_p15_trial_01.png) | [Maze 22](maze_examples/maze_22_p15_trial_01.png) | [Maze 23](maze_examples/maze_23_p15_trial_01.png) | [Maze 24](maze_examples/maze_24_p15_trial_01.png) | [Maze 25](maze_examples/maze_25_p15_trial_01.png)

## Reading the figures

Orange circle: actual start; green star: fixed goal; magenta open square: recorded endpoint (current endpoint in prefix panels); blue open diamond: design start when different. Path color runs from early purple to late yellow and denotes transition order, not elapsed time. Overlapping/revisited segments may occlude each other. Success/failure is the original task label, separate from exact grid-goal visitation. Each panel shows the full recorded path except the explicitly labeled progression prefixes. Actual human paths are not capped at 45 steps.

The ten-trial panels use different starts and are descriptive examples, not a learning-effect test. The success/failure galleries are selected to illustrate varied lengths, not a representative statistical sample.

Reproduce with `python phase_01_data/src/examples.py`, or rerun `python phase_01_data/src/run.py`. [Panel source IDs and selection rules](../results/example_figure_manifest.csv).
