# Phase 08 — Mechanism checks

- [Memory components](memory_components/README.md): separate route and visit forgetting.
- [Forgetting recovery](forgetting_recovery/README.md): identify SR-only versus all-memory forgetting.
- [Joint recovery](joint_constraints_recovery/README.md): identify forgetting plus lapses.
- [Participant bootstrap](participant_bootstrap/README.md): check sensitivity to participant composition.

All experiments use the frozen local Hybrid and 18 fitted participants: training mazes 1–15, calibration 16–20, evaluation 21–25; ten trials per maze, 45-move cap. Failures remain. Informative SR initialization remains; global-map policy features are absent. SR learns online and persists across mazes; route/maze-visit memories reset each maze, within-trial memories each trial.

These are exploratory simulations on previously inspected mazes, not clinical validation. Baseline parameters stay fixed. Each folder contains its command, one final PNG and compact results; `results/protocol.json` records detailed settings. Run commands from the project root.
