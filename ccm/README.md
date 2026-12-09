# Shared numerical modules

The phase runners use these functions instead of maintaining separate model copies. States are zero-based, the fixed goal is state 33, and action order is north/east/south/west.

| Module | Role |
|---|---|
| `data.py` | Load unchanged human data, preserve source labels, construct legal moves |
| `astar.py` | Shortest paths for evaluation and source checks |
| `sr.py` | Original softmax/TD(0) SR likelihood; goal-column projection and gradients |
| `other_models.py` | Original MB and MF likelihood conventions |
| `sr_beta.py` | Free inverse temperature and likelihood-consistent SR simulation |
| `navigation_baselines.py` | Train-only MB/MF fitting and autonomous SR/MB/MF rollouts |
| `sr_behavior.py` | Separate released epsilon-greedy/TD(lambda) simulator with human-history replay |
| `sr_behavior_decay.py` | Phase 05 decay of simulated and human-history memories |
| `sr_decay.py` | Legacy softmax decay kernel retained for independent equivalence tests |
| `provenance.py` | Strict archived-source verification with explicit cleanup hash pairs |

For the current paper, follow `data.py` → `sr.py`/`sr_beta.py` → Phase 06 features/policy/simulation → Phase 07 constraints. Phase 03.5/05 uses a different behavior protocol; its results are not interchangeable with Phase 07.

SR stores the goal column because reward occurs only at the fixed goal. That projection preserves the relevant updates; it does not mean the model has a learned complete maze map. The initial transition prior is informative. MB observes nearby walls; MF deliberately retains the released next-state-max-Q scoring convention.

Some short numerical files retain their original formatting because fitted checkpoints verify their exact source hashes. Tests compare the implementations with independent matrix updates, gradients and released outputs. Changes to a numerical model require new validation and, where applicable, new fitted results.
