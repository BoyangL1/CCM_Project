"""Finite prediction horizons, not online search or a change in gamma.

k counts transitions AFTER the candidate next state: v_k includes time 0..k.
Every horizon learns from the same transition; infinity uses original SR TD(0).
"""

import numpy as np
from numba import njit

NAME = "limited_planning"
LEVELS = (-1, 16, 8, 6, 4, 1)  # -1 denotes infinity everywhere on disk.
# k=6 was inserted after the validation-only pilot to resolve the k=8..4 gap.
# k=32 remains in the pilot record, but is redundant with the near-baseline k=16.
PILOT_LEVELS = (-1, 32, 16, 8, 6, 4, 1)
RECOVERY_LEVELS = (-1, 32, 24, 16, 12, 8, 6, 4, 2, 1, 0)


def initial_bank(gamma, transition, max_horizon, goal):
    """sum_{j=0}^h gamma**j P0**j e_goal, using ONLY the released prior P0."""
    reward = np.zeros(len(transition))
    reward[goal] = 1.0
    bank = np.empty((max_horizon + 1, len(transition)))
    bank[0] = reward
    for h in range(1, max_horizon + 1):
        bank[h] = reward + gamma * transition @ bank[h - 1]
    return bank


@njit(cache=True)
def update_bank(bank, state, nxt, alpha, gamma):
    # Descending order implements old-value/simultaneous updates, even for self-loops.
    # Call only for nonterminal departure states, exactly like the source SR.
    for h in range(len(bank) - 1, 0, -1):
        bank[h, state] += alpha * (gamma * bank[h - 1, nxt] - bank[h, state])
