"""Hybrid features without access to the current maze's nonlocal layout.

The policy still knows coordinates and the goal, and retains its informative
SR prior and own causal history. This removes layout inputs, not all priors.
"""
import numpy as np
from numba import njit

from ccm.data import GOAL
from phase_06_behavior.src.features import NAMES


REMOVED_FEATURES = (1, 9, 10, 11, 14)
RETAINED_FEATURES = tuple(i for i in range(len(NAMES)) if i not in REMOVED_FEATURES)


@njit(cache=True)
def action_features(state, previous, trial, step, values, beta, neighbors,
                    visits, history, edges):
    """Keep Phase 6's feature slots, accepting only the current adjacency row.

    ``neighbors`` has four entries. No distance or full adjacency array is
    accepted, and removed features remain zero without being calculated.
    """
    x = np.zeros((4, len(NAMES)))
    sy, sx = state // 10, state % 10
    md = abs(sy - GOAL // 10) + abs(sx - GOAL % 10)
    for a in range(4):
        nxt = neighbors[a]
        if nxt < 0:
            continue
        reverse = 1. * (previous < 4 and a == (previous + 2) % 4)
        sr = beta * (values[nxt] - values[state])
        x[a, 0] = sr
        x[a, 2] = md - abs(nxt // 10 - GOAL // 10) - abs(nxt % 10 - GOAL % 10)
        x[a, 3] = 1. * (a == previous)
        x[a, 4] = reverse
        x[a, 5] = np.log1p(visits[nxt])
        x[a, 6] = np.log1p(history[nxt])
        x[a, 7] = np.log1p(edges[state, a])
        x[a, 8] = 1. * (nxt == GOAL)
        x[a, 12] = trial / 9. * sr
        x[a, 13] = trial / 9. * reverse
        x[a, 15] = step / 45. * reverse
    return x
