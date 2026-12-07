"""A probability mixture over the same legal actions; beta is unchanged."""
from numba import njit

NAME = 'lapses'
LEVELS = (0., .05, .15, .35, .65, 1.)
PILOT_LEVELS = LEVELS
RECOVERY_LEVELS = (0., .025, .05, .1, .15, .25, .35, .5, .65, .8, 1.)


@njit(cache=True)
def mix_weights(weights, neighbors, epsilon):
    """Unnormalized equivalent of (1-epsilon)*softmax + epsilon/legal_count."""
    if epsilon:
        total = weights.sum()
        count = (neighbors >= 0).sum()
        for a in range(4):
            if neighbors[a] >= 0:
                weights[a] = (1. - epsilon) * weights[a] + epsilon * total / count
