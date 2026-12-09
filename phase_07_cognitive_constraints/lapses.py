"""A probability mixture over the same legal actions; beta is unchanged."""

from numba import njit

NAME = "lapses"
LEVELS = (0.0, 0.05, 0.15, 0.35, 0.65, 1.0)
PILOT_LEVELS = LEVELS
RECOVERY_LEVELS = (0.0, 0.025, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0)


@njit(cache=True)
def mix_weights(weights, neighbors, epsilon):
    """Unnormalized equivalent of (1-epsilon)*softmax + epsilon/legal_count."""
    if epsilon:
        total = weights.sum()
        count = (neighbors >= 0).sum()
        for a in range(4):
            if neighbors[a] >= 0:
                weights[a] = (1.0 - epsilon) * weights[a] + epsilon * total / count
