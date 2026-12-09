"""Trial-end forgetting toward the released, pre-learning SR prior."""

from numba import njit

NAME = "memory_decay"
LEVELS = (0.0, 0.01, 0.05, 0.2, 0.5, 1.0)
PILOT_LEVELS = LEVELS
RECOVERY_LEVELS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


@njit(cache=True)
def apply_decay(values, prior, delta):
    """Mutate only the private current value column, never its prior."""
    if delta:
        for s in range(len(values)):
            values[s] = (1.0 - delta) * values[s] + delta * prior[s]
