"""Trial-end forgetting toward the released, pre-learning SR prior."""
from numba import njit

NAME = 'memory_decay'
LEVELS = (0., .01, .05, .2, .5, 1.)
PILOT_LEVELS = LEVELS
RECOVERY_LEVELS = (0., .005, .01, .02, .05, .1, .2, .35, .5, .75, 1.)


@njit(cache=True)
def apply_decay(values, prior, delta):
    """Mutate only the private current value column, never its prior."""
    if delta:
        for s in range(len(values)):
            values[s] = (1. - delta) * values[s] + delta * prior[s]
