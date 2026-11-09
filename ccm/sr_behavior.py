"""Human-conditioned SR behaviour from the release's ``SR_TD.m``.

This is a distinct protocol from the likelihood model in :mod:`ccm.sr`:
epsilon-greedy actions, TD(lambda=.5), and a separate representation replaying
real human experience. Simulated experience carries between trials within a
maze. Each new maze starts from the human-replayed representation accumulated
through *previous* mazes, never from previous simulated mazes.

With fixed reward w=e_34 (zero-based goal 33), the goal column is closed under
the full eligibility-trace update. We retain that column, initialized from the
full inverse, and use exact equality for greedy ties as the MATLAB source does.
The random-number distribution matches the protocol; NumPy/Numba seeds are not
MATLAB seeds and do not imply bitwise reproduction of archived trajectories.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import inv

from .data import GOAL, allowed_next


TRACE_LAMBDA = .5


@dataclass(frozen=True)
class PreparedSRBehavior:
    """Deterministic participant inputs reusable across independent seeds.

    ``maze_values[m]`` contains only the initialization and human experience
    preceding maze m. Arrays are owned by this object; callers should not edit
    them while simulations are running.
    """

    alpha: float
    gamma: float
    allowed: np.ndarray
    starts: np.ndarray
    maze_values: np.ndarray
    max_steps: int


def behavior_action_probabilities(values, neighbors, epsilon):
    """Return N/E/S/W probabilities, including uniform exact greedy ties.

    ``neighbors`` is the four next-state IDs for a state; -1 denotes a wall.
    Exploration includes all legal actions, including the greedy action(s).
    This inspectable policy helper does not draw random numbers.
    """
    values = np.asarray(values, dtype=float)
    neighbors = np.asarray(neighbors, dtype=np.int64)
    if values.shape != (100,) or neighbors.shape != (4,):
        raise ValueError("Expected 100 state values and four action neighbors")
    if not 0 <= epsilon <= 1 or not np.all(np.isfinite(values)):
        raise ValueError("Invalid epsilon or state values")
    legal = neighbors >= 0
    if np.any(neighbors >= 100) or not legal.any():
        raise ValueError("State has no legal action or an invalid neighbor")
    best = np.zeros(4, dtype=bool)
    best[legal] = values[neighbors[legal]] == values[neighbors[legal]].max()
    probabilities = np.zeros(4)
    probabilities[legal] = epsilon / legal.sum()
    probabilities[best] += (1 - epsilon) / best.sum()
    return probabilities


@njit(cache=True)
def _trace_update(values, eligibility, state, nxt, alpha, gamma):
    eligibility[state] += 1.
    error = (state == GOAL) + gamma * values[nxt] - values[state]
    for i in range(100):
        # Match alpha * E' * TD_error, including multiplication order.
        values[i] += (alpha * eligibility[i]) * error
    for i in range(100):
        eligibility[i] = (gamma * TRACE_LAMBDA) * eligibility[i]


@njit(cache=True)
def _human_maze_values(alpha, gamma, initial, states, offsets, n_mazes):
    """Precompute old_M at each maze boundary, including post-goal replay."""
    values = initial.copy()
    maze_values = np.empty((n_mazes, 100))
    for maze in range(n_mazes):
        maze_values[maze] = values
        for trial in range(10):
            eligibility = np.zeros(100)
            ix = maze * 10 + trial
            for i in range(offsets[ix], offsets[ix + 1] - 1):
                _trace_update(values, eligibility, states[i], states[i + 1], alpha, gamma)
    return maze_values


@njit(cache=True)
def _choose_action(values, neighbors, epsilon):
    legal = np.empty(4, dtype=np.int64)
    best = np.empty(4, dtype=np.int64)
    n_legal, n_best = 0, 0
    maximum = -np.inf
    for action in range(4):
        nxt = neighbors[action]
        if nxt >= 0:
            legal[n_legal] = action
            n_legal += 1
            if values[nxt] > maximum:
                maximum = values[nxt]
                best[0] = action
                n_best = 1
            elif values[nxt] == maximum:
                best[n_best] = action
                n_best += 1
    if n_legal == 0:
        raise ValueError("State has no legal action")
    if np.random.random() < 1. - epsilon:
        if n_best == 1:
            return best[0]
        return best[int(np.random.random() * n_best)]
    return legal[int(np.random.random() * n_legal)]


@njit(cache=True)
def _simulate_behavior(alpha, gamma, seed, maze_values, allowed, starts, max_steps):
    np.random.seed(seed)
    paths = np.full((*starts.shape, max_steps + 1), -1, dtype=np.int64)
    lengths = np.zeros(starts.shape, dtype=np.int64)
    for maze in range(starts.shape[0]):
        values = maze_values[maze].copy()
        epsilon = .11
        for trial in range(10):
            epsilon -= .01
            eligibility = np.zeros(100)
            state = starts[maze, trial]
            paths[maze, trial, 0] = state
            for step in range(max_steps):
                action = _choose_action(values, allowed[maze, state], epsilon)
                nxt = allowed[maze, state, action]
                _trace_update(values, eligibility, state, nxt, alpha, gamma)
                paths[maze, trial, step + 1] = nxt
                lengths[maze, trial] = step + 1
                state = nxt
                if state == GOAL:
                    break
    return paths, lengths


def prepare_sr_behavior(mazes, human_trajectories, alpha, gamma, transition,
                        max_steps=45, allowed=None):
    """Prepare the original human simulation protocol without drawing actions.

    Real paths must have shape (maze, 10), contain zero-based states, and remain
    untruncated: ``SR_TD.m`` replays even human transitions after reaching goal.
    Empty human trials are retained and do not update the representation.
    ``max_steps`` defaults to the original 45-transition timeout.
    """
    if not 0 <= alpha <= 1 or not 0 <= gamma < 1:
        raise ValueError("alpha must lie in [0,1] and gamma in [0,1)")
    if not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    mazes = np.asarray(mazes)
    if mazes.ndim != 3 or mazes.shape[1:] != (10, 10) or len(mazes) == 0:
        raise ValueError("Expected a nonempty (maze,10,10) array")
    human_trajectories = np.asarray(human_trajectories, dtype=object)
    if human_trajectories.shape != (len(mazes), 10):
        raise ValueError("Expected one participant's (maze,10) human trajectories")
    transition = np.asarray(transition, dtype=float)
    if transition.shape != (100, 100) or not np.all(np.isfinite(transition)):
        raise ValueError("Expected a finite 100x100 training transition matrix")
    if allowed is None:
        allowed = allowed_next(mazes)
    allowed = np.asarray(allowed)
    if (allowed.shape != (len(mazes), 100, 4)
            or not np.all(np.isfinite(allowed))
            or not np.all(allowed == np.floor(allowed))
            or np.any(allowed < -1) or np.any(allowed >= 100)):
        raise ValueError("Expected legal next-state IDs in a (maze,100,4) array")
    starts = np.empty((len(mazes), 10), dtype=np.int64)
    for maze in range(len(mazes)):
        for trial in range(10):
            positions = np.flatnonzero(mazes[maze].ravel() == trial + 1)
            if len(positions) != 1:
                raise ValueError("Each maze must contain one marker per trial start")
            starts[maze, trial] = positions[0]
    offsets = [0]
    paths = []
    for raw in human_trajectories.flat:
        path = np.asarray(raw, dtype=float).ravel()
        if (not np.all(np.isfinite(path)) or not np.all(path == np.floor(path))
                or np.any(path < 0) or np.any(path >= 100)):
            raise ValueError("Human paths must contain zero-based integer states 0..99")
        paths.append(path.astype(np.int64))
        offsets.append(offsets[-1] + len(path))
    # Use the source's explicit inverse; solve(A, e_goal) and solve(A, I)
    # can differ at roundoff level and change the source's exact greedy ties.
    initial = inv(np.eye(100) - float(gamma) * transition)[:, GOAL].copy()
    maze_values = _human_maze_values(float(alpha), float(gamma), initial,
                                    np.concatenate(paths), np.asarray(offsets, dtype=np.int64),
                                    len(mazes))
    return PreparedSRBehavior(float(alpha), float(gamma),
                              np.array(allowed, dtype=np.int64, order='C', copy=True),
                              starts, maze_values, int(max_steps))


def simulate_prepared_sr_behavior(prepared, seed):
    """Simulate one independent replicate from reusable prepared inputs."""
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0,2**32)")
    padded, lengths = _simulate_behavior(prepared.alpha, prepared.gamma, int(seed),
                                         prepared.maze_values, prepared.allowed,
                                         prepared.starts, prepared.max_steps)
    trajectories = np.empty(prepared.starts.shape, dtype=object)
    for ix in np.ndindex(trajectories.shape):
        trajectories[ix] = padded[ix][:lengths[ix] + 1].copy()
    return trajectories


def simulate_sr_behavior(mazes, human_trajectories, alpha, gamma, transition,
                         seed, max_steps=45, allowed=None):
    """Return (maze,10) zero-based paths under the original human SR protocol.

    For many seeds, call :func:`prepare_sr_behavior` once and then reuse its
    result with :func:`simulate_prepared_sr_behavior`.
    """
    prepared = prepare_sr_behavior(mazes, human_trajectories, alpha, gamma, transition,
                                   max_steps=max_steps, allowed=allowed)
    return simulate_prepared_sr_behavior(prepared, seed)
