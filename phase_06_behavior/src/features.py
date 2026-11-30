"""Causal SR/history features, shared verbatim by replay and free simulation."""
import numpy as np
from numba import njit

from ccm.data import GOAL, allowed_next
from ccm.sr import initial_values

NAMES = (
    'sr_value', 'geodesic_progress', 'manhattan_progress', 'straight',
    'reverse', 'log_trial_visits', 'log_maze_visits', 'successful_edge',
    'goal_entry', 'dead_end', 'degree', 'trial_x_geodesic', 'trial_x_sr',
    'trial_x_reverse', 'step_x_geodesic', 'step_x_reverse',
)


def distances(allowed):
    """Exact BFS distances; unreachable cells remain 100 (never legal origins)."""
    result = np.full(allowed.shape[:2], 100., dtype=float)
    for m, neighbors in enumerate(allowed):
        result[m, GOAL] = 0
        queue = [GOAL]
        for state in queue:
            for nxt in neighbors[state]:
                if nxt >= 0 and result[m, nxt] == 100:
                    result[m, nxt] = result[m, state] + 1
                    queue.append(nxt)
    return result


def capped_path(path, cap=45):
    path = np.asarray(path, dtype=np.int64)
    goal = np.flatnonzero(path == GOAL)
    return path[:min(cap + 1, int(goal[0]) + 1 if len(goal) else len(path))]


@njit(cache=True)
def action_features(state, previous, trial, step, values, beta, neighbors,
                    distance, visits, history, edges):
    x = np.zeros((4, len(NAMES)))
    sy, sx = state // 10, state % 10
    md = abs(sy - GOAL // 10) + abs(sx - GOAL % 10)
    for a in range(4):
        nxt = neighbors[state, a]
        if nxt < 0:
            continue
        progress = distance[state] - distance[nxt]
        reverse = 1. * (previous < 4 and a == (previous + 2) % 4)
        degree = np.sum(neighbors[nxt] >= 0)
        sr = beta * (values[nxt] - values[state])
        x[a, 0] = sr
        x[a, 1] = progress
        x[a, 2] = md - abs(nxt // 10 - GOAL // 10) - abs(nxt % 10 - GOAL % 10)
        x[a, 3] = 1. * (a == previous)
        x[a, 4] = reverse
        x[a, 5] = np.log1p(visits[nxt])
        x[a, 6] = np.log1p(history[nxt])
        x[a, 7] = np.log1p(edges[state, a])
        x[a, 8] = 1. * (nxt == GOAL)
        x[a, 9] = 1. * (degree == 1 and nxt != GOAL)
        x[a, 10] = degree / 4.
        x[a, 11] = trial / 9. * progress
        x[a, 12] = trial / 9. * sr
        x[a, 13] = trial / 9. * reverse
        x[a, 14] = step / 45. * progress
        x[a, 15] = step / 45. * reverse
    return x


def build_examples(dataset, parameters, cap=45):
    """Pre-action features; memory only sees preceding observed transitions.

    Conditional prediction uses past observed test actions, never future ones.
    Free-running evaluation uses the same features with simulated histories.
    """
    allowed = allowed_next(dataset.mazes)
    distance = distances(allowed)
    xs, masks, ys, indices = [], [], [], []
    for p, (alpha, gamma, beta) in enumerate(parameters):
        values = initial_values(gamma, dataset.train_T)
        for m in range(len(dataset.mazes)):
            history, edges = np.zeros(100), np.zeros((100, 4))
            for t in range(10):
                path = capped_path(dataset.trajectories[p, m, t], cap)
                visits, previous = np.zeros(100), 4
                visits[path[0]] = 1
                actions = []
                for k, (state, nxt) in enumerate(zip(path[:-1], path[1:])):
                    a = int(np.flatnonzero(allowed[m, state] == nxt)[0])
                    xs.append(action_features(state, previous, t, k, values, beta,
                                             allowed[m], distance[m], visits, history, edges))
                    masks.append(allowed[m, state] >= 0)
                    ys.append(a)
                    indices.append((p, m, t, k, state, previous))
                    values[state] += alpha * (gamma * values[nxt] - values[state])
                    visits[nxt] += 1
                    actions.append(a)
                    previous = a
                history += visits
                if path[-1] == GOAL:
                    for state, a in zip(path[:-1], actions):
                        edges[state, a] += 1
    return dict(x=np.array(xs), mask=np.array(masks), y=np.array(ys),
                index=np.array(indices), allowed=allowed, distance=distance)
