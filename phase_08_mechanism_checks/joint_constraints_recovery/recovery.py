"""Individual recovery of all-memory forgetting together with random lapses.

Replay each forgetting state once per delta; all lapse probabilities read that
same observed history. Candidate selection respects the chronological split.
"""

from itertools import product
import json

import numpy as np
import pandas as pd
from numba import njit

from ccm.data import GOAL
from phase_07_cognitive_constraints.common import (
    _forget_sr_to_identity,
    simulate_constraints,
)
from phase_07_cognitive_constraints.local_features import action_features
from phase_07_cognitive_constraints.lapses import RECOVERY_LEVELS
from phase_07_cognitive_constraints.recovery import (
    EXACT_TOL,
    NEAR_NLL,
    _hybrid_candidate_logp,
    _rate_interval,
)
from phase_08_mechanism_checks.forgetting_recovery.recovery import LEVELS

DELTAS = LEVELS.copy()
# At epsilon=1 all actions are uniform, making delta unidentifiable. The scorer
# tests that boundary, but the main recovery grid covers epsilon <= .8.
EPSILONS = np.array(RECOVERY_LEVELS[:-1])
FAMILIES = ("all_memory", "lapses", "joint")


def mechanism(delta, epsilon):
    if delta == 0:
        return "baseline" if epsilon == 0 else "lapses"
    return "all_memory" if epsilon == 0 else "joint"


GENERATING = tuple(
    (mechanism(d, e), d, e) for d in (0.0, 0.05, 0.5) for e in (0.0, 0.05, 0.35)
)


def candidate_grid():
    """Canonical boundary labels; the joint family includes both single models."""
    pairs = np.array(list(product(DELTAS, EPSILONS)))
    return dict(
        candidates=[(mechanism(d, e), float(d), float(e)) for d, e in pairs],
        pairs=pairs,
        deltas=DELTAS.copy(),
        epsilons=EPSILONS.copy(),
        family_indices=dict(
            all_memory=np.flatnonzero(pairs[:, 1] == 0),
            lapses=np.flatnonzero(pairs[:, 0] == 0),
            joint=np.arange(len(pairs)),
        ),
    )


def simulate(context, delta, epsilon, seeds):
    """Reuse unchanged Phase 07 generation with both interventions active."""
    if context.get("model") != "hybrid" or not context.get("local_only"):
        raise ValueError("This experiment requires the frozen local Hybrid")
    return simulate_constraints(
        context,
        seeds,
        delta=delta,
        epsilon=epsilon,
        sr_forgetting=True,
        route_decay=delta,
        history_decay=delta,
    )


@njit(cache=True)
def _mixed_logp(logp, legal_count, epsilon):
    """Stable final-policy lapse mixture, including deterministic boundaries."""
    if epsilon == 0.0:
        return logp
    if epsilon == 1.0:
        return -np.log(legal_count)
    return np.logaddexp(
        np.log1p(-epsilon) + logp, np.log(epsilon) - np.log(legal_count)
    )


@njit(cache=True)
def _score_one(
    paths, parameters, warm_values, allowed, coefficients, temperature, deltas, epsilons
):
    """Candidate-private all-memory states; score before learning each move."""
    alpha, gamma, beta = parameters
    losses = np.zeros((2, len(deltas), len(epsilons)))
    counts = np.zeros(2, dtype=np.int64)
    for d in range(len(deltas)):
        delta = deltas[d]
        values = warm_values.copy()
        for maze in range(paths.shape[0]):
            split = int(maze >= 5)
            history, edges = np.zeros(100), np.zeros((100, 4))
            for trial in range(paths.shape[1]):
                state = paths[maze, trial, 0]
                if state < 0:
                    raise ValueError("Missing trial start")
                visits, previous = np.zeros(100), 4
                visits[state] = 1.0
                actions = np.empty(paths.shape[2] - 1, dtype=np.int64)
                length = 0
                for step in range(paths.shape[2] - 1):
                    state, nxt = paths[maze, trial, step : step + 2]
                    if nxt < 0:
                        break
                    if state < 0 or state == GOAL:
                        raise ValueError("Invalid padding or post-goal transition")
                    neighbors = allowed[maze + 15, state]
                    chosen, legal_count = -1, 0
                    for action in range(4):
                        if neighbors[action] >= 0:
                            legal_count += 1
                            if neighbors[action] == nxt:
                                chosen = action
                    if chosen < 0:
                        raise ValueError("Illegal observed transition")
                    features = action_features(
                        state,
                        previous,
                        trial,
                        step,
                        values,
                        beta,
                        neighbors,
                        visits,
                        history,
                        edges,
                    )
                    logp = _hybrid_candidate_logp(
                        features,
                        values,
                        state,
                        neighbors,
                        beta,
                        trial,
                        chosen,
                        coefficients,
                        temperature[trial],
                    )
                    for e in range(len(epsilons)):
                        losses[split, d, e] -= _mixed_logp(
                            logp, legal_count, epsilons[e]
                        )
                    if d == 0:
                        counts[split] += 1
                    values[state] += alpha * (gamma * values[nxt] - values[state])
                    visits[nxt] += 1.0
                    actions[step] = chosen
                    previous, length = chosen, step + 1
                history += visits
                if paths[maze, trial, length] == GOAL:
                    for step in range(length):
                        edges[paths[maze, trial, step], actions[step]] += 1.0
                if delta:
                    history *= 1.0 - delta
                    edges *= 1.0 - delta
                _forget_sr_to_identity(values, delta)
    return losses, counts


def score_paths(context, paths, grid=None):
    """Return NLL[person,seed,block,candidate] on complete observed records."""
    if context.get("model") != "hybrid" or not context.get("local_only"):
        raise ValueError("Recovery requires the frozen local Hybrid")
    if (
        paths.ndim != 5
        or paths.shape[0] != len(context["parameters"])
        or paths.shape[2:] != (10, 10, 46)
    ):
        raise ValueError("Expected complete person/seed/maze/trial/46-state paths")
    grid = candidate_grid() if grid is None else grid
    for name in ("deltas", "epsilons"):
        if not np.all((grid[name] >= 0) & (grid[name] <= 1)):
            raise ValueError("Rates must lie in [0,1]")
    expected = np.array(list(product(grid["deltas"], grid["epsilons"])))
    if not np.array_equal(grid["pairs"], expected):
        raise ValueError("Candidate order must match the Cartesian scoring grid")
    losses = np.empty((*paths.shape[:2], 2, len(expected)))
    counts = np.empty((*paths.shape[:2], 2), dtype=np.int64)
    for p, parameters in enumerate(context["parameters"]):
        for j in range(paths.shape[1]):
            raw, counts[p, j] = _score_one(
                paths[p, j],
                parameters,
                context["warm_values"][p],
                context["allowed"],
                context["coefficients"],
                context["temperature"],
                grid["deltas"],
                grid["epsilons"],
            )
            losses[p, j] = raw.reshape(2, -1)
    if not np.isfinite(losses).all():
        raise AssertionError("Nonfinite recovery likelihood")
    return losses, counts, grid


def select_session(nll, grid):
    """Calibration chooses parameter sets; evaluation compares frozen choices.

    Boundary solutions carry their actual canonical mechanism, even when found
    by the two-parameter joint search. All exact calibration ties are retained.
    """
    nll = np.asarray(nll)
    if nll.shape != (2, len(grid["pairs"])) or not np.isfinite(nll).all():
        raise ValueError("Expected finite calibration/evaluation candidate scores")
    selected = {}
    for family in FAMILIES:
        indices = grid["family_indices"][family]
        values = nll[0, indices]
        selected[family] = indices[values <= values.min() + EXACT_TOL]
    winners, near, winning_indices = set(), set(), set()
    for choices in product(*(selected[f] for f in FAMILIES)):
        indices = np.unique(np.array((0, *choices), dtype=int))
        values = nll[1, indices]
        for i, value in zip(indices, values):
            label = grid["candidates"][i][0]
            if value <= values.min() + EXACT_TOL:
                winners.add(label)
                winning_indices.add(int(i))
            if value <= values.min() + NEAR_NLL:
                near.add(label)
    winning_pairs = grid["pairs"][sorted(winning_indices)]
    return (
        dict(
            predicted_mechanism=(
                next(iter(winners)) if len(winners) == 1 else "ambiguous"
            ),
            winner_set=json.dumps(sorted(winners)),
            near_winner_set=json.dumps(sorted(near)),
            winner_pairs=json.dumps(winning_pairs.tolist()),
        ),
        selected,
    )


def analyze(losses, counts, seeds, generating=GENERATING, grid=None):
    grid = candidate_grid() if grid is None else grid
    if (
        losses.ndim != 5
        or losses.shape[0] != len(generating)
        or losses.shape[2:] != (len(seeds), 2, len(grid["pairs"]))
        or counts.shape != losses.shape[:-1]
    ):
        raise ValueError("Mismatched recovery-array dimensions")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Use at least two distinct seed cohorts")
    rows = []
    for c, (family, delta, epsilon) in enumerate(generating):
        for p in range(losses.shape[1]):
            for j, seed in enumerate(seeds):
                outcome, selected = select_session(losses[c, p, j], grid)
                correct = outcome["predicted_mechanism"] == family
                winning_pairs = np.asarray(json.loads(outcome["winner_pairs"]))
                complete = len(winning_pairs) == 1 and np.allclose(
                    winning_pairs[0], [delta, epsilon], atol=1e-12, rtol=0
                )
                row = dict(
                    generating_mechanism=family,
                    delta=delta,
                    epsilon=epsilon,
                    participant=p + 1,
                    seed=int(seed),
                    **outcome,
                    actions_calibration=int(counts[c, p, j, 0]),
                    actions_evaluation=int(counts[c, p, j, 1]),
                    mechanism_unique_correct=correct,
                    mechanism_truth_in_winner_set=family
                    in json.loads(outcome["winner_set"]),
                    classified_joint=outcome["predicted_mechanism"] == "joint",
                    delta_unique_exact=np.nan,
                    epsilon_unique_exact=np.nan,
                    parameters_unique_exact=np.nan,
                    parameters_exact_in_set=np.nan,
                    complete_recovery=bool(complete),
                    recovered_delta=np.nan,
                    recovered_epsilon=np.nan,
                    delta_error_min=np.nan,
                    delta_error_max=np.nan,
                    epsilon_error_min=np.nan,
                    epsilon_error_max=np.nan,
                    selected_pairs="[]"
                )
                for name, indices in selected.items():
                    pairs = grid["pairs"][indices]
                    row[name + "_selected_pairs"] = json.dumps(pairs.tolist())
                    if family != name:
                        continue
                    matches = np.all(
                        np.isclose(pairs, [delta, epsilon], atol=1e-12, rtol=0), axis=1
                    )
                    exact = bool(len(pairs) == 1 and matches[0])
                    row.update(
                        selected_pairs=json.dumps(pairs.tolist()),
                        parameters_unique_exact=exact,
                        parameters_exact_in_set=bool(matches.any()),
                    )
                    for column, field, truth in (
                        (0, "delta", delta),
                        (1, "epsilon", epsilon),
                    ):
                        values = np.unique(pairs[:, column])
                        row["recovered_" + field] = (
                            float(values[0]) if len(values) == 1 else np.nan
                        )
                        # Do not credit an absent, fixed-zero parameter as recovered.
                        if (field == "delta" and family == "lapses") or (
                            field == "epsilon" and family == "all_memory"
                        ):
                            continue
                        row[field + "_unique_exact"] = (
                            len(values) == 1 and abs(values[0] - truth) < 1e-12
                        )
                        row[field + "_error_min"] = float(abs(values - truth).min())
                        row[field + "_error_max"] = float(abs(values - truth).max())
                rows.append(row)
    sessions = pd.DataFrame(rows)
    metrics = (
        "mechanism_unique_correct",
        "mechanism_truth_in_winner_set",
        "classified_joint",
        "delta_unique_exact",
        "epsilon_unique_exact",
        "parameters_unique_exact",
        "parameters_exact_in_set",
        "complete_recovery",
        "delta_error_min",
        "delta_error_max",
        "epsilon_error_min",
        "epsilon_error_max",
    )
    summaries = []
    for (family, delta, epsilon), group in sessions.groupby(
        ["generating_mechanism", "delta", "epsilon"], sort=False
    ):
        for metric in metrics:
            valid = group.dropna(subset=[metric])
            if valid.empty:
                continue
            values = (
                valid.assign(value=valid[metric].astype(float))
                .groupby("seed")
                .value.mean()
            )
            summaries.append(
                dict(
                    generating_mechanism=family,
                    delta=delta,
                    epsilon=epsilon,
                    metric=metric,
                    **_rate_interval(values.to_numpy()),
                    n_seeds=len(values),
                    sessions=len(valid)
                )
            )
    return sessions, pd.DataFrame(summaries)
