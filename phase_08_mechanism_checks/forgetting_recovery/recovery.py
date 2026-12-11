"""Conditional recovery of two trial-end forgetting rules in the local Hybrid.

Simulation and policy calculations come from Phase 07. Replay gives every
candidate private memories, and strength selection never reads evaluation NLL.
"""

from itertools import product
import json

import numpy as np
import pandas as pd
from numba import njit

from ccm.data import GOAL
from phase_07_cognitive_constraints.common import _forget_sr_to_identity
from phase_07_cognitive_constraints.local_features import action_features
from phase_07_cognitive_constraints.recovery import (
    EXACT_TOL,
    NEAR_NLL,
    _hybrid_candidate_logp,
    _rate_interval,
)

FAMILIES = ("sr_forgetting", "all_memory")
# Same strength resolution as the earlier Phase 07 memory-recovery grid.
LEVELS = np.array([0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
GENERATING = (("baseline", 0.0),) + tuple(
    (family, delta) for family in FAMILIES for delta in (0.05, 0.2, 0.5)
)


def candidate_grid():
    """A single baseline plus ten positive strengths for each mechanism."""
    candidates, rates, families = [("baseline", 0.0)], [(0.0, 0.0, 0.0)], {}
    for family in FAMILIES:
        indices = [0]
        for delta in LEVELS[1:]:
            indices.append(len(candidates))
            candidates.append((family, float(delta)))
            history_delta = delta if family == "all_memory" else 0.0
            rates.append((delta, history_delta, history_delta))
        families[family] = np.asarray(indices)
    return dict(
        candidates=candidates,
        rates=np.asarray(rates),
        family_indices=families,
        levels=LEVELS.copy(),
    )


@njit(cache=True)
def _score_one(
    paths, parameters, warm_values, allowed, coefficients, temperature, rates
):
    """Score observed moves before learning, preserving each candidate's state.

    rates columns are SR, successful-route and maze-visit forgetting. Candidate
    histories follow observed success/failure, never hypothetical success.
    """
    alpha, gamma, beta = parameters
    losses = np.zeros((2, len(rates)))
    counts = np.zeros(2, dtype=np.int64)
    for candidate in range(len(rates)):
        sr_delta, route_delta, history_delta = rates[candidate]
        values = warm_values.copy()
        for maze in range(paths.shape[0]):
            split = 0 if maze < 5 else 1
            history, edges = np.zeros(100), np.zeros((100, 4))
            for trial in range(paths.shape[1]):
                state = paths[maze, trial, 0]
                if state < 0:
                    raise ValueError("Every recovery trial must contain its start")
                visits, previous = np.zeros(100), 4
                visits[state] = 1.0
                actions = np.empty(paths.shape[2] - 1, dtype=np.int64)
                length = 0
                for step in range(paths.shape[2] - 1):
                    state, nxt = paths[maze, trial, step : step + 2]
                    if nxt < 0:
                        break
                    if state < 0 or state == GOAL:
                        raise ValueError("Padding or post-goal transition in recovery")
                    neighbors = allowed[maze + 15, state]
                    chosen = -1
                    for action in range(4):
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
                    losses[split, candidate] -= _hybrid_candidate_logp(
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
                    if candidate == 0:
                        counts[split] += 1
                    values[state] += alpha * (gamma * values[nxt] - values[state])
                    visits[nxt] += 1
                    actions[step] = chosen
                    previous, length = chosen, step + 1
                history += visits
                if paths[maze, trial, length] == GOAL:
                    for step in range(length):
                        edges[paths[maze, trial, step], actions[step]] += 1
                if route_delta:
                    edges *= 1.0 - route_delta
                if history_delta:
                    history *= 1.0 - history_delta
                _forget_sr_to_identity(values, sr_delta)
    return losses, counts


def score_paths(context, paths, grid=None):
    """Return per-person/seed/block/candidate NLL and block action counts."""
    if context.get("model") != "hybrid" or not context.get("local_only"):
        raise ValueError("Recovery requires the frozen local Hybrid")
    if (
        paths.ndim != 5
        or paths.shape[0] != len(context["parameters"])
        or paths.shape[2:] != (10, 10, 46)
    ):
        raise ValueError(
            "Expected complete person/seed/maze16--25/trial/46-state paths"
        )
    grid = candidate_grid() if grid is None else grid
    rates = np.asarray(grid["rates"], dtype=float)
    if rates.shape != (len(grid["candidates"]), 3) or not np.all(
        (rates >= 0) & (rates <= 1)
    ):
        raise ValueError("Invalid candidate forgetting rates")
    losses = np.empty((*paths.shape[:2], 2, len(rates)))
    counts = np.empty((*paths.shape[:2], 2), dtype=np.int64)
    for p, parameters in enumerate(context["parameters"]):
        for seed in range(paths.shape[1]):
            losses[p, seed], counts[p, seed] = _score_one(
                paths[p, seed],
                parameters,
                context["warm_values"][p],
                context["allowed"],
                context["coefficients"],
                context["temperature"],
                rates,
            )
    if not np.isfinite(losses).all():
        raise AssertionError("Nonfinite recovery likelihood")
    return losses, counts, grid


def select_session(nll, grid):
    """Select each strength on calibration; propagate ties into model comparison.

    Return the outcome dict and family -> selected candidate-index arrays.
    Evaluation never chooses between tied calibration strengths.
    """
    nll = np.asarray(nll)
    if nll.shape != (2, len(grid["candidates"])) or not np.isfinite(nll).all():
        raise ValueError("Expected two finite blocks of candidate NLLs")
    selected = {}
    for family in FAMILIES:
        indices = grid["family_indices"][family]
        scores = nll[0, indices]
        selected[family] = indices[scores <= scores.min() + EXACT_TOL]
    winners, near, gaps = set(), set(), []
    for choices in product(*(selected[family] for family in FAMILIES)):
        indices = np.unique(np.asarray((0, *choices), dtype=int))
        scores = nll[1, indices]
        for i, value in zip(indices, scores):
            if value <= scores.min() + EXACT_TOL:
                winners.add(grid["candidates"][i][0])
            if value <= scores.min() + NEAR_NLL:
                near.add(grid["candidates"][i][0])
        if len(scores) > 1:
            ordered = np.sort(scores)
            gaps.append(float(ordered[1] - ordered[0]))
    return (
        dict(
            predicted_mechanism=(
                next(iter(winners)) if len(winners) == 1 else "ambiguous"
            ),
            winner_set=json.dumps(sorted(winners)),
            near_winner_set=json.dumps(sorted(near)),
            evaluation_gap_min=min(gaps) if gaps else np.nan,
        ),
        selected,
    )


def analyze(losses, counts, seeds, generating=GENERATING, grid=None):
    """Analyze each person's 100-trial record separately; never pool likelihoods."""
    grid = candidate_grid() if grid is None else grid
    if (
        losses.ndim != 5
        or losses.shape[0] != len(generating)
        or losses.shape[2:] != (len(seeds), 2, len(grid["candidates"]))
        or counts.shape != losses.shape[:-1]
    ):
        raise ValueError("Mismatched conditions/persons/seeds/blocks/candidates")
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("Use at least two distinct seed cohorts")
    rows = []
    for c, (family, delta) in enumerate(generating):
        for p in range(losses.shape[1]):
            for j, seed in enumerate(seeds):
                outcome, selected = select_session(losses[c, p, j], grid)
                winners = json.loads(outcome["winner_set"])
                row = dict(
                    generating_mechanism=family,
                    generating_level=delta,
                    participant=p + 1,
                    seed=int(seed),
                    **outcome,
                    actions_calibration=int(counts[c, p, j, 0]),
                    actions_evaluation=int(counts[c, p, j, 1]),
                    mechanism_unique_correct=outcome["predicted_mechanism"] == family,
                    mechanism_truth_in_winner_set=family in winners,
                    strength_selected_levels="[]",
                    strength_unique_value=np.nan,
                    strength_unique_exact=np.nan,
                    strength_exact_in_set=np.nan,
                    strength_error_min=np.nan,
                    strength_error_max=np.nan,
                    joint_unique_correct=np.nan
                )
                for name, indices in selected.items():
                    levels = [grid["candidates"][i][1] for i in indices]
                    row[name + "_selected_levels"] = json.dumps(levels)
                    if family == name:
                        exact = any(abs(value - delta) < 1e-12 for value in levels)
                        row.update(
                            strength_selected_levels=json.dumps(levels),
                            strength_unique_value=(
                                levels[0] if len(levels) == 1 else np.nan
                            ),
                            strength_unique_exact=exact and len(levels) == 1,
                            strength_exact_in_set=exact,
                            strength_error_min=min(
                                abs(value - delta) for value in levels
                            ),
                            strength_error_max=max(
                                abs(value - delta) for value in levels
                            ),
                            joint_unique_correct=row["mechanism_unique_correct"]
                            and exact
                            and len(levels) == 1,
                        )
                rows.append(row)
    sessions = pd.DataFrame(rows)
    return sessions, summarize(sessions)


def summarize(sessions):
    """Seed-cohort Monte Carlo intervals, conditional on the fixed participants."""
    metrics = (
        "mechanism_unique_correct",
        "mechanism_truth_in_winner_set",
        "strength_unique_exact",
        "strength_exact_in_set",
        "joint_unique_correct",
        "strength_error_min",
        "strength_error_max",
    )
    rows = []
    for (family, delta), group in sessions.groupby(
        ["generating_mechanism", "generating_level"], sort=False
    ):
        for metric in metrics:
            valid = group.dropna(subset=[metric])
            if valid.empty:
                continue
            rates = (
                valid.assign(value=valid[metric].astype(float))
                .groupby("seed")
                .value.mean()
            )
            rows.append(
                dict(
                    generating_mechanism=family,
                    generating_level=delta,
                    metric=metric,
                    **_rate_interval(rates.to_numpy()),
                    n_seeds=len(rates),
                    sessions=len(valid)
                )
            )
    return pd.DataFrame(rows)
