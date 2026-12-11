"""Separate SR, route and maze-visit forgetting in the frozen local Hybrid.

Only the three trial-end forgetting rates change. Simulation, online learning,
legal actions and fixed fitted parameters are reused from Phase 07.
"""

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from phase_06_behavior.src.simulation import path_habits, path_statistics
from phase_07_cognitive_constraints.common import (
    simulate_constraints,
    summarize_cohorts,
)

STRENGTH = 0.5
HISTORY_SCOPES = (
    ("none", 0.0, 0.0),
    ("route", STRENGTH, 0.0),
    ("visits", 0.0, STRENGTH),
    ("both", STRENGTH, STRENGTH),
)
CONDITION_COLUMNS = ["condition_id", "sr_decay", "route_decay", "history_decay"]
SUM_COLUMNS = [
    "trials",
    "successes",
    "timeouts",
    "moves",
    "revisit_moves",
    "reverse_moves",
    "capped_excess_sum",
    "penalized_excess_sum",
    "success_excess_sum",
    "optimal_sum",
]


def conditions():
    """Return the prespecified eight cells; strength is inherited from Phase 07."""
    return [
        dict(
            condition_id=f"{sr_name}__{scope}",
            sr_decay=sr_decay,
            route_decay=route_decay,
            history_decay=history_decay,
        )
        for sr_name, sr_decay in (("sr_intact", 0.0), ("sr_impaired", STRENGTH))
        for scope, route_decay, history_decay in HISTORY_SCOPES
    ]


def simulate_condition(context, condition, seeds, last_maze=25):
    """Apply independent rates to the existing identity-forgetting simulator."""
    if context["model"] != "hybrid" or not context["local_only"]:
        raise ValueError("This experiment requires the frozen local Hybrid")
    if condition not in conditions():
        raise ValueError("Condition is not in the fixed eight-cell design")
    return simulate_constraints(
        context,
        seeds,
        delta=condition["sr_decay"],
        horizon=-1,
        epsilon=0.0,
        sr_forgetting=True,
        route_decay=condition["route_decay"],
        history_decay=condition["history_decay"],
        last_maze=last_maze,
    )


def summarize_participants(paths, context, seeds, condition):
    """Keep additive per-person/seed statistics, including every failed trial.

    These sufficient statistics can later support a participant bootstrap. The
    present experiment reports seed-cohort Monte Carlo intervals only.
    """
    seeds = np.asarray(seeds)
    if paths.shape[1] != len(seeds):
        raise ValueError("Seed count does not match path array")
    steps, success, excess = path_statistics(paths, context["distance"], 15)
    reversals, revisits, moves = (
        array.reshape(steps.shape) for array in path_habits(paths)
    )
    penalized = excess + (~success)
    optimal = context["optimal"][:, 15 : 15 + paths.shape[2]]
    splits = [("validation", slice(0, min(5, paths.shape[2])))]
    if paths.shape[2] > 5:
        splits.append(("evaluation", slice(5, 10)))
    rows = []
    for split, mazes in splits:
        for p in range(paths.shape[0]):
            n_trials = int(success[p, 0, mazes].size)
            for j, seed in enumerate(seeds):
                reached = success[p, j, mazes]
                observed_excess = excess[p, j, mazes]
                n_success = int(reached.sum())
                rows.append(
                    dict(
                        **condition,
                        split=split,
                        participant=p + 1,
                        seed=int(seed),
                        trials=n_trials,
                        successes=n_success,
                        timeouts=n_trials - n_success,
                        moves=int(moves[p, j, mazes].sum()),
                        revisit_moves=int(revisits[p, j, mazes].sum()),
                        reverse_moves=int(reversals[p, j, mazes].sum()),
                        capped_excess_sum=int(observed_excess.sum()),
                        penalized_excess_sum=int(penalized[p, j, mazes].sum()),
                        success_excess_sum=int(observed_excess[reached].sum()),
                        optimal_sum=int(optimal[p, mazes].sum()),
                    )
                )
    return pd.DataFrame(rows)


def cohort_metrics(participants, split="evaluation"):
    """Pool people within each paired seed, preserving move denominators."""
    frame = participants.loc[participants.split.eq(split)].copy()
    if frame.empty:
        raise ValueError(f"No participant records for {split}")
    if frame.duplicated(["condition_id", "participant", "seed"]).any():
        raise ValueError("Duplicate participant/seed/condition records")
    if not (frame.trials == frame.successes + frame.timeouts).all():
        raise ValueError("Successes plus timeouts must equal all trials")
    keys = [*CONDITION_COLUMNS, "seed"]
    pooled = frame.groupby(keys, sort=False, as_index=False)[SUM_COLUMNS].sum()
    pooled["success"] = pooled.successes / pooled.trials
    pooled["penalized_excess"] = pooled.penalized_excess_sum / pooled.trials
    pooled["capped_excess"] = pooled.capped_excess_sum / pooled.trials
    pooled["revisit_rate"] = pooled.revisit_moves / pooled.moves.clip(lower=1)
    pooled["reverse_rate"] = pooled.reverse_moves / pooled.moves.clip(lower=1)
    pooled["optimal_mean"] = pooled.optimal_sum / pooled.trials
    return pooled


def interval(values):
    """Pointwise 95% Student-t interval across seed cohorts, not trial samples."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("A finite paired vector of at least two seeds is required")
    estimate = float(values.mean())
    half = float(
        student_t.ppf(0.975, len(values) - 1)
        * values.std(ddof=1)
        / np.sqrt(len(values))
    )
    return estimate, estimate - half, estimate + half


def analyze(participants, split="evaluation"):
    """Return condition summaries and paired factorial success contrasts.

    Positive loss means forgetting hurts success. Positive SR interaction means
    that loss is larger when SR also forgets. These are probability-scale,
    fixed-policy comparisons; they do not establish adaptive strategy switching.
    """
    pooled = cohort_metrics(participants, split)
    expected = pd.DataFrame(conditions())
    actual = pooled[CONDITION_COLUMNS].drop_duplicates()
    if set(actual.condition_id) != set(expected.condition_id):
        raise ValueError("Analysis requires all eight factorial conditions")
    joined = actual.merge(
        expected, on="condition_id", suffixes=("", "_expected"), validate="one_to_one"
    )
    for field in CONDITION_COLUMNS[1:]:
        if not (joined[field] == joined[field + "_expected"]).all():
            raise ValueError("Condition identifiers and decay settings disagree")
    # Missing person/seed cells would silently spoil the paired comparison.
    reference = None
    for _, group in participants.loc[participants.split.eq(split)].groupby(
        "condition_id"
    ):
        index = (
            group[["participant", "seed", "trials"]]
            .sort_values(["participant", "seed"])
            .reset_index(drop=True)
        )
        if reference is None:
            reference = index
        elif not reference.equals(index):
            raise ValueError(
                "Conditions must share every participant, seed and trial count"
            )
    common = pooled.assign(
        mechanism=pooled.condition_id,
        level=0.0,
        split=split,
        group="overall",
        bin="all",
    )
    summary = summarize_cohorts(common).rename(columns={"mechanism": "condition_id"})
    summary = summary.drop(columns=["level", "group", "bin", "success_only_excess"])
    summary = expected.merge(summary, on="condition_id", validate="one_to_one")
    wide = pooled.pivot(
        index="seed", columns="condition_id", values="success"
    ).sort_index()
    if wide.isna().any().any():
        raise ValueError("Unpaired seed cohorts")
    contrasts, losses = [], {}

    def record(kind, scope, sr_decay, values):
        estimate, low, high = interval(values)
        contrasts.append(
            dict(
                kind=kind,
                history_scope=scope,
                sr_decay=sr_decay,
                metric="success_loss",
                estimate=estimate,
                low=low,
                high=high,
                n_seeds=len(values),
            )
        )

    for sr_name, sr_decay in (("sr_intact", 0.0), ("sr_impaired", STRENGTH)):
        base = wide[f"{sr_name}__none"].to_numpy()
        for scope in ("route", "visits", "both"):
            values = base - wide[f"{sr_name}__{scope}"].to_numpy()
            losses[sr_name, scope] = values
            record("within_sr", scope, sr_decay, values)
        # Positive: jointly forgetting histories hurts more than their summed
        # separate effects when each other history was intact.
        values = (
            losses[sr_name, "both"]
            - losses[sr_name, "route"]
            - losses[sr_name, "visits"]
        )
        record("history_interaction", "both", sr_decay, values)
    for scope in ("route", "visits", "both"):
        values = losses["sr_impaired", scope] - losses["sr_intact", scope]
        record("difference_in_differences", scope, np.nan, values)
    return summary, pd.DataFrame(contrasts)
