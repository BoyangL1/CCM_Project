"""Selective memory forgetting, factorial contrasts, and failure-aware summaries."""

from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from ccm.data import GOAL
from phase_07_cognitive_constraints import common
from phase_07_cognitive_constraints.local_features import action_features


@pytest.mark.parametrize("sr_delta", [0.0, 0.5], ids=["sr_intact", "sr_forgetting"])
@pytest.mark.parametrize("memory", ["route", "visits"])
def test_selective_decay_changes_only_the_targeted_cross_trial_store(
    sr_delta, memory, monkeypatch
):
    # Reuse the previous independent full-matrix oracle and controlled histories:
    # success, 45-move timeout, success, empty goal-start trial, then successes.
    oracle = runpy.run_path(
        str(Path(__file__).with_name("test_all_memory_forgetting.py"))
    )
    context, matrix, trial_paths = oracle["_scripted_context"]()
    references = oracle["_matrix_and_count_oracle"](
        context, matrix, trial_paths, sr_delta, False
    )
    route_delta = 0.5 if memory == "route" else 0.0
    history_delta = 0.5 if memory == "visits" else 0.0
    route_keep, history_keep = 1 - route_delta, 1 - history_delta
    observed = []
    next_action = [None]

    def read_policy(
        state, previous, trial, step, values, beta, neighbors, visits, history, edges
    ):
        reference = references[len(observed)]
        assert (state, trial, step) == (
            reference["state"],
            reference["trial"],
            reference["step"],
        )
        np.testing.assert_allclose(values, reference["values"], atol=2e-14, rtol=1e-13)
        np.testing.assert_array_equal(visits, reference["visits"])
        assert values[GOAL] == 1
        if step == 0:
            if trial == 0:
                # Both stores reset at maze entry even when SR remains learned.
                np.testing.assert_array_equal(history, 0)
                np.testing.assert_array_equal(edges, 0)
            elif trial == 1:
                assert history[32] == history_keep
                assert history[GOAL] == history_keep
                assert edges[32, 1] == route_keep
            elif trial == 2:
                # Timeout adds 46 cell visits but no successful edges; decay
                # still applies to route memory from the previous success.
                assert history[32] == (history_keep + 23) * history_keep
                assert history[31] == 23 * history_keep
                assert history[GOAL] == history_keep**2
                assert edges[32, 1] == route_keep**2
                assert edges[32, 3] == 0
            elif trial == 4:
                # Trial 3 starts at the goal: it has no moves, but still forgets.
                assert (
                    history[32]
                    == (history_keep**2 + 23 * history_keep + 1) * history_keep**2
                )
                assert edges[32, 1] == (route_keep**2 + 1) * route_keep**2
        features = action_features.py_func(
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
        for action, successor in enumerate(neighbors):
            if successor >= 0:
                assert features[action, 6] == np.log1p(history[successor])
                assert features[action, 7] == np.log1p(edges[state, action])
        next_action[0] = 3 if trial == 1 and state == 32 else 1
        observed.append(reference)
        return features

    def scripted_policy(*_args):
        probabilities = np.zeros(4)
        probabilities[next_action[0]] = 1
        return probabilities

    monkeypatch.setattr(common, "_simulate", common._simulate.py_func)
    monkeypatch.setattr(common, "local_action_features", read_policy)
    monkeypatch.setattr(common, "policy_step", scripted_policy)
    paths = common.simulate_constraints(
        context,
        [19],
        delta=sr_delta,
        last_maze=17,
        sr_forgetting=True,
        history_decay=history_delta,
        route_decay=route_delta,
    )
    assert len(observed) == len(references)
    for maze in range(2):
        for trial, expected in enumerate(trial_paths):
            np.testing.assert_array_equal(
                paths[0, 0, maze, trial, : len(expected)], expected
            )
            assert np.all(paths[0, 0, maze, trial, len(expected) :] == -1)


@pytest.fixture(scope="module")
def small_local_context():
    context = common.prepare_context(model="hybrid")
    small = dict(context)
    for key in (
        "parameters",
        "prior",
        "prior_bank",
        "warm_values",
        "warm_bank",
        "starts",
        "optimal",
        "complexity",
    ):
        small[key] = context[key][:1].copy()
    return small


def test_factorial_wrapper_preserves_anchors_pairing_and_private_state(
    small_local_context,
):
    from phase_07_cognitive_constraints.all_memory_forgetting.run import (
        simulate as previous,
    )
    from phase_08_mechanism_checks.memory_components.experiment import (
        conditions,
        simulate_condition,
    )

    cells = {cell["condition_id"]: cell for cell in conditions()}
    assert len(cells) == 8
    assert {
        (cell["sr_decay"], cell["route_decay"], cell["history_decay"])
        for cell in cells.values()
    } == {
        (sr, route, visits)
        for sr in (0.0, 0.5)
        for route in (0.0, 0.5)
        for visits in (0.0, 0.5)
    }
    frozen = {
        key: value.copy()
        for key, value in small_local_context.items()
        if isinstance(value, np.ndarray)
    }
    seeds = (17, 41)
    for condition_id, variant, delta in (
        ("sr_intact__none", "sr_forgetting", 0.0),
        ("sr_impaired__none", "sr_forgetting", 0.5),
        ("sr_impaired__both", "all_memory", 0.5),
    ):
        paths = simulate_condition(
            small_local_context, cells[condition_id], seeds, last_maze=17
        )
        expected = previous(small_local_context, variant, delta, seeds, last_maze=17)
        np.testing.assert_array_equal(paths, expected)
    for condition_id in (
        "sr_intact__route",
        "sr_intact__visits",
        "sr_impaired__route",
        "sr_impaired__visits",
    ):
        condition = cells[condition_id]
        paths = simulate_condition(small_local_context, condition, seeds, last_maze=17)
        repeated = simulate_condition(
            small_local_context, condition, seeds[::-1], last_maze=17
        )
        np.testing.assert_array_equal(paths, repeated[:, ::-1])
    for key, value in frozen.items():
        np.testing.assert_array_equal(small_local_context[key], value)


def test_participant_summaries_retain_failures_and_match_independent_counts():
    from phase_08_mechanism_checks.memory_components.experiment import (
        conditions,
        summarize_participants,
    )

    seeds = (17, 41)
    paths = np.full((2, 2, 10, 10, 46), -1, dtype=np.int16)
    examples = (
        [32, GOAL],
        [32, 31, 32, GOAL],
        [32, 31] * 23,
        [32, 31, 32, 31, 32, GOAL],
    )
    for p, j, maze, trial in np.ndindex(paths.shape[:-1]):
        trajectory = examples[(p + j + maze + trial) % len(examples)]
        paths[p, j, maze, trial, : len(trajectory)] = trajectory
    distance = np.full((25, 100), np.nan)
    distance[:, [31, 32, GOAL]] = [2, 1, 0]
    context = dict(
        distance=distance,
        optimal=np.ones((2, 25, 10)),
        complexity=np.zeros((2, 25, 10), dtype=int),
    )
    condition = next(
        cell for cell in conditions() if cell["condition_id"] == "sr_intact__none"
    )
    actual = summarize_participants(paths, context, seeds, condition)
    assert len(actual) == 8
    for row in actual.itertuples():
        maze_range = range(5) if row.split == "validation" else range(5, 10)
        counters = dict(
            trials=0,
            successes=0,
            timeouts=0,
            moves=0,
            revisit_moves=0,
            reverse_moves=0,
            capped_excess_sum=0,
            penalized_excess_sum=0,
            success_excess_sum=0,
            optimal_sum=0,
        )
        for maze in maze_range:
            for padded in paths[row.participant - 1, seeds.index(row.seed), maze]:
                path = padded[padded >= 0].tolist()
                reached = path[-1] == GOAL
                moves = len(path) - 1
                counters["trials"] += 1
                counters["successes"] += reached
                counters["timeouts"] += not reached
                counters["moves"] += moves
                counters["capped_excess_sum"] += moves - 1
                counters["penalized_excess_sum"] += (moves if reached else 46) - 1
                counters["success_excess_sum"] += moves - 1 if reached else 0
                counters["optimal_sum"] += 1
                seen = {path[0]}
                for step, state in enumerate(path[1:], start=1):
                    counters["revisit_moves"] += state in seen
                    counters["reverse_moves"] += step >= 2 and state == path[step - 2]
                    seen.add(state)
        for name, value in counters.items():
            assert getattr(row, name) == value, (
                row.participant,
                row.seed,
                row.split,
                name,
            )
        assert row.trials == row.successes + row.timeouts
        assert row.penalized_excess_sum - row.capped_excess_sum == row.timeouts
    cohort = common.cohort_table(paths, context, seeds, "test", 0)
    cohort = cohort.loc[cohort.group.eq("overall")].set_index(["split", "seed"])
    for key, group in actual.groupby(["split", "seed"]):
        expected = cohort.loc[key]
        for name in (
            "trials",
            "successes",
            "timeouts",
            "moves",
            "revisit_moves",
            "reverse_moves",
        ):
            assert group[name].sum() == expected[name]
        assert (
            group.penalized_excess_sum.sum() / group.trials.sum()
            == expected.penalized_excess
        )


def factorial_counts():
    from phase_08_mechanism_checks.memory_components.experiment import conditions

    successes = {
        "sr_intact__none": 90,
        "sr_intact__route": 85,
        "sr_intact__visits": 88,
        "sr_intact__both": 80,
        "sr_impaired__none": 80,
        "sr_impaired__route": 70,
        "sr_impaired__visits": 76,
        "sr_impaired__both": 60,
    }
    rows = []
    for cell in conditions():
        for seed, offset in zip(range(1000, 1004), (-3, -1, 1, 3)):
            for participant in (1, 2):
                reached = (
                    successes[cell["condition_id"]] + offset + 2 * (participant - 1)
                )
                moves = 400 * participant
                rows.append(
                    dict(
                        **cell,
                        split="evaluation",
                        participant=participant,
                        seed=seed,
                        trials=100,
                        successes=reached,
                        timeouts=100 - reached,
                        moves=moves,
                        revisit_moves=10,
                        reverse_moves=2,
                        capped_excess_sum=moves - 100,
                        penalized_excess_sum=moves - reached,
                        success_excess_sum=reached,
                        optimal_sum=100,
                    )
                )
    return pd.DataFrame(rows)


def test_paired_factorial_contrasts_use_the_declared_direction():
    from phase_08_mechanism_checks.memory_components.experiment import analyze

    summary, contrasts = analyze(factorial_counts())
    intact = dict(route=0.05, visits=0.02, both=0.10)
    impaired = dict(route=0.10, visits=0.04, both=0.20)
    assert len(summary) == 8
    # Each participant has 10 revisits but different move counts. Aggregate the
    # counts first; averaging the two individual rates would give another value.
    np.testing.assert_allclose(summary.revisit_rate, 20 / 1200)
    for row in contrasts.loc[contrasts.metric.eq("success_loss")].itertuples():
        if row.kind == "within_sr":
            expected = (intact if row.sr_decay == 0 else impaired)[row.history_scope]
        elif row.kind == "difference_in_differences":
            expected = impaired[row.history_scope] - intact[row.history_scope]
        elif row.kind == "history_interaction":
            losses = intact if row.sr_decay == 0 else impaired
            expected = losses["both"] - losses["route"] - losses["visits"]
        else:
            raise AssertionError(row.kind)
        assert row.estimate == pytest.approx(expected)
        assert row.low == pytest.approx(expected)
        assert row.high == pytest.approx(expected)
    assert len(contrasts.loc[contrasts.metric.eq("success_loss")]) == 11


@pytest.mark.parametrize("corruption", ["missing", "duplicate"])
def test_contrast_analysis_rejects_unpaired_participant_seed_records(corruption):
    from phase_08_mechanism_checks.memory_components.experiment import analyze

    records = factorial_counts()
    invalid = (
        records.iloc[1:]
        if corruption == "missing"
        else pd.concat([records, records.iloc[:1]])
    )
    with pytest.raises((ValueError, AssertionError)):
        analyze(invalid)
