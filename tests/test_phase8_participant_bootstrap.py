"""Participant-cluster resampling, pairing, and source-summary checks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["analysis", "condition_id", "metric"]


def bootstrap_module():
    from phase_08_mechanism_checks.participant_bootstrap import run

    return run


def synthetic_metrics():
    """Four profiles with a constant paired effect and degenerate controls."""
    base = np.array([0.01, 0.05, 0.15, 0.19])
    specifications = [
        ("memory", "sr_intact", "route_success_loss", base),
        ("memory", "sr_impaired", "route_success_loss", base + 0.02),
        ("memory", "sr_difference", "route_success_loss", np.full(4, 0.02)),
        (
            "recovery",
            "joint:d=0.05:e=0.05",
            "mechanism_unique_correct",
            np.array([0.1, 0.4, 0.7, 1.0]),
        ),
        (
            "recovery",
            "joint:d=0.05:e=0.05",
            "complete_recovery",
            np.zeros(4),
        ),
        ("recovery", "baseline", "mechanism_unique_correct", np.ones(4)),
    ]
    people, reference = [], []
    for analysis, condition, metric, values in specifications:
        metadata = dict(analysis=analysis, condition_id=condition, metric=metric)
        people.extend(
            dict(metadata, participant=p + 1, value=float(value))
            for p, value in enumerate(values)
        )
        reference.append(
            dict(
                metadata,
                estimate=float(values.mean()),
                seed_low=float(values.mean() - 0.01),
                seed_high=float(values.mean() + 0.01),
                n_seeds=100 if analysis == "memory" else 20,
                delta=np.nan if analysis == "memory" else 0.05,
                epsilon=np.nan if analysis == "memory" else 0.05,
                sr_decay=np.nan,
            )
        )
    return pd.DataFrame(people), pd.DataFrame(reference)


def test_resampling_keeps_participant_multiplicity_and_is_reproducible():
    module = bootstrap_module()
    first = module.bootstrap_weights(4, 501, seed=918)
    repeated = module.bootstrap_weights(4, 501, seed=918)
    np.testing.assert_array_equal(first, repeated)
    assert first.shape == (501, 4)
    assert np.issubdtype(first.dtype, np.integer)
    assert (first >= 0).all()
    np.testing.assert_array_equal(first.sum(axis=1), 4)
    assert (first > 1).any()  # Sampling with replacement must retain duplicates.
    assert (first == 0).any()


def test_bootstrap_matches_explicit_repeated_people_and_leave_one_out():
    module = bootstrap_module()
    people, reference = synthetic_metrics()
    frozen_people, frozen_reference = people.copy(deep=True), reference.copy(deep=True)
    summary, _ = module.bootstrap_intervals(people, reference, n_boot=501, seed=918)
    weights = module.bootstrap_weights(4, 501, seed=918)
    indexed = summary.set_index(KEYS)
    for key, group in people.groupby(KEYS, sort=False):
        values = group.sort_values("participant").value.to_numpy()
        # Explicitly form each resampled cohort, rather than using matrix weights.
        samples = np.array([np.repeat(values, counts).mean() for counts in weights])
        expected = np.quantile(samples, [0.025, 0.975])
        row = indexed.loc[key]
        np.testing.assert_allclose(
            [row.bootstrap_low, row.bootstrap_high], expected, atol=1e-14, rtol=0
        )
        assert row.estimate == pytest.approx(values.mean(), abs=1e-14)
        leave_one_out = [np.delete(values, p).mean() for p in range(len(values))]
        assert row.loo_min == pytest.approx(min(leave_one_out), abs=1e-14)
        assert row.loo_max == pytest.approx(max(leave_one_out), abs=1e-14)
        assert row.n_participants == 4
    pd.testing.assert_frame_equal(people, frozen_people)
    pd.testing.assert_frame_equal(reference, frozen_reference)


def test_paired_effects_and_zero_or_one_rates_preserve_their_intervals():
    module = bootstrap_module()
    people, reference = synthetic_metrics()
    summary, _ = module.bootstrap_intervals(people, reference, n_boot=501, seed=918)
    table = summary.set_index(KEYS)
    intact = table.loc[("memory", "sr_intact", "route_success_loss")]
    impaired = table.loc[("memory", "sr_impaired", "route_success_loss")]
    difference = table.loc[("memory", "sr_difference", "route_success_loss")]
    np.testing.assert_allclose(
        impaired[["bootstrap_low", "bootstrap_high"]].to_numpy(float)
        - intact[["bootstrap_low", "bootstrap_high"]].to_numpy(float),
        0.02,
        atol=1e-14,
        rtol=0,
    )
    np.testing.assert_allclose(
        difference[["bootstrap_low", "bootstrap_high"]].to_numpy(float),
        0.02,
        atol=1e-14,
        rtol=0,
    )
    for condition, metric, expected in (
        ("joint:d=0.05:e=0.05", "complete_recovery", 0.0),
        ("baseline", "mechanism_unique_correct", 1.0),
    ):
        row = table.loc[("recovery", condition, metric)]
        assert row.bootstrap_low == row.bootstrap_high == expected


def test_missing_or_duplicate_cluster_cells_are_rejected():
    module = bootstrap_module()
    records = pd.DataFrame(
        [
            dict(condition_id=condition, participant=person, seed=seed)
            for condition in ("a", "b")
            for person in (1, 2, 3)
            for seed in (17, 41)
        ]
    )
    module._balanced(records, ["condition_id"])
    with pytest.raises(ValueError):
        module._balanced(records.iloc[1:], ["condition_id"])
    with pytest.raises(ValueError):
        module._balanced(pd.concat([records, records.iloc[:1]]), ["condition_id"])
    people, reference = synthetic_metrics()
    with pytest.raises(ValueError):
        module.bootstrap_intervals(people.iloc[1:], reference, n_boot=101, seed=918)
    with pytest.raises(ValueError):
        module.bootstrap_intervals(
            pd.concat([people, people.iloc[:1]]), reference, n_boot=101, seed=918
        )


def test_memory_reduction_matches_saved_effects_and_counts_failures():
    module = bootstrap_module()
    folder = ROOT / "phase_08_mechanism_checks/memory_components/results"
    raw = pd.read_csv(folder / "participants.csv")
    contrasts = pd.read_csv(folder / "contrasts.csv")
    people, reference = module.reduce_memory(raw, contrasts)
    shuffled, shuffled_reference = module.reduce_memory(
        raw.sample(frac=1, random_state=91), contrasts.sample(frac=1, random_state=17)
    )
    order = [*KEYS, "participant"]
    pd.testing.assert_frame_equal(
        people.sort_values(order).reset_index(drop=True),
        shuffled.sort_values(order).reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        reference.sort_values(KEYS).reset_index(drop=True),
        shuffled_reference.sort_values(KEYS).reset_index(drop=True),
    )
    evaluation = raw[raw.split.eq("evaluation")]
    assert evaluation.timeouts.sum() > 0
    # Hand-count one person's route-memory loss using all trials, not successes.
    selected = evaluation[evaluation.participant.eq(1)]
    totals = selected.groupby("condition_id")[["successes", "trials"]].sum()
    rates = totals.successes / totals.trials
    actual = people[(people.condition_id == "sr_intact") & (people.participant == 1)]
    assert len(actual) == 1
    assert actual.value.iloc[0] == pytest.approx(
        rates["sr_intact__none"] - rates["sr_intact__route"], abs=1e-14
    )
    estimates = people.groupby(KEYS).value.mean()
    for row in reference.itertuples():
        assert estimates.loc[
            (row.analysis, row.condition_id, row.metric)
        ] == pytest.approx(row.estimate, abs=1e-14)
    # Unequal trial denominators would change the equal-person estimand.
    malformed = raw.copy()
    index = malformed.index[malformed.split.eq("evaluation")][0]
    malformed.loc[index, ["trials", "timeouts"]] += 1
    with pytest.raises(ValueError):
        module.reduce_memory(malformed, contrasts)


def test_recovery_reduction_preserves_individual_seed_means_and_saved_rates():
    module = bootstrap_module()
    folder = ROOT / "phase_08_mechanism_checks/joint_constraints_recovery/results"
    sessions = pd.read_csv(folder / "sessions.csv")
    source_summary = pd.read_csv(folder / "summary.csv")
    people, reference = module.reduce_recovery(sessions, source_summary)
    shuffled, _ = module.reduce_recovery(
        sessions.sample(frac=1, random_state=91), source_summary
    )
    order = [*KEYS, "participant"]
    pd.testing.assert_frame_equal(
        people.sort_values(order).reset_index(drop=True),
        shuffled.sort_values(order).reset_index(drop=True),
    )
    for row in reference.itertuples():
        original = source_summary[
            source_summary.delta.eq(row.delta)
            & source_summary.epsilon.eq(row.epsilon)
            & source_summary.metric.eq(row.metric)
        ]
        assert len(original) == 1
        assert row.estimate == pytest.approx(original["mean"].iloc[0], abs=1e-14)
        actual = people[
            people.condition_id.eq(row.condition_id) & people.metric.eq(row.metric)
        ]
        assert actual.value.mean() == pytest.approx(row.estimate, abs=1e-14)
        assert len(actual) == 18
