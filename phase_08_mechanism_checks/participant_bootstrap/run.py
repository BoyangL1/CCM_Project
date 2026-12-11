"""Paired participant bootstrap of saved memory effects and joint recovery.

No agents are simulated and no model is fitted. Each sampled participant brings
their entire fixed seed history and all experimental conditions into a draw.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

KEYS = ["analysis", "condition_id", "metric"]
N_BOOT = 5000
BOOT_SEED = 20261210
MEMORY = ROOT / "phase_08_mechanism_checks/memory_components/results"
RECOVERY = ROOT / "phase_08_mechanism_checks/joint_constraints_recovery/results"
INPUTS = (
    MEMORY / "participants.csv",
    MEMORY / "contrasts.csv",
    RECOVERY / "sessions.csv",
    RECOVERY / "summary.csv",
    MEMORY / "protocol.json",
    RECOVERY / "protocol.json",
    MEMORY / "validation.json",
    RECOVERY / "validation.json",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _balanced(frame, keys):
    """Reject duplicate, missing or unequal participant/seed cells."""
    columns = [*keys, "participant", "seed"]
    if frame.empty or frame[columns].isna().any().any():
        raise ValueError("Missing condition, participant or seed records")
    if frame.duplicated(columns).any():
        raise ValueError("Duplicate participant/seed/condition records")
    people = sorted(frame.participant.unique())
    seeds = sorted(frame.seed.unique())
    if len(people) < 2 or len(seeds) < 2:
        raise ValueError("At least two participants and seeds are required")
    expected = {(p, s) for p in people for s in seeds}
    for _, group in frame.groupby(keys, sort=False):
        if set(map(tuple, group[["participant", "seed"]].to_numpy())) != expected:
            raise ValueError("Missing or unpaired participant/seed cells")
    return people, seeds


def _reference(person_values, record, estimate, low, high, n_seeds, **metadata):
    if not np.isfinite([estimate, low, high]).all() or not low <= estimate <= high:
        raise ValueError("Invalid saved seed-cohort interval")
    if not np.isclose(person_values.mean(), estimate, atol=1e-12, rtol=0):
        raise AssertionError(
            "Participant means do not reproduce the saved point estimate"
        )
    return dict(
        **record,
        estimate=float(estimate),
        seed_low=float(low),
        seed_high=float(high),
        n_seeds=int(n_seeds),
        **metadata,
    )


def reduce_memory(frame, contrasts):
    """Evaluation success losses, averaged across seeds within each person."""
    data = frame.loc[frame.split.eq("evaluation")].copy()
    expected = {
        f"{sr}__{scope}"
        for sr in ("sr_intact", "sr_impaired")
        for scope in ("none", "route", "visits", "both")
    }
    if set(data.condition_id) != expected:
        raise ValueError("Expected all eight memory conditions")
    _, seeds = _balanced(data, ["condition_id"])
    if (data.trials <= 0).any() or data.trials.nunique() != 1:
        raise ValueError(
            "This equal-person estimand requires equal positive trial counts"
        )
    if not (data.successes + data.timeouts == data.trials).all():
        raise ValueError("Success and timeout counts must retain every trial")
    if (
        (data.successes < 0) | (data.successes > data.trials) | (data.timeouts < 0)
    ).any():
        raise ValueError("Invalid trial outcomes")
    data["rate"] = data.successes / data.trials
    means = (
        data.groupby(["participant", "condition_id"], sort=True).rate.mean().unstack()
    )
    effects = {
        sr: means[f"{sr}__none"] - means[f"{sr}__route"]
        for sr in ("sr_intact", "sr_impaired")
    }
    effects["sr_difference"] = effects["sr_impaired"] - effects["sr_intact"]
    persons, references = [], []
    for name, values in effects.items():
        sr_decay = (
            0.0 if name == "sr_intact" else 0.5 if name == "sr_impaired" else np.nan
        )
        kind = "difference_in_differences" if name == "sr_difference" else "within_sr"
        selected = contrasts.loc[
            contrasts.kind.eq(kind) & contrasts.history_scope.eq("route")
        ]
        if kind == "within_sr":
            selected = selected.loc[selected.sr_decay.eq(sr_decay)]
        if len(selected) != 1:
            raise ValueError("Expected one saved route-memory contrast")
        old = selected.iloc[0]
        if old.n_seeds != len(seeds):
            raise ValueError(
                "Saved contrast seed count differs from individual records"
            )
        record = dict(analysis="memory", condition_id=name, metric="route_success_loss")
        persons.extend(
            dict(**record, participant=int(p), value=float(v))
            for p, v in values.items()
        )
        references.append(
            _reference(
                values,
                record,
                old.estimate,
                old.low,
                old.high,
                len(seeds),
                sr_decay=sr_decay,
                delta=np.nan,
                epsilon=np.nan,
            )
        )
    return pd.DataFrame(persons), pd.DataFrame(references)


def reduce_recovery(sessions, summary):
    """Known individual decisions; retain controls as well as true-joint rates."""
    keys = ["generating_mechanism", "delta", "epsilon"]
    _, seeds = _balanced(sessions, keys)
    expected = {(d, e) for d in (0.0, 0.05, 0.5) for e in (0.0, 0.05, 0.35)}
    if (
        set(map(tuple, sessions[["delta", "epsilon"]].drop_duplicates().to_numpy()))
        != expected
    ):
        raise ValueError("Expected the nine joint-recovery generating conditions")
    persons, references = [], []
    for (family, delta, epsilon), group in sessions.groupby(keys, sort=True):
        label = (
            "baseline"
            if delta == epsilon == 0
            else "lapses" if delta == 0 else "all_memory" if epsilon == 0 else "joint"
        )
        if family != label:
            raise ValueError("Generating rates and mechanism label disagree")
        metrics = (
            ("mechanism_unique_correct", "complete_recovery")
            if family == "joint"
            else ("classified_joint",)
        )
        if family == "baseline":
            metrics += ("mechanism_unique_correct",)
        for metric in metrics:
            if (
                group[metric].isna().any()
                or not group[metric].isin([True, False, 0, 1]).all()
            ):
                raise ValueError("Recovery outcomes must be complete binary decisions")
            values = (
                group.assign(rate=group[metric].astype(float))
                .groupby("participant", sort=True)
                .rate.mean()
            )
            selected = summary.loc[
                summary.generating_mechanism.eq(family)
                & summary.delta.eq(delta)
                & summary.epsilon.eq(epsilon)
                & summary.metric.eq(metric)
            ]
            if len(selected) != 1:
                raise ValueError("Expected one saved recovery summary")
            old = selected.iloc[0]
            if old.n_seeds != len(seeds):
                raise ValueError(
                    "Saved recovery seed count differs from individual records"
                )
            record = dict(
                analysis="recovery",
                condition_id=f"{family}:d={delta:g}:e={epsilon:g}",
                metric=metric,
            )
            persons.extend(
                dict(**record, participant=int(p), value=float(v))
                for p, v in values.items()
            )
            references.append(
                _reference(
                    values,
                    record,
                    old["mean"],
                    old.low,
                    old.high,
                    len(seeds),
                    sr_decay=np.nan,
                    delta=delta,
                    epsilon=epsilon,
                )
            )
    return pd.DataFrame(persons), pd.DataFrame(references)


def bootstrap_weights(n_people, n_boot=N_BOOT, seed=BOOT_SEED):
    """One paired cluster draw per row; repetitions retain full multiplicity."""
    if n_people < 2 or n_boot < 2:
        raise ValueError("Need at least two participants and draws")
    draws = np.random.default_rng(seed).integers(0, n_people, size=(n_boot, n_people))
    weights = np.zeros((n_boot, n_people), dtype=np.int64)
    np.add.at(weights, (np.arange(n_boot)[:, None], draws), 1)
    return weights


def bootstrap_intervals(person, reference, n_boot=N_BOOT, seed=BOOT_SEED):
    """Pointwise percentile intervals and descriptive leave-one-person-out ranges."""
    if (
        person.duplicated([*KEYS, "participant"]).any()
        or reference.duplicated(KEYS).any()
    ):
        raise ValueError("Duplicate participant metric or reference")
    indexed = reference.set_index(KEYS)
    values = person.pivot(
        index="participant", columns=KEYS, values="value"
    ).sort_index()
    if set(values.columns) != set(indexed.index):
        raise ValueError("Participant metrics and references disagree")
    values = values.reindex(columns=indexed.index)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Missing or nonfinite paired participant metrics")
    weights = bootstrap_weights(len(values), n_boot, seed)
    points = values.mean(axis=0).to_numpy()
    np.testing.assert_allclose(points, indexed.estimate, atol=1e-12, rtol=0)
    bootstrap = weights @ values.to_numpy() / len(values)
    low, high = np.quantile(bootstrap, [0.025, 0.975], axis=0, method="linear")
    loo = (values.sum(axis=0).to_numpy() - values.to_numpy()) / (len(values) - 1)
    result = reference.copy()
    result["bootstrap_low"], result["bootstrap_high"] = low, high
    result["loo_min"], result["loo_max"] = loo.min(axis=0), loo.max(axis=0)
    result["person_min"], result["person_max"] = (
        values.min(axis=0).to_numpy(),
        values.max(axis=0).to_numpy(),
    )
    result["n_participants"] = len(values)
    result["n_bootstrap"] = n_boot
    return result, dict(
        seed=seed,
        n_bootstrap=n_boot,
        participant_order=[int(x) for x in values.index],
        weights_sha256=hashlib.sha256(weights.tobytes()).hexdigest(),
        same_weights_for_all_metrics=True,
        count_per_draw=int(weights.sum(axis=1)[0]),
        bootstrap_monte_carlo_variability="Intervals use one fixed seed, not repeated searches for favorable draws",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "figures"), default="all")
    parser.add_argument("--output", type=Path, default=FOLDER)
    args = parser.parse_args()
    from phase_08_mechanism_checks.participant_bootstrap.plot import render

    if args.stage == "figures":
        figure = render(args.output)
        path = args.output / "results/validation.json"
        if path.exists():
            report = json.loads(path.read_text())
            report["figure"] = figure
            report["code_sha256"]["plot.py"] = digest(FOLDER / "plot.py")
            path.write_text(json.dumps(report, indent=2) + "\n")
        return
    started = time.perf_counter()
    before = {str(p.relative_to(ROOT)): digest(p) for p in INPUTS}
    memory_protocol, recovery_protocol = (
        json.loads((folder / "protocol.json").read_text())
        for folder in (MEMORY, RECOVERY)
    )
    if memory_protocol["policy_sha256"] != recovery_protocol["policy_sha256"]:
        raise ValueError(
            "Studies must use the same frozen participant-policy checkpoint"
        )
    for folder in (MEMORY, RECOVERY):
        if json.loads((folder / "validation.json").read_text())["status"] != "PASS":
            raise ValueError("Upstream validation has not passed")
    memory, memory_reference = reduce_memory(
        pd.read_csv(MEMORY / "participants.csv"), pd.read_csv(MEMORY / "contrasts.csv")
    )
    recovery, recovery_reference = reduce_recovery(
        pd.read_csv(RECOVERY / "sessions.csv"), pd.read_csv(RECOVERY / "summary.csv")
    )
    if set(memory.participant) != set(range(1, 19)) or set(recovery.participant) != set(
        memory.participant
    ):
        raise ValueError("Expected the same eighteen participants")
    person = pd.concat([memory, recovery], ignore_index=True)
    reference = pd.concat([memory_reference, recovery_reference], ignore_index=True)
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(
        prefix="ccm_bootstrap_run_"
    ) as temporary:
        stage = Path(temporary)
        results = stage / "results"
        results.mkdir()
        os.environ.setdefault("MPLCONFIGDIR", str(stage / "matplotlib"))
        summary, audit = bootstrap_intervals(person, reference)
        repeated, repeated_audit = bootstrap_intervals(person, reference)
        pd.testing.assert_frame_equal(summary, repeated)
        assert audit == repeated_audit
        person.to_csv(results / "participants.csv", index=False)
        summary.to_csv(results / "summary.csv", index=False)
        protocol = dict(
            scientific_status="EXPLORATORY",
            bootstrap="Paired participant-cluster percentile bootstrap",
            n_bootstrap=N_BOOT,
            seed=BOOT_SEED,
            cluster="Participant; sample 18 IDs with replacement per draw",
            seeds="Retain all 100 memory or 20 recovery seed histories within each person; average seeds first",
            pairing="The same multiplicity weights apply to every condition, contrast and outcome",
            memory="Evaluation mazes 21--25 only; none-minus-route success loss within each SR state, plus impaired-minus-intact loss",
            recovery="Previously computed per-person decisions on 100-trial records; no pooling or refitting of likelihoods during bootstrap",
            estimand="Equal-person mean of within-person seed-average rates or paired effects",
            interval="Pointwise 2.5th and 97.5th empirical percentiles, NumPy linear interpolation",
            seed_intervals="Earlier 95% Student-t Monte Carlo intervals shown separately; not added to bootstrap intervals",
            leave_one_out="Descriptive min/max means after excluding each person once; not a confidence interval",
            policy_sha256=memory_protocol["policy_sha256"],
            simulations_rerun=False,
            models_refitted=False,
            limitations=[
                "Only 18 observed fitted participant profiles; no TBI population validation.",
                "Seeds, fitted parameters/shared policy and mazes remain fixed; refitting and joint seed/person uncertainty excluded.",
                "Pointwise intervals are not multiplicity-adjusted or bootstrap p-values.",
                "All-zero or all-one profiles produce degenerate intervals, not certainty about future participants.",
            ],
        )
        (results / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        figure = render(stage)
        if before != {str(p.relative_to(ROOT)): digest(p) for p in INPUTS}:
            raise AssertionError("Source results changed during bootstrap")
        report = dict(
            status="PASS",
            **audit,
            repeated_seed_exact=True,
            old_point_estimates_reproduced=True,
            input_sha256=before,
            code_sha256={p.name: digest(p) for p in FOLDER.glob("*.py")},
            metrics=len(summary),
            individual_metric_records=len(person),
            figure=figure,
            elapsed_seconds=time.perf_counter() - started,
        )
        (results / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        args.output.mkdir(parents=True, exist_ok=True)
        for name in ("results", "figures"):
            destination = args.output / name
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(stage / name, destination)
    print(
        summary[
            [*KEYS, "estimate", "bootstrap_low", "bootstrap_high", "loo_min", "loo_max"]
        ].to_string(index=False)
    )
    print(f"Completed in {time.perf_counter()-started:.2f}s")


if __name__ == "__main__":
    main()
