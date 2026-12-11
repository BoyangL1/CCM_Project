"""Run individual recovery of SR-only and all-memory forgetting.

Run from the project root. The pilot checks execution without selecting settings;
the default then generates seven fixed conditions for 18 people and 20 seeds.
"""

import argparse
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
from threadpoolctl import threadpool_limits

from phase_07_cognitive_constraints.common import (
    RECOVERY_SEEDS,
    prepare_context,
    audit_paths,
    path_digest,
    source_hashes,
    digest,
    save_json,
)
from phase_07_cognitive_constraints.all_memory_forgetting.run import simulate
from phase_07_cognitive_constraints.recovery import (
    EXACT_TOL,
    NEAR_NLL,
    candidate_grid as old_grid,
    score_paths as old_score,
)
from phase_08_mechanism_checks.forgetting_recovery.recovery import (
    GENERATING,
    LEVELS,
    score_paths,
    analyze,
)


def upstream_hashes():
    hashes = source_hashes()
    for name in (
        "phase_07_cognitive_constraints/common.py",
        "phase_07_cognitive_constraints/recovery.py",
        "phase_07_cognitive_constraints/local_features.py",
        "phase_07_cognitive_constraints/all_memory_forgetting/run.py",
        "phase_07_cognitive_constraints/hybrid/results/map_information_model.json",
        "phase_07_cognitive_constraints/hybrid/results/recovery_summary.json",
    ):
        hashes[name] = digest(ROOT / name)
    return hashes


def protocol(context):
    return dict(
        scientific_status="EXPLORATORY",
        model="Frozen local Hybrid; no complete-layout policy features",
        policy_source=context["policy_source"],
        policy_sha256=context["policy_sha256"],
        fitted_parameters="Known participant alpha/gamma/beta, shared policy coefficients and trial temperatures; all fixed",
        generating_conditions=[dict(mechanism=f, delta=d) for f, d in GENERATING],
        candidate_levels=LEVELS.tolist(),
        seeds=list(RECOVERY_SEEDS),
        design="One canonical baseline plus two families with one common delta each; 21 candidate settings",
        selection="Generating strengths and grid fixed before pilot; no seed/strength tuning",
        sr_forgetting="M <- (1-delta)*M + delta*I after each trial; terminal goal value remains 1",
        all_memory="Same SR forgetting plus E <- (1-delta)*E and H <- (1-delta)*H on raw counts after trial accumulation",
        states="SR persists across mazes; E/H reset each maze; within-trial visits/heading reset each trial; all candidate states private",
        timing="Score current observed action before ordinary SR learning. At trial end accumulate visits and edges of successful paths, then forget; include empty and timeout trials",
        train_mazes=[1, 15],
        strength_selection_mazes=[16, 20],
        mechanism_comparison_mazes=[21, 25],
        initialization="Human training-only warmup; both generator and scorer then use generated maze16--25 history",
        unit="Individual participant x seed; each session has 50 calibration and 50 evaluation trials",
        likelihood="Sum of negative log probabilities of observed legal actions, including failed trials; no route-summary fitting",
        family_selection="Minimize total calibration NLL within each family, including delta0",
        mechanism_selection="Compare the frozen family settings and canonical baseline by evaluation NLL",
        exact_tolerance_total_nll=EXACT_TOL,
        tie_rule="Keep every calibration minimizer; union evaluation winners over all fixed tie resolutions. Never use evaluation to resolve calibration ties",
        near_nll=NEAR_NLL,
        near_rule="Descriptive total-NLL band only; not a confidence region",
        strength_recovery="Calibration estimates conditional on the true family being known; exact-grid and absolute-error metrics reported separately from joint mechanism+strength recovery",
        uncertainty="Pointwise 95% Student-t Monte Carlo intervals over 20 seed-cohort rates, each averaging the fixed 18 people. No participant bootstrap or fitting uncertainty",
        cap=45,
        goal=33,
        failures="All timeout and empty goal-start trials retained; counts and decay follow observed outcomes",
        scope="Only baseline, SR-only identity forgetting and shared-delta all-memory forgetting compete; no lapses, prior reversion or mixed constraints",
        limitations=[
            "Known generating parameters and candidate model class make this conditional synthetic recovery, not a clinical test.",
            "True strengths lie on a discrete candidate grid; off-grid recovery is untested.",
            "The same 18 participants and previously inspected mazes are used; no fresh population or confirmatory holdout.",
            "Equal delta is not matched behavioral severity across families.",
            "Identity forgetting can change SR even at alpha=0; the old prior-reversion invariance does not apply.",
        ],
    )


def first_people(context, count):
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
        small[key] = context[key][:count].copy()
    return small


def run_conditions(context, seeds, *, check_baseline=False):
    losses, counts, checks = [], [], []
    snapshots = {
        key: value.copy()
        for key, value in context.items()
        if isinstance(value, np.ndarray)
    }
    archived = json.loads(
        (
            ROOT / "phase_07_cognitive_constraints/hybrid/results/recovery_summary.json"
        ).read_text()
    )
    for family, delta in GENERATING:
        started = time.perf_counter()
        variant = "sr_forgetting" if family == "baseline" else family
        paths = simulate(context, variant, delta, seeds)
        trials = audit_paths(paths, context)
        nll, actions, _ = score_paths(context, paths)
        observed_counts = (paths[..., 1:] >= 0).sum(axis=(3, 4))
        expected = np.stack(
            (observed_counts[:, :, :5].sum(-1), observed_counts[:, :, 5:].sum(-1)),
            axis=-1,
        )
        np.testing.assert_array_equal(actions, expected)
        repeated = simulate(context, variant, delta, seeds[:1])
        np.testing.assert_array_equal(repeated, paths[:, :1])
        replay, _, _ = score_paths(context, paths[:, :1])
        np.testing.assert_array_equal(replay, nll[:, :1])
        baseline_error, archived_equal = None, False
        if family == "baseline":
            # Only the old null scorer is reused: its positive-delta rule differs.
            grid = old_grid()
            grid["levels"]["limited_planning"] = np.array([-1])
            grid["raw_indices"] = np.array([0])
            grid["candidates"] = [("baseline", 0.0)]
            reference, reference_counts, _ = old_score(context, paths[:, :1], grid)
            baseline_error = float(np.max(abs(nll[:, :1, :, 0] - reference[..., 0])))
            np.testing.assert_allclose(
                nll[:, :1, :, 0], reference[..., 0], rtol=0, atol=1e-9
            )
            np.testing.assert_array_equal(actions[:, :1], reference_counts)
            if check_baseline:
                saved = next(
                    row["path_sha256"]
                    for row in archived["generating_paths"]
                    if row["condition_id"] == "baseline:0"
                )
                if path_digest(paths) != saved:
                    raise AssertionError("Archived recovery baseline paths changed")
                archived_equal = True
        checks.append(
            dict(
                mechanism=family,
                delta=delta,
                generated_trials=trials,
                path_sha256=path_digest(paths),
                repeated_first_seed_exact=True,
                replay_repeated_exact=True,
                counts_match_observed=True,
                old_null_nll_max_error=baseline_error,
                archived_baseline_exact=archived_equal,
            )
        )
        losses.append(nll)
        counts.append(actions)
        print(
            f"{family:14s} delta={delta:g}: {trials:,} trials scored in {time.perf_counter()-started:.1f}s",
            flush=True,
        )
    for key, value in snapshots.items():
        np.testing.assert_array_equal(context[key], value)
    return np.asarray(losses), np.asarray(counts), checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "pilot", "figures"), default="all")
    parser.add_argument("--output", type=Path, default=FOLDER)
    args = parser.parse_args()
    if args.stage == "figures":
        from phase_08_mechanism_checks.forgetting_recovery.plot import render

        figures = render(args.output)
        path = args.output / "results/validation.json"
        if path.exists():
            report = json.loads(path.read_text())
            report["figures"] = figures
            report["code_sha256"]["plot.py"] = digest(FOLDER / "plot.py")
            save_json(path, report)
        return
    before = upstream_hashes()
    started = time.perf_counter()
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(
        prefix="ccm_recovery_run_"
    ) as temporary:
        stage = Path(temporary)
        results = stage / "results"
        results.mkdir()
        os.environ.setdefault("MPLCONFIGDIR", str(stage / "matplotlib"))
        context = prepare_context(max_horizon=1, model="hybrid")
        pilot_losses, pilot_counts, pilot_checks = run_conditions(
            first_people(context, 2), RECOVERY_SEEDS[:2]
        )
        pilot = dict(
            status="PASS",
            people=2,
            seeds=list(RECOVERY_SEEDS[:2]),
            generated_trials=sum(row["generated_trials"] for row in pilot_checks),
            condition_count=len(pilot_checks),
            no_tuning=True,
        )
        analyze(pilot_losses, pilot_counts, RECOVERY_SEEDS[:2])
        if args.stage == "pilot":
            print("Pilot passed; fixed protocol unchanged.", flush=True)
            return
        losses, counts, checks = run_conditions(
            context, RECOVERY_SEEDS, check_baseline=True
        )
        sessions, summary = analyze(losses, counts, RECOVERY_SEEDS)
        sessions.to_csv(results / "sessions.csv", index=False)
        summary.to_csv(results / "summary.csv", index=False)
        save_json(results / "protocol.json", protocol(context))
        from phase_08_mechanism_checks.forgetting_recovery.plot import render

        figures = render(stage)
        if upstream_hashes() != before:
            raise AssertionError("Upstream inputs changed during recovery")
        report = dict(
            status="PASS",
            pilot=pilot,
            checks=checks,
            generated_trials=sum(c["generated_trials"] for c in checks),
            individual_sessions=len(sessions),
            shared_states_unchanged=True,
            figures=figures,
            input_sha256=before,
            code_sha256={p.name: digest(p) for p in FOLDER.glob("*.py")},
            elapsed_seconds=time.perf_counter() - started,
        )
        save_json(results / "validation.json", report)
        args.output.mkdir(parents=True, exist_ok=True)
        for name in ("results", "figures"):
            destination = args.output / name
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(stage / name, destination)
        print(
            summary.loc[
                summary.metric.isin(
                    [
                        "mechanism_unique_correct",
                        "strength_unique_exact",
                        "joint_unique_correct",
                    ]
                )
            ].to_string(index=False),
            flush=True,
        )
    print(f"Completed in {time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
