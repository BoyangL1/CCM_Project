"""Memory retention experiment extending the replicated original SR behavior."""

from pathlib import Path
import hashlib
import json
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from ccm.data import load_dataset, allowed_next
from ccm.astar import distance
from ccm.sr_behavior_decay import (
    DECAY_PROTOCOL,
    prepare_sr_behavior_decay,
    simulate_prepared_sr_behavior_decay_padded,
)

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / "phase_05_memory_decay"
SUPPORTED_PROTOCOL = {
    "decay_protocol": "sr_behavior_two_memory_decay_v1",
    "policy": "epsilon_greedy",
    "update": "TD_lambda",
    "trace_lambda": 0.5,
    "epsilon_initial": 0.11,
    "epsilon_decrement_before_trial": 0.01,
    "max_steps": 45,
    "decay_scope": "simulation_and_human_history",
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_gate():
    """Check scientific prerequisites without replacing any experiment output."""

    def read(relative):
        path = ROOT / relative
        return json.loads(path.read_text()) if path.exists() else {}

    replication = read("phase_03_replication/results/validation.json")
    recovery = read("phase_04_recovery/results/validation.json")
    behavior = read("phase_03_5_behavior_replication/results/validation.json")
    config = read("config/memory_decay_protocol.json")
    sr_pass = replication.get("SR", {}).get("status") == "PASS"
    recovered = recovery.get("allow_memory_decay", False) is True
    authorized = config.get("allow_exploratory_after_failed_recovery", False) is True
    behavior_pass = (
        behavior.get("status") == "PASS"
        and behavior.get("baseline_protocol") == "original_behavior_sr_td"
    )
    baseline_matches = config.get("baseline_protocol") == "original_behavior_sr_td"
    implemented = DECAY_PROTOCOL == SUPPORTED_PROTOCOL["decay_protocol"] and all(
        config.get(key) == value for key, value in SUPPORTED_PROTOCOL.items()
    )
    allowed = bool(
        sr_pass
        and behavior_pass
        and baseline_matches
        and implemented
        and (recovered or authorized)
    )
    reason = (
        "Original SR likelihood replication has not passed."
        if not sr_pass
        else (
            "Phase 3.5 original behavior simulation replication must pass first."
            if not behavior_pass
            else (
                "The configured baseline must be the replicated original behavior protocol."
                if not baseline_matches
                else (
                    "The requested decay configuration is not the implemented two-memory original-behavior extension."
                    if not implemented
                    else (
                        "Recovery failed and exploratory continuation has not been authorized."
                        if not (recovered or authorized)
                        else (
                            "Original behavior baseline passed; the user authorized this exploratory extension. Delta=0 is checked against every saved Phase 3.5 trajectory before publication."
                            if not recovered
                            else "Prerequisites passed; the delta=0 equivalence check is still required in the run."
                        )
                    )
                )
            )
        )
    )
    report = dict(
        allowed_to_run=allowed,
        execution_status=(
            ("READY" if recovered else "READY_EXPLORATORY") if allowed else "BLOCKED"
        ),
        sr_replication_passed=sr_pass,
        recovery_passed=recovered,
        recovery_status=recovery.get("status", "MISSING"),
        behavior_replication_passed=behavior_pass,
        baseline_protocol_matches=baseline_matches,
        protocol_implemented=implemented,
        exploratory_authorized=authorized,
        reason=reason,
    )
    out = ROOT / "phase_05_memory_decay/results"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "gate_status.json", report)
    return report


def ci(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        raise ValueError("At least two finite independent cohorts are required")
    mean = float(values.mean())
    half = float(
        student_t.ppf(0.975, len(values) - 1)
        * values.std(ddof=1)
        / np.sqrt(len(values))
    )
    return mean, mean - half, mean + half


def aggregate(frame, reference, phase):
    """Aggregate independent full cohorts, retaining paired delta contrasts."""
    cohort = frame.groupby(["delta", "seed", "trial"], as_index=False).agg(
        mean_epl=("EPL", "mean"),
        mean_path_length=("path_length", "mean"),
        success_rate=("success", "mean"),
        censored_rate=("route_censored", "mean"),
        completed_mean_epl=("completed_EPL", "mean"),
    )
    cohort.to_csv(phase / "results/seed_cohort_learning_curves.csv", index=False)
    completed = frame.groupby(["delta", "trial"]).completed_EPL.mean()
    rows = []
    for (delta, trial), group in cohort.groupby(["delta", "trial"]):
        mean, low, high = ci(group.mean_epl)
        success, slow, shigh = ci(group.success_rate)
        rows.append(
            dict(
                delta=delta,
                trial=trial,
                mean_epl=mean,
                mc_ci95_low=low,
                mc_ci95_high=high,
                success_rate=success,
                success_mc_ci95_low=slow,
                success_mc_ci95_high=shigh,
                censored_rate=group.censored_rate.mean(),
                completed_mean_epl=completed.loc[delta, trial],
                mean_path_length=group.mean_path_length.mean(),
                seed_cohorts=len(group),
            )
        )
    curves = pd.DataFrame(rows)
    curves.to_csv(phase / "results/epl_by_trial_and_decay.csv", index=False)
    control_slope = float(np.polyfit(reference.trial, reference.cap_only_epl, 1)[0])
    rows = []
    for (delta, seed), group in cohort.groupby(["delta", "seed"]):
        group = group.sort_values("trial")
        slope = float(np.polyfit(group.trial, group.mean_epl, 1)[0])
        rows.append(
            dict(
                delta=delta,
                seed=seed,
                learning_slope=slope,
                cap_only_reference_slope=control_slope,
                slope_minus_cap_reference=slope - control_slope,
                mean_epl=group.mean_epl.mean(),
                success_rate=group.success_rate.mean(),
            )
        )
    slopes = pd.DataFrame(rows)
    baseline = slopes[slopes.delta == 0].set_index("seed")
    for result, metric in [
        ("paired_slope_change_vs_delta0", "learning_slope"),
        ("extra_epl_vs_delta0", "mean_epl"),
        ("success_change_vs_delta0", "success_rate"),
    ]:
        slopes[result] = slopes[metric] - slopes.seed.map(baseline[metric])
    slopes.to_csv(phase / "results/learning_slopes.csv", index=False)
    rows = []
    for delta, group in slopes.groupby("delta"):
        mean, low, high = ci(group.learning_slope)
        change, clow, chigh = ci(group.paired_slope_change_vs_delta0)
        epl, elo, ehi = ci(group.mean_epl)
        success, slo, shi = ci(group.success_rate)
        extra, xlo, xhi = ci(group.extra_epl_vs_delta0)
        success_change, sclo, schi = ci(group.success_change_vs_delta0)
        rows.append(
            dict(
                delta=delta,
                mean_learning_slope=mean,
                mc_ci95_low=low,
                mc_ci95_high=high,
                paired_slope_change_vs_delta0=change,
                paired_change_ci95_low=clow,
                paired_change_ci95_high=chigh,
                mean_epl=epl,
                mean_epl_ci95_low=elo,
                mean_epl_ci95_high=ehi,
                success_rate=success,
                success_mc_ci95_low=slo,
                success_mc_ci95_high=shi,
                mean_extra_epl=extra,
                extra_epl_ci95_low=xlo,
                extra_epl_ci95_high=xhi,
                paired_success_change_vs_delta0=success_change,
                paired_success_change_ci95_low=sclo,
                paired_success_change_ci95_high=schi,
                seed_cohorts=len(group),
                cap_only_reference_slope=control_slope,
            )
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(phase / "results/learning_slope_summary.csv", index=False)
    return curves, summary


def audit_paths(paths, lengths, starts, adjacency, goal, cap):
    if paths.shape != (25, 10, cap + 1) or lengths.shape != (25, 10):
        raise AssertionError("Unexpected simulation array shape")
    if np.any(lengths < 1) or np.any(lengths > cap):
        raise AssertionError("Invalid path length")
    used = np.arange(cap + 1) < (lengths + 1)[..., None]
    if (
        np.any(paths[used] < 0)
        or np.any(paths[used] >= 100)
        or np.any(paths[~used] != -1)
    ):
        raise AssertionError("Invalid state or padding")
    if not np.array_equal(paths[:, :, 0], starts):
        raise AssertionError("Wrong design start")
    before, after = paths[:, :, :-1], paths[:, :, 1:]
    mask = np.arange(cap) < lengths[..., None]
    legal = adjacency[np.arange(25)[:, None, None], before.clip(0), after.clip(0)]
    if not np.all(legal[mask]) or np.any((before == goal) & mask):
        raise AssertionError("Illegal or post-goal transition")
    terminal = np.take_along_axis(paths, lengths[..., None], axis=2)[:, :, 0]
    success = terminal == goal
    if not np.all(success | (lengths == cap)):
        raise AssertionError("Failed trial stopped before its cap")
    return terminal, success


def publish(working):
    """Replace the two generated directories only after a complete validated run."""
    installed, previous = [], []
    try:
        for name in ("results", "figures"):
            destination = PHASE / name
            if destination.exists():
                destination.replace(working / f"previous_{name}")
                previous.append(name)
            (working / name).replace(destination)
            installed.append(name)
    except BaseException:
        for name in reversed(installed):
            (PHASE / name).replace(working / name)
        for name in reversed(previous):
            (working / f"previous_{name}").replace(PHASE / name)
        raise
    # Previous result folders remain inside TemporaryDirectory until cleanup.
    # The user requested their removal, not an archive alongside the new run.


def main():
    gate = check_gate()
    if not gate["allowed_to_run"]:
        raise SystemExit(gate["reason"])
    config = json.loads((ROOT / "config/memory_decay_protocol.json").read_text())
    deltas, seeds, cap = config["delta_values"], config["seeds"], config["max_steps"]
    if deltas != [0.0, 0.1, 0.25, 0.5, 0.75] or seeds != list(range(100)):
        raise ValueError(
            "Expected five declared delta values and the 100 Phase 3.5 seed cohorts"
        )
    started = time.perf_counter()
    recovery_path = ROOT / "phase_04_recovery/results/validation.json"
    recovery_hash = hashlib.sha256(recovery_path.read_bytes()).hexdigest()
    behavior_folder = ROOT / "phase_03_5_behavior_replication/results"
    upstream = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            behavior_folder / "validation.json",
            behavior_folder / "protocol.json",
            behavior_folder / "simulated_trajectories.npz",
            recovery_path,
        )
    }
    behavior_protocol = json.loads((behavior_folder / "protocol.json").read_text())
    baseline_kernel = hashlib.sha256(
        (ROOT / "ccm/sr_behavior.py").read_bytes()
    ).hexdigest()
    if (
        behavior_protocol["implementation_sha256"]["ccm/sr_behavior.py"]
        != baseline_kernel
    ):
        raise AssertionError("Original behavior kernel changed since its replication")
    source_manifest = json.loads((ROOT / "data/raw/manifest.json").read_text())
    hashes = {}
    for item in source_manifest["files"]:
        digest = hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise AssertionError(f"Original input changed: {item['path']}")
        hashes[item["path"]] = digest
    protocol = {
        **config,
        "original_file_sha256": hashes,
        "upstream_sha256": upstream,
        "implementation_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (
                "ccm/sr_behavior.py",
                "ccm/sr_behavior_decay.py",
                "phase_05_memory_decay/src/experiment.py",
                "phase_05_memory_decay/src/plot_results.py",
                "phase_05_memory_decay/src/report.py",
            )
        },
    }
    ds = load_dataset()
    allowed = allowed_next(ds.mazes)
    original = np.load(behavior_folder / "simulated_trajectories.npz")
    original_paths, original_counts = original["states"], original["node_counts"]
    if (
        original_paths.shape != (18, 100, 25, 10, 46)
        or not np.array_equal(original["participant"], np.arange(1, 19))
        or not np.array_equal(original["replicate"], seeds)
        or not np.array_equal(
            original["rng_seed"], np.arange(1, 19)[:, None] * 100000 + np.arange(100)
        )
        or not np.array_equal(original["alpha"], ds.params["SR"][:, 0])
        or not np.array_equal(original["gamma"], ds.params["SR"][:, 1])
    ):
        raise AssertionError("Phase 3.5 saved inputs do not match this experiment")
    starts = np.array(
        [
            [np.flatnonzero(maze.ravel() == t + 1)[0] for t in range(10)]
            for maze in ds.mazes
        ]
    )
    optimal = np.array(
        [
            [distance(maze, int(starts[m, t])) for t in range(10)]
            for m, maze in enumerate(ds.mazes)
        ],
        dtype=np.int16,
    )
    reference = pd.DataFrame(
        dict(
            trial=np.arange(1, 11),
            mean_optimal_path_length=optimal.mean(axis=0),
            cap_only_epl=cap - optimal.mean(axis=0),
        )
    )
    adjacency = np.zeros((25, 100, 100), dtype=bool)
    for m, s, a in np.ndindex(allowed.shape):
        if allowed[m, s, a] >= 0:
            adjacency[m, s, allowed[m, s, a]] = True
    cases = 18 * len(deltas) * len(seeds)
    n = cases * 250
    dtypes = {
        "participant": "int16",
        "maze": "int16",
        "trial": "int16",
        "alpha": "float64",
        "gamma": "float64",
        "delta": "float64",
        "seed": "int16",
        "rng_seed": "int64",
        "path_length": "int16",
        "optimal_path_length": "int16",
        "EPL": "int16",
        "success": "bool",
        "route_censored": "bool",
        "hit_step_limit": "bool",
        "start_state": "int16",
        "goal_state": "int16",
        "terminal_state": "int16",
        "completed_EPL": "float64",
    }
    columns = {name: np.empty(n, dtype=dtype) for name, dtype in dtypes.items()}
    padded = np.full((cases, 25, 10, cap + 1), -1, dtype=np.int16)
    counts = np.empty((cases, 25, 10), dtype=np.int16)
    keys, case, zero_count = [], 0, 0
    for p, (alpha, gamma) in enumerate(ds.params["SR"], 1):
        for delta in deltas:
            prepared = prepare_sr_behavior_decay(
                ds.mazes,
                ds.trajectories[p - 1],
                alpha,
                gamma,
                ds.train_T,
                delta,
                max_steps=cap,
                allowed=allowed,
            )
            for seed in seeds:
                rng_seed = p * 100000 + seed
                paths, lengths = simulate_prepared_sr_behavior_decay_padded(
                    prepared, rng_seed
                )
                terminal, success = audit_paths(
                    paths, lengths, starts, adjacency, ds.goal, cap
                )
                if delta == 0:
                    if not np.array_equal(
                        paths, original_paths[p - 1, seed]
                    ) or not np.array_equal(lengths + 1, original_counts[p - 1, seed]):
                        raise AssertionError(
                            f"delta=0 differs from Phase 3.5 for participant {p}, seed {seed}"
                        )
                    zero_count += 250
                if not np.array_equal(paths[0, 0], original_paths[p - 1, seed, 0, 0]):
                    raise AssertionError(
                        "Decay affected the first trial before any retention interval"
                    )
                padded[case], counts[case] = paths, lengths + 1
                epl = lengths - optimal
                sl = slice(case * 250, (case + 1) * 250)
                fields = dict(
                    participant=p,
                    maze=np.repeat(np.arange(1, 26), 10),
                    trial=np.tile(np.arange(1, 11), 25),
                    alpha=alpha,
                    gamma=gamma,
                    delta=delta,
                    seed=seed,
                    rng_seed=rng_seed,
                    path_length=lengths.ravel(),
                    optimal_path_length=optimal.ravel(),
                    EPL=epl.ravel(),
                    success=success.ravel(),
                    route_censored=(~success).ravel(),
                    hit_step_limit=(lengths == cap).ravel(),
                    start_state=starts.ravel() + 1,
                    goal_state=ds.goal + 1,
                    terminal_state=terminal.ravel() + 1,
                    completed_EPL=np.where(success, epl, np.nan).ravel(),
                )
                for key, value in fields.items():
                    columns[key][sl] = value
                keys.append((p, delta, seed, rng_seed))
                case += 1
        print(
            f"Participant {p:02d}/18: five deltas complete; delta=0 exactly matches Phase 3.5.",
            flush=True,
        )
    if case != cases or zero_count != 450000:
        raise AssertionError("Incomplete experiment or baseline comparison")
    frame = pd.DataFrame(columns, copy=False)
    with tempfile.TemporaryDirectory(
        prefix=".new_behavior_decay_", dir=PHASE
    ) as staging:
        working = Path(staging)
        for name in ("results", "figures"):
            (working / name).mkdir()
        write_json(working / "results/protocol.json", protocol)
        write_json(working / "results/gate_status.json", gate)
        reference.to_csv(working / "results/cap_only_reference.csv", index=False)
        frame.to_csv(
            working / "results/memory_decay_simulation.csv",
            index=False,
            float_format="%.17g",
        )
        keys = np.asarray(keys)
        np.savez_compressed(
            working / "results/simulated_trajectories.npz",
            states=padded,
            node_counts=counts,
            participant=keys[:, 0].astype(np.int16),
            delta=keys[:, 1],
            seed=keys[:, 2].astype(np.int16),
            rng_seed=keys[:, 3].astype(np.int64),
            alpha=ds.params["SR"][keys[:, 0].astype(int) - 1, 0],
            gamma=ds.params["SR"][keys[:, 0].astype(int) - 1, 1],
            state_index_base=np.int8(0),
            padding=np.int8(-1),
        )
        curves, summary = aggregate(frame, reference, working)
        if hashlib.sha256(recovery_path.read_bytes()).hexdigest() != recovery_hash:
            raise AssertionError("Recovery evidence changed")
        for name, digest in upstream.items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise AssertionError("Upstream evidence changed during simulation")
        report = dict(
            status="PARTIAL",
            execution_status="EXPLORATORY_COMPLETED",
            simulation_executed=True,
            baseline_protocol=config["baseline_protocol"],
            decay_protocol=config["decay_protocol"],
            model_modified=True,
            numerical_validation="PASS",
            original_behavior_validation_status="PASS",
            recovery_status=gate["recovery_status"],
            exploratory_authorized=gate["exploratory_authorized"],
            simulation_rows=len(frame),
            participants=18,
            delta_values=deltas,
            seeds_per_delta=len(seeds),
            zero_decay_trajectories_compared=zero_count,
            zero_decay_exact_match=True,
            zero_decay_saved_phase35_exact_match=True,
            original_parameters_fixed=True,
            all_transitions_legal=True,
            all_trials_accounted_for=True,
            initial_trial_matches_across_delta=True,
            recovery_validation_unchanged=True,
            original_files_verified=len(hashes),
            previous_phase5_outputs_replaced=True,
            decay_scope=config["decay_scope"],
            baseline_success_rate=float(summary.iloc[0].success_rate),
            cap_only_reference_slope=float(summary.iloc[0].cap_only_reference_slope),
            mean_slopes_monotonically_increase=bool(
                np.all(np.diff(summary.mean_learning_slope) >= 0)
            ),
            mean_epl_monotonically_increases=bool(
                np.all(np.diff(summary.mean_epl) >= 0)
            ),
            success_monotonically_decreases=bool(
                np.all(np.diff(summary.success_rate) <= 0)
            ),
            slopes=summary.to_dict(orient="records"),
            elapsed_seconds=time.perf_counter() - started,
            interpretation="Exploratory retention intervention conditional on fixed human replay. The original behavior baseline is validated; Phase 4 recovery failure is unchanged. Reversion toward the pretrained prior can help or hurt, and trial geometry/epsilon also affect raw slopes.",
        )
        write_json(working / "results/validation.json", report)
        from phase_05_memory_decay.src.plot_results import make_figures

        make_figures(curves, summary, reference, config, phase=working)
        publish(working)
    from phase_05_memory_decay.src.report import print_summary

    print_summary(report, summary)
