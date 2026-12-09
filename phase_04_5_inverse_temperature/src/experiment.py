"""Human refitting and matched recovery for the three-parameter likelihood SR."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ccm.data import ROOT, allowed_next, load_dataset
from ccm.sr import pack_trajectories, simulate_sr, sr_objective
from ccm.sr_beta import sr_beta_likelihood, sr_beta_objective, simulate_sr_beta
from .fit import BOUNDS, FIXED_STARTS, STARTS, OPTIONS, NEAR_OPTIMAL_NLL, fit_sr

ALPHAS = (0.2, 0.4, 0.7, 0.95, 1.0)
GAMMAS = (0.6, 0.8, 0.9)
BETAS = (1.0, 5.0, 20.0)
CRITERIA = dict(
    alpha_rmse_max=0.10, gamma_rmse_max=0.05, log_beta_rmse_max=float(np.log(1.5))
)
TRAIN_MAZES = 20
MAX_STEPS = 45
DATA = ALLOWED = None


def initialize_worker():
    global DATA, ALLOWED
    threadpool_limits(limits=1)
    DATA = load_dataset()
    ALLOWED = allowed_next(DATA.mazes)


def prefixed(fit, prefix):
    return {f"{prefix}_{key}": value for key, value in fit.items()}


def path_digest(paths):
    """Canonical little-endian int16 paths and node counts; no saved raw arrays."""
    padded = np.full((*paths.shape, MAX_STEPS + 1), -1, dtype="<i2")
    lengths = np.empty(paths.shape, dtype="<i2")
    for ix in np.ndindex(paths.shape):
        padded[ix][: len(paths[ix])] = paths[ix]
        lengths[ix] = len(paths[ix])
    return hashlib.sha256(padded.tobytes() + lengths.tobytes()).hexdigest()


def heldout_score(paths, mazes, transition, fit, allowed, split=TRAIN_MAZES):
    """Warm up on training history, then score before each heldout TD update."""
    scored = sr_beta_likelihood(
        paths,
        mazes,
        fit["alpha"],
        fit["gamma"],
        fit["beta"],
        transition,
        allowed=allowed,
    )
    return float(scored.trial_ll[split:].sum())


def human_job(job):
    participant, scope = job
    paths = DATA.trajectories[participant - 1]
    stop = len(DATA.mazes) if scope == "full" else TRAIN_MAZES
    packed = pack_trajectories(paths[:stop])
    # Published estimates used only for full-data fitting, never train-only fits.
    extra = (tuple(DATA.params["SR"][participant - 1]),) if scope == "full" else ()
    fixed = fit_sr(
        packed, ALLOWED[:stop], DATA.train_T, free_beta=False, extra_starts=extra
    )
    free = fit_sr(
        packed,
        ALLOWED[:stop],
        DATA.train_T,
        extra_starts=((fixed["alpha"], fixed["gamma"], 1.0),),
    )
    n = len(packed[0])
    row = dict(
        participant=participant,
        fit_scope=scope,
        n_trials=stop * 10,
        n_actions=n,
        **prefixed(fixed, "fixed"),
        **prefixed(free, "free"),
        delta_aic=2 * (fixed["nll"] - free["nll"]) - 2,
        delta_bic=2 * (fixed["nll"] - free["nll"]) - np.log(n),
    )
    if scope == "train":
        row["test_n_actions"] = len(pack_trajectories(paths[stop:])[0])
        for name, fit in [("fixed", fixed), ("free", free)]:
            row[f"heldout_{name}_ll"] = heldout_score(
                paths, DATA.mazes, DATA.train_T, fit, ALLOWED
            )
        row["heldout_gain_per_action"] = (
            row["heldout_free_ll"] - row["heldout_fixed_ll"]
        ) / row["test_n_actions"]
    else:
        source = DATA.params["SR"][participant - 1]
        row["published_nll"] = sr_objective(source, packed, ALLOWED, DATA.train_T)[0]
    if free["nll"] > fixed["nll"] + 1e-6:
        raise RuntimeError(
            f"Nested-model optimization failed for participant {participant}, {scope}"
        )
    return row


def recovery_job(job):
    alpha, gamma, beta, seed = job
    paths = simulate_sr_beta(
        DATA.mazes,
        alpha,
        gamma,
        beta,
        DATA.train_T,
        seed,
        max_steps=MAX_STEPS,
        allowed=ALLOWED,
    )
    packed = pack_trajectories(paths)
    fixed = None
    if beta == 1.0:
        # Identical data and starts to Phase 04; also anchors the nested free fit.
        fixed = fit_sr(packed, ALLOWED, DATA.train_T, free_beta=False)
    extra = () if fixed is None else ((fixed["alpha"], fixed["gamma"], 1.0),)
    free = fit_sr(packed, ALLOWED, DATA.train_T, extra_starts=extra)
    true_nll = sr_beta_objective((alpha, gamma, beta), packed, ALLOWED, DATA.train_T)[0]
    legal_counts = np.sum(ALLOWED[packed[2], packed[0]] >= 0, axis=1)
    row = dict(
        alpha_true=alpha,
        gamma_true=gamma,
        beta_true=beta,
        seed=seed,
        n_trials=paths.size,
        n_actions=len(packed[0]),
        success_rate=float(np.mean([p[-1] == DATA.goal for p in paths.flat])),
        trajectory_sha256=path_digest(paths),
        nll_true=true_nll,
        nll_uniform=float(np.log(legal_counts).sum()),
        **prefixed(free, "free"),
    )
    if fixed is not None:
        row.update(prefixed(fixed, "fixed"))
        original = simulate_sr(
            DATA.mazes,
            alpha,
            gamma,
            DATA.train_T,
            seed=seed,
            max_steps=MAX_STEPS,
            allowed=ALLOWED,
        )
        row["beta1_paths_match_phase04"] = all(
            np.array_equal(paths[ix], original[ix]) for ix in np.ndindex(paths.shape)
        )
    return row


def recovery_summary(frame):
    rows = []
    for keys, group in frame.groupby(
        ["alpha_true", "gamma_true", "beta_true"], sort=True
    ):
        row = dict(zip(["alpha_true", "gamma_true", "beta_true"], keys))
        row.update(runs=len(group), mean_success_rate=float(group.success_rate.mean()))
        for name in ("alpha", "gamma", "beta"):
            error = group[f"free_{name}"] - group[f"{name}_true"]
            row[f"{name}_bias"] = float(error.mean())
            row[f"{name}_rmse"] = float(np.sqrt(np.mean(error**2)))
            row[f"{name}_boundary_fraction"] = float(
                group[f"free_boundary_{name}"].mean()
            )
        row["log_beta_rmse"] = float(
            np.sqrt(np.mean(np.log(group.free_beta / group.beta_true) ** 2))
        )
        row["converged_fraction"] = float(group.free_converged.mean())
        row["passes_practical_thresholds"] = bool(
            row["alpha_rmse"] <= CRITERIA["alpha_rmse_max"]
            and row["gamma_rmse"] <= CRITERIA["gamma_rmse_max"]
            and row["log_beta_rmse"] <= CRITERIA["log_beta_rmse_max"]
            and group.free_converged.all()
        )
        if keys[2] == 1.0:
            for name in ("alpha", "gamma"):
                row[f"fixed_{name}_rmse"] = float(
                    np.sqrt(
                        np.mean((group[f"fixed_{name}"] - group[f"{name}_true"]) ** 2)
                    )
                )
        rows.append(row)
    return pd.DataFrame(rows)


def protocol(seeds, workers):
    return dict(
        phase="04.5",
        model="SR TD(0) with free softmax inverse temperature",
        alpha_grid=ALPHAS,
        gamma_grid=GAMMAS,
        beta_grid=BETAS,
        seeds=list(range(seeds)),
        workers=workers,
        threads_per_worker=1,
        bounds=BOUNDS,
        fixed_starts=FIXED_STARTS,
        free_starts=STARTS,
        optimizer="L-BFGS-B with analytic gradients",
        optimizer_options=OPTIONS,
        near_optimal_endpoint_delta_nll=NEAR_OPTIMAL_NLL,
        beta_optimization="log(beta); beta=0 excluded from estimation",
        recovery_criteria=CRITERIA,
        max_steps=MAX_STEPS,
        recovery_status_rule="PASS: all cells pass; PARTIAL: at least half pass; FAIL: majority fail or selected optimizer fails",
        training_mazes=list(range(1, TRAIN_MAZES + 1)),
        heldout_mazes=list(range(TRAIN_MAZES + 1, 26)),
        heldout_prediction="Frozen parameters; continuous observed-history TD replay; score before update",
        full_fit_extra_start="Published alpha/gamma only for full-data fixed-beta fit",
        free_fit_extra_start="Best fixed-beta fit on the same fitting data, when available",
        recovery_true_parameters_used_as_starts=False,
        recovery_fixed_beta_control="Same generated beta=1 paths; refit alpha/gamma with beta fixed to1",
        initialization="(I-gamma*T)^-1 goal column; fixed original T and unit goal reward",
        memory="Carries across all trials and mazes; no traces, human replay or decay",
        trajectory_hash="SHA256: C-order little-endian int16 padded paths then node counts",
        retention="No synthetic trajectory arrays or individual optimizer histories",
        interpretation="Practical finite-sample thresholds, not universal identifiability criteria",
    )


def numerical_checks():
    checks = {}
    errors = []
    for p in range(len(DATA.trajectories)):
        packed = pack_trajectories(DATA.trajectories[p])
        alpha, gamma = DATA.params["SR"][p]
        a = sr_objective((alpha, gamma), packed, ALLOWED, DATA.train_T)
        b = sr_beta_objective((alpha, gamma, 1.0), packed, ALLOWED, DATA.train_T)
        errors.append(max(abs(a[0] - b[0]), float(np.max(np.abs(a[1] - b[1][:2])))))
    checks["beta1_max_objective_gradient_error_all_humans"] = max(errors)
    # Independent finite differences at non-unit beta on actual human history.
    packed = pack_trajectories(DATA.trajectories[0, :2])
    x = np.array([0.43, 0.81, 5.0])
    value, gradient = sr_beta_objective(x, packed, ALLOWED[:2], DATA.train_T)
    numeric = []
    for j, step in enumerate((1e-5, 1e-6, 1e-4)):
        offset = np.zeros(3)
        offset[j] = step
        numeric.append(
            (
                sr_beta_objective(x + offset, packed, ALLOWED[:2], DATA.train_T)[0]
                - sr_beta_objective(x - offset, packed, ALLOWED[:2], DATA.train_T)[0]
            )
            / (2 * step)
        )
    checks["gradient_max_absolute_error"] = float(np.max(np.abs(gradient - numeric)))
    checks["objective_scorer_absolute_error"] = abs(
        value
        + sr_beta_likelihood(
            DATA.trajectories[0, :2],
            DATA.mazes[:2],
            *x,
            DATA.train_T,
            allowed=ALLOWED[:2],
        ).total_ll
    )
    if (
        max(errors) > 1e-8
        or checks["gradient_max_absolute_error"] > 1e-4
        or checks["objective_scorer_absolute_error"] > 1e-8
    ):
        raise RuntimeError(f"Numerical validation failed: {checks}")
    return checks


def input_provenance():
    manifest = json.loads((ROOT / "data/raw/manifest.json").read_text())
    for entry in manifest["files"]:
        if (
            hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest()
            != entry["sha256"]
        ):
            raise RuntimeError(f"Changed original: {entry['path']}")
    paths = [
        "data/raw/manifest.json",
        "data/raw/Analyses/Humans/humans.mat",
        "data/raw/Standard Functions (add to path)/mazes.mat",
        "data/raw/Modelling/SR/train_T.mat",
        "data/raw/Modelling/SR/human_params.mat",
        "phase_04_recovery/results/sr_parameter_recovery.csv",
    ]
    return {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths
    }


def summarize(human, recovery, cells, checks):
    full = human[human.fit_scope == "full"]
    test = human[human.fit_scope == "train"]
    grouped = []
    for beta, group in recovery.groupby("beta_true"):
        metrics = dict(
            beta_true=float(beta),
            datasets=len(group),
            success_rate=float(group.success_rate.mean()),
            alpha_rmse=float(
                np.sqrt(np.mean((group.free_alpha - group.alpha_true) ** 2))
            ),
            gamma_rmse=float(
                np.sqrt(np.mean((group.free_gamma - group.gamma_true) ** 2))
            ),
            log_beta_rmse=float(
                np.sqrt(np.mean(np.log(group.free_beta / group.beta_true) ** 2))
            ),
        )
        if beta == 1.0:
            metrics.update(
                fixed_alpha_rmse=float(
                    np.sqrt(np.mean((group.fixed_alpha - group.alpha_true) ** 2))
                ),
                fixed_gamma_rmse=float(
                    np.sqrt(np.mean((group.fixed_gamma - group.gamma_true) ** 2))
                ),
            )
        grouped.append(metrics)
    bad = int((~cells.passes_practical_thresholds).sum())
    convergence = bool(
        human.fixed_converged.all()
        and human.free_converged.all()
        and recovery.free_converged.all()
        and recovery.loc[recovery.beta_true == 1, "fixed_converged"].all()
    )
    max_excess = float((recovery.free_nll - recovery.nll_true).max())
    baseline_match = bool(
        recovery.loc[recovery.beta_true == 1, "beta1_paths_match_phase04"].all()
    )
    archived = pd.read_csv(
        ROOT / "phase_04_recovery/results/sr_parameter_recovery.csv",
        float_precision="round_trip",
    )
    control = recovery[recovery.beta_true == 1].merge(
        archived,
        on=["alpha_true", "gamma_true", "seed"],
        suffixes=("", "_phase04"),
        validate="one_to_one",
    )
    control_error = max(
        float(np.max(np.abs(control[f"fixed_{p}"] - control[f"{p}_fit"])))
        for p in ["alpha", "gamma"]
    )
    checks.update(
        beta1_recovery_paths_exact=baseline_match,
        beta1_trajectories_compared=int((recovery.beta_true == 1).sum() * 250),
        max_fitted_minus_generating_nll=max_excess,
        human_nested_models_valid=bool(
            (human.free_nll <= human.fixed_nll + 1e-6).all()
        ),
        all_selected_optimizers_converged=convergence,
        archived_phase04_controls_compared=len(control),
        archived_phase04_control_parameter_max_error=control_error,
    )
    if not baseline_match or max_excess > 1e-4:
        raise RuntimeError(f"Recovery numerical check failed: {checks}")
    status = (
        "FAIL"
        if bad > len(cells) / 2 or not convergence
        else "PARTIAL" if bad else "PASS"
    )
    return dict(
        status="PASS" if status == "PASS" else "PARTIAL",
        execution_status="COMPLETED",
        numerical_status="PASS",
        recovery_status=status,
        numerical_checks=checks,
        recovery_cells_passed=len(cells) - bad,
        recovery_cells_total=len(cells),
        recovery_by_beta=grouped,
        optimization_diagnostics=dict(
            recovery_projected_gradient_above_0_01=int(
                (recovery.free_projected_gradient_max > 0.01).sum()
            ),
            recovery_max_projected_gradient=float(
                recovery.free_projected_gradient_max.max()
            ),
            recovery_beta_boundary_count=int(recovery.free_boundary_beta.sum()),
            human_train_max_near_optimal_alpha_span=float(
                test.free_alpha_span_near_optimal.max()
            ),
            note="Optimizer convergence is not a guarantee of stationarity or unique estimates; endpoint spans are not confidence intervals",
        ),
        human_comparison=dict(
            participants=len(full),
            total_full_ll_gain=float((full.fixed_nll - full.free_nll).sum()),
            participants_favor_free_aic=int((full.delta_aic > 0).sum()),
            participants_favor_free_bic=int((full.delta_bic > 0).sum()),
            total_heldout_ll_gain=float(
                (test.heldout_free_ll - test.heldout_fixed_ll).sum()
            ),
            mean_participant_heldout_gain_per_action=float(
                test.heldout_gain_per_action.mean()
            ),
            pooled_heldout_gain_per_action=float(
                (test.heldout_free_ll - test.heldout_fixed_ll).sum()
                / test.test_n_actions.sum()
            ),
            participants_with_positive_heldout_gain=int(
                (test.heldout_gain_per_action > 0).sum()
            ),
            full_fit_beta_min=float(full.free_beta.min()),
            full_fit_beta_median=float(full.free_beta.median()),
            full_fit_beta_max=float(full.free_beta.max()),
            human_beta_boundary_count=int(human.free_boundary_beta.sum()),
        ),
        criteria=CRITERIA,
        interpretation="Conditional action prediction and finite-sample recovery; does not validate clinical impairment or change Phases04/05",
    )
