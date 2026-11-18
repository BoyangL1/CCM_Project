"""Deterministic multistart SR fitting with a fixed or estimated temperature.

The third optimization coordinate is log(beta); all public parameters and
returned estimates are on their original scales. Optimizer endpoints are kept
only long enough to calculate compact diagnostics, not written as trace files.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from ccm.sr import sr_objective
from ccm.sr_beta import sr_beta_objective


BOUNDS = ((0.0, 1.0), (1e-5, 1.0 - 1e-5), (0.01, 100.0))
FIXED_STARTS = ((0.25, 0.65), (0.65, 0.85), (0.95, 0.75), (0.5, 0.95))
STARTS = (
    (0.25, 0.65, 1.0), (0.65, 0.85, 1.0),
    (0.95, 0.75, 1.0), (0.5, 0.95, 1.0),
    (0.25, 0.65, 5.0), (0.65, 0.85, 5.0),
    (0.93, 0.88, 5.0), (0.5, 0.95, 20.0),
    (0.9, 0.6, 20.0), (0.25, 0.9, 0.2),
)
OPTIONS = {"ftol": 1e-12, "gtol": 1e-6, "maxiter": 1000, "maxls": 50}
NEAR_OPTIMAL_NLL = 1.0
CONVERGED_TIE_NLL = 1e-8


def log_beta_objective(coordinates, packed, allowed, transition):
    """Return NLL and gradient in (alpha, gamma, log(beta)) coordinates."""
    parameters = np.asarray(coordinates, dtype=float).copy()
    parameters[2] = np.exp(parameters[2])
    loss, gradient = sr_beta_objective(parameters, packed, allowed, transition)
    gradient = np.asarray(gradient, dtype=float).copy()
    gradient[2] *= parameters[2]
    return float(loss), gradient


def _select_best(results):
    """Prefer convergence only within a negligible objective-value tie."""
    finite = [fit for fit in results
              if np.isfinite(fit.fun) and np.all(np.isfinite(fit.x))]
    if not finite:
        raise RuntimeError("Every SR optimizer returned a nonfinite estimate")
    best = min(finite, key=lambda fit: fit.fun)
    if not best.success:
        tied = [fit for fit in finite if fit.success
                and fit.fun <= best.fun + CONVERGED_TIE_NLL]
        if tied:
            best = min(tied, key=lambda fit: fit.fun)
    return best, finite


def _projected_gradient(coordinates, gradient, bounds):
    projected = np.asarray(gradient, dtype=float).copy()
    for i, (value, (lower, upper)) in enumerate(zip(coordinates, bounds)):
        if ((value <= lower + 1e-8 and projected[i] > 0)
                or (value >= upper - 1e-8 and projected[i] < 0)):
            projected[i] = 0.0
    return float(np.max(np.abs(projected)))


def _physical(coordinates, free_beta):
    return np.array([coordinates[0], coordinates[1],
                     np.exp(coordinates[2]) if free_beta else 1.0])


def fit_sr(packed, allowed, transition, *, free_beta=True, extra_starts=()):
    """Fit one chronological dataset using fixed, outcome-independent starts.

    ``extra_starts`` contains physical-scale tuples. Pass a fixed-beta optimum
    as an extra free-beta start to enforce the nesting comparison numerically.
    Never supply synthetic generating parameters as recovery optimizer starts.
    Near-optimal spans describe multistart endpoints within one NLL unit; they
    are neither profile-likelihood intervals nor confidence intervals.
    """
    starts = list(STARTS if free_beta else FIXED_STARTS)
    for start in extra_starts:
        candidate = tuple(float(x) for x in start)
        if not free_beta and len(candidate) == 3:
            if candidate[2] != 1.0:
                raise ValueError("Fixed-beta starts must have beta=1")
            candidate = candidate[:2]
        if len(candidate) != (3 if free_beta else 2):
            raise ValueError("An optimizer start has the wrong parameter count")
        if candidate not in starts:
            starts.append(candidate)
    for candidate in starts:
        if any(not np.isfinite(value) or not lower <= value <= upper
               for value, (lower, upper) in zip(candidate, BOUNDS)):
            raise ValueError("Optimizer starts must be finite and within bounds")

    bounds = list(BOUNDS[:2])
    if free_beta:
        bounds.append(tuple(np.log(BOUNDS[2])))
    objective = log_beta_objective if free_beta else sr_objective
    results = []
    for start in starts:
        coordinates = np.asarray(start, dtype=float).copy()
        if free_beta:
            coordinates[2] = np.log(coordinates[2])
        results.append(minimize(
            objective, coordinates, args=(packed, allowed, transition),
            jac=True, method="L-BFGS-B", bounds=bounds, options=OPTIONS,
        ))
    best, finite = _select_best(results)
    parameters = _physical(best.x, free_beta)
    loss, gradient = objective(best.x, packed, allowed, transition)
    near = np.stack([_physical(fit.x, free_beta) for fit in finite
                     if fit.fun <= best.fun + NEAR_OPTIMAL_NLL])
    spans = np.ptp(near, axis=0)
    boundary = [bool(value <= lower + 1e-5 or value >= upper - 1e-5)
                for value, (lower, upper) in zip(best.x, bounds)]
    if not free_beta:
        boundary.append(False)
    return {
        "alpha": float(parameters[0]), "gamma": float(parameters[1]),
        "beta": float(parameters[2]), "nll": float(loss),
        "converged": bool(best.success),
        "boundary_alpha": boundary[0], "boundary_gamma": boundary[1],
        "boundary_beta": boundary[2], "n_starts": len(results),
        "n_converged": sum(bool(fit.success) for fit in finite),
        "n_nonfinite": len(results) - len(finite),
        "nll_spread": float(max(fit.fun for fit in finite) - min(fit.fun for fit in finite)),
        "alpha_span_near_optimal": float(spans[0]),
        "gamma_span_near_optimal": float(spans[1]),
        "beta_span_near_optimal": float(spans[2]),
        "projected_gradient_max": _projected_gradient(best.x, gradient, bounds),
    }
