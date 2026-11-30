"""One interpretable hybrid: shared linear weights and trial-wise temperature."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def temperatures(schedule, trials):
    """Zero-based trial index. Equal early/late recovers constant temperature."""
    early, late, tau = (float(schedule[key]) for key in ('early', 'late', 'tau'))
    if not np.all(np.isfinite([early, late, tau])) or min(early, late, tau) <= 0:
        raise ValueError('Temperature endpoints and decay time must be positive and finite')
    return late + (early-late) * np.exp(-np.asarray(trials)/tau)


def probabilities(logits, mask):
    masked = np.where(mask, logits, -np.inf)
    return np.exp(masked - logsumexp(masked, axis=1, keepdims=True))


def linear_objective(coefficients, x, mask, y, ridge=.0001):
    logits = np.einsum('naf,f->na', x, coefficients)
    masked = np.where(mask, logits, -np.inf)
    loss = np.mean(logsumexp(masked, axis=1)-masked[np.arange(len(y)), y])
    delta = probabilities(logits, mask)
    delta[np.arange(len(y)), y] -= 1
    gradient = np.einsum('na,naf->f', delta, x)/len(y) + ridge*coefficients
    return loss + .5*ridge*(coefficients @ coefficients), gradient


def fit_linear(x, mask, y):
    initial = np.zeros(x.shape[-1]); initial[0] = 1
    fit = minimize(linear_objective, initial, args=(x, mask, y), jac=True,
                   method='L-BFGS-B', options={'maxiter':400, 'ftol':1e-10})
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f'Hybrid fit failed: {fit.message}')
    return fit.x, dict(converged=bool(fit.success), objective=float(fit.fun), iterations=int(fit.nit))


def predict(model, x, mask, trials):
    logits = np.einsum('naf,f->na', x, model['coefficients'])
    return probabilities(logits / temperatures(model['temperature'], trials)[:, None], mask)
