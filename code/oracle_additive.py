"""Portable numerical core from fit_structured_additive_hi_v3.py.
Frozen additive oracle: robust Huber data term, L1 health curvature,
evolving annual harmonics with full-calendar zero-mean constraints.
No monotonic constraint and no filled response observations.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import osqp
from scipy import sparse
from scipy.linalg import null_space,cho_factor,cho_solve
from scipy.optimize import minimize
from scipy.interpolate import BSpline
OUT=Path(__file__).resolve().parents[1]/'results/input_teacher_benchmark'

@dataclass(frozen=True)
class Config:
    health_knot_weeks: int
    season_knot_weeks: int
    health_penalty: float
    season_penalty: float = .002

def basis(x, length, spacing):
    # Avoid a tiny final knot span at a calendar boundary. Its derivative
    # penalty can explode in an unobserved edge and make the QP ill-conditioned.
    internal = np.arange(spacing, length-.5*spacing, spacing)
    knots = np.r_[np.zeros(4), internal, np.full(4, length)]
    b = BSpline(knots, np.eye(len(knots)-4), 3)
    return b(x), b

def phase(dates):
    start = pd.to_datetime(dates.year.astype(str)+'-01-01')
    end = pd.to_datetime((dates.year+1).astype(str)+'-01-01')
    return np.asarray((dates-start)/(end-start), float)

def prepare(index, observed, config):
    """Daily full-calendar centering, independent of observation availability."""
    start = pd.Timestamp(year=index[0].year, month=1, day=1)
    end = pd.Timestamp(year=index[-1].year, month=12, day=31)
    daily = pd.date_range(start, end, freq='D')
    length = float((end-start).days)/365.25
    t = np.asarray((index-start).days, float)/365.25
    td = np.arange(len(daily))/365.25
    T, hb = basis(t, length, config.health_knot_weeks*7/365.25)
    A, sb = basis(t, length, config.season_knot_weeks*7/365.25)
    Ad = sb(td)
    angles = 2*np.pi*phase(index)
    anglesd = 2*np.pi*phase(daily)
    harmonics = np.c_[np.sin(angles), np.cos(angles), np.sin(2*angles), np.cos(2*angles)]
    hd = np.c_[np.sin(anglesd), np.cos(anglesd), np.sin(2*anglesd), np.cos(2*anglesd)]
    S = np.c_[*[A*harmonics[:, k:k+1] for k in range(4)]]
    Sd = np.c_[*[Ad*hd[:, k:k+1] for k in range(4)]]
    # Project seasonal coefficients into the null space of full-year daily
    # mean constraints. No constant seasonal level can leak into health.
    C = np.vstack([Sd[daily.year == year].mean(0) for year in np.unique(daily.year)])
    N = null_space(C, rcond=1e-10)
    Z = np.c_[T, S@N]
    grid = np.linspace(0, length, max(20, int(length*12)))
    Dh = hb.derivative(2)(grid)
    D = np.c_[Dh, np.zeros((len(grid), N.shape[1]))]
    # Missing phase coverage strengthens borrowing of the seasonal shape.
    cov = []
    bins = np.floor(phase(index)*12).astype(int).clip(0, 11)
    for loc in grid:
        window = abs(t-loc) <= 1.5
        possible = np.bincount(bins[window], minlength=12)
        available = np.bincount(bins[window & observed], minlength=12)
        ratio = available/np.maximum(possible, 1)
        cov.append(float(np.min(ratio[possible > 0])) if window.any() else 0.)
    strength = 1+4*(1-np.asarray(cov))
    Ds = sparse.block_diag([sparse.csc_matrix(sb.derivative(1)(grid))]*4).toarray()@N
    Ds *= np.tile(np.sqrt(strength), 4)[:, None]
    penalty = np.zeros((Z.shape[1], Z.shape[1]))
    penalty[T.shape[1]:, T.shape[1]:] = config.season_penalty*(Ds.T@Ds)/len(grid)
    return dict(Z=Z, T=T, S=S, N=N, D=D, penalty=penalty,
                calendar_constraint=C, daily_season_design=Sd,
                coverage_min=float(min(cov)), coverage_mean=float(np.mean(cov)),
                dates=index, config=config)

def fit(y, index, config, delta=None, prepared=None, max_irls_iter=60,
        convergence_tol=2e-6, weight_tol=.001):
    y = np.asarray(y, float)
    valid = np.isfinite(y)
    if valid.sum() < 104:
        raise ValueError('At least 104 finite weekly observations required')
    p = prepare(index, valid, config) if prepared is None else prepared
    Z, T, D = p['Z'], p['T'], p['D']
    X, target = Z[valid], y[valid]
    center = float(np.median(target)); target = target-center
    n, k, q = len(target), Z.shape[1], len(D)
    constraints = sparse.vstack([
        sparse.hstack([sparse.csc_matrix(D), -sparse.eye(q)]),
        sparse.hstack([-sparse.csc_matrix(D), -sparse.eye(q)]),
        sparse.hstack([sparse.csc_matrix((q, k)), sparse.eye(q)])], format='csc')
    weights = np.ones(n)
    beta = np.zeros(k)
    fixed_delta = delta
    converged = False
    dual_fallbacks = 0
    for iteration in range(max_irls_iter):
        gram = X.T@(weights[:, None]*X)/n+p['penalty']
        gram += np.eye(k)*1e-10
        P = sparse.block_diag([sparse.csc_matrix(np.triu(gram)), sparse.csc_matrix((q, q))], format='csc')
        linear = np.r_[-X.T@(weights*target)/n, np.full(q, config.health_penalty/q)]
        solver = osqp.OSQP()
        # Scaling the entire objective preserves its minimizer and prevents
        # tiny curvature costs from being dwarfed by dual stopping tolerances.
        solver.setup(P=P*1000, q=linear*1000, A=constraints,
                     l=np.r_[np.full(2*q, -np.inf), np.zeros(q)],
                     u=np.r_[np.zeros(2*q), np.full(q, np.inf)],
                     eps_abs=1e-6, eps_rel=1e-6, max_iter=200000, adaptive_rho_interval=50,
                     verbose=False, polishing=True)
        solver.warm_start(x=np.r_[beta, abs(D@beta)])
        solved = solver.solve(raise_error=False)
        if solved.info.status_val != 1:
            # Retry the identical convex problem with a different ADMM step.
            solver.update_settings(rho=.001, adaptive_rho=False, max_iter=200000)
            solved = solver.solve(raise_error=False)
        if solved.info.status_val != 1:
            # Exact box-constrained dual of the same quadratic + L1 problem.
            # Eliminating beta avoids ill-conditioned epigraph ADMM steps.
            new_beta = dual_l1_qp(gram, X.T@(weights*target)/n, D, config.health_penalty/q)
            dual_fallbacks += 1
        else:
            new_beta = solved.x[:k]
        residual = target-X@new_beta
        if fixed_delta is None:
            scale = max(.004, float(1.4826*np.median(abs(residual-np.median(residual)))))
            fixed_delta = 1.345*scale
        new_weights = np.minimum(1., fixed_delta/np.maximum(abs(residual), 1e-12))
        change = float(np.max(abs(Z@(new_beta-beta))))
        beta = new_beta
        if iteration > 1 and change < convergence_tol and np.max(abs(new_weights-weights)) < weight_tol:
            converged = True
            break
        weights = new_weights
    if not converged:
        raise RuntimeError('Huber IRLS did not converge')
    health = center+T@beta[:T.shape[1]]
    season_coef = p['N']@beta[T.shape[1]:]
    season = p['S']@season_coef
    all_weights = np.zeros(len(y)); all_weights[valid] = new_weights
    zero_error = float(np.max(abs(p['calendar_constraint']@season_coef)))
    assert zero_error < 1e-9
    return dict(health=health, season=season, fitted=health+season, weights=all_weights,
                beta=beta, center=center, delta=float(fixed_delta), config=config,
                iterations=iteration+1, calendar_zero_max_error=zero_error,
                qp_dual_fallbacks=dual_fallbacks,
                fit_mae=float(np.mean(abs((health+season-y)[valid]))),
                health_mae=float(np.mean(abs((health-y)[valid]))),
                coverage_min=p['coverage_min'], coverage_mean=p['coverage_mean'])

def dual_l1_qp(gram, rhs, D, lam):
    factor = cho_factor(gram)
    beta0 = cho_solve(factor, rhs)
    GD = cho_solve(factor, D.T)
    K = lam*lam*(D@GD)
    K = (K+K.T)/2
    linear = lam*(D@beta0)
    def objective(u):
        return 1e6*float(.5*u@K@u-linear@u), 1e6*(K@u-linear)
    result = minimize(objective, np.zeros(len(D)), jac=True, method='L-BFGS-B',
                      bounds=[(-1., 1.)]*len(D),
                      options={'ftol': 1e-15, 'gtol': 1e-9, 'maxiter': 20000, 'maxls': 50})
    gradient = objective(result.x)[1]
    projected = gradient.copy()
    projected[(result.x <= -1+1e-7)&(gradient > 0)] = 0
    projected[(result.x >= 1-1e-7)&(gradient < 0)] = 0
    if np.max(abs(projected)) > 1e-5:
        result = minimize(objective, result.x, jac=True, method='SLSQP',
                          bounds=[(-1., 1.)]*len(D), options={'ftol': 1e-12, 'maxiter': 3000})
        gradient = objective(result.x)[1]
        projected = gradient.copy()
        projected[(result.x <= -1+1e-7)&(gradient > 0)] = 0
        projected[(result.x >= 1-1e-7)&(gradient < 0)] = 0
    if np.max(abs(projected)) > 1e-5:
        np.savez(OUT/'qp_debug.npz', gram=gram, rhs=rhs, D=D, lam=lam)
        raise RuntimeError(f'Dual QP failed KKT check: {result.message}, {np.max(abs(projected))}')
    return beta0-lam*GD@result.x

def reference_window(y, index):
    for begin in range(max(1, len(y)-52)):
        region = slice(begin, begin+52)
        good = np.isfinite(y[region])
        covered = np.unique(np.floor(phase(index[region][good])*12).astype(int))
        if good.sum() >= 40 and len(covered) >= 10:
            return region
    raise ValueError('No initial reference window has adequate seasonal coverage')
