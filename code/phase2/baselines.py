"""Causal re-implementations of literature baselines, refit at every forecast origin.

YOY: RdTools-style year-on-year median slope (Jordan 2018), trailing window.
CPD: decomposition + continuous piecewise-linear change-point regression with
BIC-selected breakpoints (Theristis et al. 2020/2021 family), refit on data up
to the origin; the last segment is extrapolated.
"""
import numpy as np

YW = 52.1775


def yoy(y, c, window=156):
    lo = max(0, c - window)
    t = np.arange(lo, c + 1)
    v = y[lo:c + 1]
    lag = 52
    a, b = v[:-lag], v[lag:]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 13:
        return np.nan, np.nan
    slopes = (b[ok] - a[ok]) / a[ok] * (YW / lag)
    r = -float(np.median(slopes))
    last = v[-lag:]
    lv = last[np.isfinite(last)]
    tt = t[-lag:][np.isfinite(last)]
    h = float(np.median(lv + r * (c - tt) / YW)) if len(lv) else np.nan
    return h, r


def _design(t, knots):
    u = t / YW
    cols = [np.ones_like(u), u, np.sin(2 * np.pi * u), np.cos(2 * np.pi * u),
            np.sin(4 * np.pi * u), np.cos(4 * np.pi * u)]
    cols += [np.maximum(0, u - k / YW) for k in knots]
    return np.column_stack(cols)


def cpd(y, c, max_knots=3, grid=4, min_seg=52):
    t = np.arange(c + 1, dtype=float)
    v = y[:c + 1]
    ok = np.isfinite(v)
    t, v = t[ok], v[ok]
    n = len(v)
    if n < 104:
        return np.nan, np.nan, []
    first = t[0]
    knots = []
    X = _design(t, knots)
    beta, rss = _ls(X, v)
    bic = n * np.log(rss / n) + X.shape[1] * np.log(n)
    while len(knots) < max_knots:
        cand = [k for k in range(int(first) + min_seg, c - min_seg + 1, grid)
                if all(abs(k - j) >= min_seg for j in knots)]
        if not cand:
            break
        Xs = np.stack([_design(t, knots + [k]) for k in cand])
        G = np.einsum('mni,mnj->mij', Xs, Xs) + 1e-9 * np.eye(Xs.shape[2])
        g = np.einsum('mni,n->mi', Xs, v)
        B = np.linalg.solve(G, g[..., None])[..., 0]
        res = v[None] - np.einsum('mni,mi->mn', Xs, B)
        r2 = (res ** 2).sum(1)
        j = int(np.argmin(r2))
        nb = n * np.log(r2[j] / n) + Xs.shape[2] * np.log(n)
        if nb >= bic:
            break
        bic = nb
        knots.append(cand[j])
    X = _design(t, knots)
    beta, _ = _ls(X, v)
    slope = beta[1] + sum(beta[6:6 + len(knots)])
    h = float(beta[0] + slope * (c / YW) - sum(beta[6 + i] * knots[i] / YW for i in range(len(knots))))
    return h, -float(slope), sorted(knots)


def _ls(X, v):
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    r = v - X @ beta
    return beta, float(r @ r)


def glr_segment(y, c, knots, min_len=13, full_len=52):
    t = np.arange(c + 1, dtype=float)
    v = y[:c + 1]
    ok = np.isfinite(v)
    t, v = t[ok], v[ok]
    if len(v) < 104:
        return np.nan, np.nan
    kn = [k for k in knots if k <= c - min_len]
    X = _design(t, kn)
    beta, _ = _ls(X, v)
    pre = beta[1] + sum(beta[6:6 + len(kn) - 1]) if kn else beta[1]
    slope = beta[1] + sum(beta[6:6 + len(kn)])
    if kn:
        w = min(1., (c - kn[-1]) / full_len)
        slope = w * slope + (1 - w) * pre
    h = float(beta[0] + (beta[1] + sum(beta[6:6 + len(kn)])) * (c / YW) - sum(beta[6 + i] * kn[i] / YW for i in range(len(kn))))
    return h, -float(slope)
