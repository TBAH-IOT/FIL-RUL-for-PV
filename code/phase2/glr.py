"""Causal Kalman-GLR phase detector with signature-based state correction.

The seasonal Kalman filter (six states: health, rate, two harmonic pairs) is run
forward. For every candidate onset theta inside a sliding window, the exact
innovation signature of a level jump and of a rate jump is propagated through
the filter gains (Willsky and Jones). The joint level+rate GLR is compared with
the best level-only GLR over all onsets, so pure level steps, offsets and
outages do not count as rate-phase changes. Statistics are deflated by an
online long-run variance factor of the standardized innovations, so serially
correlated residuals do not inflate the evidence. On confirmation the filter
state and covariance receive the closed-form GLR correction (health, rate and
covariance), which removes the post-change lag of the Kalman rate.
"""
from dataclasses import dataclass, asdict
import numpy as np
import kalman as K

YW = K.Y_


@dataclass
class GLRConfig:
    window: int = 104
    min_post: int = 4
    gain: float = 8.0
    confirm: int = 2
    tolerance: int = 8
    abs_rate: float = .005
    rel_rate: float = .5
    z_rate: float = 2.5
    clip: float = 5.0
    noise_lag: int = 52
    ar_window: int = 104
    kappa_max: float = 9.0
    refractory: int = 13
    min_valid_frac: float = .6
    correct: bool = True
    det_level: float = 0.0
    det_accel: float = 0.0
    det_amplitude: float = .015
    det_season_q: float = .05
    det_season_p0: float = .1
    alarm_stat: str = 'joint'
    soft_center: float = 12.0
    soft_scale: float = 3.0
    prior_level: float = .05
    soft_rate_center: float = 4.0
    soft_mode: str = 'split'
    inflate: float = 1.0
    warmup: int = 104
    decel_factor: float = 3.0
    min_post_commit: int = 4
    prior_rate: float = .01


def lrv_factor(z, cap):
    v = z[np.isfinite(z)]
    if len(v) < 26:
        return 1., 1.
    med = np.median(v)
    scale = max(1.4826 * np.median(np.abs(v - med)), .05)
    v = np.clip((v - med) / scale, -3, 3)
    a, b = v[:-1], v[1:]
    s = np.sum(a * a)
    if s <= 0:
        return scale, 1.
    phi = float(np.clip(np.sum(a * b) / s, 0, .95))
    return scale, float(np.clip((1 + phi) / (1 - phi), 1, cap))


def sig(F, H, Kh, vh, k, t):
    Dt = np.c_[np.eye(6)[0], np.eye(6)[1]]
    for s_ in range(k, t + 1):
        if s_ > k:
            Dt = F @ Dt
        if vh[s_]:
            Dt = Dt - np.outer(Kh[s_], H @ Dt)
    return Dt


def run(y, kal, cfg=GLRConfig(), rs=None, stop=None):
    y = np.asarray(y, float)
    n = len(y) if stop is None else min(len(y), stop + 1)
    rs = np.ones(len(y)) if rs is None else rs
    th = K.theta_from_cfg(kal)
    F, Qt, P0t = K.mats(th)
    thd = dict(r=th['r'], a=cfg.det_accel ** 2, l=cfg.det_level ** 2, m=cfg.det_amplitude ** 2)
    Fd, Q, P0 = K.mats(thd)
    for hh in (1, 2):
        ix = 2 * hh; ang = hh * 2 * np.pi * K.DT; c_, s_ = np.cos(ang), np.sin(ang)
        Fd[ix:ix + 2, ix:ix + 2] = np.array([[c_, s_], [-s_, c_]])
    Q[2:, 2:] *= cfg.det_season_q
    P0[2:, 2:] = np.eye(4) * cfg.det_season_p0 ** 2
    xt = np.zeros(6); Pt = P0t.copy(); Kh = np.zeros((n, 6)); vh = np.zeros(n, bool)
    H = K.Z
    W = cfg.window
    x = np.zeros(6); P = P0.copy()
    xs = np.zeros((n, 6)); xs[:, 0] = 1.; Ps = np.zeros((n, 6, 6))
    zstd = np.full(n, np.nan)
    xsoft = np.zeros((n, 6)); xsoft[:, 0] = 1.; wsoft = np.zeros(n)
    xdet = np.zeros((n, 6)); xdet[:, 0] = 1.; xdsoft = np.zeros((n, 6)); xdsoft[:, 0] = 1.
    stat = np.full((n, 10), np.nan)
    D = np.zeros((0, 6, 2)); A = np.zeros((0, 2, 2)); C = np.zeros((0, 2)); M = np.zeros(0, int)
    T0 = np.zeros(0, int); RP = np.zeros(0)
    E2 = np.c_[np.eye(6)[0], np.eye(6)[1]]
    events = []
    started = False
    streak = 0; pend = -10 ** 6; last_alarm = -10 ** 6; floor_theta = -1
    for t in range(n):
        valid = np.isfinite(y[t])
        if not started:
            if not valid:
                Ps[t] = P; continue
            x[0] = y[t]; xt[0] = y[t]; started = True
            floor_theta = t + cfg.warmup
        else:
            x = Fd @ x; P = Fd @ P @ Fd.T + Q
            xt = F @ xt; Pt = F @ Pt @ F.T + Qt
        if valid:
            pz = Pt @ H; hph = pz @ H; inn = y[t] - xt @ H; rn = th['r'] * rs[t]; sn = hph + rn
            re = rn * (4 + inn ** 2 / sn) / 5; Kt = pz / (hph + re)
            xt = xt + Kt * inn; A_ = np.eye(6) - np.outer(Kt, H)
            Pt = A_ @ Pt @ A_.T + re * np.outer(Kt, Kt); Pt = .5 * (Pt + Pt.T)
            Kh[t] = Kt; vh[t] = True
        if len(D):
            D = np.einsum("ij,mjk->mik", Fd, D)
        if t > floor_theta:
            D = np.concatenate([D, E2[None]]); A = np.concatenate([A, np.zeros((1, 2, 2))])
            C = np.concatenate([C, np.zeros((1, 2))]); M = np.r_[M, 0]; T0 = np.r_[T0, t]; RP = np.r_[RP, -x[1]]
        keep = T0 >= t - W
        if not keep.all():
            D, A, C, M, T0, RP = D[keep], A[keep], C[keep], M[keep], T0[keep], RP[keep]
        if valid:
            pz = P @ H; hph = pz @ H; inn = y[t] - x @ H; rn = th['r'] * rs[t]; sn = hph + rn
            re = rn * (4 + inn ** 2 / sn) / 5; S = hph + re; Kg = pz / S
            z = inn / np.sqrt(S); zstd[t] = z
            sc, lrv = lrv_factor(zstd[max(0, t - cfg.noise_lag - cfg.ar_window):max(0, t - cfg.noise_lag)], cfg.kappa_max)
            zc = float(np.clip(z, -cfg.clip * sc, cfg.clip * sc))
            G = np.einsum('j,mjk->mk', H, D)
            A += G[:, :, None] * G[:, None, :] / S; C += G * zc / np.sqrt(S); M += 1
            x = x + Kg * inn
            A_ = np.eye(6) - np.outer(Kg, H)
            P = A_ @ P @ A_.T + re * np.outer(Kg, Kg)
            D = D - Kg[None, :, None] * G[:, None, :]
        P = .5 * (P + P.T)
        xs[t] = xt; Ps[t] = Pt; xsoft[t] = xt; xdet[t] = x; xdsoft[t] = x
        if len(D) == 0:
            streak = 0; continue
        sc, lrv = lrv_factor(zstd[max(0, t - cfg.noise_lag - cfg.ar_window):max(0, t - cfg.noise_lag)], cfg.kappa_max)
        kappa = sc * sc * lrv
        good = M >= 2
        ll = np.where(good, C[:, 0] ** 2 / np.maximum(A[:, 0, 0], 1e-300), 0.) / kappa
        best_level = float(ll.max()) if good.any() else 0.
        post = t - T0 + 1
        elig = good & (post >= cfg.min_post) & (M >= np.maximum(2, (cfg.min_valid_frac * post).astype(int)))
        det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] ** 2
        elig &= det > 1e-12 * np.maximum(A[:, 0, 0] * A[:, 1, 1], 1e-300)
        if not elig.any():
            streak = 0; continue
        idx = np.flatnonzero(elig)
        Ae = A[idx]; Ce = C[idx]; de = det[idx]
        Ai = np.stack([np.stack([Ae[:, 1, 1], -Ae[:, 0, 1]], -1), np.stack([-Ae[:, 1, 0], Ae[:, 0, 0]], -1)], 1) / de[:, None, None]
        nu = np.einsum('mij,mj->mi', Ai, Ce)
        lj = np.einsum('mi,mi->m', Ce, nu) / kappa
        j = int(np.argmax(lj)); i = idx[j]
        evidence = max(0., float(lj[j]) - best_level)
        nuj = nu[j]; Aij = Ai[j]
        prec = Ae[j] / kappa + np.diag([cfg.prior_level ** -2, cfg.prior_rate ** -2])
        Vb = np.linalg.inv(prec); nub = Vb @ (Ce[j] / kappa)
        sd_r = np.sqrt(max(Aij[1, 1] * kappa, 1e-16))
        dr = float(nuj[1]); r_pre = float(RP[i]); r_post = r_pre - dr
        rel = abs(dr) / max(abs(r_pre), abs(r_post), .001)
        zr = abs(dr) / sd_r
        k = int(T0[i])
        stat[t] = [evidence, lj[j], best_level, k, -dr, r_pre, r_post, zr, kappa, rel]
        fac = cfg.decel_factor if r_post < r_pre else 1.
        w = 1. / (1. + np.exp(-np.clip((float(lj[j]) - fac * cfg.soft_center) / cfg.soft_scale, -50, 50)))
        wsoft[t] = w
        wr = 1. / (1. + np.exp(-np.clip((evidence - fac * cfg.soft_rate_center) / cfg.soft_scale, -50, 50)))
        if cfg.soft_mode == 'split':
            wv = np.array([w, w * wr])
        else:
            wv = np.array([w, w])
        if w > 1e-3:
            xsoft[t] = xt + sig(F, H, Kh, vh, k, t) @ (wv * nub)
            xdsoft[t] = x + D[i] @ (wv * nub)
        if cfg.alarm_stat == 'joint':
            evidence = float(lj[j])
        ok = evidence >= fac * cfg.gain and abs(dr) >= cfg.abs_rate and rel >= cfg.rel_rate and zr >= cfg.z_rate
        ok = ok and (t - k + 1) >= cfg.min_post_commit
        if ok and t - last_alarm >= cfg.refractory:
            streak = streak + 1 if abs(k - pend) <= cfg.tolerance else 1
            pend = k
        else:
            streak = 0
        if streak >= cfg.confirm:
            events.append(dict(detected=t, estimated=k, rate_before=r_pre, rate_after=r_post,
                               rate_change=r_post - r_pre, level_change=float(nuj[0]), gain=evidence,
                               z_rate=float(zr), kappa=kappa))
            Dp = D[i]
            x = x + Dp @ nub
            P = P + Dp @ Vb @ Dp.T
            P = .5 * (P + P.T)
            if cfg.correct:
                Dt = sig(F, H, Kh, vh, k, t)
                xt = xt + Dt @ nub
                Pt = Pt + cfg.inflate * (Dt @ Vb @ Dt.T)
                Pt = .5 * (Pt + Pt.T)
                xs[t] = xt; Ps[t] = Pt; xsoft[t] = xt
            xdet[t] = x; xdsoft[t] = x
            last_alarm = t; streak = 0; floor_theta = t
            D = D[:0]; A = A[:0]; C = C[:0]; M = M[:0]; T0 = T0[:0]; RP = RP[:0]
    return dict(x=xs, P=Ps, events=events, stat=stat, z=zstd, valid=vh, xsoft=xsoft, wsoft=wsoft, xdet=xdet, xdsoft=xdsoft)


def config_dict(cfg):
    return asdict(cfg)
