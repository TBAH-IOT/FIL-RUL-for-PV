"""Controlled weekly health simulator following config/phase_detector_validation.json."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / "config/phase_detector_validation.json").read_text())
SIM = CFG["simulation"]
FAMILIES = CFG["families"]
POSITIVE = CFG["positive_families"]
NULL = CFG["null_families"]
YW = 52.1775


def ar_noise(rng, n, sd, phi):
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    x = np.zeros(n)
    x[0] = rng.normal(0, sd)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def trace(family, seed, rep=0):
    rng = np.random.default_rng([seed, FAMILIES.index(family), rep])
    n = SIM["weeks"]
    t = np.arange(n)
    u = t / YW
    sd = float(rng.choice(SIM["noise_sd"]))
    phi = float(rng.choice(SIM["ar"]))
    amp = float(rng.choice(SIM["season_amplitude"]))
    ph = rng.uniform(0, 2 * np.pi)
    cp = int(SIM["cp_center"] + rng.integers(-SIM["cp_jitter"], SIM["cp_jitter"] + 1))
    r0 = rng.uniform(.003, .010)
    if family == "rate_down":
        r0 = rng.uniform(.010, .020)
    if family == "stable_season":
        r0 = 0.
    rate = np.full(n, r0)
    level = np.zeros(n)
    obs_offset = np.zeros(n)
    amp_t = np.full(n, amp)
    ph_t = np.full(n, ph)
    sd_t = np.full(n, 1.)
    miss = rng.random(n) < SIM["missing_fraction"]
    truth = dict(family=family, seed=seed, rep=rep, cp=None, before=r0, after=r0, sd=sd, phi=phi, amp=amp)
    if family in ("rate_up", "rate_plus_level"):
        r1 = r0 + rng.uniform(.008, .020)
        rate[cp:] = r1
        truth.update(cp=cp, after=r1)
        if family == "rate_plus_level":
            level[cp:] -= rng.uniform(.015, .04)
    elif family == "rate_down":
        r1 = r0 * rng.uniform(0., .3)
        rate[cp:] = r1
        truth.update(cp=cp, after=r1)
    elif family == "gradual_transition":
        r1 = r0 + rng.uniform(.008, .020)
        w = np.clip((t - (cp - 26)) / 52, 0, 1)
        rate = r0 + (r1 - r0) * w
        truth.update(cp=cp, after=r1, gradual=True)
    elif family == "curvature":
        rate = r0 + rng.uniform(.002, .004) * u
    elif family == "level_step":
        level[cp:] -= rng.uniform(.015, .04)
    elif family == "level_recovery":
        back = cp + int(rng.integers(26, 53))
        step = rng.uniform(.015, .04)
        level[cp:back] -= step
    elif family == "sensor_offset":
        obs_offset[cp:] += rng.choice([-1, 1]) * rng.uniform(.01, .03)
    elif family == "season_amplitude":
        amp_t[cp:] = amp * 2.
    elif family == "season_phase":
        ph_t[cp:] = ph + np.pi / 3
    elif family == "noise_variance":
        sd_t[cp:] = 2.5
    elif family == "temporary_outage":
        length = int(rng.integers(8, 21))
        level[cp:cp + length] -= rng.uniform(.05, .15)
    elif family == "missing_block":
        length = int(rng.integers(20, 41))
        miss[cp:cp + length] = True
    truth["cp_any"] = cp
    health = 1. + level - np.r_[0., np.cumsum(rate[:-1])] / YW
    season = amp_t * np.sin(2 * np.pi * u + ph_t) + .3 * amp_t * np.sin(4 * np.pi * u + 2 * ph_t)
    noise = ar_noise(rng, n, sd, phi) * sd_t
    y = health + season + noise + obs_offset
    out = rng.random(n) < SIM["outlier_fraction"]
    y[out] -= rng.uniform(.05, .2, out.sum())
    y[miss] = np.nan
    y[:52] = np.nan
    return dict(y=y, health=health, rate=rate, truth=truth)


def cases(seeds, reps=1):
    for s in seeds:
        for f in FAMILIES:
            for r in range(reps):
                yield f, s, r
