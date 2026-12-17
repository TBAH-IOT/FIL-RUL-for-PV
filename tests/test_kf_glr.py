import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code" / "phase2")]

import numpy as np
import pytest

import glr
import recent
import simulate as S
import baselines as BL

KAL = dict(sigma_obs=.01, sigma_accel=.002, sigma_level=.004, amplitude=.015)
YW = 52.1775


def series(rate0=.007, rate1=.024, cp=255, n=480, sd=.002, seed=0, step=0.):
    t = np.arange(n)
    r = np.where(t < cp, rate0, rate1)
    h = 1 - np.r_[0, np.cumsum(r[:-1])] / YW
    h = h - np.where(t >= cp, step, 0.)
    y = h + .03 * np.sin(2 * np.pi * t / YW) + np.random.default_rng(seed).normal(0, sd, n)
    y[:52] = np.nan
    return y, h, r


def test_tracking_filter_equals_q1_without_corrections():
    y, _, _ = series()
    obs = dict(y=y, repair13=np.zeros(len(y)), rs=np.ones(len(y)))
    q = recent.replay_bank(obs, KAL, multipliers=[1])["x"][:, 0]
    g = glr.run(y, KAL, glr.GLRConfig(gain=1e12, soft_center=1e9))
    assert np.nanmax(np.abs(q - g["x"])) < 1e-12


def test_causality_prefix_invariance():
    y, _, _ = series()
    full = glr.run(y, KAL, glr.GLRConfig())
    for stop in (200, 300, 400):
        part = glr.run(y[:stop + 1], KAL, glr.GLRConfig())
        np.testing.assert_allclose(part["xsoft"][:stop + 1], full["xsoft"][:stop + 1], atol=1e-12)
        np.testing.assert_allclose(part["x"][:stop + 1], full["x"][:stop + 1], atol=1e-12)


def test_evidence_rises_after_rate_increase_with_correct_direction():
    y, _, _ = series(sd=.002)
    g = glr.run(y, KAL, glr.GLRConfig())
    post = slice(255, 255 + 52)
    assert np.max(g["wsoft"][post]) > .9
    assert np.mean(-g["xsoft"][255 + 52:255 + 104, 1]) > .015


def test_corrected_rate_closer_to_truth_after_change():
    y, _, r = series(sd=.002)
    obs = dict(y=y, repair13=np.zeros(len(y)), rs=np.ones(len(y)))
    q = recent.replay_bank(obs, KAL, multipliers=[1])["x"][:, 0]
    g = glr.run(y, KAL, glr.GLRConfig())
    win = slice(300, 400)
    err_q = np.mean(np.abs(-q[win, 1] - r[win]))
    err_g = np.mean(np.abs(-g["xsoft"][win, 1] - r[win]))
    assert err_g < err_q


def test_pure_level_step_gives_little_rate_evidence():
    y, _, _ = series(rate1=.007, step=.03, sd=.002)
    g = glr.run(y, KAL, glr.GLRConfig(alarm_stat="nested", gain=30))
    rate_alarms = [e for e in g["events"] if abs(e["rate_change"]) >= .005 and 250 <= e["estimated"] <= 280]
    assert not rate_alarms


def test_soft_weight_bounded_and_finite():
    y, _, _ = series(sd=.008, seed=3)
    g = glr.run(y, KAL, glr.GLRConfig())
    w = g["wsoft"]
    assert np.all((w >= 0) & (w <= 1))
    assert np.all(np.isfinite(g["xsoft"][60:]))


def test_simulator_is_deterministic_and_matches_config():
    a = S.trace("rate_up", 880001, 0)
    b = S.trace("rate_up", 880001, 0)
    np.testing.assert_array_equal(np.nan_to_num(a["y"]), np.nan_to_num(b["y"]))
    assert len(a["y"]) == S.SIM["weeks"]
    assert a["truth"]["cp"] is not None and a["truth"]["after"] > a["truth"]["before"]
    assert S.trace("level_step", 880001, 0)["truth"]["cp"] is None


def test_baselines_recover_linear_rate():
    t = np.arange(400)
    y = 1 - .008 * t / YW + .02 * np.sin(2 * np.pi * t / YW)
    h, r = BL.yoy(y, 399)
    assert r == pytest.approx(.008, rel=.1)
    h2, r2, knots = BL.cpd(y, 399)
    assert r2 == pytest.approx(.008, rel=.05)
    assert h2 == pytest.approx(1 - .008 * 399 / YW, abs=.003)


def test_baseline_cpd_finds_break():
    y, _, _ = series(sd=.001, n=500, cp=260)
    y = np.where(np.isnan(y), np.nan, y)
    _, r, knots = BL.cpd(y, 499)
    assert knots and min(abs(k - 260) for k in knots) <= 16
    assert r == pytest.approx(.024, rel=.15)
