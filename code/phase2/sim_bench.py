"""Controlled phase-detection benchmark: old detectors vs Kalman-GLR."""
import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import numpy as np
import pandas as pd
import simulate as S
import glr
import recent
import phase_detector as PD

ROOT = HERE.parents[1]
KAL = dict(sigma_obs=.01, sigma_accel=.002, sigma_level=.004, amplitude=.015)
CPCFG = json.loads((ROOT / "config/gate_changepoint.json").read_text())["detector"]
PH = S.CFG
CACHE = ROOT / "runs/phase2_cache"


def old_scan(task):
    fam, seed, rep = task
    path = CACHE / f"old_{fam}_{seed}_{rep}.pkl"
    if path.exists():
        return task, pickle.loads(path.read_bytes())
    d = S.trace(fam, seed, rep)
    obs = dict(y=d["y"], repair13=np.zeros(len(d["y"])), rs=np.ones(len(d["y"])))
    b = recent.replay_bank(obs, KAL, multipliers=[1])
    h = b["x"][:, 0, 0].copy()
    h[~np.isfinite(d["y"])] = np.nan
    old, ph = PD.scan(h, CPCFG)
    out = dict(old=old, phase=ph, H=b["x"][:, 0])
    path.write_bytes(pickle.dumps(out))
    return task, out


def old_events(scan, cut):
    ev = PD.all_alarms(scan["old"], scan["phase"], CPCFG, PH, cut)
    return ev


def match(events, truth, start=156, horizon=52, max_err=13):
    """Return per-trace record: matched event info and unmatched alarm count."""
    ev = [e for e in events if e["detected"] >= start]
    cp = truth.get("cp") if truth["family"] in S.POSITIVE else None
    hit = None
    unmatched = 0
    for e in ev:
        if cp is not None and hit is None:
            delay = e["detected"] - cp
            err = abs(e["estimated"] - cp)
            right = np.sign(e["rate_change"]) == np.sign(truth["after"] - truth["before"])
            if 0 <= delay <= horizon and err <= max_err and right:
                hit = dict(delay=delay, onset_error=e["estimated"] - cp, rate_after_hat=e.get("rate_after", np.nan),
                           detected=e["detected"], estimated=e["estimated"])
                continue
        unmatched += 1
    return hit, unmatched, len(ev)


def summarize(rows):
    df = pd.DataFrame(rows)
    years = (S.SIM["weeks"] - 156) / 52.1775
    out = {}
    for alg, g in df.groupby("alg"):
        nul = g[g.family.isin(S.NULL)]
        lev = g[g.family.isin(["level_step", "level_recovery", "sensor_offset", "temporary_outage"])]
        pos = g[g.family.isin(S.POSITIVE)]
        delay = pos.delay
        r = dict(null_alarms_per_year=nul.n_alarms.sum() / (len(nul) * years),
                 level_false_prob=float((lev.n_alarms > 0).mean()),
                 recall13=float((delay <= 13).mean()), recall26=float((delay <= 26).mean()),
                 recall52=float((delay <= 52).mean()),
                 median_delay=float(delay.median()), mean_delay=float(delay.mean()),
                 median_abs_onset_error=float(pos.onset_error.abs().median()),
                 median_rel_rate_error=float(pos.rel_rate_error.median()),
                 positive_false_per_trace=float(pos.unmatched.mean()),
                 gradual_detect52=float(g[g.family == "gradual_transition"].delay.notna().mean()),
                 curvature_alarm_prob=float((g[g.family == "curvature"].n_alarms > 0).mean()),
                 n_pos=len(pos), n_null=len(nul))
        out[alg] = r
    return pd.DataFrame(out).T


def rows_for(alg, events_by_case):
    rows = []
    for (fam, seed, rep), events in events_by_case.items():
        truth = S.trace(fam, seed, rep)["truth"]
        if fam == "gradual_transition":
            truth = dict(truth, family="rate_up")
        hit, unm, n = match(events, truth)
        row = dict(alg=alg, family=fam, seed=seed, rep=rep, n_alarms=n, unmatched=unm,
                   delay=np.nan, onset_error=np.nan, rel_rate_error=np.nan)
        if hit:
            row.update(delay=hit["delay"], onset_error=hit["onset_error"])
            dr = abs(truth["after"] - truth["before"])
            if np.isfinite(hit["rate_after_hat"]):
                row["rel_rate_error"] = abs(hit["rate_after_hat"] - truth["after"]) / dr
        rows.append(row)
    return rows


def glr_task(args):
    case, cfg = args
    d = S.trace(*case)
    return case, glr.run(d["y"], KAL, cfg)["events"]


def glr_events(cases, cfg, workers):
    with ProcessPoolExecutor(workers) as pool:
        return dict(pool.map(glr_task, [(c, cfg) for c in cases], chunksize=8))


def calibrate(evfun, grid, cases):
    """Smallest cut meeting null <= .25/yr and level false <= .10 on calibration cases."""
    for cut in grid:
        s = summarize(rows_for("x", evfun(cut)))
        r = s.loc["x"]
        if r.null_alarms_per_year <= .25 and r.level_false_prob <= .10:
            return cut, r
    return grid[-1], r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/phase2")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    cal = list(S.cases(PH["calibration_seeds"], a.reps))
    test = list(S.cases(PH["test_seeds"], a.reps))
    with ProcessPoolExecutor(a.workers) as pool:
        scans = dict(pool.map(old_scan, cal + test, chunksize=4))
    print("scans ready", flush=True)
    results = {}
    old_cal = {c: old_events(scans[c], CPCFG["gain_threshold"]) for c in cal}
    old_test = {c: old_events(scans[c], CPCFG["gain_threshold"]) for c in test}
    for k in ["old_any", "old_rate_typed"]:
        results[k] = {c: v[k] for c, v in old_test.items()}
    cut, _ = calibrate(lambda g: {c: old_events(scans[c], g)["phase_nested"] for c in cal}, PH["gain_grid"], cal)
    print("phase_nested cut", cut)
    results["phase_nested"] = {c: old_events(scans[c], cut)["phase_nested"] for c in test}
    cfg = glr.GLRConfig(alarm_stat="nested")
    grid = [4., 6., 8., 10., 12., 16., 20., 25., 30., 40., 60., 1e12]
    gcut, _ = calibrate(lambda g: glr_events(cal, glr.GLRConfig(**{**glr.config_dict(cfg), "gain": g}), a.workers), grid, cal)
    print("glr cut", gcut)
    results["kalman_glr"] = glr_events(test, glr.GLRConfig(**{**glr.config_dict(cfg), "gain": gcut}), a.workers)
    rows = sum([rows_for(k, v) for k, v in results.items()], [])
    pd.DataFrame(rows).to_csv(a.out / "sim_rows.csv", index=False)
    s = summarize(rows)
    s.to_csv(a.out / "sim_summary.csv")
    pd.set_option("display.width", 250)
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
