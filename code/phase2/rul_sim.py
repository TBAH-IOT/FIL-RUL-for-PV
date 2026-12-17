"""Synthetic RUL extrapolation benchmark for the dashed block (state + rate after phase changes)."""
import argparse, sys, pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import numpy as np, pandas as pd
import simulate as S, glr, recent, phase_detector as PD, baselines as BL
import sim_bench as SB

KAL = SB.KAL
THR = .80
YW = 52.1775


def true_rul(d, c):
    h = d["health"]; r_end = d["rate"][-1]
    below = np.flatnonzero(h[c:] <= THR)
    if len(below):
        return float(below[0])
    extra = (h[-1] - THR) / max(r_end, 1e-6) * YW
    return float(min(len(h) - 1 - c + extra, 1560))


def pred_rul(hc, rc):
    return float(np.clip((hc - THR) / max(rc, 1e-4) * YW, 0, 1560))


def old_intervention(d, scan, rho):
    y = d["y"]; n = len(y)
    obs = dict(y=y, repair13=np.zeros(n), rs=np.ones(n))
    ev = PD.all_alarms(scan["old"], scan["phase"], SB.CPCFG, SB.PH, SB.CPCFG["gain_threshold"])["old_rate_typed"]
    times = [e["detected"] + 1 for e in ev if e["detected"] + 1 < n]
    level = np.zeros((n, 1)); scale = np.ones((n, 1))
    for t in times:
        level[t] = .005 ** 2; scale[t] = np.sqrt(rho)
    return recent.replay_bank(obs, KAL, multipliers=[1.], level_jump_var=level, slope_sd_scale=scale)["x"][:, 0]


def methods(task):
    case, gcfg = task
    d = S.trace(*case)
    y = d["y"]; n = len(y)
    obs = dict(y=y, repair13=np.zeros(n), rs=np.ones(n))
    out = {"Q1": recent.replay_bank(obs, KAL, multipliers=[1])["x"][:, 0]}
    scan = SB.old_scan(case)[1]
    out["Q1+old_alarm(rho=.1)"] = old_intervention(d, scan, .1)
    g = glr.run(y, KAL, gcfg)
    out["GLR_hard"] = g["x"]
    out["GLR_soft"] = g["xsoft"]
    out["DET_hard"] = g["xdet"]
    out["DET_soft"] = g["xdsoft"]
    rows = []
    cp = d["truth"]["cp"] if d["truth"]["cp"] is not None else d["truth"]["cp_any"]
    for c in range(156, n, 4):
        T = true_rul(d, c)
        seg = "null" if case[0] in S.NULL else ("post" if c >= cp else "pre")
        if case[0] in S.POSITIVE and c >= cp:
            seg = "post_0_52" if c < cp + 52 else ("post_52_104" if c < cp + 104 else "post_104+")
        hy, ry = BL.yoy(y, c)
        hp, rp, kn = BL.cpd(y, c)
        committed = [e["estimated"] for e in g["events"] if e["detected"] <= c]
        st = g["stat"][c]
        live = [int(st[3])] if np.isfinite(st[1]) and st[1] >= gcfg.soft_center and (not committed or st[3] > committed[-1] + 26) else []
        hs, rs_ = BL.glr_segment(y, c, committed + live)
        extra = {"YoY_RdTools": (hy, ry), "STL_CPD_Theristis": (hp, rp), "GLR_segment": (hs, rs_)}
        cands = [(m, x[c, 0], -x[c, 1]) for m, x in out.items()] + [(m, a, b) for m, (a, b) in extra.items()]
        last_knot = kn[-1] if kn else -1
        for m, hc, rc in cands:
            rows.append(dict(family=case[0], seed=case[1], rep=case[2], C=c, seg=seg, method=m, T=T,
                             pred=pred_rul(hc, rc), rate_err=abs(rc - d["rate"][c]), h_err=abs(hc - d["health"][c]), last_knot=last_knot, cp=cp))
    return rows


def run(cases, gcfg, workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = sum(pool.map(methods, [(c, gcfg) for c in cases], chunksize=4), [])
    df = pd.DataFrame(rows)
    df["AE"] = (df.pred - df["T"]).abs()
    return df


def table(df):
    df = df[df.family.isin(S.POSITIVE + S.NULL + ["gradual_transition", "curvature"])].copy()
    df["group"] = np.where(df.family.isin(S.POSITIVE), "phase:" + df.seg, np.where(df.family.isin(S.NULL), "null", df.family))
    t = df.groupby(["group", "method"]).agg(RUL_MAE=("AE", "mean"), RUL_MedAE=("AE", "median"),
                                           rate_MAE_pp=("rate_err", lambda v: 100 * v.mean())).reset_index()
    return t.pivot(index="group", columns="method")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="test")
    ap.add_argument("--gain", type=float, default=8.)
    ap.add_argument("--stat", default="joint")
    ap.add_argument("--soft", type=float, default=12.)
    ap.add_argument("--out", type=Path, default=SB.ROOT / "runs/phase2")
    a = ap.parse_args()
    seeds = S.CFG["test_seeds"] if a.seeds == "test" else S.CFG["calibration_seeds"]
    cases = list(S.cases(seeds, 2))
    gcfg = glr.GLRConfig(gain=a.gain, alarm_stat=a.stat, soft_center=a.soft, det_season_q=.05, det_accel=0.)
    df = run(cases, gcfg, 2)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / f"rul_{a.seeds}_{a.stat}_{a.gain}_{a.soft}.csv.gz", index=False)
    pd.set_option("display.width", 250)
    print(table(df).round(2).to_string())
