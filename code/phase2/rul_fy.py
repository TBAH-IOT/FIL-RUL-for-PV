"""Final-year RUL benchmark (PHM-style): origins within 52 weeks before a relative threshold crossing."""
import sys, json, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import numpy as np, pandas as pd
import simulate as S, glr, recent, baselines as BL
import sim_bench as SB

KAL = SB.KAL
YW = 52.1775
THS = (.95, .925, .90)
GLR_VARIANTS = {}


def states(case):
    d = S.trace(*case)
    y = d["y"]; n = len(y)
    obs = dict(y=y, repair13=np.zeros(n), rs=np.ones(n))
    out = {"Q1": recent.replay_bank(obs, KAL, multipliers=[1])["x"][:, 0]}
    for name, cfg in GLR_VARIANTS.items():
        g = glr.run(y, KAL, cfg)
        out[name + "_hard"] = g["x"]; out[name + "_soft"] = g["xsoft"]
    return d, out


def rows_for(task):
    case, variants = task
    GLR_VARIANTS.clear(); GLR_VARIANTS.update(variants)
    d, out = states(case)
    y = d["y"]; h = d["health"]; rows = []
    need = {}
    for thr in THS:
        hit = np.flatnonzero(h <= thr)
        if not len(hit) or hit[0] < 160:
            continue
        T = int(hit[0])
        for c in range(max(156, T - 52), T, 4):
            need.setdefault(c, []).append((thr, T))
    for c, items in need.items():
        cands = [(m, x[c, 0], -x[c, 1]) for m, x in out.items()]
        a, b = BL.yoy(y, c); cands.append(("YoY_RdTools", a, b))
        a, b, _ = BL.cpd(y, c); cands.append(("CPD_Theristis", a, b))
        for thr, T in items:
            for m, hc, rc in cands:
                pred = np.clip((hc - thr) / max(rc, 1e-4) * YW, 0, 1560) if np.isfinite(hc) and np.isfinite(rc) else 1560.
                rows.append(dict(family=case[0], seed=case[1], rep=case[2], thr=thr, C=c, T=T - c, method=m,
                                 pred=pred, rate_err=abs(rc - d["rate"][c]), h_err=abs(hc - h[c]),
                                 since_cp=(c - d["truth"]["cp"]) if d["truth"]["cp"] is not None else np.nan))
    return rows


def run(seeds, variants, reps=2, workers=2):
    cases = list(S.cases(seeds, reps))
    with ProcessPoolExecutor(workers) as pool:
        rows = sum(pool.map(rows_for, [(c, variants) for c in cases], chunksize=4), [])
    df = pd.DataFrame(rows)
    df["AE"] = (df.pred - df["T"]).abs()
    df["group"] = np.where(df.family.isin(S.POSITIVE), np.where(df.since_cp >= 0, "phase_post", "phase_pre"),
                           np.where(df.family.isin(S.NULL), "null", df.family))
    return df


def summary(df):
    cell = df.groupby(["group", "family", "seed", "rep", "thr", "method"]).AE.mean().reset_index()
    return cell.groupby(["group", "method"]).AE.mean().unstack().round(2)
