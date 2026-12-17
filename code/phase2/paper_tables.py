"""Ablation and significance tables for the paper (real DKASC final-year registry)."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import real_fy as R, glr, baselines as BL, benchmark as B

OUT = B.ROOT / "results/paper"
OUT.mkdir(parents=True, exist_ok=True)
ABL = {"Full model": glr.GLRConfig(), "No lagged noise calibration": glr.GLRConfig(noise_lag=0),
       "No deceleration asymmetry": glr.GLRConfig(decel_factor=1.), "No warm-up": glr.GLRConfig(warmup=0),
       "No Bayesian shrinkage": glr.GLRConfig(prior_rate=1., prior_level=1.),
       "No long-run variance factor": glr.GLRConfig(kappa_max=1.), "No nested rate weight": glr.GLRConfig(soft_mode="joint")}


def drop_case(s):
    return s[~((s.index.get_level_values("site") == "DKA_site_16A") & np.isclose(s.index.get_level_values("thr"), .8))]


def ablation():
    R.VARIANTS.clear()
    R.VARIANTS.update({f"v{i}": c for i, c in enumerate(ABL.values())})
    BL.cpd = lambda y, c: (np.nan, np.nan, [])
    BL.yoy = lambda y, c: (np.nan, np.nan)
    with ProcessPoolExecutor(2) as p:
        rows = sum(p.map(R.site_rows, B.PRIMARY), [])
    df = pd.DataFrame(rows); df["AE"] = (df.pred - df["T"]).abs()
    s = drop_case(df.groupby(["thr", "site", "method"]).AE.mean().unstack())
    m = s.groupby(level=0).mean().mean()
    names = {f"v{i}_soft": k for i, k in enumerate(ABL)} | {"Q1": "Q1 Kalman"}
    tab = pd.DataFrame([dict(config=names[k], MAE=round(v, 2)) for k, v in m.items() if k in names])
    tab.to_csv(OUT / "table_ablation.csv", index=False)
    return tab


def significance():
    df = pd.read_csv(B.ROOT / "runs/phase2/real_fy.csv"); df["AE"] = (df.pred - df["T"]).abs()
    s = drop_case(df.groupby(["thr", "site", "method"]).AE.mean().unstack())
    rows = []
    rng = np.random.default_rng(0); sites = s.index.get_level_values("site").unique()
    for b in ["Q1", "CPD_Theristis", "YoY_RdTools"]:
        d = s["glr_soft"] - s[b]
        boots = []
        for _ in range(2000):
            pick = rng.choice(sites, len(sites))
            boots.append(np.mean([d.xs(x, level="site").mean() for x in pick]))
        rows.append(dict(baseline=b, cells=len(d), wins=int((d < 0).sum()), mean_MAE_glr=s["glr_soft"].groupby(level=0).mean().mean(),
                         mean_MAE_baseline=s[b].groupby(level=0).mean().mean(), median_diff=d.median(),
                         wilcoxon_p=wilcoxon(s["glr_soft"], s[b]).pvalue, ci_low=np.percentile(boots, 2.5), ci_high=np.percentile(boots, 97.5)))
    t = pd.DataFrame(rows).round(4)
    t.to_csv(OUT / "table_significance.csv", index=False)
    return t


if __name__ == "__main__":
    print(significance().to_string())
    print(ablation().to_string())
