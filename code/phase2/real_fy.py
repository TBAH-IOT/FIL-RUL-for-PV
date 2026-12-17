"""Real DKASC final-year registry: Q1, GLR, YoY, CPD with the point readout."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import numpy as np, pandas as pd
import benchmark as B, glr, recent, baselines as BL

YW = 52.1775
KAL = B.KALMAN
VARIANTS = {"glr": glr.GLRConfig(), "glrN": glr.GLRConfig(gain=30, alarm_stat="nested")}


def site_rows(site):
    a = np.load(B.ROOT / "runs/weekly" / f"{site}.npz")
    y = a["y_clean"]; f = float(a["eval_factor"])
    obs = dict(y=y, repair13=a["repair13"], rs=np.ones(len(y)))
    st = {"Q1": recent.replay_bank(obs, KAL, multipliers=[1])["x"][:, 0]}
    for k, cfg in VARIANTS.items():
        g = glr.run(y, KAL, cfg)
        st[k + "_hard"] = g["x"]; st[k + "_soft"] = g["xsoft"]
    rows = []
    for th, end, cs in B.origins(a["bent"]):
        for c in cs:
            cands = [(m, x[c, 0], -x[c, 1]) for m, x in st.items()]
            hy, ry = BL.yoy(y, c); cands.append(("YoY_RdTools", hy, ry))
            hp, rp, _ = BL.cpd(y, c); cands.append(("CPD_Theristis", hp, rp))
            for m, h, r in cands:
                pred = np.clip((h * f - th) / max(r * f, 1e-4) * YW, 0, 1560) if np.isfinite(h) and np.isfinite(r) else 1560.
                rows.append(dict(site=site, thr=th, C=int(c), T=int(end - c), method=m, pred=float(pred)))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        rows = sum(pool.map(site_rows, B.PRIMARY), [])
    df = pd.DataFrame(rows)
    df["AE"] = (df.pred - df["T"]).abs()
    df.to_csv(B.ROOT / "runs/phase2/real_fy.csv", index=False)
    s = df.groupby(["thr", "site", "method"]).AE.mean().reset_index()
    pd.set_option("display.width", 250)
    print(s.groupby(["thr", "method"]).AE.mean().unstack().round(1).to_string())
    print(s.groupby("method").AE.mean().round(1).to_string())
    print(s.pivot_table(index=["thr", "site"], columns="method", values="AE").round(1).to_string())
