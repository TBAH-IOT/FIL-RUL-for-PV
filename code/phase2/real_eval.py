"""Real-site check with the point readout (gap / rate), no GMB head required."""
import sys, json, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import numpy as np, pandas as pd
import benchmark as B
import glr

ARMS = {
    "glrJ_hard": glr.GLRConfig(gain=8, alarm_stat="joint", soft_center=12, soft_rate_center=4),
    "glrJ_soft": glr.GLRConfig(gain=8, alarm_stat="joint", soft_center=12, soft_rate_center=4),
    "glrN_hard": glr.GLRConfig(gain=30, alarm_stat="nested", soft_center=12, soft_rate_center=4),
    "glrN_soft": glr.GLRConfig(gain=30, alarm_stat="nested", soft_center=12, soft_rate_center=4),
}


def task(site):
    B.GLR_ARMS.clear(); B.GLR_ARMS.update(ARMS)
    return B.prepare_site((site, B.ROOT / "runs/weekly"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=B.ROOT / "runs/phase2")
    a = ap.parse_args()
    with ProcessPoolExecutor(2) as pool:
        res = list(pool.map(task, B.PRIMARY))
    q = pd.concat([f for _, _, fr, _ in res for f in fr], ignore_index=True)
    q["pred"] = np.clip(q.d / q.nu, 0, 1560)
    q["AE"] = (q.pred - q.T_value).abs()
    q.to_csv(a.out / "real_point_predictions.csv.gz", index=False)
    keep = (q.gate.isin(["off"] + list(ARMS))) | ((q.gate == "level_like") & (q.rho == .1)) | ((q.gate == "all") & (q.rho == .1))
    z = q[keep].copy()
    z["arm"] = np.where(z.gate.isin(["off"] + list(ARMS)), z.gate.replace({"off": "Q1"}), z.gate + "_rho.1")
    site = z.groupby(["threshold", "site", "arm"]).AE.mean().reset_index()
    tab = site.groupby(["threshold", "arm"]).AE.mean().unstack()
    print(tab.round(2).to_string())
    tab.to_csv(a.out / "real_point_summary.csv")
    site.to_csv(a.out / "real_point_by_site.csv", index=False)


if __name__ == "__main__":
    main()
