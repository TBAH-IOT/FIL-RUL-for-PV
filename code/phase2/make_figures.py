"""Paper figures from saved results and the prepared weekly archives."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import glr, recent, baselines as BL, simulate as S
import benchmark as B

ROOT = B.ROOT
OUT = ROOT / "results/paper/figures"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "runs/phase2"
KAL = B.KALMAN
YW = 52.1775
COL = {"KF-GLR-SC": "#1f5fbf", "Q1 Kalman": "#7f7f7f", "YoY (RdTools)": "#d98c1f", "Change-point (Theristis)": "#2a9d5b", "Truth": "#000000"}
NAME = {"glr_soft": "KF-GLR-SC", "Q1": "Q1 Kalman", "YoY_RdTools": "YoY (RdTools)", "CPD_Theristis": "Change-point (Theristis)"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def fig_site_health(site, thr):
    a = np.load(ROOT / "runs/weekly" / f"{site}.npz")
    y = a["y_clean"]; f = float(a["eval_factor"]); t = np.arange(len(y)) / YW
    obs = dict(y=y, repair13=a["repair13"], rs=np.ones(len(y)))
    q = recent.replay_bank(obs, KAL, multipliers=[1])["x"][:, 0]
    g = glr.run(y, KAL, glr.GLRConfig())
    first = int(np.flatnonzero(np.isfinite(y))[0])
    q = q.copy(); q[:first] = np.nan
    g["xsoft"] = g["xsoft"].copy(); g["xsoft"][:first] = np.nan
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
    ax[0].plot(t, y * f, ".", ms=2, color="#bbbbbb", label="Weekly WCPR (normalised)")
    ax[0].plot(t, a["bent"], color="k", lw=1.2, label="Bent-cable reference (retrospective)")
    ax[0].plot(t, q[:, 0] * f, color=COL["Q1 Kalman"], lw=1, label="Q1 Kalman health")
    ax[0].plot(t, g["xsoft"][:, 0] * f, color=COL["KF-GLR-SC"], lw=1.2, label="KF-GLR-SC health")
    ax[0].axhline(thr, ls="--", lw=.8, color="#c0392b")
    ax[0].text(t[5], thr + .003, f"threshold {thr:.0%}", color="#c0392b", fontsize=8)
    for e in g["events"]:
        if e["detected"] > 156:
            ax[0].axvline(e["estimated"] / YW, color=COL["KF-GLR-SC"], ls=":", lw=.8)
    ax[0].set_ylabel("Relative health")
    ax[0].set_ylim(np.nanpercentile(y * f, 1) - .02, 1.06)
    ax[0].legend(fontsize=7, loc="lower left", frameon=False)
    ax[0].set_title(f"{site.replace('DKA_site_', 'DKASC array ')}: health tracking and phase corrections")
    ax[1].plot(t, np.nan_to_num(g["wsoft"]), color=COL["KF-GLR-SC"], lw=1)
    ax[1].set_ylabel("Evidence weight w")
    ax[1].set_xlabel("Years since first record")
    ax[1].set_ylim(0, 1.05)
    save(fig, f"fig_health_{site}")


def fig_rul_curves(site, thr):
    df = pd.read_csv(RES / "real_fy.csv")
    z = df[(df.site == site) & (np.isclose(df.thr, thr))]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    T = z[z.method == "Q1"].sort_values("C")
    ax.fill_between(T["T"], T["T"] * .7, T["T"] * 1.3, color="#dddddd", label="±30% band")
    ax.plot(T["T"], T["T"], color="k", lw=1.2, label="True RUL")
    for m in ["Q1", "YoY_RdTools", "CPD_Theristis", "glr_soft"]:
        s = z[z.method == m].sort_values("C")
        ax.plot(s["T"], s.pred.clip(upper=200), marker="o", ms=3, lw=1, color=COL[NAME[m]], label=NAME[m])
    ax.invert_xaxis()
    ax.set_xlabel("True RUL (weeks)")
    ax.set_ylabel("Predicted RUL (weeks, clipped at 200)")
    ax.set_title(f"{site.replace('DKA_site_', 'Array ')}, threshold {thr:.1%}")
    ax.legend(fontsize=7, frameon=False)
    save(fig, f"fig_rul_{site}_{int(thr*1000)}")


def fig_real_bars():
    df = pd.read_csv(RES / "real_fy.csv")
    df["AE"] = (df.pred - df["T"]).abs()
    s = df.groupby(["thr", "site", "method"]).AE.mean().reset_index()
    s = s[~((s.site == "DKA_site_16A") & np.isclose(s.thr, .8))]
    tab = s.groupby(["thr", "method"]).AE.mean().unstack()
    tab = tab[["YoY_RdTools", "CPD_Theristis", "Q1", "glr_soft"]].loc[[.85, .875, .9]]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    w = .2
    for i, m in enumerate(tab.columns):
        xs = np.arange(len(tab)) + (i - 1.5) * w
        ax.bar(xs, tab[m], w, color=COL[NAME[m]], label=NAME[m])
        for x, v in zip(xs, tab[m]):
            ax.text(x, v + 2, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(tab)), [f"{t:.1%}" for t in tab.index])
    ax.set_xlabel("Relative health threshold")
    ax.set_ylabel("RUL MAE (weeks)")
    ax.set_title("DKASC, final-year registry: KF-GLR-SC has the lowest error at every threshold")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "fig_real_mae")
    tab.round(2).to_csv(ROOT / "results/paper/table_real_mae.csv")


def fig_sim_bars():
    df = pd.read_csv(RES / "fy_test_v1.csv.gz", keep_default_na=False, na_values=[""])
    cell = df.groupby(["group", "family", "seed", "rep", "thr", "method"]).AE.mean().reset_index()
    tab = cell.groupby(["group", "method"]).AE.mean().unstack()
    groups = [g for g in ["phase_post", "gradual_transition", "curvature", "null"] if g in tab.index]
    tab = tab.loc[groups, ["YoY_RdTools", "CPD_Theristis", "Q1", "glr_soft"]]
    labels = {"phase_post": "After abrupt\nrate change", "gradual_transition": "Gradual\ntransition", "curvature": "Smooth\ncurvature", "null": "No phase change\n(nuisances)"}
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    w = .2
    for i, m in enumerate(tab.columns):
        xs = np.arange(len(tab)) + (i - 1.5) * w
        ax.bar(xs, tab[m], w, color=COL[NAME[m]], label=NAME[m])
    ax.set_xticks(range(len(tab)), [labels[g] for g in tab.index])
    ax.set_ylabel("RUL MAE (weeks)")
    ax.set_title("Controlled simulation (test seeds), final-year RUL")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "fig_sim_mae")
    tab.round(2).to_csv(ROOT / "results/paper/table_sim_mae.csv")


def fig_sim_example():
    case = ("rate_up", 880002, 0)
    d = S.trace(*case); y = d["y"]; n = len(y); t = np.arange(n) / YW
    obs = dict(y=y, repair13=np.zeros(n), rs=np.ones(n))
    q = recent.replay_bank(obs, KAL, multipliers=[1])["x"][:, 0]
    g = glr.run(y, KAL, glr.GLRConfig())
    cs = np.arange(156, n, 4)
    cp_rate = np.array([BL.cpd(y, c)[1] for c in cs])
    yoy_rate = np.array([BL.yoy(y, c)[1] for c in cs])
    cp = d["truth"]["cp"]
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
    ax[0].plot(t, y, ".", ms=2, color="#bbbbbb", label="Observation")
    ax[0].plot(t, d["health"], color="k", lw=1.2, label="True health")
    ax[0].plot(t, g["xsoft"][:, 0], color=COL["KF-GLR-SC"], lw=1.2, label="KF-GLR-SC")
    ax[0].plot(t, q[:, 0], color=COL["Q1 Kalman"], lw=1, label="Q1 Kalman")
    ax[0].axvline(cp / YW, color="#c0392b", ls="--", lw=.8)
    ax[0].text(cp / YW + .05, ax[0].get_ylim()[1] - .01, "true change", color="#c0392b", fontsize=8, va="top")
    ax[0].set_ylabel("Health")
    ax[0].legend(fontsize=7, frameon=False, loc="lower left")
    ax[0].set_title("Simulated abrupt rate increase: the corrected state follows the new phase")
    ax[1].plot(t, 100 * d["rate"], color="k", lw=1.2, label="True rate")
    ax[1].plot(t, -100 * g["xsoft"][:, 1], color=COL["KF-GLR-SC"], lw=1.2, label="KF-GLR-SC")
    ax[1].plot(t, -100 * q[:, 1], color=COL["Q1 Kalman"], lw=1, label="Q1 Kalman")
    ax[1].plot(cs / YW, 100 * cp_rate, color=COL["Change-point (Theristis)"], lw=1, label="Change-point (refit)")
    ax[1].plot(cs / YW, 100 * yoy_rate, color=COL["YoY (RdTools)"], lw=1, label="YoY (trailing)")
    ax[1].axvline(cp / YW, color="#c0392b", ls="--", lw=.8)
    ax[1].set_ylabel("Rate (%/year)")
    ax[1].set_xlabel("Years")
    ax[1].set_ylim(-1, 5)
    ax[1].set_xlim(2.5, 10)
    ax[1].legend(fontsize=7, frameon=False, ncol=3)
    save(fig, "fig_sim_example")


def fig_ablation():
    p = ROOT / "results/paper/table_ablation.csv"
    if not p.exists():
        return
    tab = pd.read_csv(p).sort_values("MAE")
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    c = [COL["KF-GLR-SC"] if n == "Full model" else ("#7f7f7f" if n == "Q1 Kalman" else "#9fb8de") for n in tab.config]
    ax.barh(tab.config, tab.MAE, color=c)
    for yv, v in enumerate(tab.MAE):
        ax.text(v + .5, yv, f"{v:.1f}", va="center", fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("RUL MAE on DKASC (weeks)")
    ax.set_title("Ablation: lagged noise calibration matters most")
    save(fig, "fig_ablation")


def fig_detection():
    p = RES / "sim_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p, index_col=0)
    names = {"old_any": "Window scan\n(any break)", "old_rate_typed": "Window scan\n(rate-typed)", "phase_nested": "Nested scan\n(calibrated)", "kalman_glr": "KF-GLR nested\n(calibrated)"}
    s = s.loc[[k for k in names if k in s.index]]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax[0].bar([names[k] for k in s.index], s.level_false_prob, color="#c0392b")
    ax[0].set_ylabel("P(alarm | level step only)")
    ax[0].set_title("False alarms on level-type nuisances")
    ax[1].bar([names[k] for k in s.index], s.recall52, color="#1f5fbf")
    ax[1].set_ylabel("Recall within 52 weeks")
    ax[1].set_title("Detection of pure rate changes")
    for a_ in ax:
        a_.tick_params(axis="x", labelsize=7)
        a_.set_ylim(0, 1.05)
    save(fig, "fig_detection_limit")


if __name__ == "__main__":
    fig_real_bars()
    fig_sim_bars()
    fig_sim_example()
    for site, thr in [("DKA_site_20", .9), ("DKA_site_16A", .875), ("DKA_site_14", .9)]:
        fig_site_health(site, thr)
    for site, thr in [("DKA_site_20", .9), ("DKA_site_16A", .9), ("DKA_site_13", .875), ("DKA_site_20", .875)]:
        fig_rul_curves(site, thr)
    fig_ablation()
    fig_detection()
    print(sorted(p.name for p in OUT.glob("*.png")))


def fig_method():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_xlim(0, 100); ax.set_ylim(2, 53); ax.axis("off")
    def box(x, y, w, h, text, fc="#ffffff", ec="#444444", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, fontweight="bold" if bold else "normal")
    def arrow(x0, y0, x1, y1, label=None, lx=None, ly=None, ha="center"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=.9, color="#444444"))
        if label:
            ax.text(lx, ly, label, ha=ha, fontsize=6.5, color="#555555")
    box(1, 20, 13, 10, "Weekly WCPR")
    box(20, 33, 22, 11, "Tracking filter (Q1)\nhealth, rate, harmonics")
    box(20, 6, 22, 11, "Detection filter\nstiff, undamped season")
    box(48, 6, 22, 11, "Dual-signature GLR\nlevel + rate jumps\nlagged self-normalisation")
    box(48, 33, 22, 11, "Bayesian closed-form\ncorrection\nhealth, rate, covariance", fc="#e3ecfa", ec="#1f5fbf", bold=True)
    box(78, 33, 20, 11, "RUL readout\n(h − τ) / r")
    box(78, 6, 20, 11, "Phase report\n" + r"onset $\hat\theta$, $\Delta$rate")
    arrow(14, 27, 20, 37); arrow(14, 23, 20, 12)
    arrow(42, 11.5, 48, 11.5, "innovations", 45, 19)
    arrow(59, 17.6, 59, 32.4, r"$\hat\theta,\ \hat\nu,\ A^{-1}$, evidence", 60.5, 24.5, "left")
    arrow(42, 38.5, 48, 38.5, "state, gains", 45, 45.5)
    arrow(70, 38.5, 78, 38.5); arrow(70, 11.5, 78, 11.5)
    ax.text(50, 51, "KF-GLR-SC: evidence-weighted phase correction without alarm delay", ha="center", fontsize=9, fontweight="bold")
    save(fig, "fig_method")
