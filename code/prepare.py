"""Download or reuse a typical meteorological year, then prepare DKA raw CSVs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

from bent_cable import fit_bent
import oracle_additive as additive
import recent
import weather

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "config/sites_clean.json").read_text())
KALMAN = dict(sigma_obs=.01, sigma_accel=.002, sigma_level=.004, amplitude=.015)
TEACHER = additive.Config(78, 260, .002, .002)
CUTOFF = "2025-08-23 23:59:59"


def download_tmy(path, startyear, endyear):
    facility = META["facility"]
    answer = pvlib.iotools.get_pvgis_tmy(
        facility["latitude"], facility["longitude"], startyear=startyear,
        endyear=endyear, coerce_year=1990, url="https://re.jrc.ec.europa.eu/api/v5_3/", timeout=120)
    data, metadata = answer[0], answer[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    data.sort_index().to_csv(path, index_label="time(UTC)")
    path.with_suffix(".json").write_text(json.dumps(dict(
        endpoint="https://re.jrc.ec.europa.eu/api/v5_3/tmy", latitude=facility["latitude"],
        longitude=facility["longitude"], startyear=startyear, endyear=endyear,
        pvlib=pvlib.__version__, metadata=metadata), default=str, indent=2))


def prepare_teacher(site, arrays, out):
    dates = arrays["dates"]
    obs = dict(y=arrays["y_clean"], repair13=arrays["repair13"], rs=np.ones(len(dates)))
    x = recent.replay_bank(obs, KALMAN, multipliers=[1])["x"][:, 0]
    first = int(np.flatnonzero(np.isfinite(obs["y"]))[0])
    ref_week = first + 78
    if ref_week >= len(x) or ref_week >= 156:
        raise ValueError(f"{site}: the 78-week Q1 reference must be available before forecast week 156")
    level = float(np.median(x[ref_week-12:ref_week+1, 0]))
    prefix = recent.replay_bank(obs, KALMAN, stop=ref_week, multipliers=[1])["x"][:, 0]
    np.testing.assert_allclose(prefix, x[:ref_week+1], rtol=0, atol=1e-12)
    norm = float(arrays["normalizer"])
    absolute = arrays["absolute_clean"].copy()
    absolute[:52] = np.nan
    ix = np.flatnonzero(np.isfinite(absolute))
    lo, hi = int(ix[0]), int(ix[-1])
    idx = pd.DatetimeIndex(dates[lo:hi+1]) - pd.Timedelta(days=1)
    y = absolute[lo:hi+1]
    spline = additive.fit(y, idx, TEACHER, max_irls_iter=240)
    b0 = float(np.median(spline["health"][additive.reference_window(y, idx)]))
    plan = additive.prepare(idx, np.isfinite(y), TEACHER)
    initial = norm*x[first, 0]
    bent, _ = fit_bent(y*(100/initial), plan)
    bent_normalized = np.full(len(dates), np.nan)
    bent_normalized[lo:hi+1] = bent*initial/(100*norm*level)
    spline_normalized = np.full(len(dates), np.nan)
    spline_normalized[lo:hi+1] = spline["health"]/b0
    np.savez_compressed(out/f"{site}.npz", **arrays, bent=bent_normalized,
                        spline=spline_normalized, eval_factor=1/level,
                        source_factor=norm/b0, reference_week=ref_week)
    return site


def raw_path(raw, name):
    path = raw/name
    return path if path.is_file() else raw/(name+".gz")


def prepare_raw(task):
    site, raw, out, refs = task
    config = META["sites"][site]
    sample, index, end, _, _, clips = weather.selected_actual(
        raw_path(raw, config["file"]), config, META["facility"], CUTOFF)
    tc = weather.ross_temperature(sample.gpoa, sample.temp, config)
    expected = config["array_rating_kw"]*sample.gpoa/1000*(1+config["gamma_pdc"]*(tc-refs[site]["ross"]))
    if not expected.gt(0).all():
        raise ValueError(f"{site}: nonpositive expected power")
    measured = sample.power.clip(lower=0)
    daily = pd.DataFrame(dict(measured=measured/12, expected=expected/12, n=1,
                         outage=(measured<=.001).astype(int)), index=sample.index).resample("D").sum(min_count=1).reindex(index)
    daily = daily[daily.index+pd.DateOffset(days=1)<=end].copy()
    daily["ratio"] = (daily.measured/daily.expected).where(daily.n.ge(6)&daily.expected.gt(0))
    daily["clipped_count"] = clips.reindex(daily.index)
    w, norm, _ = weather.weekly_v3(daily, str(end))
    w.to_csv(out/f"{site}_weekly.csv")
    arrays = dict(dates=w.available_at.dt.tz_localize(None).to_numpy(dtype="datetime64[ns]"),
                  y_clean=w.y_clean.to_numpy(), y_raw=w.y_raw.to_numpy(), repair13=w.repair13.to_numpy(),
                  absolute_clean=w.clean.to_numpy(), normalizer=norm)
    return prepare_teacher(site, arrays, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT/"Dataset")
    parser.add_argument("--tmy", type=Path, default=ROOT/"reference/tmy_input.csv")
    parser.add_argument("--download-tmy", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--startyear", type=int)
    parser.add_argument("--endyear", type=int)
    parser.add_argument("--out", type=Path, default=ROOT/"runs/weekly")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sites", nargs="+", choices=sorted(META["sites"]))
    args = parser.parse_args()
    if args.download_tmy or args.download_only:
        if args.tmy.resolve()==(ROOT/"reference/tmy_input.csv").resolve():
            parser.error("--download-tmy requires --tmy with a separate destination for the new snapshot")
        download_tmy(args.tmy, args.startyear, args.endyear)
        if args.download_only:
            return
    sites = args.sites or sorted(META["sites"])
    missing = [META["sites"][s]["file"] for s in sites if not raw_path(args.raw_dir, META["sites"][s]["file"]).is_file()]
    if missing:
        parser.error("Missing DKA files in "+str(args.raw_dir)+": "+", ".join(missing))
    args.out.mkdir(parents=True, exist_ok=True)
    refs, table = weather.tmy_reference(args.tmy, META)
    table[table.thermal=="ross"].to_csv(args.out/"thermal_references.csv",index=False)
    (args.out/"inputs.json").write_text(json.dumps(dict(
        sites=sites, cutoff=CUTOFF, tmy_sha256=hashlib.sha256(args.tmy.read_bytes()).hexdigest(),
        pvlib=pvlib.__version__),indent=2))
    tasks = [(s,args.raw_dir,args.out,refs) for s in sites]
    with ProcessPoolExecutor(args.workers) as pool:
        for site in pool.map(prepare_raw,tasks):
            print("Prepared",site,flush=True)


if __name__=="__main__":
    main()
