# Photovoltaic remaining useful life from WCPR and Kalman covariance interventions

This repository reproduces a retrospective benchmark on the Desert Knowledge Australia Solar Centre (DKASC), Alice Springs. The main model is a robust seasonal Kalman estimator with a **single covariance intervention at qualifying alarms**, followed by a Gamma first-passage (GMB) readout. One alarm rule and one rate-variance retention fraction are selected from source sites and used for all four thresholds of the held-out site.

## Data and setup

Use the **5-minute full data with weather** CSVs from the Alice Springs catalogue. Download each named array from its start of operation through at least **23 August 2025**. Place the exports directly in `Dataset/` and rename them to the following filenames.

| Array | Filename | Cohort |
|---|---|---|
| 3 | `DKA_site_3.csv` | Primary |
| 7 | `DKA_site_7.csv` | Optional sensitivity dataset, outside the primary LOSO benchmark |
| 8 | `DKA_site_8.csv` | Primary |
| 10 | `DKA_site_10.csv` | Primary |
| 11 | `DKA_site_11.csv` | Primary |
| 12 | `DKA_site_12.csv` | Primary |
| 13 | `DKA_site_13.csv` | Primary |
| 14 | `DKA_site_14.csv` | Primary |
| 16A | `DKA_site_16A.csv` | Primary |
| 19 | `DKA_site_19.csv` | Primary |
| 20 | `DKA_site_20.csv` | Primary |
| 23 | `DKA_site_23.csv` | Primary |

Required header fields are `timestamp`, `Active_Power` in kW, `Global_Horizontal_Radiation` and `Diffuse_Horizontal_Radiation` in W/m², and `Weather_Temperature_Celsius`. Naive timestamp values are interpreted as Darwin local time. Preserve timestamps and missing readings. Site metadata and commissioning dates are in [sites_clean.json](config/sites_clean.json), including the **5.100 kW** rating used for site 12 by this benchmark. Quote the date of your own DKA export in any report. [DKASC data download](https://www.dkasolarcentre.com.au/download?location=alice-springs) · [DKASC notes](https://dkasolarcentre.com.au/download/notes-on-the-data)

Run from the repository root with Python 3.12 or newer and the package versions in [requirements.txt](requirements.txt).

```text
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` on PowerShell or `source .venv/bin/activate` on a POSIX shell. For reproducible BLAS execution, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` in that shell before running.

```text
python -m pip install -r requirements.txt
python code/prepare.py --workers 4
python code/benchmark.py --workers 4
```

With only the 11 primary exports, pass `--sites DKA_site_3 DKA_site_8 DKA_site_10 DKA_site_11 DKA_site_12 DKA_site_13 DKA_site_14 DKA_site_16A DKA_site_19 DKA_site_20 DKA_site_23` to `prepare.py`. The default prepares all 12. Both commands support `--out`. The benchmark fits many nested GMB heads and may take several minutes. Completed heads are cached in the output directory by calibration data and implementation hash. Generated files in `runs/` are local.

For a faster reproduction of the historical experiment, run `python code/benchmark.py --workers 4 --reference-heads` after raw preparation. It uses the archived source-only GMB parameters in [reference/gmb_heads.json](reference/gmb_heads.json) only if the site membership and numeric calibration table fingerprint match for every inner and outer fold. It still regenerates the alarm trajectories and selects the intervention. Run without this option to fit heads afresh, or when using different input data or a newly downloaded TMY.

### Typical meteorological year and preprocessing

For report parity, the preparation command defaults to the historical weather snapshot in [reference/tmy_input.csv](reference/tmy_input.csv). Its SHA-256 is `f758bb137ab05cf615cd2b6dac0c9da6daad0a19c553c93abef9dfe32820431b`. The exact original API query metadata was not preserved. A new, explicitly identified TMY can be retrieved with pvlib from PVGIS 5.3. That run records the downloaded metadata and input digest. A fresh service response may select different representative months and change the output.

```text
python code/prepare.py --download-tmy --tmy runs/weather/pvgis_tmy.csv --workers 4 --out runs/weekly_live
python code/benchmark.py --weekly runs/weekly_live --out runs/benchmark_live --workers 4
```

`prepare.py` accepts optional `--startyear` and `--endyear` for the PVGIS TMY selection period. Use `--download-only --tmy runs/weather/pvgis_tmy.csv` to download without preparing DKA data. With an existing PVGIS TMY exported in the repository CSV schema, pass it using `--tmy path/to/file.csv`. [pvlib PVGIS TMY API](https://pvlib-python.readthedocs.io/en/stable/reference/generated/pvlib.iotools.get_pvgis_tmy.html) · [European Commission PVGIS TMY tool](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/using-pvgis-5/pvgis-5-tools/pvgis-typical-meteorological-year-tmy-generator_en)

1. Compute solar position, DNI from GHI/DHI, Perez plane-of-array irradiance and angle-of-incidence corrections with pvlib. Apply physical, clear-sky and inverter clipping selection to the raw records.
2. Compute Ross cell temperature as `Tcell = Tair + (NOCT − 20) × G_POA / 800`. Calculate both the TMY annual mean air temperature and the **effective-POA-weighted TMY Ross cell temperature** for each array. The latter is the WCPR reference. Expected power is `P_rated × G_POA / 1000 × [1 + gamma × (Tcell − Tref)]`.
3. Aggregate matched measured and expected energy to completed days. Apply the forward v3 daily power filter to the energy ratios. Aggregate to closed weeks with at least 80 selected samples. Normalize native observations by the first 52-week raw ratio median. Weekly model observations are masked through this calibration window.
4. Run Q1 and form a site-local health reference from the trailing 13-week median ending 78 weeks after the first Q1 update. The reference must be available before the first eligible forecast at week 156. Fit the additive-spline source teacher and the bent-cable evaluation teacher as separate retrospective labels.

The weather stage writes the reference temperatures and weekly tables. The benchmark takes prepared weekly archives directly and regenerates alarms and source calibration rows. Published CSVs in `results/` are reports. The optional reference heads live separately in `reference/`.

## Model and evaluation

The six-state Kalman filter models health, rate, and annual and semiannual harmonics. Its fixed Q1 trajectory supplies the causal change-point scan. The alarm candidate must pass the historical rate criteria. The selected intervention rule may additionally require sustained standardized innovations, a level-like residual pattern, or the same level evidence with a rate magnitude at most 1.25 percentage points per 52 weeks.

At the week following confirmation, the intervention adds health variance corresponding to a standard deviation of **0.5 percentage points of normalized health**. It retains a fraction `rho` of the rate variance by scaling the corresponding covariance row and column by `sqrt(rho)`. The mean state is updated through the subsequent Kalman innovation. The updated state and covariance are propagated into later weeks. GMB reads the gap and rate and produces a median threshold-crossing time, with the historical maximum horizon of 1,560 weeks.

The public benchmark runs 11 outer held-site folds, with three inner groups of source sites to select the alarm rule and `rho`. The inner GMB head excludes both the outer held site and its inner validation group. The GMB heads use only source additive-spline events at 90%, 87.5%, and 85% with the historical sustained-crossing registry and event-only CRPS calibration. The intervention is selected by RUL MAE across all **four** source thresholds with the bent-cable FPT registry. A fixed source-trained GMB is shared by Q1 and the intervention within each comparison. A single rule per outer fold applies at all thresholds. Reported scores average equally across sites within each threshold.

The evaluated event is the first weekly bent-cable value at or below a threshold relative to the stable Kalman reference. The final-year registry is selected retrospectively and contains forecast origins every four weeks from 52 weeks before FPT, subject to the warmup and absence of an intervening bent-cable transition. Oracle health, phase geometry, and future FPT are used for offline labels, source tuning, or scoring. Forecast updates and alarm evidence on the held site use observations through the issue week. The benchmark quantifies retrospective transfer within this facility. The intervention family and thresholds have been explored on this cohort, and prospective calendar-cutoff or independent-site validation is outside the reported experiment.

## Reference results

| Threshold | Sites | Origins | Q1 + GMB, weeks | Selected intervention, weeks |
|---|---:|---:|---:|---:|
| 90% | 11 | 139 | 40.68 | 26.23 |
| 87.5% | 9 | 113 | 22.58 | 20.43 |
| 85% | 4 | 52 | 7.25 | 5.91 |
| 80% | 3 | 39 | 101.86 | 32.77 |
| 80%, sensitivity excluding only 16A–80% from reporting | 2 | 26 | 9.77 | 9.83 |

These numbers are the archived experiment results. The rebuild writes fresh predictions, selected parameters, and summaries under `runs/benchmark/`. [Archived results by threshold](results/summary.csv) · [Archived results by site](results/by_site.csv) · [Archived source configuration grid](results/source_grid.csv)

### Sensitivity case 16A at 80%

The full primary table retains site 16A at 80%. This pair is a retrospective sensitivity case because the bent-cable health is nearly flat or slightly recovering for about 220 weeks and then returns to a decline of approximately 2.21 percentage points per 52 weeks. The first final-year forecast occurs only nine weeks after that transition. Native Q1 estimates a decline of approximately 0.21 percentage points per 52 weeks at that point. The held-site model reduces MAE from **286.06 to 78.66 weeks**. Selection using 90%, 87.5%, and 85% alone also returned the same held-16A result in the archived threshold-transfer check. The useful alarms can occur before the final transition. Their forecast utility does not establish that the detector localized that transition. The two other 80% sites have essentially unchanged aggregate error. Omitting the pair for the sensitivity summary does not remove it from other folds' source libraries or alter any prediction. [16A and site 14 health curves](results/hai_ca_cuc_doan_health_fpt.png)

At 85%, the 52 evaluated forecasts come from four event sites. The reduction is strongest in site 3. At 90%, gains in site 14 account for a large share of the mean improvement and several other sites worsen. The endpoints represent modeled operating-health milestones rather than observed hardware failures.

**Data acknowledgement.** Desert Knowledge Australia Centre. *Download Data: DKASC, Alice Springs*. Consult the provider's citation and usage terms for your export. [DKASC terms and citation](https://dkasolarcentre.com.au/download/terms-conditions)
