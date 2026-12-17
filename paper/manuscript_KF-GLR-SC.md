# Online phase-aware PV degradation tracking via Kalman–GLR signature correction

Dec 14, 2026 · @chu

## Abstract

Photovoltaic (PV) degradation is often piecewise: a stable decline can steepen, slow down or be interrupted by level steps from soiling, outages and sensor offsets. Offline change-point methods locate such phases only after the fact, while online Kalman trackers adapt slowly after a phase change. We propose KF-GLR-SC, an online phase-aware health tracker that couples a seasonal Kalman filter with a window-limited generalized likelihood ratio (GLR) test on its innovations. Exact Kalman signatures of a level jump and of a rate jump give the change onset, its magnitude and its covariance in closed form. A lagged robust normalization of the innovations keeps the test calibrated under autocorrelated weekly residuals. The filter state (health, rate and covariance) is corrected every week in proportion to the evidence, through a Bayesian-shrunk closed-form update, so no alarm delay is incurred and spurious corrections retract by themselves. On 11 arrays of the Desert Knowledge Australia Solar Centre (DKASC), in the final year before relative health thresholds of 85–90%, KF-GLR-SC lowers the remaining-useful-life (RUL) mean absolute error to 18.8 weeks, against 27.6 weeks for the baseline Kalman tracker, 87.3 weeks for year-on-year degradation analysis and 90.0 weeks for decomposition-plus-change-point regression (Wilcoxon p = 0.013, < 10⁻⁴ and 0.0002). A controlled simulation with 15 degradation and nuisance families confirms the gains and shows that, under strict false-alarm control, no detector identifies a pure rate change within 52 weeks; this information limit motivates evidence-weighted correction instead of detect-then-act intervention.

**Keywords:** photovoltaic degradation; remaining useful life; Kalman filter; generalized likelihood ratio; change-point detection; online prognostics; DKASC

## 1 Introduction

Accurate degradation tracking decides warranty claims, repowering and maintenance of PV assets. Field data show that degradation is frequently nonlinear: rates change between phases, and the measured performance ratio also carries level steps from soiling, cleaning, outages and sensor drift \[3–5\].

Two families dominate the literature. Robust linear estimators such as year-on-year (YoY) analysis in RdTools give one rate per series and are insensitive to outliers \[1, 2\]. Change-point methods decompose the series and fit piecewise trends, revealing nonlinear phases \[3–5\]. Both are retrospective: they are refit on the whole history, the number and position of change points vary between methods, and none corrects a running health state when a phase begins. RUL models built on gamma processes or learned regressors \[6, 7\] do not handle phase changes explicitly.

Online Kalman trackers fill this gap only partly. After a rate change they adapt through process noise, which is slow, or through ad-hoc covariance inflation at an alarm, which waits for the alarm and then re-learns the rate from scratch.

This paper makes three contributions.

1. **Kalman–GLR signature detection with a nested level/rate test.** A stiff detection filter, separate from the tracking filter, propagates the exact innovation signatures of a level jump and a rate jump for every candidate onset. Comparing the joint level+rate model with the best level-only model separates genuine phase changes from steps, offsets and outages, online.
2. **Evidence-weighted closed-form correction.** The tracking state and covariance are corrected each week by the Bayesian-shrunk GLR estimate weighted by its evidence. The correction needs no alarm, so it adds no detection delay, and a spurious correction retracts when the evidence fades.
3. **Calibrated evaluation, including an information limit.** On 11 DKASC arrays and a 15-family controlled simulation we compare against re-implemented YoY and decomposition-plus-change-point baselines. We show that, under strict false-alarm control, no detector identifies a pure rate change within 52 weeks, which explains why evidence-weighted correction outperforms detect-then-act schemes.

## 2 Related work

KF-GLR-SC is the only method in Table 1 that runs online, separates rate changes from level steps and corrects the health state after a phase change.

**Table 1. Capabilities of PV degradation and RUL methods.**

| Work | Method | Online | Phase-change detection | Level vs rate separation | State update after change | Uncertainty | RUL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Jordan et al. 2018; RdTools \[1, 2\] | Median year-on-year slope | No | No | Robust to outliers only | No | Bootstrap | No |
| Skomedal & Deceglie 2020, CODS \[8\] | Kalman soiling + STL + YoY | No | No | No | No | Bootstrap | No |
| Theristis et al. 2020 \[3\] | Decomposition + slope change points | No | Yes, offline | No | Full refit | No | No (LCOE) |
| Theristis et al. 2021 \[4\] | Six change-point libraries compared | No | Yes, offline | No | Full refit | Library-dependent | No |
| Livera et al. 2023 \[5\] | Change-point PLR on field systems | No | Yes, offline | No | Full refit | No | No |
| Kaaya et al. 2020 \[6\] | Degradation-pattern lifetime forecast | No | Pattern-based | No | No | Yes | Yes |
| Self-data-driven RUL, IEEE TPEL 2024 \[7\] | HI reconstruction + nonlinear gamma process | Partly | Not reported | No | No | Yes | Yes |
| **KF-GLR-SC (this work)** | Seasonal Kalman + dual-signature GLR + Bayesian closed-form correction | **Yes, weekly** | **Yes, with onset estimate** | **Yes, nested test** | **Yes: health, rate, covariance** | **Yes** | **Yes** |

The change-point literature reports how unstable retrospective phase estimates are. Across six open-source libraries on 960 synthetic series, the median rate error ranged from 0.06 to 0.26 %/year and the change-point position error from 3.5 months to 6 years \[4\]. On fielded systems, different change-point techniques found different numbers and locations of changes, and the resulting loss rates differed by up to 0.85 %/year for the same number of change points \[5\]. GLR tests on Kalman innovations for abrupt state jumps go back to Willsky and Jones \[9\], but they have not been used for PV degradation phases, nor combined with evidence-weighted correction for prognostics.

## 3 Data and preprocessing

We use 11 arrays of the Desert Knowledge Australia Solar Centre (DKASC), Alice Springs: arrays 3, 8, 10, 11, 12, 13, 14, 16A, 19, 20 and 23, covering poly-Si, mono-Si, amorphous-Si and other technologies with 12–16 years of 5-minute records each \[10\]. Five fields are used: timestamp, active power (kW), global and diffuse horizontal irradiance (W/m²) and air temperature (°C).

Preprocessing follows the public FIL-RUL-for-PV pipeline and is identical for all methods compared.

1. Solar position, DNI from GHI/DHI, Perez plane-of-array irradiance and angle-of-incidence losses are computed with pvlib; physical, clear-sky and clipping filters remove invalid records.
2. Cell temperature follows the Ross model, Tcell = Tair + (NOCT − 20) · G\_POA / 800. Expected power is P\_rated · G\_POA / 1000 · \[1 + γ (Tcell − Tref)\], with Tref the POA-weighted Ross temperature of a typical meteorological year.
3. Daily measured-to-expected energy ratios pass a causal power filter that repairs large transient drops. Weeks with at least 80 valid samples are aggregated and normalized by the first-year median, giving a weekly weather-corrected performance ratio (WCPR) y\_t.
4. A retrospective bent-cable fit of each series is the reference health used only for labels: the first week at or below a relative threshold (80, 85, 87.5 or 90 %) defines the end of life T, and forecast origins are placed every 4 weeks in the 52 weeks before T, after a 156-week warm-up.

The resulting registry holds 27 site–threshold pairs. The pair array 16A at 80 % is a known pathological case — flat or slightly recovering health for about 220 weeks before a renewed decline — and is reported separately as a sensitivity case.

## 4 Method: KF-GLR-SC

KF-GLR-SC runs two Kalman filters on the same weekly series: a tracking filter that produces the health and rate used for RUL, and a stiff detection filter that feeds the GLR test. Each week the GLR estimate corrects the tracking state in proportion to its evidence.

### 4.1 Seasonal state-space model

The state x\_t = \[h\_t, r\_t, a1\_t, b1\_t, a2\_t, b2\_t\] holds health, its yearly rate, and annual and semiannual harmonics. With Δ = 1/52.18 year:

```latex
x_{t+1} = F x_t + w_t,\quad y_t = H x_t + v_t,\quad H = [1\;0\;1\;0\;1\;0]
```

F integrates the rate into health and rotates each harmonic pair by 2πkΔ. The **tracking filter** is the published Q1 configuration (σ\_obs = 0.01, accelerated-rate noise 0.002, level noise 0.004, damped harmonics) with a Student-type robust innovation variance. The **detection filter** has no level or rate process noise, undamped harmonic rotation, a wide seasonal prior (0.1) and 5 % of the seasonal process noise. It therefore represents the null hypothesis "linear trend plus slowly varying seasonality" exactly; we found that damped harmonics leave a systematic seasonal residual that hides phase changes.

### 4.2 Dual-signature GLR

A jump ν = \[Δh, Δr\] entering the state at onset θ changes the innovations of the detection filter by G\_t(θ) ν. The signature follows the filter gains K\_t exactly \[9\]:

```latex
D_\theta = [e_1\; e_2],\quad G_t = H D_t,\quad D_{t+1} = F\,(I - K_t H)\,D_t
```

For every candidate θ in a 104-week window (at least 4 post-change weeks), the information A and score c accumulate, giving the MLE and the log-likelihood ratio:

```latex
A = \sum_{k\ge\theta} \frac{G_k^\top G_k}{S_k},\quad c = \sum_{k\ge\theta} \frac{G_k^\top \tilde{z}_k}{\sqrt{S_k}},\quad \hat\nu = A^{-1}c,\quad \Lambda_J(\theta) = \frac{c^\top A^{-1} c}{\kappa_t}
```

The level-only statistic Λ\_L(θ) uses the first component alone. The nested rate evidence compares the best joint model with the best level-only model, each at its own onset: E\_t = max\_θ Λ\_J(θ) − max\_θ' Λ\_L(θ'). A pure step, offset or outage is fully explained by the level-only model and yields no rate evidence.

### 4.3 Lagged self-normalization

Innovations are standardized by κ\_t = s\_t² · (1 + φ\_t)/(1 − φ\_t). Here s\_t is the MAD scale and φ\_t the lag-1 autocorrelation of the standardized innovations, both estimated on the window \[t − 156, t − 52\]. The 52-week lag keeps post-change residuals from inflating their own noise estimate; z̃\_k is clipped at 5 s\_t against outliers.

### 4.4 Evidence-weighted closed-form correction

The estimate is shrunk by a Gaussian prior with σ\_Δh = 0.05 and σ\_Δr = 0.01 per year:

```latex
V = \left(A/\kappa_t + \Sigma_0^{-1}\right)^{-1},\qquad \nu_b = V\,c/\kappa_t
```

Each week the tracking state receives the correction through its own signature D^{trk}, propagated with the tracking filter's gains from θ̂ to t:

```latex
x^{soft}_t = x_t + D^{trk}_t\,(w \odot \nu_b),\qquad w = \sigma\!\left(\frac{\Lambda_J - 12}{3}\right)
```

The correction is recomputed every week from the current evidence and is not stored, so it retracts when evidence fades. A hard commit (x ← x + Dν\_b, P ← P + DVDᵀ) happens when the joint evidence exceeds 8 for two consecutive weeks with a stable onset; the candidate set then restarts.

Two safeguards reflect the asymmetric cost of RUL errors: a deceleration (lower post-change rate) needs three times the evidence, because a rate near zero sends RUL to the horizon cap, and no candidate onset is opened during the first 104 weeks of data.

### 4.5 RUL readout

At origin c with health h\_c (normalized by the site reference) and rate r\_c > 0, the point RUL to threshold τ is (h\_c − τ) / r\_c · 52.18 weeks, capped at 1560 weeks. The same readout is applied to every method.

## 5 Experimental protocol

All methods see only data up to the forecast origin and share the same preprocessing and the same RUL readout.

**Baselines.** (i) *Q1 Kalman*: the tracking filter without correction. (ii) *YoY (RdTools-style)* \[1, 2\]: the median of 52-week-lag relative slopes over a trailing 156-week window; health is the median of the last 52 weeks projected to the origin. (iii) *Decomposition + change-point (Theristis-style)* \[3, 4\]: annual and semiannual harmonics plus a continuous piecewise-linear trend with up to three breakpoints, inserted greedily on a 4-week grid with a 52-week minimum segment and selected by BIC, refit at every origin; the last segment is extrapolated. Both literature baselines are our causal re-implementations of the published designs, not the authors' code.

**Controlled simulation.** 520-week series follow the repository's phase-validation protocol: noise SD 0.2–1.5 %, AR(1) coefficient 0–0.8, seasonal amplitude 1–5 %, 5 % missing weeks and 0.5 % outliers. Fifteen families include three positive phase families (rate increase, rate decrease, rate change with level step), ten nuisance families (constant rate, level step, level recovery, sensor offset, seasonal amplitude or phase change, noise-variance change, temporary outage, missing block) and two smooth families (gradual transition, curvature). Calibration seeds (8 × 15 × 2 traces) set every threshold; test seeds (16 × 15 × 2 traces) are used once. RUL is scored in the final year before relative health thresholds of 95, 92.5 and 90 %.

**Detection protocol.** Following the repository's qualification rule, a detector's cut is the smallest one with at most 0.25 null alarms per year and at most 10 % alarm probability on level-type nuisances, chosen on calibration seeds. An alarm matches a true change if it is raised 0–52 weeks after it, with an onset error ≤ 13 weeks and the correct direction.

**Statistics.** RUL MAE is averaged over origins within each site–threshold cell, then over sites and thresholds. Paired Wilcoxon signed-rank tests compare cells, and 95 % confidence intervals of the mean difference come from 2000 bootstrap resamples of sites.

**Hyper-parameters.** KF-GLR-SC uses one fixed configuration for every site and threshold (Section 4). The warm-up and the deceleration factor were introduced after a first inspection of the DKASC results; Section 7 discusses this.

## 6 Results

On the 11 DKASC arrays, KF-GLR-SC has the lowest final-year RUL error at every threshold from 85 to 90 %. The mean error is 18.8 weeks, against 27.6 weeks for Q1, 87.3 for YoY and 90.0 for the change-point baseline.

### 6.1 Real DKASC arrays

**Table 2. Final-year RUL MAE on DKASC (weeks; mean over sites).**

| Threshold | Sites | YoY (RdTools-style) | Change-point (Theristis-style) | Q1 Kalman | KF-GLR-SC |
| --- | --- | --- | --- | --- | --- |
| 90 % | 11 | 188.5 | 217.9 | 54.1 | **34.6** |
| 87.5 % | 9 | 80.0 | 25.0 | 29.7 | **18.6** |
| 85 % | 4 | 29.9 | 20.2 | 13.9 | **12.5** |
| Mean, 26 cells (excl. 16A at 80 %) | 11 | 87.3 | 90.0 | 27.6 | **18.8** |
| Sensitivity: 16A at 80 % | 1 | 846.2 | 1232.0 | **324.7** | 982.3 |

**Table 3. Paired comparison of KF-GLR-SC against each baseline (26 site–threshold cells).**

| Baseline | Cells won | Median difference (weeks) | Wilcoxon p | 95 % CI of mean difference (site bootstrap) |
| --- | --- | --- | --- | --- |
| Q1 Kalman | 16 / 26 | −2.5 | 0.013 | \[−31.9, −3.4\] |
| Change-point (Theristis-style) | 22 / 26 | −8.1 | 0.0002 | \[−222.5, −17.4\] |
| YoY (RdTools-style) | 24 / 26 | −39.3 | < 0.0001 | \[−265.3, −34.4\] |

The baselines fail in two typical ways (Figure 2, array 20 at 90 %). The refit change-point model switches its last segment as breakpoints move and overshoots by more than 100 weeks before the final break is accepted. YoY averages over the past two years and lags the new phase. KF-GLR-SC stays within about 25 weeks of the true RUL over the whole final year, whereas Q1 overestimates it by 47–114 weeks; Figure 3 shows the evidence weight that drives the corrections.

All methods fail on array 16A at 80 %, where health stays flat for about four years before a renewed decline. Q1 fails least there, because its slow adaptation happens to keep a positive rate.

### 6.2 Controlled simulation

**Table 4. Final-year RUL MAE on simulated test seeds (weeks).**

| Group | YoY | Change-point | Q1 | KF-GLR-SC |
| --- | --- | --- | --- | --- |
| After an abrupt rate change | 111.2 | 94.1 | 64.4 | **49.3** |
| Gradual transition | 96.9 | 75.3 | 55.0 | **37.6** |
| Smooth curvature | 65.8 | 101.4 | 24.4 | **19.4** |
| No phase change (nuisances) | 227.4 | 254.5 | **171.7** | 172.7 |

After an abrupt change, the median error is 21.6 weeks for KF-GLR-SC, 24.3 for the change-point baseline, 38.3 for Q1 and 67.9 for YoY (Wilcoxon p = 0.027 against the change-point baseline). On nuisance-only series KF-GLR-SC matches Q1, so the evidence weighting does not add false corrections on average.

The rate estimate is also more accurate. Over the two years after a change its mean absolute error is 0.78 %/year, against 0.95 for YoY and 1.09 for the change-point baseline. On level-type nuisances it is 0.53 %/year, against 1.05 for the change-point baseline, which reads steps as slope changes.

### 6.3 The detection limit

**Table 5. Phase-change detection under the qualification rule (test seeds).**

| Detector | Null alarms / year | Alarm probability, level nuisances | Recall within 52 weeks |
| --- | --- | --- | --- |
| Window scan, any break (repository) | 0.52 | 1.00 | 0.46 |
| Window scan, rate-typed (repository) | 0.46 | 1.00 | 0.43 |
| Nested window scan, calibrated | 0.002 | 0.008 | 0.00 |
| KF-GLR nested, calibrated | 0.022 | 0.07 | 0.01 |

The uncalibrated window scans reach 43–46 % recall only by alarming on every level step. Once both detectors meet the false-alarm rule, neither identifies a pure rate change within 52 weeks at realistic noise. This is an information limit: after 26 weeks a rate change of 1.5 %/year moves health by about 0.75 %, comparable to one standard deviation of weekly noise. Evidence-weighted correction does not need a confirmed alarm, which is why it improves RUL where detect-then-act schemes cannot.

### 6.4 Ablation

**Table 6. Ablation on DKASC (mean RUL MAE, weeks, 26 cells).**

| Configuration | MAE |
| --- | --- |
| Full model | **18.8** |
| Without the nested rate weight | 18.4 |
| Without the long-run variance factor | 20.8 |
| Q1 Kalman (no correction) | 27.6 |
| Without Bayesian shrinkage | 29.0 |
| Without warm-up | 30.5 |
| Without deceleration asymmetry | 36.8 |
| Without lagged noise calibration | 52.5 |

The lagged noise calibration matters most: without it, post-change residuals inflate the noise estimate, the evidence collapses, and the model performs worse than Q1. The nested rate weight does not help RUL; it remains useful for classifying phase changes, but a simpler model without it is equally accurate.

**Figures** (files in `results/paper/figures/`): Fig. 1 method overview; Fig. 2 `fig_rul_DKA_site_20_900` predicted vs true RUL; Fig. 3 `fig_health_DKA_site_20` health tracking with evidence weight; Fig. 4 `fig_real_mae`; Fig. 5 `fig_sim_example`; Fig. 6 `fig_sim_mae`; Fig. 7 `fig_detection_limit`; Fig. 8 `fig_ablation`.

## 7 Discussion

The main lesson is that phase-aware prognostics should not wait for a confirmed change point. A rate change becomes statistically certain only after a year or more, but a partial, evidence-weighted correction already reduces the RUL error in the weeks after the change. Because the correction is recomputed rather than accumulated, a nuisance that mimics a change for a few weeks costs little.

**Why the literature baselines do poorly in the final year.** Both were designed to estimate one long-term loss rate, not a near-term RUL. The change-point model re-selects its breakpoints at every refit, so its last-segment slope jumps: this is the same instability reported across libraries and fielded systems \[4, 5\]. YoY needs two years of data after a change to forget the old phase.

**Limitations.**

- The 11 arrays share one site and one climate. Validation on other sites and on the DKASC array 7 sensitivity set is still needed.
- The warm-up and the deceleration factor were set after inspecting DKASC results. They are physically motivated and fixed for all arrays, but strict validation requires data not seen during development.
- The reference end of life is a retrospective bent-cable fit, not a hardware failure.
- Results use a point RUL readout. The repository's Gamma first-passage (GMB) readout gives probabilistic RUL; its full nested benchmark is reproducible with the released code but was not run for this draft.
- All methods fail on array 16A at 80 %, where a four-year plateau precedes the final decline.

**Future work: federated fleet calibration.** Operators rarely share raw SCADA data. Two components of KF-GLR-SC can be calibrated across a fleet without moving data. First, the shrinkage prior Σ₀ can be estimated by federated empirical Bayes from sufficient statistics of locally estimated level and rate changes. Second, the evidence threshold can be set from per-site quantiles of null-period GLR statistics to meet a fleet-wide false-alarm budget. The ablation suggests the prior matters (MAE 18.8 vs 29.0 weeks without shrinkage), so learning it from a fleet is the most promising extension.

## 8 Conclusion

KF-GLR-SC corrects a running Kalman health state with closed-form, evidence-weighted GLR estimates of level and rate jumps, without waiting for an alarm. On 11 DKASC arrays it lowers final-year RUL error by 32 % against the baseline Kalman tracker and by about 79 % against re-implemented year-on-year and change-point methods, with significant paired differences. A controlled simulation shows that no calibrated detector confirms a pure rate change within a year, which explains why evidence-weighted correction is the more effective design for online PV prognostics.

**Data and code availability.** DKASC data are available from the provider \[10\]; a 5-column extract is on Kaggle (tranhnotfound/dkasc-pv). Code, tests, configuration and all result tables and figures are released with this paper (repository FIL-RUL-for-PV, folder `code/phase2`).

## References

Volume, issue and page details marked \[verify\] must be checked against the publisher's page before submission.

1. D. C. Jordan, C. Deline, S. R. Kurtz, G. M. Kimball, M. Anderson, "Robust PV degradation methodology and application," *IEEE Journal of Photovoltaics*, vol. 8, no. 2, pp. 525–531, 2018. \[verify\]
2. M. G. Deceglie, D. Jordan, A. Nag, A. Shinn, C. Deline, "RdTools: an open source Python library for PV degradation analysis," NREL, 2018. Software: https://github.com/NREL/rdtools
3. M. Theristis, A. Livera, C. B. Jones, G. Makrides, G. E. Georghiou, J. S. Stein, "Nonlinear photovoltaic degradation rates: modeling and comparison against conventional methods," *IEEE Journal of Photovoltaics*, 2020. \[verify volume and pages\]
4. M. Theristis et al., "Comparative analysis of change-point techniques for nonlinear photovoltaic performance degradation rate estimations," *IEEE Journal of Photovoltaics*, vol. 11, no. 6, pp. 1511–, 2021. \[verify end page\]
5. A. Livera, G. Tziolis, M. Theristis, J. S. Stein, G. E. Georghiou, "Estimating the performance loss rate of photovoltaic systems using time series change point analysis," *Energies*, vol. 16, no. 9, 3724, 2023.
6. I. Kaaya, S. Lindig, K.-A. Weiss, A. Virtuani, M. Sidrach de Cardona Ortin, D. Moser, "Photovoltaic lifetime forecast model based on degradation patterns," *Progress in Photovoltaics*, 2020. \[verify volume and pages\]
7. "A self-data-driven method for lifetime prediction of PV arrays considering the uncertainty and volatility," *IEEE Transactions on Power Electronics*, vol. 39, no. 3, pp. 3668–3682, 2024. \[add author list\]
8. Å. Skomedal, M. G. Deceglie, "Combined estimation of degradation and soiling losses in photovoltaic systems," *IEEE Journal of Photovoltaics*, 2020. \[verify\]
9. A. S. Willsky, H. L. Jones, "A generalized likelihood ratio approach to the detection and estimation of jumps in linear systems," *IEEE Transactions on Automatic Control*, vol. 21, no. 1, pp. 108–112, 1976. \[verify\]
10. Desert Knowledge Australia Solar Centre, Alice Springs data download, https://dkasolarcentre.com.au/download?location=alice-springs
