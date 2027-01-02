# SpatialWavePredict for Python

[Compare issued predictive medians on shared held-out targets](../docs/point-benchmark/README.md) using `benchmark_point_scores`.

A Python port of the SpatialWavePredict MATLAB toolbox: fit an incidence series as a wave of overlapping sub-epidemics, rank the fitted models by AICc, forecast with the top-ranked models and their ensembles, score the forecasts against a flat baseline, and report parameter identifiability and the effective reproduction number.

The public workflow follows the MATLAB names, argument order and output conventions, so the [main README](../README.md) describes this port as well. This page covers what is specific to Python.

[Quick start](#quick-start) · [MATLAB to Python](#matlab-to-python) · [Options and settings](#options-and-settings) · [Differences from MATLAB](#differences-from-matlab) · [Tests and validation](#tests-and-validation)

**Version 2.3.1+sw23 (SW-23, unreleased).** This package includes the SW-21 rolling checks, SW-22 adaptive search and SW-23 archives and validation. Refit earlier results. Keep the ABC file, all ranked files and the final ranking together. The [MATLAB and Python guide](../docs/adaptive-threshold.md) explains the new search settings and diagnostics.

With `method1=0` and `dist1=2`, the default fit estimates Pearson dispersion separately for each rank. To reproduce the rolling estimate, pass `fit_settings={"dispersionMethod": "legacy"}` to the fit runner. Refit to change dispersion. Ranked and ensemble point scores now use `point_forecast = predictive_median`, the nonnegative issued median. Trajectory files retain `model_median` and append `predictive_mean`.

## Installation

Python 3.9 or later with NumPy (1.22 or later), SciPy and Matplotlib. No MATLAB toolbox is needed. The port was written and tested with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11; it has not been run on older versions.

From the repository root:

```bash
pip install -e python
```

The editable install (`-e`) leaves the package in the repository, where it finds the example datasets in `spatialWave_subepidemicFramework code/input`. To use the package without installing it, run Python from the `python` folder.

To check the installation before a full fit (about 3 seconds; the first fits a small example):

```python
import spatialwavepredict as sw

sw.spatialWaveSelfCheck()       # simulator, scoring, diagnostics and one small fit
sw.spatialWaveEnsembleCheck()   # ensemble weights, weighted quantiles and scores
```

## Quick start

Forecast daily reported U.S. COVID-19 cases from May 11, 2020 (column 52 of the bundled file) and score the forecast against the next 30 days, as in the main README.

```python
import spatialwavepredict as sw

area = 52
origin = '05-11-2020'
horizon = 30
weightType = 1    # Akaike weights

sw.Run_SW_subepidemicFramework(area, origin)
sw.plotRankings_SW_subepidemicFramework(area, origin)
sw.plotFit_SW_subepidemicFramework(area, origin)
ranked, ensembles, baseline, scores, identified, quantiles = sw.plotForecast_SW_subepidemicFramework(
    area, origin, horizon, weightType)
```

The first pass screens 163 candidates in this example. SW-22 revisits selected candidates with new starts, refines local minima and verifies the winner before bootstrapping the four selected models 300 times each. The extra searches increase runtime. Results go to `./output` by default. The example allows up to 12 sub-epidemics. It fits a seven-day moving average by least squares and simulates counts using the Pearson dispersion estimate for each rank. Check [the two component limits](docs/images/sw23-python/README.md) before interpreting the wave.

`scores` has one row per model and horizon, `[model, horizon, MAE, MSE, coverage of the 95% PI, WIS, WIS relative to the baseline]`; model 0 is the flat baseline, model k is ranked model k and model 100+k is Ensemble(k). To compare the models over the full 30 days:

```python
print(scores[scores[:, 1] == horizon])
```

The two checks of the main README, which depend on the data only:

```python
flat = quantiles[quantiles[:, 0] == 0][0, 3 + 11]    # median of the baseline forecast
assert abs(flat - 23802.14) < 0.005                  # cases per day
assert abs(baseline[0] - 2956.69) < 0.005            # MAE over May 12 to June 10
```

The other functions follow the main README:

```python
# Set pathogen-specific generation interval parameters before calling plotReproductionNumber_SW.
R = sw.spatialWaveRollingForecast(['04-27-2020', '05-11-2020', '05-25-2020'], 30, 52, 1, 'quiet', True)
sw.plot_SW_subepidemic(1, 0.3, 0.9, 1, 1000, 0.3, 4, 300, 1, 5, 150)      # one wave from given parameters
sw.plot_SW_illustrate_profiles()
```

Figures are numbered as in MATLAB and are not shown by the functions. To see or keep them:

```python
import matplotlib.pyplot as plt

plt.figure(100).savefig('rankings.png', dpi=150)
plt.show()                                   # in an interactive session
```

![SW-23 ranked U.S. models fitted by Python.](docs/images/sw23-python/rankings.png)

*Ranked models.* The black line is the accepted total. Colored curves show active components. The same upper limit can lead to different numbers of active components at the end of calibration.

![SW-23 Python forecasts for ensembles of two, three and four ranks.](docs/images/sw23-python/ensemble_forecasts.png)

*Ensemble forecasts.* These are the weighted mixtures shown in figure 500. [Figure 11](docs/images/sw23-python/ensembles.png) shows the individual ranks. The [SW-23 gallery](docs/images/sw23-python/) includes the local threshold diagnostic and dated predictions. The historical [SW-15 comparison](#agreement-with-the-matlab-toolbox) uses different settings.

From the `python` folder, `python -m spatialwavepredict.make_readme_figures` fits the example if needed and exports the panels to `docs/images/sw23-python`. Use `--parallel` for a process pool, `--refit` to rerun optimization, or `--images output/figures` for another destination. To export an existing custom fit, supply matching options and fit settings. Set `include_rt=True` only after supplying an appropriate `options_Rt`.

### Bundled examples

`sw.example_options(name)` pairs the fit, verification horizon and advanced settings. Use `usa`, `usa6`, `tutorial`, `sars`, `fmd`, `mpox`, `mpx` or `yearly`. The [example table](../README.md#bundled-examples) gives each horizon and noise model.

```python
name = "sars"
opts, forecast, settings = sw.example_options(name)
args = dict(options=opts, fit_settings=settings, output_dir="output/" + name)
run = sw.Run_SW_subepidemicFramework(**args, plot=False)[0]
files = sw.make_readme_figures(**args, options_forecast=forecast, folder="output/" + name + "/figures")
print(run.archiveDir)
```

A supplied settings dictionary replaces the shipped overrides. Start from `sw.options_fit_settings_sw()` to keep the other example features enabled. For an unsmoothed daily sensitivity run, use `opts = sw.options().replace(smoothfactor1=1)` with `settings = dict(sw.options_fit_settings_sw(), weekdayAdjustment=True)` and a separate output folder.

### Your own data

Put the file in `./input` under the folder you run Python from, named as the main README describes, and pass options that match its name:

```python
opts = sw.options().replace(cumulative1=0, outbreakx=1, caddate1='03-15-2024', cadregion='Chile',
                            caddisease='flu', datatype='cases', DT=7,
                            datevecfirst1=[2023, 10, 1], datevecend1=[2024, 6, 30],
                            smoothfactor1=1, calibrationperiod1=20, npatches_fixed=3)
sw.Run_SW_subepidemicFramework(options=opts)
sw.plotForecast_SW_subepidemicFramework(None, None, 4, 1, options=opts)
```

`input_dir=` and `output_dir=` change the two folders. Pass the same `options`, `input_dir` and `output_dir` to the fit and to each report so it can validate your calibration data. When the dated input is absent, readers still verify that the saved files belong to one completed run.

Use `result[0].archiveDir` for the first fitted area and `R.archiveDir` for a rolling result. The [archive layout](../README.md#output-files) preserves repeated forecasts, including scored issues followed by prospective runs. Annual origins use the observation anniversary. Growth parameters absent from the model cannot be activated by custom bounds.

## MATLAB to Python

| MATLAB | Python |
|---|---|
| `Run_SW_subepidemicFramework(52, '05-11-2020')` | `sw.Run_SW_subepidemicFramework(52, '05-11-2020')` |
| `[~, ~, ~, scores] = plotForecast_SW_subepidemicFramework(52, '05-11-2020', 30, 1)` | `_, _, _, scores, _, _ = sw.plotForecast_SW_subepidemicFramework(52, '05-11-2020', 30, 1)` |
| an empty argument `[]` | `None` |
| edit `options.m` | `options=sw.options().replace(npatches_fixed=3, typedecline2=[1])` |
| copy a file of `option_presets/` over `options.m` | `options=sw.options_fmd` |
| edit `options_forecast.m`, `options_Rt_sw.m` | `options_forecast=sw.options_forecast().replace(...)`, `options_Rt=sw.options_Rt_sw().replace(mean_GI1=5.2, var_GI1=2.9)` |
| edit `options_fit_settings_sw.m` | `fit_settings={'useParallel': True, 'KUB': 5e6}` |
| `spatialWaveFitSettings()` | `sw.spatialWaveFitSettings()` |
| global `method1`, `dist1`, `npatches_fixed`, `onset_fixed`, `smoothfactor1`, `calibrationperiod1` | fields of the options object; keyword arguments of the lower-level functions |
| `rng(1)` | `sw.rng(1)` (the drivers set the seed themselves: setting `rngSeed`, default 1) |
| `spatialWaveRollingForecast(dates, 30, 52, 1, 'quiet', true)` | the same call, or `quiet=True` |
| `spatialWaveOutputTag(6, 7, 90)` | `sw.spatialWaveOutputTag(6, 7, 90)` |
| `readtable(file)` | `names, values = sw.readtable(file)` |
| `load(file)` | `sw.load_mat(file)`; `sw.load_rank_file(file)` for the file of a ranked model |
| `runtests('tests')` | `python -m pytest` in the `python` folder |
| error identifier `ME.identifier` | `exception.identifier` of `sw.SpatialWaveError` |
| `warning('off', id)`, `lastwarn` | the `warnings` module with `sw.SpatialWaveWarning`; `sw.lastwarn()` |

Every MATLAB function of the code directory is available under its MATLAB name (`simulateSpatialWave`, `fitSpatialWaveModel`, `spatialWaveObjective`, `fittingModifiedLogisticFunctionPatchABC`, `spatialWaveBootstrapRefits`, `finalizeSpatialWaveFits`, `AddPoissonError`, `getAICc`, `computeWIS`, `spatialWaveBaselineForecast`, `spatialWaveIdentifiability`, `spatialWaveRt`, ...), except `cleanup_leftover_files` (housekeeping for an older MATLAB working copy) and `xticklabel_rotate` (Matplotlib rotates tick labels itself). The `legacy` folder is not ported: nothing calls it. Outputs are returned as a tuple in the MATLAB order. Arguments that count things from 1 in MATLAB (the area column, ranks, the rows `epidemic_period`) count from 1 in Python too; arrays that hold indices (`fitInfo.freeIndex`, `fitInfo.atUpperBound`) are zero-based, as Python indexes arrays.

## Options and settings

`sw.options()` returns the quick-start settings of `options.m` as an object, and `sw.options_forecast()` and `sw.options_Rt_sw()` those of the other two files. The files of `option_presets/` are `sw.options_covid19`, `options_sw`, `options_tutorial`, `options_SARS`, `options_SARS2003Singapore`, `options_fmd`, `options_mpx`, `options_mpox`, `options_mpx2`, `options_yearly` and `options_forecast_sw`; as the presets README says, check their settings before use. `optionsx.m` (older layout, a data file that is no longer bundled) is not ported. The number of bootstrap realizations is the field `B`, as in `options.m`.

`fit_settings` takes the settings of `options_fit_settings_sw.m` as a dict (bounds, log scales, optimizer options, start points, random seed, parallel use, weekday adjustment, interval adjustment, identifiability limits; `help(sw.spatialWaveFitSettings)` lists them). Unknown names are an error. Without `fit_settings` the port applies `sw.options_fit_settings_sw()`, which is equivalent to the MATLAB settings except for `useParallel`.

### Adaptive thresholds

SW-22 enables `adaptiveMultiStart=True`, `enhancedStarts=60` and `adaptiveThreshold=True` by default. The shipped settings also export the refinement figure when a profile is available. Supply the same `output_dir` to plotting and forecasting functions.

```python
import spatialwavepredict as sw

settings = dict(sw.options_fit_settings_sw(), adaptiveThreshold=True, plotThresholdSensitivity=True)
run = sw.Run_SW_subepidemicFramework(
    52, "05-11-2020", fit_settings=settings, output_dir="output_adaptive", plot=False
)[0]
print(run.search.refinementSummaryColumns)
print(run.search.refinementSummary)
print(run.finalRanking.fits[0].patchDiagnostic)
```

The last row of `run.search.multiStartDiagnostics` is the independent check. Read its columns using `run.search.multiStartDiagnosticsColumns`. A zero in `stable` flags a disagreement. The best valid result is kept. The default `checkPatchLimit=True` reports whether a further activation was delayed. To run the original grid use `dict(sw.options_fit_settings_sw(), adaptiveMultiStart=False, adaptiveThreshold=False)`.

### Rolling fit reuse

SW-21 validates calibration inputs, including the previous cumulative observation, against the dated file for the forecast origin. To correct the calibration history, update that origin file. A changed input or a missing, mixed or corrupt set of ranked fits triggers a refit. A verification-only revision updates scores using the saved fit. A skipped refit produces no scores for that origin. Review `R.status` and `R.notes` in the result of `spatialWaveRollingForecast`.

### Other settings

**Growth bounds.** Flags 0–2 use a lower rate limit of 0.0001. Logistic and Gompertz use `rRateBounds`, by default `(0.001, 10)`, and Richards uses its lower endpoint. The [main README](../README.md#model-and-settings) describes the count-based upper limits and the initial-state constraint on capacity. Use `fit_settings={"legacyBounds": True}` for the SW-17 nominal bounds. Capacity checks still apply.

**Parallel runs.** `fit_settings={'useParallel': True}` runs the local solves of each multi-start, and the bootstrap refits, on a pool of worker processes. The Python pool is off by default (MATLAB checks toolbox availability) because on Windows and macOS a script that starts worker processes must protect its entry point:

```python
import spatialwavepredict as sw

if __name__ == '__main__':
    sw.Run_SW_subepidemicFramework(52, '05-11-2020', fit_settings={'useParallel': True})
```

For Singapore SARS, `sw.options_SARS()` and `sw.options_SARS2003Singapore()` use April 21 for calibration and May 5 for verification. A forecast issued on May 5 has no later observations in the bundled series. Daily and weekly exports include year, month and day. Annual exports use calendar year. The 23 quantile columns precede these target keys.

**SW-15.** Generalized growth activates each component when its predecessor reaches the threshold, independently of carrying capacity. A single decline family represents this kernel because it has no capacity or decline parameter. Negative-binomial methods 3–5 condition on the first count in fitting, bootstrap refitting and ranking. AICc counts the applicable free coordinates, the searched onset threshold for asynchronous multi-component fits, and any profiled Gaussian variance or Laplace scale. Fixed bounds remove a coordinate from the penalty. Refit earlier results before comparing scores or regenerating forecasts under SW-15. Run `testSW15` from the MATLAB code folder in MATLAB or GNU Octave. Run `python -m pytest tests/test_sw15.py` from the Python folder.

SW-14 applies the original smoothing to simulated observations during each bootstrap refit. Refit previously smoothed models before reusing bootstrap results. For models capped at one component the decline parameter is not applicable. Doubling durations use the first time cumulative incidence reaches each threshold, including the final observation.

Run the seeded coverage example in `docs/validation/bootstrap_smoothing.py` from the Python directory. In 40 simulated logistic outbreaks with a known growth rate and additive reporting noise, the nominal 95% intervals covered the growth rate in 31 runs and the next observation in 39. These results apply to that single simulation design.

## Decline diagnostics

SW-17 retains the decline diagnostics introduced in version 2.2.0. The threshold profile also records the number of components that contributed growth during calibration.

The fit, plot and forecast functions now check how many components produced incidence during calibration. With a single contributing wave in a multicomponent model, the practical report labels `q` as `uninformed`. With two, inspect the carrying-capacity ratio `rho` and the matching exponent of the other family. With three or more, `assess` leaves the choice open. See [interpretation and CSV columns](../README.md#what-the-calibration-window-tells-you-about-decline).

To refresh an existing SW-15 report without a new fit, set `rank_file` to the saved rank MAT file and run

```python
import spatialwavepredict as sw

s = sw.load_mat(rank_file)
pii = sw.spatialWaveSavedIdentifiability(
    s.Phatss, s.P0, s.bootstrapDiagnostics, fitResult=s.fitResult
)
print(pii.structural)
sw.spatialWavePrintPII(pii)
```

The standalone helper `sw.spatialWaveStructuralDiagnostics(s.fitResult, s.bootstrapDiagnostics.searchLB, s.bootstrapDiagnostics.searchUB)` computes the count, point ratio and equivalence check without bootstrap intervals. A fresh fit stores the full result in `bootstrapDiagnostics.identifiability.structural`. Calls with neither fit context nor a previously saved diagnostic preserve the original report.

## Outputs

The files have the names and columns the main README lists (`ABC-original-*.mat`, `FinalFit-original-*.mat`, `modifiedLogisticPatch-original-*-rank-k.mat`, `ranked(k)-*.csv`, `Ensemble(k)-*.csv`, `quantile-*`, `doublingTimes-*`, `AICc-topRanked-*` for likelihood fits or `penalized_pearson_chi2-topRanked-*` for method 2, `parameters-topRanked-*`, `performance-*`, `identifiability-*`, `Rt-*`, `rolling-forecast-*`, `rolling-log-*`).

A nonempty adaptive search writes `*-refinementProfile.csv` and `*-refinementSummary.csv` with 17 significant digits and optionally `*-thresholdSensitivity.png`. Forecasts write `firstActivation-ranked(k)-*.csv` for each rank.

The general Python CSV writer uses up to 15 significant digits (`%.15g`). The dedicated identifiability writer uses up to 10 significant digits (`%.10g`) in `identifiability-*.csv`, matching MATLAB. To obtain full precision, recompute the report from the saved MAT file as shown [above](#decline-diagnostics).

The MAT files are in MATLAB's version 5 format and hold the variables the plotting, forecast and Rt functions read (`RMSES`, `PS`, `Phatss`, `curves`, `data1`, `P0`, `fitResult`, `fitRunId`, `fitSettings`, `bootstrapDiagnostics`, ...), not the whole workspace MATLAB saves. A fit made in one language has not been tested with the plotting functions of the other.

For example, the first three forecast days of ranked model 1 after the quick start:

```python
tag = sw.spatialWaveOutputTag(sw.options())
suffix = ('onsetfixed-0-typedecline-3-flag1-1-method-0-dist-2-horizon-30-'
          'daily-coronavirus-cases-USA-area-52-05-11-2020.csv')
names, trajectory = sw.readtable('output/ranked(1)-' + tag + suffix)
print(names)                  # year, month, day, data, median, LB, UB, predictive_median,
                              # model_median, point_forecast, point_score_uses_model_median, predictive_mean
print(trajectory[75:78])      # rows 76-78 of the MATLAB table
```

The drivers also return their results. `Run_SW_subepidemicFramework` returns a list with one entry per area (final ranking, parameter vectors, the search table with its diagnostics, bootstrap results, file names); `plotFit_SW_subepidemicFramework` the calibration scores; `plotRankings_SW_subepidemicFramework` the AICc and relative likelihoods; `plotForecast_SW_subepidemicFramework` six outputs by default; `plotReproductionNumber_SW` the Rt summary; `spatialWaveRollingForecast` the struct `R` of MATLAB.

## Differences from MATLAB

- **Random numbers.** Python uses NumPy MT19937 streams derived from the seed, stage, model rank and replicate. MATLAB uses Twister for the initial search and separate MRG32k3a substreams for the bootstrap, refit starts and forecast noise. Repeat a run in the same language and environment to reproduce its draws. Use `rngSeed=None` in Python or `U.rngSeed=[]` in MATLAB to manage the random state yourself.
- **Optimizer.** MATLAB runs `fmincon` from each start point of a `MultiStart`; the port runs SciPy's SLSQP in the same unit coordinates, on the same scaled objective, with the same finite-difference step, from start points drawn the same way, and the same Nelder-Mead polish when the gradient at the solution is large. The surface of a wave model has several local minima, and the two programs can end in different ones. The historical comparison below illustrates such a difference.
- **ODE solver.** MATLAB calculates each crossing time from the active component’s growth law, integrates all components to that time with `ode15s` and restarts at the crossing. The sub-epidemics are coupled only through the time of that crossing, so the port integrates them one at a time with LSODA (`scipy.integrate.odeint`) at the same tolerances (1e-8 relative, 1e-10 absolute) and locates each crossing to that tolerance. Trajectories agree with an event-driven solve of the coupled system to about 5e-7 relative (`tests/test_model.py`).
- **Parallel use** is off by default, as explained above.
- **Search results.** `fittingModifiedLogisticFunctionPatchABC` returns a seventh output, `search`, with what the MATLAB function leaves in its saved workspace (fit diagnostics of every candidate, relative likelihoods, bounds, the fitted series).
- **`plot_SW_subepidemic`.** The MATLAB function has no case for the models 0 (generalized growth) and 5 (Gompertz) and prints a note when a value is missing. The port draws all six models and raises `SpatialWave:PlotInput` for a missing value.
- **`make_readme_figures`.** Both versions save the ensemble figure (500) as `ensemble_forecasts.png`. `ensembles.png` is figure 11 (the ranked forecasts), as in MATLAB.
- **Messages.** Texts name the MATLAB files (`options.m`, `options_fit_settings_sw.m`) where the setting lives in MATLAB; in Python the same setting is a field of the options object or a key of `fit_settings`. The screen prints one line per fitted candidate.
- **Data files of the rolling forecast.** A snapshot that is missing for a date is written to `input_dir` (default `./input`), never into the repository's MATLAB `input` folder.

For absolute deviations (`method1 = 6`), explicitly setting `dist1 = 1` uses Poisson draws for bootstraps and forecasts. Otherwise the toolbox uses Laplace draws. `method1 = 2` (Pearson chi-squared) runs with `dist1 = 1` only. With `dist1 = 0` or `2` nothing sets the noise scale of the bootstrap, so both implementations stop with `SpatialWave:InvalidSettings` before the search starts.

## Tests and validation

```bash
cd python
python -m pytest tests/test_structural_diagnostics.py
python -m pytest -q tests/test_rolling_safeguards.py tests/test_adaptive_multistart.py
python -m pytest tests/test_activation_accuracy.py tests/test_adaptive_threshold.py tests/test_patch_diagnostic.py tests/test_threshold_plot.py
python -m pytest -m "not slow"
python -m pytest
```

The tests include ports of the MATLAB test folder: `spatialWaveSelfCheck` (45 checks, with the reference values the MATLAB file states), `spatialWaveEnsembleCheck` (38 checks), `test_candidate_count_isolation`, `test_selected_decline_family_wiring` and `spatialWaveFitDiagnostic`. The others were written for the port. They check each function against an independent calculation (closed-form growth curves, the negative binomial of `scipy.stats`, hand-computed AICc, WIS, weighted quantiles and rolling summaries, the moments of every error structure), the simulator against a reference solver that integrates the coupled system with events, the error identifiers, and whole runs with small settings: fit, final ranking and its guards, plots, forecasts with every weight code, ensembles, Rt, every estimation method and growth model, simultaneous onsets, the weekday adjustment, weekly and yearly data, several areas, repeatability with a seed, parallel against serial, and the rolling forecast with reuse of saved fits and interval adjustment.

### One-subepidemic validation

The Python fit and forecast functions in SubEpiPredict `m11` and SpatialWavePredict `SW-20` produced identical results for all nine shared estimation and noise combinations. The check used one generalized logistic component, 56 daily Singapore SARS observations through April 21, 2003, and seed `1307`. With three bootstrap refits per combination, all **27 paired refits** matched. The fitted curves, shared parameters, AICc, bootstrap draws, forecast trajectories, 23 quantiles at each of 14 forecast leads and ranked forecast scores also matched exactly.

Run this command from the [SubEpiPredict repository root](https://github.com/gchowell/SubEpiPredict-Toolbox) with SpatialWavePredict in a sibling directory. Adjust the path if needed.

```bash
python3 check_spatial_wave.py ../SpatialWavePredict-Toolbox --bootstraps 3
```

The script prints `PASS 9 configurations, 27 paired refits, 14 leads, 23 quantiles. All differences zero.` For the empirical negative binomial case alone, use `--case 0,2`. The [MATLAB and Octave results](../README.md#one-subepidemic-validation) compare the two toolboxes separately within each environment.

### Agreement with the MATLAB toolbox

The archived comparison below uses the published MATLAB quick-start values from SW-15. The SW-20 one-component comparison above also predates the new defaults.

The MATLAB figure, the Python fit, its figures in [`docs/images`](docs/images) and the forecast scores below were made with revision SW-15 (2026-12-10). The four models and their AICc, below, are unchanged since revision SW-12 in both; the Python forecast scores differ from those of its SW-12 run. Before revision SW-12 the AICc of the same four models was 1343.27, 1345.32, 1346.88 and 1353.92.

- **Data checks.** The two README values hold: the flat baseline is 23,802.14 cases per day and its MAE over the 30 days after May 11 is 2,956.69.
- **Ranked models.** The four models of [`docs/images/rankings.png`](../docs/images/rankings.png) are in the Python search with the same number of active sub-epidemics, onset threshold and AICc, to every digit the figure prints:

| MATLAB rank | Active sub-epidemics | C_thr | AICc (MATLAB figure) | AICc (Python) | Python rank |
|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 18397.1632 | 1217.06 | 1217.0558 | 2 |
| 2 | 4 | 18397.1632 | 1219.08 | 1219.0779 | 3 |
| 3 | 6 | 220.6997 | 1220.62 | 1220.6234 | 4 |
| 4 | 6 | 220.6997 | 1227.57 | 1227.5676 | (5th in the search) |

- **One more model.** For the candidate with six sub-epidemics, power-law decline and C_thr = 73.0406, the Python search found a minimum with AICc 1202.16, lower than any model of the MATLAB figure: r = 0.549882, p = 0.924343, K = 328101.7, q = 0.210030 (sum of squared errors 4.1138e7 against the 7-day moving average). It is ranked model 1 of the Python fit. One of the 22 local runs of that candidate ended there, so a search can miss it; whether the MATLAB search reaches it has not been checked. The AICc was confirmed with the second simulator. This model fits the calibration period best and forecasts worst: over the 30 days its WIS is 3.1 times the baseline's, while ranked models 2 and 3 (MATLAB's 1 and 2) score 0.44 and 0.42, and with Akaike weights the ensembles follow ranked model 1.

[`docs/validation/quickstart_vs_matlab.py`](docs/validation/quickstart_vs_matlab.py) checks the current search against the historical MATLAB figure using the original grid, six-component limit and Gaussian noise. It writes the new comparison to the specified output folder. The archived comparison is in [`quickstart_vs_matlab.txt`](docs/validation/quickstart_vs_matlab.txt).

Bootstrap intervals, forecast scores and figures that depend on random numbers were not compared number by number; they differ from MATLAB's as two seeds do. For the SW-23 update, the two matched U.S. examples ran with their full settings. The other six examples were checked with reduced search budgets and 12 bootstrap refits per model.

### Bounds of `r` by growth model (revision SW-11)

[`docs/validation/r_bounds_by_kernel.py`](docs/validation/r_bounds_by_kernel.py) fits the logistic and Richards models with the earlier count-scaled bounds of `r` and with the current ones, on calibration windows of the bundled series (up to 6 sub-epidemics, 10 start points, seed 1). The results are in [`r_bounds_by_kernel.txt`](docs/validation/r_bounds_by_kernel.txt) and [`r_bounds_by_kernel.csv`](docs/validation/r_bounds_by_kernel.csv). Logistic model with least squares, 15 windows: the current bounds gave a lower AICc in 13 (by 23 to 342) and the same fit in the 2 windows that start with small counts; in 11 windows the earlier fit was a single sub-epidemic with a carrying capacity below 5% of the cases in the window. Fit MAE fell by 52% to 84% and the forecast MAE was lower in all 13. With the Poisson and negative binomial likelihoods (2 windows each) the AICc was lower in all 4; the forecast MAE was lower in 2 and higher in 2. Richards model, 3 windows: AICc lower in all 3, with a search that took 222 to 1,198 seconds against 90 to 176 before, because the earlier search stopped on the failed fit. The historical quick start used the generalized logistic model.

## Citation and license

Chowell G, Tariq A, Dahal S, Bleichrodt A, Luo R, Hyman JM. SpatialWavePredict: a tutorial-based primer and toolbox for forecasting growth trajectories using the ensemble spatial wave sub-epidemic modeling framework. *BMC Medical Research Methodology*. 2024;24:131. [doi:10.1186/s12874-024-02241-2](https://doi.org/10.1186/s12874-024-02241-2)

Distributed under the [GNU General Public License v3.0](../LICENSE), like the MATLAB toolbox.
