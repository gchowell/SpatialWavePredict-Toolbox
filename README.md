# SpatialWavePredict Toolbox

SpatialWavePredict is a MATLAB toolbox for fitting epidemic curves and generating short-term forecasts. It represents a reported incidence series as the sum of overlapping sub-epidemics. The timing and size of those components can produce several peaks or a prolonged plateau. Each component is inferred from the aggregate curve. When a dataset contains several regions, the toolbox fits each region separately.

The toolbox ranks fitted models by the corrected Akaike information criterion (AICc) for likelihood fits and by a penalized Pearson statistic for method 2. It generates individual and ensemble forecasts, and scores them against a flat baseline. It also reports practical parameter identifiability and estimates the effective reproduction number from the fitted incidence curve.

**Version 2.3.1+sw23** (fit revision `SW-23`, unreleased). MATLAB and Python now archive each experiment and check that every report uses one complete fit. Refit older models before forecasting. See the [changelog](CHANGELOG.md).

[Quick start](#quick-start) · [Other examples](#bundled-examples) · [Figures](#example-figures) · [One-subepidemic validation](#one-subepidemic-validation) · [Use your own data](#use-your-own-data) · [Model and settings](#model-and-settings) · [Adaptive thresholds](docs/adaptive-threshold.md) · [Evaluate forecasts](#evaluate-forecasts-across-dates) · [Parameter identifiability](#parameter-identifiability) · [Reproduction number](#effective-reproduction-number) · [Output files](#output-files) · [Python version](#python-version) · [Citation](#citation)

## Quick start

The bundled example forecasts daily reported U.S. COVID-19 cases from **May 11, 2020**. It uses column 52 of the calibration file, then scores the forecast against the next 30 daily observations, **May 12 through June 10**.

### 1. Open the code directory in MATLAB

Download the repository using **Code → Download ZIP**, or clone it in a terminal. Keep the entire directory structure when extracting or moving the toolbox. The MATLAB benchmark test reads three CSV files from [docs/point-benchmark](docs/point-benchmark/), one level above the MATLAB code folder.

```bash
git clone https://github.com/gchowell/SpatialWavePredict-Toolbox.git
```

Start MATLAB in the repository root and run the following commands. Keep the code directory as the current folder throughout the analysis. The scripts read `input/` and write `output/` relative to this folder.

```matlab
cd('spatialWave_subepidemicFramework code')
addpath(pwd)
if ~isfolder('output'), mkdir('output'); end
which options -all
```

The first result should be the `options.m` in the current folder. Other toolboxes, such as SubEpiPredict, also provide an `options.m`.

| MATLAB product | Used for |
| --- | --- |
| Optimization Toolbox | Constrained parameter estimation with `fmincon` |
| Global Optimization Toolbox | Searching from multiple initial guesses with `MultiStart` |
| Statistics and Machine Learning Toolbox | Sampling for the bootstrap and forecast distributions |
| Parallel Computing Toolbox (optional) | Parallel candidate fits and bootstrap refits |

The examples use parallel fitting when MATLAB detects an installed and licensed Parallel Computing Toolbox. For a serial run, edit the existing [options_fit_settings_sw.m][overrides] and set `U.useParallel = false;`. The full fitting workflow requires MATLAB. To check the installation before running a full fit, run the self-check from the code directory. It checks the simulator, scoring and diagnostics and fits a small example.

```matlab
addpath(fullfile(pwd,'tests'))
testSpatialWaveExamples();     % check all eight configurations and their targets without fitting
spatialWaveSelfCheck();
spatialWaveEnsembleCheck();   % ensemble weights, weighted quantiles and scores
```

`runtests('tests')` runs the MATLAB unit tests in `tests/`. Run the following additional functions by name from the code directory in a fresh session. The [regression workflow](.github/workflows/spatialwavepredict-regression.yml) runs regression checks on pushes, pull requests and manual dispatch. The three jobs use Python 3.12, GNU Octave and MATLAB R2024a. Octave runs the fixed-parameter search and the rolling file checks. MATLAB also exercises the full rolling scores and native MultiStart.

```matlab
% SW-23
testAnnualOrigins                    % annual calendar and publication dates
testSpatialWaveParameterMask         % bounds, bootstrap, parameter applicability and AICc
testRunExports                       % manifests and score retirement
testSpatialWaveRollingSafeguards     % readers, changed data, scoring and archive integration

% SW-22
testSpatialWaveMultiStart            % threshold selection, partial activation and stability checks
testSpatialWaveMultiStart(true)      % free parameters with native MultiStart

% Existing checks
testSpatialWaveReproducibility       % starts and independent random streams
testRollingLeadScores
testSW18
testStructuralDiagnostics            % decline support, matched families, saved fit reports and CSV
testSpatialWaveActivationAccuracy   % growth laws and 13 fixed U.S. fits on different grids
testSpatialWaveAdaptiveThreshold     % local refinement, partial activation and saved results
testSpatialWavePatchDiagnostic       % extra component at or before the calibration cutoff
testSpatialWaveThresholdSensitivity  % threshold plots and PNG export
testSpatialWaveFirstActivation       % first new activation during forecasting
testSW15                    % generalized-growth activation, first-count conditioning, AICc counts
testForecastRevisions       % held-out observations, target dates, doubling times, bootstrap refits
testAICcLabels              % ranking score, its columns and labels for each method
testEnsembleWeightRules     % the ensemble weight rules
testIssuedWIS               % WIS from the issued quantiles
testPointForecastMedians    % medians and point errors in the forecast CSVs
testBenchmarkPointScores    % the files in docs/point-benchmark
```

### 2. Fit, inspect and forecast

From the MATLAB code directory, run the U.S. example in a fresh session. The plots use numbered figure windows. This command fits the models, checks the completed fit, exports figures and scores the next 30 days.

```matlab
E = runSpatialWaveExample();
disp(E.figureDir)
disp(E.forecastDir)
```

The [active options][options] fit generalized logistic curves by least squares to a seven-day moving average. The bootstrap and forecast use **count noise estimated separately for each rank** (`method1 = 0`, `dist1 = 2`). Pearson dispersion is estimated against the reported counts. When the estimate is undefined or no larger than one, the toolbox uses Poisson draws. Reported counts also supply the forecast targets.

The calibration window allows 90 days. All 75 observations from February 27 through May 11 enter this example. The search compares an individual component with waves of up to **12 components** under exponential and power-law decline. Only components whose onset is reached become active. The initial budget is 20 random starts. Selected candidates get 60 fresh starts, followed by local threshold refinement and an independent check of the winner. Up to four accepted models receive 300 bootstrap refits each, using seed 1.

The MATLAB and Python examples use the same settings. The figures below come from the Python implementation of SW-23. Optimizers and random streams differ between languages.

![U.S. fit with bootstrap parameter distributions, overlapping components and residuals.](python/docs/images/sw23-python/model_fit.png)

*Rank 1 in the Python example.* Four components were active during calibration. The top panels show the bootstrap distributions for growth, initial capacity and size decline. Read the residuals alongside the identifiability and activation reports in the run archive.

<details>
<summary>Run the MATLAB drivers individually</summary>

Use these commands instead of the wrapper if you need each intermediate result.

```matlab
area = 52;
origin = '05-11-2020';
horizon = 30;
weightType = 1;
fit = Run_SW_subepidemicFramework(area, origin);
assert(fit.success, 'Fit failed. Check fit.reason.');
plotRankings_SW_subepidemicFramework(area, origin);
plotFit_SW_subepidemicFramework(area, origin);
[~,~,~,scores,~,~,~,issue] = plotForecast_SW_subepidemicFramework(area, origin, horizon, weightType);
assert(strcmp(fit.runId, issue.fitRunId))
```

</details>

### 3. Read the forecast

The forecast plot shows predicted incidence, its 95% prediction interval and the later observations. To compare models over the **full 30 days**, display the rows for the requested horizon.

```matlab
names = {'Model','Horizon','MAE','MSE','Coverage95Pct','WIS','RelativeWIS'};
disp(array2table(E.fullHorizon, 'VariableNames', names))
```

Model `0` is the flat baseline, model `1` is the best AICc-ranked refit, and model `102` is the ensemble of the first two ranks. A relative weighted interval score (WIS) below 1 means the model beat the baseline over those 30 observations. MAE and MSE are the mean absolute and mean squared errors.

**Check your dates and column selection.** The final seven daily increments in the May 11 snapshot total 166,615 cases in column 52. The flat baseline therefore predicts **23,802.14 cases per day**. Against the 30 observations from May 12 through June 10 in the verification file, its MAE is **2,956.69 cases per day**. These two values can be checked directly from the data, independently of the optimizer and bootstrap. To see *when* a ranked forecast missed, compare `data`, `median`, `LB` and `UB` after May 11 in its [dated trajectory file](#output-files).

![Four ranked forecasts from the SW-23 Python run, with observed counts and 95% prediction intervals.](python/docs/images/sw23-python/ensembles.png)

*Individual forecasts.* Black circles show calibration data. Red circles show the subsequent daily counts. The gray bands show 95% prediction intervals. The separate [ensemble forecasts](python/docs/images/sw23-python/ensemble_forecasts.png) combine two, three or four ranks with Akaike weights.

### Why allow 12 components?

In a matched run with a limit of six, the first three ranked models reached the limit. At the fitted parameters, rank 1 would have activated a seventh component about 27 days before the end of calibration. In all 300 simulations for that rank, another component started as soon as the limit was lifted for forecasting. Rank 1 received 99.79% of the four-model ensemble weight. A high weight can therefore carry a calibration constraint into the forecast.

With a limit of 12, the selected fits had four, eight, four and twelve active components. The check found no delayed activation at their fitted parameters. The extra capacity allows the threshold to determine how many components enter calibration. Use the same diagnostic for each new dataset.

![Matched four-model ensemble forecasts under the two component limits.](python/docs/images/sw23-python/component_limits.png)

| Forecast | MAE, cases/day | Weighted interval score (WIS) | WIS / baseline | Days inside 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Seven-day mean baseline | 2,956.69 | 3,463.47 | 1.00 | 30/30 |
| Four-model ensemble, limit 6 | 14,669.54 | 13,400.36 | 3.87 | 3/30 |
| Four-model ensemble, limit 12 | 2,086.83 | 1,318.37 | 0.38 | 29/30 |

Lower MAE and WIS indicate better forecasts on these targets. **The limit still affected some simulations.** With a limit of 12, a new component started immediately after the cutoff in 195 of 300 draws for rank 4, which carried 16.1% of the ensemble weight. Ranks 1–3 had no immediate activations. Check both the fitted parameters and the [activation counts and weights](python/docs/images/sw23-python/component_limit_activations.csv).

Both runs used the same revised data, seed, search budgets, count noise, horizon and weighting rule. The six-component run isolates the effect of the limit. The former Gaussian default used a different noise model. This comparison covers a single forecast origin. Use [rolling evaluation](#evaluate-forecasts-across-dates) before drawing conclusions about comparative skill. [Scores for all models](python/docs/images/sw23-python/component_limit_scores.csv) · [Dated predictions](python/docs/images/sw23-python/component_limit_targets.csv) · [Reproduction instructions](python/docs/images/sw23-python/README.md)

### Bundled examples

Use `runSpatialWaveExample('sars','check')` for a data and settings check. Omit `'check'` to fit and score the example. Named alternatives have separate working folders and leave the active options files in place. The [preset guide][presets] lists the files and aliases.

| Name | Series | Calibration observations used | Horizon | Fit and noise |
| --- | --- | ---: | --- | --- |
| `usa` | U.S. COVID-19, active defaults | 75 | 30 days | Smoothed least squares, Pearson dispersion, limit 12 |
| `usa6` | Same U.S. data | 75 | 30 days | Matched sensitivity run, limit 6 |
| `tutorial` | Same U.S. data | 75 | 30 days | Smaller search, limit 3 and power-law decline |
| `sars` | Singapore SARS | 56 | 14 days | Poisson likelihood on incident counts |
| `fmd` | England foot-and-mouth disease | 58 | 14 days | Negative binomial likelihood with quadratic variance |
| `mpox` | U.S. weekly mpox, column 1 | 28 | 4 weeks | Least squares, Pearson dispersion |
| `mpx` | U.S. weekly mpox, column 7 | 24 of 29 | 4 weeks | Same noise rule, five leading zeros removed |
| `yearly` | Synthetic calendar example | 28 | 4 annual steps | Weekly counts relabeled to test annual dates |

**Other features to try.** To explore day-of-week reporting, set `smoothfactor1 = 1` in [options.m][options] and `U.weekdayAdjustment = true` in [options_fit_settings_sw.m][overrides] for the daily U.S. example, then refit. Compare forecast scores using the same target dates. Restore the shipped values before running the other examples. The smoothed and weekday-adjusted fits use different responses, so comparing their AICc values is inappropriate.

To compare ensemble rules on the **same U.S. fit**, run the following from the MATLAB code directory after the active example. Each forecast gets a separate archive. Equal weights use −1, Akaike weights use 1, inverse calibration WIS uses 2 and softmax calibration WIS uses 3. These runs keep the test outcomes out of the weights.

```matlab
for rule = [-1 1 2 3]
    [~,~,~,S,~,~,~,issue] = plotForecast_SW_subepidemicFramework(52,'05-11-2020',30,rule);
    disp([rule, S(S(:,1)==104 & S(:,2)==30,[3 5 6 7])])  % rule, MAE, coverage, WIS, relative WIS
    disp(issue.forecast)
end
```

<a id="input-data"></a>

## Use your own data

1. **Prepare one numeric text matrix.** Put a whitespace-delimited `.txt` file in `input/`, with one observation interval per row and one region or group per column. The loader expects numeric observations only. Keep dates, column labels and other metadata separately. Set `outbreakx` to the one-based index of the column to fit.
2. **Specify the time axis in `options.m`.** Set `datevecfirst1` to the date of row 1 and `DT` to `1` (daily), `7` (weekly) or `365` (yearly). Set `caddate1` to the date of the last calibration observation, using `mm-dd-yyyy`. The runner reads the entire file, so its **last row** must actually correspond to that date.
3. **Match the filename to the data type.** Set `caddisease`, `datatype` and `cadregion` to the strings used in the filename. Set `cumulative1` using the table below.
4. **Set the forecast horizon and verification data.** In [options_forecast.m][forecast-options], `forecastingperiod` counts observation intervals. For example, `4` means four weeks for weekly observations. For retrospective scoring, set `getperformance = 1` and point `datevecend1` in `options.m` to a later snapshot covering the entire horizon, with the same first date, frequency and column order. To skip verification, use `getperformance = 0` and the default Akaike weights.

| Input | Setting | Filename pattern |
| --- | --- | --- |
| New counts per interval | `cumulative1 = 0` | `<frequency>-<disease>-<datatype>-<region>-<mm-dd-yyyy>.txt` |
| Cumulative counts | `cumulative1 = 1` | `cumulative-<frequency>-<disease>-<datatype>-<region>-<mm-dd-yyyy>.txt` |

For the quick start, the two files are `cumulative-daily-coronavirus-cases-USA-05-11-2020.txt` (calibration) and `cumulative-daily-coronavirus-cases-USA-05-31-2021.txt` (verification). To adapt the workflow, edit the assignments in the active configuration functions. Each entry point reads those files again.

**Annual data.** Every forecast origin must match the month and day of row 1. For February 29, use February 28 in common years and February 29 in leap years. A verification snapshot can be published later, but it cannot contain observations from the future. The synthetic yearly preset uses July 20. If you copied the previous preset to `options.m`, update the dates and the matching input filename.

**Check the incidence that will be fitted.** Cumulative input `y` becomes `[y(1); diff(y)]`. A cumulative series that starts mid-outbreak can therefore contribute its entire pre-existing total as the first observation. Supply interval counts when that baseline can be separated. Reconcile downward reporting corrections and missing intervals before fitting. Count likelihoods describe nonnegative integer counts. The raw-count path rejects negative values and warns about fractional observations.

The runner requires at least one positive observation in the selected window. It retains the most recent `calibrationperiod1` observations and drops leading zeros in that window. It skips series with fewer than eight remaining observations. A candidate also needs more than $k+1$ observations for a finite AICc, where $k$ is its parameter count.

<a id="configuration"></a>

## Model and settings

With the generalized-logistic growth function (`flag1 = 1`), the cumulative size $C_j$ of active sub-epidemic $j$ follows

```math
\frac{dC_j}{dt}=r C_j^p\left(1-\frac{C_j}{K_j}\right).
```

The components share the growth coefficient $r$ and early-growth exponent $p$. The first component has carrying capacity $K_0$. Later capacities follow $K_j=K_0\exp[-q(j-1)]$ (exponential) or $K_j=K_0 j^{-q}$ (power law). At $q=0$ their capacities are equal. With threshold-triggered onset, the next component begins growing when its predecessor reaches the fitted onset threshold. A model can therefore produce a higher aggregate peak when components overlap even if each successive component has a smaller capacity. [Model equations][ode] · [Simulation and activation][simulator]

| Active file | Settings to change |
| --- | --- |
| [options.m][options] | Dataset and dates, smoothing, calibration window, growth model, decline family, estimation method, search start points, bootstrap size and number of ranked models |
| [options_forecast.m][forecast-options] | Horizon, ensemble weights, scoring and retention of intermediate forecast files |
| [options_fit_settings_sw.m][overrides] | Overrides for fitting and reporting. The examples enable threshold PNGs and rolling model-error intervals. Weekday adjustment is off. MATLAB checks parallel toolbox availability. Inspect the effective settings with `spatialWaveFitSettings()`. |
| [options_Rt_sw.m][rt-options] | Generation-interval distribution, mean, variance and minimum coverage for the reproduction-number calculation |

**Candidate models.** Choose one growth function with `flag1` — `0` generalized growth, `1` generalized logistic, `2` generalized Richards, `3` logistic, `4` Richards or `5` Gompertz. Generalized growth has no carrying-capacity term. Set `onset_fixed = 0` for threshold-triggered onset or `1` for simultaneous onset. Use `typedecline2 = [1]`, `[2]` or `[1 2]` for exponential decline, power-law decline or both. The number of components active during calibration can be smaller than `npatches_fixed`. Eligible wave models can activate up to ten additional components in the forecast.

**Growth bounds.** For generalized growth, generalized logistic and generalized Richards (flags 0–2), the default lower limit on `r` is 0.0001. The upper limit is the larger of 50 times the largest absolute count among the first two observations and 10 times the peak absolute count (at least one). Logistic and Gompertz use `rRateBounds`, by default `[0.001 10]` per time step. Richards uses the lower rate limit and the count-based upper limit. [Search space][search-space]

For flags 1–5, the lower limit on the first capacity is `IC + 1e-6 × max(1, IC)`. The one-component candidate uses its full initial state. The joint wave search uses the smallest first-component seed among the wave candidates, accounting for any weekday adjustment and synchronous splitting. The default upper limit is `min(1e9, 1000 × max(1, sum(abs(y))))`. Every active capacity must exceed its component’s seed. Generalized growth ignores capacity. To use the SW-17 nominal limits, set `U.legacyBounds = true` in the advanced settings. Custom bounds and legacy limits remain subject to feasibility. [Earlier rate comparison][r-bounds-validation]

**Fitting and observation error.** `method1` selects the objective. `dist1` controls how observation-level variation is simulated. The toolbox resolves permitted combinations before fitting. [Error-structure rules][errors]

| `method1` | Objective | Effective `dist1` |
| --- | --- | --- |
| `0` | Least squares | Choose `0` normal, `1` Poisson or `2` negative binomial with an empirical variance-to-mean factor |
| `2` | Pearson chi-squared | Set `1` (Poisson). The toolbox stops with `SpatialWave:InvalidSettings` for `0` or `2`, because nothing sets the noise scale of the bootstrap for those two |
| `1` | Poisson likelihood | `1` |
| `3`, `4` or `5` | Negative-binomial likelihood with variance $\mu+\alpha\mu$, $\mu+\alpha\mu^2$ or $\mu+\alpha\mu^d$, respectively | Matches `method1` |
| `6` | Absolute deviations | `6` Laplace by default, or `1` Poisson when explicitly selected |

With the shipped settings, Poisson and negative-binomial objectives use raw counts. Least squares and absolute deviations use a moving average when `smoothfactor1 > 1`. With absolute deviations, the noise choice affects the simulated observations and leaves the Laplace AICc formula unchanged. Smoothing reduces day-to-day residual variation and can produce narrow prediction intervals when evaluated against reported counts. For an unsmoothed fit, set `smoothfactor1 = 1`. Optional weekday adjustment for daily data estimates reporting factors from the calibration window. It needs at least 21 observations and sufficient data for each weekday. Keep smoothing off when using it, and compare its performance on held-out observations. The AICc calculation omits the weekday factors from its parameter count. [Fitted-series rules][fit-series] · [Advanced settings][settings]

**Rankings and ensembles.** The runner screens candidates, refits the selected models, then recomputes the ranking score for each accepted refit. The resulting rank 1 has the lowest score among those refits. Ensemble($k$) combines the first $k$ ranks as a weighted mixture: it pools every trajectory of every member, and each trajectory carries its member's weight divided by that member's number of trajectories. The ensemble's median, intervals, quantiles and scores are weighted quantiles. No trajectories are drawn at random, so an ensemble depends on the random seed only through its members. The shipped `weight_type1 = 1` uses normalized Akaike weights for likelihood fits, proportional to $\exp[-(\mathrm{AICc}_i-\mathrm{AICc}_{\min})/2]$. The forecast and rolling drivers accept numeric codes or rule names. Use `equal` (−1), `akaike` (1, with 0 as a legacy alias), `inverse_calibration_wis` (2), or `softmax_calibration_wis` (3). For selected members with calibration scores `s`, code 2 normalizes `1/s` and code 3 normalizes `exp(-s/median(s))`. Both require one finite, strictly positive calibration WIS per member. Each origin uses its own calibration window. Each `ensemble-weights*.csv` lists the member, weight code, rule, normalized weight, ranking score, and calibration WIS. An unavailable calibration score is recorded as NaN for rules that use other inputs. Earlier single- and rolling-origin code-3 runs used inverse calibration WIS. Use code 2 to reproduce those weights. The ensemble figure has one panel per ensemble, three per row. Evaluate forecast skill at later dates. [Weight calculation][weights] · [Weighted quantile][weighted-quantile]

**Reading the ranking CSV.** For likelihood fits, use `AICc-topRanked-*.csv`. The `neg2_log_likelihood` and `complexity_penalty` columns sum to AICc. The penalty is 2k + 2k(k+1)/(n_eff−k−1).

For `method1 = 2`, use `penalized_pearson_chi2-topRanked-*.csv`. The score is `twice_adjusted_pearson_chi2` plus the same penalty. Compare it only among Pearson candidates fitted to the same observations. The `relative_score_support` column is exp[−(score−minimum score)/2]. Ensemble codes 0 and 1 normalize this support and record the rule as `exponential_pearson_score`. The numeric codes and legacy MAT fields such as `AICc` retain their earlier meanings for existing scripts. New fit records identify the score in `ranking_criterion` and `ranking_score`. A zero in `pearson_denominators_valid` flags a curve with nonpositive fitted values on the scoring scale. Its Pearson score and any weights based on it are unreliable.

<a id="evaluating-forecasts-over-many-dates"></a>

### Adaptive onset thresholds

Both languages use the adaptive search introduced in SW-22. In MATLAB, edit the existing assignments in [options_fit_settings_sw.m][overrides]. In Python, pass a `fit_settings` dictionary to the runner.

| Setting | Default | What it controls |
| --- | ---: | --- |
| `numstartpoints` in the example options | 20 | Random starts for the first grid search. A fit without a previous solution gets three times this budget. |
| `adaptiveMultiStart` | true | Repeat selected candidates with fresh starts, then independently verify the winner. |
| `enhancedStarts` | 60 | New Latin hypercube points per extra fit, plus the standard initial guess. Duplicate starts are removed. |
| `adaptiveThreshold` | true | Refine the local minima of asynchronous waves after the additional searches. |
| `refineMaxMinima` | 3 | Maximum number of minima refined per component limit and decline family. |
| `refineMaxRounds` | 10 | Maximum rounds of midpoint probes per minimum. |

The additional searches cover threshold zero, the first retained positive threshold, the added low thresholds, each local minimum and candidates within six AICc units of the best grid fit. Method 2 uses penalized Pearson scores and omits the six-unit rule. Each trial keeps the configured component limit and decline family. A fit with two active components under a limit of six is eligible. Only a better valid score replaces an existing fit.

**Checking the winner.** The last row of `multiStartDiagnostics` in the ABC file records a fresh search at the final threshold. A zero in the `stable` column triggers `SpatialWave:UnstableOptimization`. Review the two scores, onset times, counts and limit diagnostics before interpreting the inferred wave. The best valid fit is kept. Agreement at a single threshold does not establish that the overall optimum is unique or will forecast well.

To run the original grid, set both `adaptiveMultiStart` and `adaptiveThreshold` to false. Keep the calibration period and seed fixed for comparisons and use separate output folders. The example settings export a sensitivity PNG whenever the fit has a refinement profile. Set `plotThresholdSensitivity` to false to skip the PNG.

The default `U.checkPatchLimit = true` checks whether another component would have started before the calibration cutoff. A warning suggests comparing a larger component limit. See the [guide and reproducible U.S. example](docs/adaptive-threshold.md) for both languages, including how to interpret the activation times and the conditional bootstrap.

## Evaluate forecasts across dates

A rolling-origin evaluation repeats the fit and forecast at several historical cutoffs. For example, these three bundled snapshots give forecasts two weeks apart, each scored against the following 30 days. In `options_forecast.m`, set `getperformance = 1`.

```matlab
origins = {'04-27-2020','05-11-2020','05-25-2020'};
R = spatialWaveRollingForecast(origins, 30, 52, 1, 'quiet', true);
disp(R.status)      % Column labels in R.statusColumns
disp(R.summary)     % Column labels in R.summaryColumns
```

The by-horizon score CSV records the effective averaging window in `baseline_window`. The baseline predicts the recent mean at every horizon (last seven observations for daily data, last observation for weekly or yearly data). Its intervals use historical errors of the same rule within the calibration series. Scores **over $h$** average the first $h$ forecast steps. The rolling summary also reports WIS and coverage **at step $h$** across origins. For example, a forecast may be accurate in week one and miss a turn in week two. The score over 14 days will average those periods together.

**Missing verification outcomes.** If lead 2 is missing and lead 3 is observed, the origin still contributes to WIS and 95% coverage at lead 3. Scores through lead 3 require all three observations. This applies to missing values within the verification series. The driver still skips origins that extend beyond the end of the file.

`R.scores` and its CSV append `WIS_at_lead` and `coverage95_pct_at_lead`. The first eight columns of `R.scores` retain their order. In `R.summary`, `dates` counts origins with MAE through the given lead. Columns 14–16 give the separate counts for WIS at that lead (`dates_WIS_at_lead`), WIS paired with a baseline on the same dates (`dates_WIS_relative_at_lead`), and coverage at that lead (`dates_coverage95_at_lead`). A row can have `dates = 0` and valid scores at that lead.

The summary function still accepts legacy eight-column matrices and returns 13 columns for them. Those matrices cannot recover individual scores after a gap. Rerun rolling evaluation with unchanged data and settings to regenerate the scores using eligible saved fits.

| Rolling WIS comparison | Interpretation |
| --- | --- |
| Ratio of means | Mean model WIS divided by mean baseline WIS on paired origins. Below 1 favors the model. |
| Typical ratio | Geometric mean of the origin-specific ratios for positive scores. Below 1 favors the model. |
| Share better | Fraction of paired origins won by the model, counting ties as one-half. Above 0.5 favors the model. |

Inspect `R.byDate` for differences across origins and `R.status` and `R.notes` for skipped dates or warnings. Overlapping horizons share target observations, so the three example dates illustrate the workflow and give limited evidence about comparative skill.

**Data vintages and saved fits.** The rolling driver uses an existing, correctly sized snapshot for each origin. If one is missing, it writes the prefix of the later verification file to `input/`. Such a reconstruction can include revisions made after the origin. Use archived snapshots to evaluate forecasts with counts available at the time. The bundled 2020 U.S. snapshots, including the three origins above, were built this way from the May 31, 2021 file, so they carry later revisions. [Input data][input-readme] When correcting history, update the affected origin files. An archived origin remains authoritative even when the latest file contains different historical counts.

**SW-21 fit reuse.** For each origin, the [rolling driver][rolling] compares the actual calibration inputs, including the preceding cumulative count when differencing, and the settings that affect the fit. It checks the ABC screen, every rank and the `FinalFit` record against the same run. A missing, damaged or mixed set triggers a new fit. A change only to later verification outcomes reuses the fit and updates the scores.

The runner invalidates the previous completion record before a new attempt and writes `FinalFit` last. A skipped refit records a reason in the rolling results and contributes zero score rows. Inspect `R.status` and `R.notes` when comparing the number of scored dates. Keep all files from the same run together. To force a new fit, use `'refit', true` in MATLAB or `refit=True` in Python.

**Intervals adjusted for earlier forecast errors.** The shipped override enables `modelErrorIntervals` for rolling evaluation. Alongside the original scores, `R.adjustedScores` and `R.adjustedSummary` show the effect of widening model intervals using past forecast errors whose target dates have already passed by the new origin. The adjustment preserves the median. With fewer than ten eligible errors at the default settings, it reports a scale factor of one. Compare coverage and WIS together because an interval can gain coverage simply by becoming wider. [Interval adjustment][model-error]

## Parameter identifiability

Each ranked fit reports how precisely its continuous parameters are estimated within the chosen model and search bounds. The forecast function exports one row per parameter and rank in `identifiability-*.csv`. The bootstrap holds the selected onset threshold and decline family fixed across refits.

### What the calibration window tells you about decline

The report checks the accepted cumulative component curves before classifying the precision of $q$. A component contributes if a post-initial increment exceeds $10^{-8}$ times the larger of one and its maximum absolute cumulative value. The count excludes dormant seeds and a component that first activates at the final time. It can be smaller than both the configured cap and the activation count. This is a targeted check of the decline equations. A general structural identifiability proof would require a separate analysis.

| Calibration support | `q_status` | Interpretation of `family_status` |
| --- | --- | --- |
| Generalized growth or a model configured for a single component | `not applicable` | There is no decline effect to estimate. |
| Fewer than two contributing components in a wave model | `uninformed` | The observed window cannot inform decline. A future wave can still depend on the simulator value of $q$. |
| Two contributors | `conditional` | `equivalent` means the other family can reproduce both capacities with its matched exponent. `bounds restricted` means that exponent is outside the specified search interval. |
| Three or more contributors | `conditional` | `assess` calls for comparing the families. When $q=0$ they remain equivalent for every component. |
| Insufficient or inconsistent fit information | `unknown` | Check the input curves. A flat component after a clear earlier activation could be at equilibrium. |

Only a conditional $q$ gets a precision verdict. When the report suppresses $q$, its row retains the reason and its estimates and precision fields are NaN. It drops out of the practical parameter counts and trade-offs. The stored simulator inputs, likelihood, AICc parameter count, ranks and forecasts are unchanged.

Both MATLAB and Python write numeric values in `identifiability-*.csv` with up to 10 significant digits (`%.10g`). Use the saved MAT file for full precision.

Each row in the forecast identifiability CSV includes `n_contributing`, `decline_family` (1 exponential, 2 power law), `q_status`, `family_status`, `rho`, `rho_lower`, `rho_upper`, `matched_q` and `match_in_bounds`. The ratio $\rho=K_2/K_1$ is $\exp(-q)$ for the exponential family and $2^{-q}$ for the power law. It describes carrying capacities, even when the second component has only partially developed. The conditional 95% interval transforms the upper and lower bootstrap limits for $q$ in reverse order. It excludes uncertainty in selecting the threshold and family.

For example, $q_{\mathrm{exp}}=0.3$ and $q_{\mathrm{power}}=0.3/\log(2)$ give the same $\rho\approx0.741$. The match holds the threshold and remaining parameters fixed. It does not require both models to appear in the ranking. The helper uses the supplied shared bounds, or an unrestricted mathematical comparison when they are omitted. No preference between the families follows from a narrow interval for $q$.

A fresh fit stores the diagnostic under `bootstrapDiagnostics.identifiability.structural`. To update a report from a saved SW-15 rank file, use the usual fit or forecast plotting command, or load one file directly.

```matlab
S = load(rankFile);  % path to a modifiedLogisticPatch-...-rank-k.mat file
pii = spatialWaveSavedIdentifiability(S.Phatss, S.P0, S.bootstrapDiagnostics, ...
    S.fitResult.patchCap, S.fitResult);
disp(pii.structural)
spatialWavePrintPII(pii)
```

For a check without bootstrap intervals, call `spatialWaveStructuralDiagnostics(S.fitResult, S.bootstrapDiagnostics.searchLB, S.bootstrapDiagnostics.searchUB)`. Standalone calls without a fit or a saved structural report retain the legacy precision analysis.

### Reading the precision report

| Read this field | What it tells you |
| --- | --- |
| `CI_LB`, `CI_UB`, `PII` | The 95% bootstrap interval and its log-width, $\log_{10}(\mathrm{CI}_{UB}/\mathrm{CI}_{LB})$. A PII of 1 means a tenfold span. The log-width is defined for a positive lower interval limit. |
| `PII_rangeFrac`, `PII_ratio` | How much of the allowed search range the interval occupies. The default headline scale uses log-width for a positive lower search bound and range fraction for a zero lower bound. |
| `fracLB`, `fracUB`, `MCSE_PII` | Fractions of refits near each search bound and Monte Carlo standard error of the log-width. |
| `verdict`, `most_correlated_with`, `rank_correlation` | The practical-identifiability classification and the strongest pairwise association across refits. The printed report flags trade-offs at absolute rank correlation of at least 0.9 by default. |

For example, a strong $r$–$p$ trade-off means that different growth coefficients and exponents produced similar fitted curves. Read each interval alongside the correlations and the number of unresolved bootstrap refits. The code can retain a valid optimizer endpoint from an unresolved refit, marked in `bootstrapDiagnostics.usedFallback`. These diagnostics describe practical identifiability under the selected data, bounds and bootstrap assumptions. [Identifiability calculations][pii]

## Effective reproduction number

Set the generation interval in [options_Rt_sw.m][rt-options] before interpreting $R_t$. Choose gamma, exponential or fixed and express the mean in observation intervals (days for daily data, weeks for weekly data). The gamma option takes a **variance** in squared observation intervals. The supplied values are illustrative.

```matlab
edit options_Rt_sw
summary = plotReproductionNumber_SW(52, '05-11-2020', 30);
```

The function uses the renewal equation to estimate $R_t$ from the model incidence curve, excluding reporting-day effects. It reads the saved rank files and repeats the calculation over the bootstrap refits. Early estimates are blank until the available incidence history covers the specified fraction of the generation-interval distribution (99% by default). The 95% interval reflects fitted-parameter uncertainty conditional on the selected model and generation interval. The magnitude and timing of a crossing of 1 can depend on the generation interval, especially near a turning point. [Reproduction-number calculation][rt]

![Archived SW-15 reproduction number across calibration and forecast periods for four ranked models, with bootstrap intervals and a reference line at one.](docs/images/reproductionnumber.png)

*Historical SW-15 illustration with a placeholder generation interval.* The vertical dashed line marks the last calibration observation. To its right, each curve shows the model’s projected $R_t$. The solid red line is the bootstrap median and the dashed red lines give the 95% interval. The horizontal dotted line marks $R_t=1$.

<a id="outputs"></a>

## Output files

The trajectory CSV records the value used for MAE, MSE and RMSE in `point_forecast`. For ranked models and ensembles it equals `predictive_median`, the issued 0.50 quantile after observation noise, floored at zero. Ensembles use the weighted quantile of the pooled predictive draws. The flag `point_score_uses_model_median` is 0. The file retains `model_median` before observation noise and appends `predictive_mean`, the mean of the nonnegative predictive draws with ensemble weights where applicable.

To reproduce MAE or MSE through lead *h*, average absolute or squared differences between `data` and `point_forecast` over forecast rows 1 through *h*. A missing observation makes cumulative coverage unavailable for any horizon that includes it. Later observed leads still have individual scores.

For least squares with empirical negative binomial noise (`method1=0`, `dist1=2`), the default `dispersionMethod='pearson'` compares raw incidence with each accepted fit on the observation scale. It excludes the fixed initial count and fitted means below 0.5, and divides the Pearson sum by the number of usable observations minus the free curve parameter count. An undefined estimate or one at most 1 selects Poisson noise. The rank file stores the estimate and effective factor in `bootstrapDiagnostics.dispersion`. To reproduce the previous seven-observation calculation, set `U.dispersionMethod = 'legacy'` in `options_fit_settings_sw.m` and refit. Forecasts reuse the saved factor.

For cross-toolbox MAE and MSE, use the [issued-median benchmark](docs/point-benchmark/README.md). It scores all supplied forecast files on the same held-out observations and reports the number of shared targets.

In the single-origin score table, `WIS_at_lead` scores the target at lead *h*. `WIS_through_lead` averages target scores from lead 1 through *h* for the same model and origin. Both use the 23 issued quantiles, including the median, after negative quantiles are set to zero. The table also reports absolute and squared error and 95% interval coverage for each target alongside their running means. Coverage is expressed as a percentage in the explicitly labeled columns.

Run the median regression with `testPointForecastMedians` in the MATLAB code directory. Run the WIS regression with `testIssuedWIS` in the MATLAB code directory or `python -m pytest tests/test_issued_wis.py` in the Python directory.

The toolbox writes to `output/`. SW-9 result tables and rolling logs now include the number of sub-epidemics allowed during fitting, the smoothing span and the requested calibration-window length. For the shipped example the tag is `npatchesfixed-12-smoothing-7-calibrationperiod-90-`. The `90` records the configured window even though only 75 observations were available. In the rest of the filename, `typedecline-3` denotes a search over both decline families because the writer records the sum of `[1 2]`. [Filename construction][output-tag]

For example, after the quick start the first-ranked trajectory can be read as follows.

```matlab
tag = spatialWaveOutputTag(12, 7, 90);
suffix = 'onsetfixed-0-typedecline-3-flag1-1-method-0-dist-2-horizon-30-daily-coronavirus-cases-USA-area-52-05-11-2020.csv';
trajectory = readtable(fullfile('output', ['ranked(1)-' tag suffix]));
disp(trajectory(76:78, {'year','month','day','data','median','LB','UB'}))
```

Rows 76–78 are the first three forecast days in this example. To check another configuration, call `options();` followed by `spatialWaveOutputTag()` to see its tag. Flat filenames can repeat across runs. Use the archives for comparisons.

**Experiment archives.** The fit driver returns `archiveDir` for each area. Its directory `output/runs/<fitRunId>/fit/` contains the screen, accepted rank files, final ranking and available threshold diagnostics. Each forecast, fit report, ranking or reproduction-number report has a separate directory under the same run ID. A rolling evaluation returns `R.archiveDir` under `output/runs/rolling-*/`. The score paths in `R` point to that directory, which also retains any quiet logs. Its manifest lists each date, status and forecast directory. Only use folders with a completed `manifest.json`. Archives retain copies of results, so allow space for repeated experiments. Use separate working directories for simultaneous writers.

**Current exports.** The files directly under `output/` serve existing scripts. For one internally consistent set, use the filenames listed in the chosen manifest. The WIS in `performance-calibration-topRanked-*.csv` summarizes the bootstrap fit. The `calibration_wis` column of `ensemble-weights*.csv` uses predictive draws for the ensemble rules. With scoring disabled, the forecast moves matching older score copies to `output/runs/superseded-*/` and preserves the scored archives.

| To find… | Open in `output/` |
| --- | --- |
| Final ranking and matching fit files for plotting | `FinalFit-original-*.mat` and `modifiedLogisticPatch-original-*-rank-*.mat`. The `ABC-original-*.mat` file contains the earlier candidate search. |
| Threshold search and sensitivity | The ABC file stores `coarseRMSES`, `coarsePS`, `multiStartDiagnostics`, `multiStartDiagnosticsColumns`, `RMSES` and `PS`. A nonempty adaptive search writes `*-refinementProfile.csv`, `*-refinementSummary.csv` and optionally `*-thresholdSensitivity.png`. |
| First new activation in each forecast draw | `firstActivation-ranked(k)-*.csv` for each rank. The calibration check is in the ranked MAT file under `fitResult.patchDiagnostic`. |
| Ranking score, parameters and calibration performance | `AICc-topRanked-*.csv` or `penalized_pearson_chi2-topRanked-*.csv`, `parameters-topRanked-*.csv`, `performance-calibration-*.csv` |
| Monte Carlo standard errors and interval widths of the parameters | `MCSES-topRanked-*.csv` (standard deviation of the bootstrap estimates divided by the square root of their number) and `SCIs-topRanked-*.csv` (log10 of the ratio of the upper to the lower 95% bound). `plotFit_SW_subepidemicFramework` writes both with `parameters-topRanked-*.csv`, one row per ranked model. |
| Dated forecasts and 95% prediction intervals | `ranked(k)-*.csv` and `Ensemble(k)-*.csv` for the chosen rank or ensemble size. These include calibration and forecast rows. Scored and prospective forecasts use the same target keys. Daily and weekly observations use year, month and day. Annual observations use year. |
| Predictive distributions and doubling times | `quantile-*.csv`, `doublingTimes-*.csv`. Quantile CSVs contain 23 predictive quantiles from 0.01 to 0.99, followed by the same calendar keys as the trajectory. Calibration rows come first. In the quick start, forecast rows are 76–105. `Forecast-*.mat` retains intermediate draws when `deletetempfiles = 0`. |
| Scores against later observations | `performance-forecasting-byHorizon-*.csv` for baseline, ranked models and ensembles. The top-ranked and ensemble performance CSVs summarize the full horizon. |
| Performance across origins | `rolling-forecast-scores-*.csv`, `rolling-forecast-summary-*.csv`, and `rolling-forecast-scores-modelerror-*.csv` for adjusted scores when enabled. The rolling driver returns the actual paths as `R.scoresFile` and `R.summaryFile` for scored runs. With `'quiet', true`, see `rolling-log-*.txt` for each run. |
| Parameter uncertainty and effective reproduction number | `identifiability-*.csv`, `Rt-ranked(k)-*.csv` and `Rt-summary-*.csv` |

### Changes for existing users

**Version 2.3.1+sw23 (SW-23).** Refit once after upgrading. Reports check the saved screen, final ranking, ranks and available calibration observations. A change to calibration data requires a refit. Revised future targets alone only require rescoring. Unused parameters are excluded from optimization and uncertainty summaries even if you supplied custom bounds. The decline parameter remains eligible when the configured model can activate later patches.

**Version 2.3.1+sw22 (SW-21 and SW-22).** Refit once to create a complete record of the calibration inputs and all ranked files. Expect more fitting time with both adaptive settings on. Archived figures, rankings and one-component comparisons below refer to their stated revisions. The current adaptive search may select a different threshold or number of active components.

**Version 2.3.1+sw20 (SW-20).** Refit saved models and reissue forecasts. Empirical negative binomial noise now uses rank-specific Pearson dispersion. Point scores use the issued predictive median. The one-component comparison uses SubEpiPredict m11.

**Version 2.3.1+sw19 (SW-19).** Refit saved models. Single-component candidates start at the same growth guesses as SubEpiPredict m10, with the inactive decline parameter fixed at zero. A configured wave still allows decline when only its first component has activated. The search, bootstrap data, refit starts and forecast noise use separate streams for a fixed seed. Each replicate has its own draws. Only free parameters are perturbed. Run `testSpatialWaveReproducibility` from the MATLAB code folder. The SubEpiPredict m10 repository includes cross-toolbox checks for MATLAB, Octave and Python.

**Version 2.3.1+sw18 (SW-18).** Refits use the updated growth bounds. Each active component must start below its carrying capacity, including components activated during a forecast. For each component, a decrease of at most `1e-10 + 1e-8 × running peak` is treated as a numerical fluctuation and corrected to the peak. A larger drop invalidates the trajectory. Zero incidence is preserved. For Poisson, negative binomial and Pearson, a zero observation at zero mean contributes zero and a positive observation at zero mean invalidates the fit. Least squares and absolute deviations use the actual residual.

**Version 2.3.1 (SW-17).** Refit older results. MATLAB and Octave now calculate each threshold crossing from the growth equation independently of the output spacing. Python keeps its existing solver. Both versions guard against spurious activation when a component approaches its carrying capacity from below. They share the updated fit revision and [activation-time checks](docs/adaptive-threshold.md#interpretation-and-validation).

**Version 2.3.0 (SW-16).** Refit to compare grid and adaptive searches. Use separate output directories because both searches use the same filenames. Rolling forecasts check the fit revision, the search method and the active refinement settings before reusing a fit. The new [threshold diagnostics](docs/adaptive-threshold.md) also report whether the component limit delays activation.

**Version 2.2.1.** The MATLAB fitting script now uses `cumulative1` to interpret your data. Set it to `1` for cumulative counts or `0` for incidence. If MATLAB stopped with an `upper` error, rerun the interrupted fit with the updated script. Completed SW-15 fits remained compatible within that revision.

**Version 2.2.0.** The [decline diagnostics](#what-the-calibration-window-tells-you-about-decline) add nine fields at the end of the identifiability CSV. Scripts that select columns by position or expect a fixed width should use column names. You can regenerate the reports from existing SW-15 fits without running the optimizer again.

**SW-15.** Generalized growth activates each component when its predecessor reaches the threshold, independently of carrying capacity. A single decline family represents this kernel because it has no capacity or decline parameter. Negative-binomial methods 3–5 condition on the first count in fitting, bootstrap refitting and ranking. AICc counts the applicable free coordinates, the searched onset threshold for asynchronous multi-component fits, and any profiled Gaussian variance or Laplace scale. Fixed bounds remove a coordinate from the penalty. Refit earlier results before comparing scores or regenerating forecasts under SW-15. Run `testSW15` from the MATLAB code folder in MATLAB or GNU Octave. Run `python -m pytest tests/test_sw15.py` from the Python folder.

**SW-14.** Rerun the fit before regenerating forecasts, identifiability reports or reproduction-number intervals from previously smoothed fits. Each bootstrap replicate now goes through the original smoothing before parameter refitting. Forecasts of reported counts still include observation noise. Bootstrap intervals are conditional on the selected onset threshold, decline family and any fitted weekday factors. For models capped at one component, the decline parameter `q` is marked `not applicable` and excluded from estimated-parameter counts and trade-offs.

**Historical figures.** The original files in `docs/images/` and `python/docs/images/` remain available for the SW-15 comparisons. The [six-component threshold illustration](docs/adaptive-threshold.md#worked-example) documents the earlier refinement example. The new gallery has its own [SW-23 directory](python/docs/images/sw23-python/).

The Singapore SARS presets fit the 56 daily observations from February 25 through April 21, 2003. After fitting that origin, run `plotForecast_SW_subepidemicFramework(1,'04-21-2003',4,1)`. The next four observed counts are 2, 1, 1 and 1. A fit issued on May 5 uses all 70 observations and has no later observations available for scoring. Calibration and verification snapshots must agree with the calendar specified by the first row, frequency and last observation. Within a partially observed horizon, later target data and their scores stay missing. Doubling times use the first crossing of successive multiples of the starting cumulative count, with linear interpolation between observations. Run `testForecastRevisions` from the MATLAB code directory for the focused regression checks.


- **CSV imports.** Revision SW-9 adds the sub-epidemic cap, smoothing span and calibration-window length to result-table filenames ([source revision, November 22, 2026][revision]). Earlier output tables keep their old names. A broad pattern such as `ranked(1)-*.csv` can now match multiple settings and older files for the same origin. Use the new tag plus the dataset, origin and horizon when selecting a table. The existing MAT-file naming scheme carried forward, and so did the fitting revision (`SW-2`, until revision SW-12). A compatible saved fit can be used to regenerate tables by rerunning the corresponding plot or forecast command. [Output tag][output-tag] · [Fit revision][fit-revision]
- **Bounds of `r` for the logistic and Richards models.** Revision SW-11 gives these two models a rate interval for `r` (see [Model and settings](#model-and-settings)). With the earlier count-scaled interval, a calibration window that starts mid-epidemic had a lower bound far above any plausible rate (about 100 per day for a window that starts near 20,000 cases), and the fit returned a single component much smaller than the cases already observed. Fits with `flag1` 0, 1, 2 or 5 do not change. Revision SW-11 left the fitting revision at `SW-2` (it is `SW-12` now, see below); the rolling forecast fits a saved date again when the fit was saved before the setting `rBoundsByKernel` existed, unless that setting is switched off. Richards fits take longer than before, because the earlier ones stopped at the failed fit.
- **Option presets.** Use `runSpatialWaveExample` to select a preset and its horizon without replacing any source files. For an older installation with extra copies, `cleanup_leftover_files()` previews the proposed moves. See the [cleanup utility][cleanup] and [preset guide][presets].
- **Quantile helper.** The function declaration in `computeQuantiles.m` now matches its filename. For scripts that already have observation-scale draws, `[Qcal,Qforecast,levels] = computeQuantiles(data1,curvesforecasts2,horizon)` returns separate calibration and forecast matrices plus their quantile levels. Rows of the draws matrix run in time order, with one column per simulated trajectory. [Quantile helper][quantiles]
- **AICc (revision SW-12).** For likelihood fits, AICc includes the full likelihood of the calibration observations after the first and the complexity penalty. Cross-model comparisons require the same response, observation rows and initial-condition convention. Least squares uses the complete Gaussian log-likelihood (before: `n*log(SSE)`). The Poisson and negative-binomial values include the data term `sum(log(y!))` (before: twice the objective without it, a large negative number for large counts). The first point is not counted: the model starts at the first observation, so every fitted curve passes through it and it carries no information about the parameters. The sample size is `n - 1`, and the residual of that point, which is not zero when least squares is fitted to a moving average, is left out. A least-squares fit also counts the residual variance as one estimated parameter whatever `dist1` is (before: only for `dist1 = 0`). The fitted parameters of a candidate do not change. Its AICc does, and values from earlier revisions are not comparable with the new ones. Within one run the first two changes add the same constant to every candidate; the smaller sample size changes AICc differences slightly, so close rankings and Akaike weights can change, and a candidate needs one more observation to be fitted. The fitting revision is now `SW-12`: the rolling forecast fits again a date saved with `SW-2`. The reference figures in `docs/images/` were made again with this revision (2026-12-05): the four ranked models are the same, in the same order, with AICc 1217.06, 1219.08, 1220.62 and 1227.57 (before: 1343.27, 1345.32, 1346.88 and 1353.92). `getAICc.m`, `spatialWaveAICcAdjustment.m`, `get_nparams.m`.
- **Generalized Richards model (revision SW-13).** `flag1 = 2` is now `dC/dt = r C^p (1 − (C/K)^a)`, with the exponent `a` on `C/K`, as in GrowthPredict. With `p = 1` it is the Richards model (`flag1 = 4`) and with `a = 1` the generalized logistic model (`flag1 = 1`). Before, it was `r C^p (1 − C/K)^a`, a different curve for `a ≠ 1`: estimates of `a`, `r` and `K` from the two forms are not comparable, and the earlier form is no longer available. Fits with any other `flag1` do not change, so the reference figures (`flag1 = 1`) are the same. The fitting revision is now `SW-13`: the rolling forecast fits again a date saved with an earlier revision. `modifiedLogisticGrowthPatch.m`.

### Example figures

The [SW-23 Python gallery](python/docs/images/sw23-python/) includes the [fit](python/docs/images/sw23-python/model_fit.png), [ranked forecasts](python/docs/images/sw23-python/ensembles.png), [actual ensemble forecasts](python/docs/images/sw23-python/ensemble_forecasts.png) and [threshold sensitivity](python/docs/images/sw23-python/threshold_sensitivity.png). The filename `ensembles.png` is retained for figure 11 for compatibility. Figure 500 shows the actual ensembles.

![Local onset threshold diagnostic from the matched SW-23 U.S. fit.](python/docs/images/sw23-python/threshold_sensitivity.png)

*Local sensitivity.* The panels compare the ranking score, last onset and active component count for trials in one neighborhood of the selected threshold. They describe the search around one solution.

`runSpatialWaveExample` already writes a gallery inside the run directory. To regenerate a MATLAB gallery from the existing active fit without repeating optimization, use the command below. It verifies the fit settings and generates a fresh forecast issue with the current scoring settings. Omit the folder to write to `../docs/images/sw23-matlab/`.

```matlab
[files,issue,scores] = make_readme_figures(52,'05-11-2020',30,1,fullfile('output','figures'));
```

Use a fresh folder for each configuration. Generation-interval values are pathogen-specific. Only after setting [options_Rt_sw.m][rt-options], pass `true` as argument six to include the reproduction-number figure.

## One-subepidemic validation

**In the archived comparison, SubEpiPredict `m11` and SpatialWavePredict `SW-20` agreed exactly on all nine shared estimation and noise combinations.** Each comparison used the same 56 daily Singapore SARS observations through April 21, 2003, with 23 predictive quantiles for each of the next 14 days. The two toolboxes used matched settings and random streams within each run.

| Environment | Model | Refits per combination | Paired refits | Largest absolute score difference |
|---|---|---:|---:|---:|
| MATLAB, native `MultiStart` | Logistic | 10 | 90 | 0 |
| MATLAB, quick | Logistic | 3 | 27 | 0 |
| Octave 7.3.0, quick | Logistic | 3 | 27 | 0 |
| Python, public fit and forecast functions | Generalized logistic | 3 | 27 | 0 |

In native MATLAB, the maximum absolute difference was also zero for parameter estimates, objective values, AICc, bootstrap samples, refitted parameters, forecast trajectories and predictive quantiles. The fixed-parameter checks covered six growth laws, both onset modes and six shared objectives. SpatialWavePredict’s Pearson objective with Poisson noise (`method1=2`, `dist1=1`) passed a separate formula check and is excluded from the nine comparisons.

Both toolboxes also passed `testPointForecastMedians` for individual and weighted ensemble forecasts. The test recomputes MAE and MSE from the issued predictive median, checks the predictive mean and verifies that a missing observation leaves cumulative coverage undefined.

These results measure agreement between the toolboxes within each environment. Estimating interval calibration or forecast accuracy across outbreaks requires separate evaluation.

### Reproduce the comparison

Use complete copies of [SubEpiPredict](https://github.com/gchowell/SubEpiPredict-Toolbox) and [SpatialWavePredict](https://github.com/gchowell/SpatialWavePredict-Toolbox) at the revisions above. Start MATLAB in SubEpiPredict’s `ensemble n-subepidemic code v1.0` folder. At the prompt, select `simulateSpatialWave.m` in SpatialWavePredict’s `spatialWave_subepidemicFramework code` folder.

```matlab
R = check_spatial_wave('quick',3);
T = check_spatial_wave('native',10,R.spRoot,R.swRoot);
assert(strcmp(R.status,'PASS') && strcmp(T.status,'PASS'))
disp(array2table(T.summary,'VariableNames',T.columns))

cd(R.spRoot)
testPointForecastMedians
cd(R.swRoot)
testPointForecastMedians
cd(R.spRoot)
```

Quick mode uses Statistics and Machine Learning Toolbox. Native mode also requires Optimization Toolbox and Global Optimization Toolbox. For the [Python comparison](python/README.md#one-subepidemic-validation), use the same two repositories.

<a id="reproducibility-and-troubleshooting"></a>

## Troubleshooting and reproducibility

| Symptom | What to check |
| --- | --- |
| Input file missing or unexpected options | Run `pwd`, `which options -all` and `which options_forecast -all`. Check filename spelling, cumulative prefix, column index and four-digit year. |
| `SpatialWave:FinalFitResultsRequired`, rank mismatch or missing $R_t$ fit | Run the fit for the same area, origin and settings. Keep its final ranking with the rank files produced in that run. |
| `SpatialWave:PatchLimitBinding` | The calibration check detected an earlier crossing, or extra components started at the forecast cutoff in bootstrap curves. Compare with a fit allowing a larger `npatches_fixed`. |
| `SpatialWave:PatchDiagnosticFailed` | Inspect `fitResult.patchDiagnostic.message`. The accepted fit is retained and the effect of the limit is unknown. |
| `SpatialWave:SameCurveModels` | Two candidates produce the same calibration curve. Their forecasts can diverge when a previously unreached threshold is crossed. |
| `SpatialWave:BootstrapAtBound` or `SpatialWave:NotIdentified` | Inspect search bounds, interval widths, boundary-hit fractions and parameter trade-offs before interpreting an estimate. |
| A logistic or Richards fit differs from one made before revision SW-11 | The default interval for `r` changed for these two models. For the earlier nominal bounds, use `U.legacyBounds = true` and `U.rBoundsByKernel = false`. Capacity checks still apply. |
| A Richards or generalized Richards fit returns `a` close to 0 with a large `r` | The curve is approaching the limit `a → 0` (the Gompertz model when `p = 1`), where only the product of `r` and `a` is identified. Read the two estimates together, or fit the Gompertz model (`flag1 = 5`). |
| Forecast scoring stops or an origin is skipped | Check that the later file has observations through the last target date, and compare its start date, sampling interval and columns with the calibration file. For rolling runs inspect `R.notes`. |

For a reproducible analysis, retain the Git commit (`git rev-parse HEAD`), MATLAB and toolbox versions (`ver`), active option files, exact input snapshots, and the final ranking with its rank files. The fit and forecast drivers apply `rngSeed` internally (default `1`). To use a caller-controlled random stream, set `U.rngSeed = [];` in the advanced settings. Include the command, settings and complete error text when opening a [GitHub issue][issues].

## Python version

The folder [`python`](python) holds a Python port of the toolbox (NumPy, SciPy and Matplotlib; no MATLAB needed). The functions keep their MATLAB names and argument order, and the output files keep their names and layouts:

```python
import spatialwavepredict as sw

sw.Run_SW_subepidemicFramework(52, '05-11-2020')
scores = sw.plotForecast_SW_subepidemicFramework(52, '05-11-2020', 30, 1)[3]
```

Install from the repository root with `python -m pip install -e 'python[test]'`. Run the two new regression suites with `python -m pytest -q python/tests/test_rolling_safeguards.py python/tests/test_adaptive_multistart.py`. Run the complete suite with `python -m pytest -q python/tests`. The [Python README](python/README.md) includes a quick start and archived results for comparison.

## Citation

Cite the toolbox tutorial and report the release you used. The repository's [CITATION.cff](CITATION.cff) gives both, and GitHub shows it under **Cite this repository**. The tutorial and video cover the original workflow. The commands above correspond to the current repository layout.

- **Toolbox tutorial.** Chowell G, Tariq A, Dahal S, Bleichrodt A, Luo R, Hyman JM. SpatialWavePredict: a tutorial-based primer and toolbox for forecasting growth trajectories using the ensemble spatial wave sub-epidemic modeling framework. *BMC Medical Research Methodology*. 2024, 24, 131. [Article][tutorial] · [Video walkthrough][video]
- **Original framework.** Chowell G, Tariq A, Hyman JM. A novel sub-epidemic modeling framework for short-term forecasting epidemic waves. *BMC Medicine*. 2019, 17, 164. [Article][framework]
- **Forecasting application.** Chowell G, Rothenberg R, Roosa K, Tariq A, Hyman JM, Luo R. Sub-epidemic Model Forecasts During the First Wave of the COVID-19 Pandemic in the USA and European Hotspots. In *Mathematics of Public Health*. 2022, pp. 85–137. [Chapter][application]

## License

SpatialWavePredict is distributed under the GNU General Public License, version 3. [License terms](LICENSE)

[revision]: https://github.com/gchowell/SpatialWavePredict-Toolbox/tree/d17f624944ead9fb41406ac907c1d1e30750ec37
[output-tag]: spatialWave_subepidemicFramework%20code/spatialWaveOutputTag.m
[cleanup]: spatialWave_subepidemicFramework%20code/cleanup_leftover_files.m
[presets]: spatialWave_subepidemicFramework%20code/option_presets/README.md
[quantiles]: spatialWave_subepidemicFramework%20code/computeQuantiles.m
[fit-revision]: spatialWave_subepidemicFramework%20code/spatialWaveFitRevision.m
[tutorial]: https://doi.org/10.1186/s12874-024-02241-2
[framework]: https://doi.org/10.1186/s12916-019-1406-6
[application]: https://doi.org/10.1007/978-3-030-85053-1_5
[video]: https://www.youtube.com/watch?v=qxuF_tTzcR8
[issues]: https://github.com/gchowell/SpatialWavePredict-Toolbox/issues
[options]: spatialWave_subepidemicFramework%20code/options.m
[forecast-options]: spatialWave_subepidemicFramework%20code/options_forecast.m
[overrides]: spatialWave_subepidemicFramework%20code/options_fit_settings_sw.m
[rt-options]: spatialWave_subepidemicFramework%20code/options_Rt_sw.m
[errors]: spatialWave_subepidemicFramework%20code/spatialWaveErrorStructure.m
[fit-series]: spatialWave_subepidemicFramework%20code/spatialWaveFitSeries.m
[weights]: spatialWave_subepidemicFramework%20code/spatialWaveEnsembleWeights.m
[weighted-quantile]: spatialWave_subepidemicFramework%20code/spatialWaveWeightedQuantile.m
[ode]: spatialWave_subepidemicFramework%20code/modifiedLogisticGrowthPatch.m
[simulator]: spatialWave_subepidemicFramework%20code/simulateSpatialWave.m
[settings]: spatialWave_subepidemicFramework%20code/spatialWaveFitSettings.m
[search-space]: spatialWave_subepidemicFramework%20code/spatialWaveSearchSpace.m
[r-bounds-validation]: python/docs/validation/r_bounds_by_kernel.txt
[rolling]: spatialWave_subepidemicFramework%20code/spatialWaveRollingForecast.m
[model-error]: spatialWave_subepidemicFramework%20code/spatialWaveModelErrorIntervals.m
[pii]: spatialWave_subepidemicFramework%20code/spatialWaveIdentifiability.m
[rt]: spatialWave_subepidemicFramework%20code/spatialWaveReproductionNumber.m
[input-readme]: spatialWave_subepidemicFramework%20code/input/README.md
