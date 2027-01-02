# Changelog

One version number covers the MATLAB toolbox and the Python port. It is recorded in [`CITATION.cff`](CITATION.cff), `python/pyproject.toml` and `spatialwavepredict.__version__`. The [2.2.1 release](https://github.com/gchowell/SpatialWavePredict-Toolbox/releases/tag/2.2.1) uses the tag `2.2.1`. Earlier tags use a leading `v` (for example `v2.2.0`).

The **fit revision** (`spatialWaveFitRevision.m`, `spatialWaveFitRevision()` in the Python port) changes whenever a revision changes what a fit computes. Every change of fit revision gets a new version, so a version identifies the numbers it produces. The README section [Changes for existing users](README.md#changes-for-existing-users) describes each revision in full.

## 2.3.1+sw23 — unreleased (fit revision SW-23)

Refit earlier analyses in MATLAB and Python before generating reports or forecasts.

- Updated examples retain the SW-23 fitting engine. The U.S. example now allows 12 components and uses rank-specific Pearson dispersion for count draws. The six-component comparison is available as `usa6`. The former Gaussian example used `npatches_fixed=6` and `dist1=0`.
- MATLAB and Python pair the SARS, FMD, weekly and synthetic annual examples with observed forecast horizons. The example settings export the threshold figure. MATLAB checks for a parallel toolbox license.
- The gallery exports ranked forecasts and the actual ensemble panel separately and makes reproduction-number output opt-in. Ranking components use the reporting scale for weekday-adjusted fits. Existing SW-15 images are retained.

- Each driver fit now keeps its screen, final ranking, accepted ranks and threshold diagnostics in `output/runs/<fitRunId>/fit/`. Each forecast and diagnostic invocation gets a separate directory. Rolling manifests link each origin to the exact issue that was scored.
- Fit, ranking, reproduction-number and forecast readers validate the completed run and its calibration history. Extra ranks from a prior fit are ignored. Revising only future outcomes permits rescoring.
- Annual origins must match the observation anniversary. A February 29 series uses February 28 in common years. The synthetic yearly preset now uses July 20 consistently.
- Unscored forecasts move matching old score tables out of the current output directory. The fit report uses bootstrap calibration WIS. Ensemble weights use predictive calibration WIS.
- Bounds on parameters absent from the equation no longer affect the search, bootstrap or identification reports. The likelihood-specific AICc count and the order of spatial components are preserved.

## 2.3.1+sw22 — unreleased (fit revision SW-22)

This package combines SW-21 and SW-22 in MATLAB and Python. Refit saved models before forecasting.

- **SW-21.** A completed fit now links the calibration snapshot, candidate screen, final ranking and all ranked files to one run. Rolling evaluation refits after calibration corrections or incomplete output, including changes to the cumulative count immediately before the calibration window. Revised outcomes alone only require rescoring. A skipped refit reports the reason and contributes zero scores.
- **SW-22.** By default the search revisits low thresholds, local minima and competitive candidates with 60 fresh Latin hypercube starts plus the standard initial guess. It refines asynchronous thresholds and checks the winner independently. The original grid, the additional trials and the final ranking are retained. Partial activation remains eligible. Set both `adaptiveMultiStart` and `adaptiveThreshold` to false for the original grid.
- The regression workflow exercises both revisions in Python, Octave and MATLAB R2024a. The MATLAB job runs native MultiStart and the full rolling scoring path.

## 2.3.1+sw20 — unreleased (fit revision SW-20)

- Rolling evaluation now retains observed targets after an earlier missing outcome. The score table appends direct WIS and coverage, and the summary appends counts for WIS, paired relative WIS and coverage at each lead. This also applies to intervals adjusted for past model errors. The fit revision is unchanged by this correction.
- Refit saved models. With `method1=0` and `dist1=2`, each rank uses Pearson dispersion around its fitted incidence curve for bootstrap and forecast noise. Set `dispersionMethod` to `legacy` to reproduce the old rolling estimate.
- Ranked and ensemble MAE, MSE and RMSE use the issued nonnegative predictive median. Trajectory files keep the model median and append `predictive_mean`. Recompute forecasts before comparing point scores.

## 2.3.1+sw19 — unreleased (fit revision SW-19)

- Refit saved analyses before forecasting. The seed now selects a different sequence of draws.
- With a fixed seed, the initial search, simulated bootstrap observations, refit starts and forecast noise have independent random streams. Draws for each rank and replicate can be reproduced regardless of task order. Changing the number of refit starts preserves each synthetic dataset for a given fitted distribution.
- Random perturbations use free parameters only. Each bootstrap refit starts from the fitted vector, one perturbed copy and `bootstrapStarts` Latin-hypercube points. Duplicate rows are removed.
- One configured component uses the SubEpiPredict growth guesses and fixes the unused decline parameter at zero during search and refitting. A wave retains its configured dimension even if only one component activates. Run `testSpatialWaveReproducibility` from the MATLAB code folder.

## 2.3.1+sw18 — unreleased (fit revision SW-18)

- Refit previously saved models. The default growth bounds agree with SubEpiPredict m9 for one component. `legacyBounds` restores the nominal SW-17 bounds subject to capacity feasibility. Each active component must have capacity above its own seed. Generalized growth has no capacity.
- Both implementations remove solver-scale dips from each cumulative trajectory and reject larger declines. Fitting, bootstrap and forecasting use the corrected increments.
- Exact zeros are preserved in residuals, likelihoods and the first-point adjustment. A zero observation at zero mean contributes zero, including for Pearson. A positive observation at zero mean is impossible for count models and invalid for Pearson.
- When fitting by absolute deviations, an explicit `dist1 = 1` now selects Poisson draws for bootstrap and forecast observations. The default remains Laplace.
- Run `testSW18` from the MATLAB code directory or `python -m pytest` from the Python directory.

## 2.3.1 — 2026-12-24 (fit revision SW-17)

- The MATLAB and Octave simulator now calculates the time to each reachable threshold directly from the growth equation. It integrates the active components to that time and returns the original observation grid. Forecasts still respect the calibration limit until the cutoff.
- Both implementations prevent numerical overshoot from starting a new component when the predecessor approaches its carrying capacity from below and the threshold equals or exceeds that capacity.
- The free-rate test accepts the original grid solution when no probe improves it. It checks the successful probes, the best score in the bracket and retention of the grid fit on ties. The fixed-rate example still requires improvement.
- Both languages test all 13 fitted parameter vectors from the [U.S. example](docs/adaptive-threshold.md) against independent reference scores and activation times. Python retains its existing solver.
- Refit saved results under SW-17 before comparing scores or forecasts. The version and fit revision apply to both languages.

## 2.3.0 — 2026-12-24 (fit revision SW-16)

- MATLAB and Python now support optional adaptive refinement after the original onset threshold grid. Each local minimum keeps one ranking position. A wave with fewer active components than the configured limit remains eligible.
- The calibration diagnostic replays a fitted wave with one extra component and reports when the limit delayed an onset. This check is on by default. It does not change the fitted cap, the scoring rule or the forecast extension.
- Both simulators handle activation times that round to an observation time. Forecasts record the first new activation for each bootstrap draw in a separate CSV for each rank.
- Adaptive searches record the original ranks and parameters, a profile and a summary. An optional three-panel figure shows the score, activation timing and component count. Method 2 uses the penalized Pearson statistic.
- Refit with SW-16 when comparing searches. The original grid remains the default. Rolling forecasts distinguish adaptive and original fits. The bootstrap remains conditional on the selected threshold and family.

See [Adaptive onset thresholds](docs/adaptive-threshold.md) for settings, outputs and validation.

## 2.2.1 — 2026-12-15 (fit revision SW-15)

The MATLAB runner now uses the validated `cumulative1` setting to convert cumulative counts to incidence and to pass incidence data through unchanged. It also uses `lowerBound` and `upperBound` for the search bounds. These changes resolve the `upper` error that could stop a run before fitting began. Completed SW-15 fits remain compatible. Python calculations are unchanged.

The [original 2.2.1 archive](https://github.com/gchowell/SpatialWavePredict-Toolbox/releases/tag/2.2.1) contains the corrected MATLAB runner but still reports 2.2.0 in its version metadata. A subsequent update on `main` aligns the metadata with the release.

[Compare v2.2.0 with 2.2.1](https://github.com/gchowell/SpatialWavePredict-Toolbox/compare/v2.2.0...2.2.1)

## 2.2.0 — 2026-12-15 (fit revision SW-15)

This release adds decline diagnostics to MATLAB and Python. The fit revision remains `SW-15`. Existing SW-15 rank files can be used to generate updated reports.

### Decline diagnostics

- Both ports check the contributions of the accepted components before classifying the precision of the decline exponent. Reports now include the conditional carrying-capacity ratio, the matched exponent when applicable and a check against the search bounds.
- The forecast identifiability CSV appends nine columns. Model scores, simulator parameters and forecast calculations are unchanged.

### Other changes

- `method1 = 2` (Pearson chi-squared) is accepted with `dist1 = 1` (Poisson) only. With `dist1 = 0` or `2` nothing sets the noise scale `factor1` of the bootstrap: MATLAB stopped in the error generator after the search in a new session and otherwise reused the value an earlier run had left in the global variable, and the Python port stopped with `SpatialWave:ErrorGenerator`. `spatialWaveErrorStructure` now refuses the pair with `SpatialWave:InvalidSettings` before the search starts, in both languages. A script that ran Pearson fits with `dist1 = 0` or `2` after another fit in the same MATLAB session has to set `dist1 = 1`.

### Fixes

- `runtests('tests')` failed in ten tests of `test_candidate_count_isolation` (`Unrecognized function or variable 'spatialWaveFitSettings'`) when the code folder was the current folder but not on the MATLAB path. The tests run the search in a temporary working folder; their setup now adds the code folder to the path, as the other three suite files do.
- `testPointForecastMedians` could not be parsed in MATLAB when the Deep Learning Toolbox was installed (`Invalid syntax for calling function 'mae'`). It created `mse` and `mae` inside an `evalc` string; they are now outputs of the `evalc` call and are named `mseF` and `maeF`. The values checked are the same.

### Documentation

- Both ports write up to 10 significant digits in `identifiability-*.csv`. The general Python CSV writer uses up to 15. This clarification leaves the exported values unchanged.
- The MATLAB quick start describes the three benchmark CSVs, the 15 tests in four suites and the eight checks run by name. The method table gives the rule for `method1 = 2`. The output table lists `MCSES-topRanked-*.csv` and `SCIs-topRanked-*.csv`.
- The Python README gives the updated test counts (412 outside the slow group, 467 in all), names all eleven columns of a trajectory CSV and explains the new error for `method1 = 2`.

## 2.1.0 — 2026-12-10 (fit revision SW-15)

Changes to fitted numbers since 2.0.0 (fit revision SW-2):

- **SW-11** (2026-11-28). The logistic and Richards models have a rate interval for `r`. Fits with `flag1` 0, 1, 2 or 5 do not change. The fit revision stayed `SW-2`; the setting `rBoundsByKernel` switches the change off.
- **SW-12** (2026-12-05). AICc uses the complete likelihood of the calibration points after the first one, and a least-squares fit counts the residual variance. The fitted parameters of a candidate do not change. Its AICc does, and with it close rankings and Akaike weights. Quick-start AICc: 1217.06, 1219.08, 1220.62 and 1227.57 (before: 1343.27, 1345.32, 1346.88 and 1353.92).
- **SW-13** (2026-12-05). The generalized Richards model (`flag1 = 2`) is `r C^p (1 - (C/K)^a)`, with the exponent on `C/K`. Fits with `flag1 = 2` change; all others do not.
- **SW-14** (2026-12-08). Each bootstrap replicate goes through the original smoothing before it is refitted. Bootstrap intervals, forecasts and reproduction-number intervals of smoothed fits change; the ranked models and their AICc do not.
- **SW-15** (2026-12-10). Generalized growth activates each component when its predecessor reaches the threshold. Negative-binomial methods 3 to 5 condition on the first count. AICc counts the free coordinates, the searched onset threshold and any profiled variance or scale; a coordinate with fixed bounds is not counted.

Other changes:

- The MATLAB and Python reference figures were made again with fit revision SW-15 (2026-12-10).
- The Python package takes the toolbox version (it was 1.0.0).

## 2.0.0 — 2026-11-26 (fit revision SW-2)

Tag `v2.0.0`.
