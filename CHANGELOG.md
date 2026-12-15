# Changelog

One version number covers the MATLAB toolbox and the Python port. It is recorded in [`CITATION.cff`](CITATION.cff), `python/pyproject.toml` and `spatialwavepredict.__version__`. The [2.2.1 release](https://github.com/gchowell/SpatialWavePredict-Toolbox/releases/tag/2.2.1) uses the tag `2.2.1`. Earlier tags use a leading `v` (for example `v2.2.0`).

The **fit revision** (`spatialWaveFitRevision.m`, `spatialWaveFitRevision()` in the Python port) changes whenever a revision changes what a fit computes. Every change of fit revision gets a new version, so a version identifies the numbers it produces. The README section [Changes for existing users](README.md#changes-for-existing-users) describes each revision in full.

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
