# Changelog

One version number covers the MATLAB toolbox and the Python port. It is recorded in [`CITATION.cff`](CITATION.cff), `python/pyproject.toml` and `spatialwavepredict.__version__`, and each version has a Git tag of the same name with a leading `v` (for example `v2.1.0`).

The **fit revision** (`spatialWaveFitRevision.m`, `spatialWaveFitRevision()` in the Python port) changes whenever a revision changes what a fit computes. Every change of fit revision gets a new version, so a version identifies the numbers it produces. The README section [Changes for existing users](README.md#changes-for-existing-users) describes each revision in full.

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
