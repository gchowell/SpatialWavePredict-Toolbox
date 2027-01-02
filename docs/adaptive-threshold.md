# Adaptive onset thresholds in SpatialWavePredict

Version 2.3.1+sw23 • Fit revision SW-23 • [MATLAB](../README.md) • [Python](../python/README.md)

SpatialWavePredict starts the next component when its predecessor reaches a cumulative count called the onset threshold. The original grid can leave large gaps between plausible thresholds. Refinement checks the fit between grid points and records how the onset times change.

**Keep two questions separate.** Does a different threshold fit the observations better? Does the configured component limit prevent the fitted wave from continuing during calibration? A better fit can still have a delayed activation. Both checks use only calibration data.

## Configure the search

Use a fresh output directory or archive your earlier results. The filenames do not distinguish adaptive and grid fits. A grid-only rerun at the same path removes the corresponding refinement CSVs and figure. Rolling forecasts check the fit revision and fitting settings before reusing a fit. Regenerate your fits under SW-23 for a paired comparison.

### MATLAB

In [options_fit_settings_sw.m](../spatialWave_subepidemicFramework%20code/options_fit_settings_sw.m), the example settings already enable the following options.

```matlab
U.adaptiveMultiStart = true;
U.enhancedStarts = 60;
U.adaptiveThreshold = true;
U.plotThresholdSensitivity = true;
U.checkPatchLimit = true;
```

From the MATLAB code directory, run the usual fit. For the bundled U.S. data use

```matlab
Run_SW_subepidemicFramework(52,'05-11-2020');
```

The fit writes to `output/`. Use the corresponding `ABC-original-*.mat` file to inspect the original grid and refined search. Load a ranked MAT file to inspect `fitResult.patchDiagnostic` after the selected model has been refitted.

### Python

Start with the shipped settings to keep options such as model-error intervals unchanged. Pass the same output directory to the plot and forecast functions.

```python
import spatialwavepredict as sw

settings = dict(sw.options_fit_settings_sw(), adaptiveThreshold=True,
                plotThresholdSensitivity=True, checkPatchLimit=True)
run = sw.Run_SW_subepidemicFramework(
    52, "05-11-2020", fit_settings=settings, output_dir="output_adaptive", plot=False
)[0]
print(run.search.refinementSummaryColumns)
print(run.search.refinementSummary)
print(run.finalRanking.fits[0].patchDiagnostic)
```

The figure export has its own switch and works with Python's `plot=False`. Changing the export switch alone does not invalidate cached estimates. Use the saved profile to draw a figure without repeating a fit.

## Reading the independent check

Read `multiStartDiagnostics` and `multiStartDiagnosticsColumns` from the ABC file. Stage 1 revisits eligible grid candidates. Stage 2 verifies the winner after any threshold refinement. Each row records the configured cap, decline family, threshold, original and new scores, last onsets, active and contributing counts, limit status and decision flags. The `After` columns describe the fresh trial even when the earlier fit is retained. `valid` indicates a usable trial and `improved` indicates a replacement. Only stage 2 reports `stable`.

A stable check requires a valid repeat within 0.1 score units and half an observation interval of the last onset, the same active and contributing counts and agreement on any enabled component-limit checks. Failed limit diagnostics cannot establish stability. An unstable check raises `SpatialWave:UnstableOptimization`. Inspect the competing fits and repeat the search with additional starts before drawing conclusions about component timing.

To compare against the original grid, turn off **both** adaptive switches. For the same fit, `coarseRMSES` and `coarsePS` contain the original grid, the refinement CSVs describe the intermediate threshold trials and `RMSES` and `PS` contain the final search after verification. A better in-sample score alone cannot establish better forecast accuracy.

## Worked example

The active U.S. example now allows 12 components. Run `runSpatialWaveExample('usa6')` for the matched six-component count-noise comparison. The example below documents a historical check.

This short check starts from the [published Python fit](../python/docs/validation/quickstart_vs_matlab.txt) for U.S. daily cases through May 11, 2020. It uses 75 observations, seven-day smoothing, generalized logistic growth, power-law decline, Gaussian least squares and a six-component limit. Day 0 is the first observation. The cutoff is day 74.

| Local fit | Threshold | AICc | Sixth onset, day | Seventh onset if allowed, day | Delay to cutoff, days |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original grid | 73.04 | 1202.16 | 40.35 | 49.57 | 24.43 |
| After six rounds | 41.73 | 1192.58 | 37.73 | 46.59 | 27.41 |

The AICc fell by 9.58. Both fits reached the six-component limit. At the refined threshold a seventh component would have started about 27 days before the cutoff if it had been available. Compare a larger limit before attributing this difference to the onset threshold alone.

![Threshold sensitivity. The minimum shifts from 73.04 to 41.73. All six components remain active and the limit delays the next activation.](images/USA-thresholdSensitivity.png)

The [reproduction script](../python/docs/validation/adaptive_threshold_us.py) refits three grid points using the published solution and the model's initial guess, then refines one bracket. It independently recomputes the selected score from the trajectory. A fresh global search can reach different local solutions. This example does not rerank the entire grid, bootstrap the fit or estimate forecast accuracy.

From `python/` with the dependencies installed, run

```bash
python docs/validation/adaptive_threshold_us.py
```

Compare `output/threshold-demo/` with the included [profile](USA-refinementProfile.csv) and [summary](USA-refinementSummary.csv). To redraw the included profile from the MATLAB code directory, run

```matlab
fig = plotSpatialWaveThresholdSensitivity(fullfile('..','docs','USA-refinementProfile.csv'));
```

From the Python directory, use

```python
import spatialwavepredict as sw
fig = sw.plotSpatialWaveThresholdSensitivity("../docs/USA-refinementProfile.csv")
fig.show()
```

## How the search works

1. Complete the existing grid, including the extra low thresholds. Keep the original ranking, parameters and optimization diagnostics. Skip refinement for a one-component model or simultaneous onset.
2. With `adaptiveMultiStart` on, draw new starts for threshold zero, the first successful positive threshold, the additional low log-spaced thresholds, all local minima and all candidates within six AICc units of the best grid score. Method 2 omits the AICc rule. These fits include the standard guess and exclude continuation starts. Keep each better valid fit paired with its new parameters. Then find local minima separately for each configured component limit and decline family. Generalized growth has one family. A wave with two active components under a limit of six is eligible. A tied minimum starts at its lowest threshold. Order minima by score, then threshold.
3. Use neighboring grid points as the initial bracket. A failed grid fit can define an edge. The outer limits are zero and the total smoothed count. Try a midpoint on each available side, skipping thresholds equivalent to starting every component at the initial observation.
4. Refit the free continuous parameters at each trial. Start from distinct solutions at the current center and available neighbors, plus the model's initial guess. This deterministic pass leaves the bootstrap random stream independent of the number of trials.
5. Move the center only for a strict score improvement. Narrow the bracket around the best point. A successful improvement replaces its parent's ranking row and corresponding parameter vector. Other trials stay in the profile. The number of ranking slots remains unchanged.
6. When adaptive multistart is enabled, verify the best score at its final threshold with fresh starts. Sort again after any improvement. The normal selection, refitting, final ranking and bootstrap follow.

The search retains the conditioning and parameter count used by the grid, including the active count used for the threshold penalty. For method 2, the score is the penalized Pearson statistic throughout. The additional trials do not add free parameters.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `adaptiveMultiStart` | true | Repeat selected grid fits and verify the final winner independently. |
| `enhancedStarts` | 60 | Number of fresh Latin hypercube starts per extra fit, before the standard guess and deduplication. |
| `adaptiveThreshold` | true | Refine the grid after the extra starts. |
| `refineMaxMinima` | 3 | Maximum local minima per configured limit and family. |
| `refineMaxRounds` | 10 | Maximum rounds per minimum, with up to two trial thresholds per round. |
| `refineAICcTol` | 0.01 | Maximum improvement for the stopping check, in units of the ranking score. |
| `refineOnsetTol` | 0.1 | Maximum change in the last onset for each probe, in observation intervals. |
| `plotThresholdSensitivity` | true for examples | Export a PNG for the best local search when a profile exists. |
| `checkPatchLimit` | true | Check selected fits and successful profile points for delayed activation. Also applies to selected grid-only fits. |

With these settings, refinement tries at most 60 additional thresholds per eligible limit and family. Each threshold can require several local optimizer runs. Turning off the component check also removes its stability requirement when stopping refinement.

## Read the results

The ABC file stores the original sorted grid in `coarseRMSES` and `coarsePS`, and the updated search in `RMSES` and `PS`. Each ranking row gives active count, threshold, family and score. Its parameter row has the same index. `fitDiagnostics` describes the original grid. In Python, `run.search.coarseRMSES` and `run.search.coarsePS` hold the original grid. The runner exposes the updated search after duplicate removal as `run.searchRMSES` and `run.searchPS`. Use the ABC file for the full search before duplicate removal. The final ranked refits are in `run.RMSES` and `run.PS`.

A nonempty threshold refinement saves two CSVs alongside the ABC file and records both numeric matrices with their column names. Use `refinementProfileColumns` and `refinementSummaryColumns` when working with the matrices.

- **`*-refinementProfile.csv`** contains the original local fit at round 0 and every trial. Group rows by `patchCap`, `declineFamily` and `parentThreshold`. Compare `onset_thr`, the score, decline parameter `q`, `success` and optimizer `exitflag`. Exactly one `selected` row identifies the local winner. A failed trial cannot win.
- **`*-refinementSummary.csv`** gives one row per bracket with the original and selected thresholds and scores, rounds, stopping code, active count and component-limit flag. Method 2 uses `coarse_penalized_pearson_chi2` and `penalized_pearson_chi2`. Other methods use `coarseAICc` and `AICc`.
- **`*-thresholdSensitivity.png`** shows score differences from the local minimum against threshold and last activation time, then active count against threshold. Purple triangles flag a delayed activation. To choose a bracket in either language, pass the profile, method, limit, family and original threshold to `plotSpatialWaveThresholdSensitivity` in that order. A CSV supplies the score label. For a numeric Pearson profile, pass method 2.

The `coarseAICc` column in the refinement summary is the score **entering refinement**, after any fresh grid searches. Compare it with `coarseRMSES` for the initial grid. A subsequent improvement during independent verification appears in `multiStartDiagnostics` and the final search arrays. The threshold profile remains a record of the refinement stage.

The profile records `activationTime1` through the configured limit, `secondOnset` and `lastOnset`. Dormant components have missing times. When only one component activates, the two later-onset summaries are missing. `activeChanged` compares the active count with the original parent. `nActive` includes a component starting at the final observation. `nContributing` counts components with measurable growth using the same rule as the decline diagnostic. A component starting at the cutoff has no observed growth.

| Stop code | Meaning |
| ---: | --- |
| 1 | Score improvement is within tolerance. All available probes succeeded, agree with the previous center on active count and component-limit status, and have last onsets within tolerance. A missing later onset or failed diagnostic cannot establish stability. |
| 2 | The search used its round budget. Inspect the final trials for remaining changes. |
| 3 | No distinct eligible midpoint remains. |

### Calibration and forecast timing

The calibration check replays the fitted model at the same parameters with one additional component available from the start. `fitResult.patchDiagnostic` reports `applicable`, `capBinding`, `nextOnset`, `delay`, `status` and `message`. In the profile, `nextOnset` is the simulated onset of component **limit + 1** during this replay. A crossing before the cutoff sets `capBinding=1` and the delay is the remaining time to the cutoff. A crossing at the cutoff has zero delay. If the crossing never occurs during calibration, its time is missing and delay is zero for applicable models.

The status is `ok`, `not_applicable` or `failed`. Single-component or simultaneous models and thresholds ineligible for the forecast extension have no applicable delay. A failed replay leaves the accepted fit usable and its binding status unknown. A `SpatialWave:PatchLimitBinding` warning calls for a comparison with a larger limit. It never automatically rejects a fit or increases the limit.

The forecast retains its existing extension rule and warning. Each `firstActivation-ranked(k)-*.csv` reports the first new component in each bootstrap trajectory. Both `realization` and `componentIndex` start at 1. `activationTime` uses model time. An extra component released immediately at the cutoff counts and has `immediateAtUnlock=1`. An ordinary within-limit onset exactly at the cutoff belongs to calibration. A successful trajectory with no new component within the forecast horizon has missing index and time. A skipped simulation retains its realization number with `simulationOK=0` and missing results.

## Interpretation and validation

A stopping tolerance measures numerical stability. A flat profile can leave the threshold poorly determined, even when the score is stable. Examine near-tied fits for different activation times, component counts and future trajectories. The bootstrap conditions on the selected threshold and family. The profile does not provide a confidence interval.

Compare the two search modes at matched origins and random seeds before changing defaults. Report held-out weighted interval score, mean absolute error, coverage, interval width, component-limit warnings and runtime. Separately test recovery of known onsets in simulated data.

### Activation timing and numerical accuracy

Earlier releases let the ODE solver locate trigger times between requested output points. In GNU Octave 7.3 this could change the ranking of nearly tied fits. For a component with cumulative count $C$ and growth rate $f(C)$, SW-17 calculates the elapsed time to the threshold $C_{thr}$ as

$$
\Delta t = \int_{C_{start}}^{C_{thr}} \frac{dC}{f(C)}.
$$

The MATLAB and Octave implementation uses closed forms where available and numerical quadrature for the other kernels. It advances the entire wave to the crossing, activates the successor, then continues. It preserves the original observation times, incidence intervals and likelihood sample size. A component with an unreachable threshold has no finite activation time. The Python solver continues to locate each crossing from the predecessor's trajectory.

The [shared validation fixture](validation/USA-activation-reference.csv) contains the 13 fitted vectors in this example. Its reference times come from direct integration of the reciprocal growth rate. An independent DOP853 solve for each component supplies the reference daily incidence and Gaussian AICc. The two tests compare daily scores and sixth onsets for all vectors. They also check seventh onsets on daily and sparse time grids for the original and refined solutions. The expected winner is 41.73469. This is a comparison at fixed parameters. Independent optimizers may find different local solutions.

On the original daily observations, GNU Octave 7.3 selected 44.02537 with SW-16. With SW-17 it selected 41.73469 at all four output spacings (1, 0.1, 0.025 and 0.01 days), matching Python and the independent calculation. Across the 13 fits the largest absolute daily AICc difference from the reference fell from 4.0524 to 0.0000511. All four comparisons use the same 74 daily incidence intervals. Refit earlier results under SW-17 before comparing scores.

A valid search can keep the grid fit. The free-rate check verifies that the selected fit minimizes the scores among the successful trials in its bracket. It also verifies that ties keep the grid estimate. The fixed-rate example continues to require a strictly lower score.

From the MATLAB code directory, run the following checks. The final command requires MATLAB with the optimization toolboxes.

```matlab
testSpatialWaveActivationAccuracy
testSpatialWavePatchDiagnostic
testSpatialWaveFirstActivation
testSpatialWaveThresholdSensitivity
testSpatialWaveAdaptiveThreshold(false,true)
testSpatialWaveAdaptiveThreshold(true)
```

From `python/`, run

```bash
python -m pytest tests/test_activation_accuracy.py tests/test_adaptive_threshold.py tests/test_patch_diagnostic.py tests/test_threshold_plot.py tests/test_forecast_activation.py
```
