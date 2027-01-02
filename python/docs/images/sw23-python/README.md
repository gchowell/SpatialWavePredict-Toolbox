# U.S. COVID-19 example · SW-23

The model uses 75 daily observations in column 52 through May 11, 2020. The 30 daily targets come from the May 31, 2021 verification snapshot. They cover May 12 through June 10, 2020. These are retrospective forecasts using the data distributed with the toolbox.

![Forecast medians and prediction intervals for the two component limits](component_limits.png)

## How to interpret the comparison

The six-component fit triggered a warning during calibration. Its leading model reached the limit while another component could already have started. Raising the limit to 12 allowed the search to select a different threshold. The leading model then used **four active components**. The limit sets a maximum during calibration. It does not force every component to start.

The four-model Akaike ensemble covered 3 of 30 targets with the lower limit and 29 of 30 with the higher limit. Its weighted interval score divided by the baseline score was 3.87 and 0.38, respectively. A value below one favors the ensemble. The comparison uses one forecast origin. Use [rolling forecasts](../../../../README.md#evaluate-forecasts-across-dates) to assess performance across dates.

| Limit | Active components in the leading fit | Ensemble weight of rank 1 | Immediate activations by rank, out of 300 draws each |
| ---: | ---: | ---: | --- |
| 6 | 6 | 99.79% | 300, 300, 300, 0 |
| 12 | 4 | 38.67% | 0, 0, 0, 195 |

The check at the fitted parameters and the check over bootstrap draws answer different questions. At the higher limit, none of the four fitted solutions had a delayed activation. Some rank 4 draws still activated another component immediately when the calibration limit was lifted. Rank 4 received 16.13% of the ensemble weight.

- [Scores over 30 days](component_limit_scores.csv) include the baseline (0), individual ranks (1–4) and ensembles (102–104). Model 104 is the four-model ensemble.
- [Target dates and predictions](component_limit_targets.csv) give observations, predictive medians and 95% interval endpoints for model 104.
- [Activation counts and weights](component_limit_activations.csv) give the AICc, Akaike weight and immediate activation count of each ensemble member.

## Figures from the 12-component example

| Question | Figures |
| --- | --- |
| How did the search select the models? | [Ranking scores](relativelikelihood.png) · [Ranked curves](rankings.png) · [Local onset threshold sensitivity](threshold_sensitivity.png) |
| How well did the models fit calibration data? | [Leading fit and residuals](model_fit.png) · [Parameters by rank](parameters.png) · [Calibration scores](performance_calibration.png) |
| What did each rank predict? | [Component trajectories](forecasts.png) · [Ranked prediction intervals](ensembles.png) · [Forecast scores](performance_forecast.png) |
| How did the ensembles perform? | [Two-, three- and four-model forecasts](ensemble_forecasts.png) · [Ensemble scores](performance_ensemble.png) |

The historical filename `ensembles.png` refers to individual ranks in figure 11. Figure 500 contains the weighted forecasts. The reproduction-number plot requires a separate choice of generation interval.

## Reproduce the figures

These figures use the **Python implementation of SW-23**, with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. The MATLAB and Python optimizers and random streams can give different results. Both U.S. runs used seed 1, the same seven-day smoothing, Pearson dispersion by rank, 20 initial starts, 60 enhanced starts, both decline families and 300 bootstrap refits per selected model. All 1,200 refits completed in each run. Only the component limit changed between runs. The older Gaussian example had different settings.

Follow the [Python installation instructions](../../../README.md). From the repository's `python` directory, this command regenerates the standard figures into a separate folder.

```bash
python -m spatialwavepredict.make_readme_figures --parallel --output output/usa --images output/gallery12
```

For the matched comparison, the following standalone script fits both configurations and records their forecast directories. Run it from `python` in a fresh output directory. Set `useParallel=False` for serial execution.

```python
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import spatialwavepredict as sw
from docs.validation.compare_component_limits import compare

def run(name):
    opts, fc, settings = sw.example_options(name)
    root = Path("output/comparison") / name
    settings.update(useParallel=True)
    args = dict(options=opts, fit_settings=settings, output_dir=str(root))
    try:
        fitted = sw.Run_SW_subepidemicFramework(**args, plot=False)[0]
    finally:
        sw.shutdown_pool()
    folder = Path(fitted.archiveDir).parent
    previous = set(folder.glob("forecast-*"))
    sw.make_readme_figures(**args, options_forecast=fc, folder=root / "figures")
    issued, = set(folder.glob("forecast-*")) - previous
    return issued

if __name__ == "__main__":
    compare(run("usa6"), run("usa"), Path("output/comparison/summary"))
```

If both forecasts already exist, pass the two forecast issue directories to [the comparison script](../../validation/compare_component_limits.py), with the lower limit first. Each directory must have its completed manifest and a sibling `fit/` directory. The script checks the settings, dates, baseline, activation records and target counts, then verifies MAE, interval coverage and relative WIS before exporting the figure and tables.

```bash
python docs/validation/compare_component_limits.py path/to/issue6 path/to/issue12 --destination output/comparison/summary
```

For MATLAB, follow the [main quick start](../../../../README.md#quick-start) and run `runSpatialWaveExample()` and `runSpatialWaveExample('usa6')`. Inspect the `figureDir` and `forecastDir` returned by each call.
