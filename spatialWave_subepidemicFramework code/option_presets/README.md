# Example presets

Run these commands from the MATLAB code directory in a fresh session. Each example checks the input dates and the availability of verification targets before fitting.

```matlab
testSpatialWaveExamples()                       % all configurations, no fitting
cfg = runSpatialWaveExample('mpox','check');    % inspect one configuration
E = runSpatialWaveExample('mpox');              % fit, export and score
disp(E.fullHorizon)
disp(E.figureDir)
disp(E.forecastDir)
```

| Name | Options file | Forecast horizon |
| --- | --- | --- |
| `usa` | Active [options.m](../options.m) | 30 days in the shipped configuration |
| `usa6` | [options_usa6.m](options_usa6.m) | 30 days |
| `tutorial` | [options_tutorial.m](options_tutorial.m), also `options_sw.m` and `options_covid19.m` | 30 days |
| `sars` | [options_SARS.m](options_SARS.m), also `options_SARS2003Singapore.m` | 14 days |
| `fmd` | [options_fmd.m](options_fmd.m) | 14 days |
| `mpox` | [options_mpox.m](options_mpox.m), also `options_mpx2.m` | 4 weeks, column 1 |
| `mpx` | [options_mpx.m](options_mpx.m) | 4 weeks, column 7 |
| `yearly` | [options_yearly.m](options_yearly.m) | 4 synthetic annual steps |

The [example table](../../README.md#bundled-examples) describes calibration windows and noise models. The runner passes each horizon explicitly. All examples read the shared advanced settings and the scoring and weighting switches from the code directory. The active run also uses the horizon set in `options_forecast.m`.

For a named alternative, the runner copies the preset to `options.m` and the relevant data to `input/` in a fresh working folder under `output/examples/`. It restores the previous directory, path and option variables on return. The check mode uses a temporary folder. The original files stay in place. To reopen a named example in the same session, use `cd(E.workDir)` with the MATLAB code directory on your path and pass `E.horizon` explicitly to the forecast driver.

Keep this directory off the MATLAB path. The files define `options` or `options_forecast` for use under those names. If copying assignments manually, keep the current function signature and set the horizon in `options_forecast.m`. The historical `optionsx.m` has an incompatible output layout. The optional `options_forecast_sw.m` uses equal weights. The annual example demonstrates calendar handling using relabeled weekly counts.
