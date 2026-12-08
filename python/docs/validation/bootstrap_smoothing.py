"""Coverage check for a logistic curve with known growth rate and reporting noise.

Run from the Python directory with the package installed:
    python docs/validation/bootstrap_smoothing.py

The other model parameters are fixed. Each simulated series contains 31
observations for fitting and one additional observation for verification.
"""

import numpy as np

import spatialwavepredict as sw
from spatialwavepredict.utils import Struct


def main():
    rng = np.random.default_rng(827)
    n_fit, n_series, n_boot = 31, 40, 59
    times = np.arange(n_fit + 1, dtype=float)
    true_params = np.array([0.17, 1, 1, 600, 0, 0, 0])
    lower, upper = true_params.copy(), true_params.copy()
    lower[0], upper[0] = 0.05, 0.35
    log_scale = np.zeros(7, dtype=bool)
    settings = sw.spatialWaveFitSettings(dict(useParallel=False, polish=False, bootstrapStarts=0))

    def incidence(params):
        return sw.simulateSpatialWave(times, 12, 1, 0, 0, 3, 1, *params[:5])[2]

    truth = incidence(true_params)
    parameter_hits = observation_hits = 0
    for _ in range(n_series):
        observed = truth + rng.normal(0, 4, truth.size)
        observed[0] = truth[0]
        target, _ = sw.spatialWaveFitSeries(observed[:n_fit], 7, 0, settings)
        context = Struct(timevect=times[:n_fit], I0=observed[0], npatches=1, onset_fixed=0,
                         onset_thr=0, flag1=3, typedecline1=1, method1=0, odeOptions=None,
                         smoothingSpan=7, ydata=target)
        fit, _, info = sw.fitSpatialWaveModel(context, true_params, lower, upper, log_scale,
                                              [true_params], 0, settings)
        assert info.success
        fitted = incidence(fit)
        sigma = np.sqrt(np.sum((fitted[:n_fit] - observed[:n_fit]) ** 2) / (n_fit - 2))
        raw = sw.AddPoissonError(np.cumsum(fitted[:n_fit]), n_boot, 0, sigma, rng=rng)
        starts = [fit[None, :]] * n_boot
        draws, _ = sw.spatialWaveBootstrapRefits(context, raw, fit, lower, upper,
                                                 log_scale, starts, settings, False)
        interval = np.quantile(draws[:, 0], [0.025, 0.975])
        parameter_hits += interval[0] <= true_params[0] <= interval[1]
        next_means = np.array([incidence(params)[-1] for params in draws])
        next_draws = next_means[:, None] + rng.normal(0, sigma, (n_boot, 20))
        interval = np.quantile(next_draws, [0.025, 0.975])
        observation_hits += interval[0] <= observed[-1] <= interval[1]

    print(f"Growth rate covered in {parameter_hits}/{n_series} simulated series")
    print(f"Next observation covered in {observation_hits}/{n_series} simulated series")


if __name__ == "__main__":
    main()
