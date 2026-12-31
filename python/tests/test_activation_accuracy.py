"""U.S. fixed fits shared with testSpatialWaveActivationAccuracy.m.

Reference onsets come from integrating 1/f(C) to the threshold, followed
by separate DOP853 solves for the component curves at their respective
ages. Only the original daily observations enter the Gaussian score.
"""

from pathlib import Path

import numpy as np

import spatialwavepredict as sw
from spatialwavepredict.io import load_area_series


def test_us_activation_accuracy_and_ranking():
    path = Path(__file__).resolve().parents[2] / "docs/validation/USA-activation-reference.csv"
    fits = np.loadtxt(path, delimiter=",", skiprows=1)
    assert fits.shape == (13, 9)
    y, _ = load_area_series("cumulative-daily-coronavirus-cases-USA-05-11-2020.txt", 52, 1)
    assert len(y) == 75 and y[0] == 17
    target = sw.spatialWaveFitSeries(y, 7, 0, sw.spatialWaveFitSettings({}))[0].ravel()
    daily = np.arange(len(y), dtype=float)
    # r, p, K, q, searched threshold and profiled Gaussian variance.
    n, k = len(y) - 1, 6
    scores = []
    best = np.argmin(fits[:, 6])
    for i, row in enumerate(fits):
        theta, params = row[0], row[1:6]
        t, states, curve, _, act = sw.simulateSpatialWave(daily, y[0], 6, 0, theta, 1, 2, *params)
        np.testing.assert_array_equal(t, daily)
        assert states.shape == (75, 6) and act.nActive == 6
        mse = np.mean((curve[1:] - target[1:]) ** 2)
        score = n * (np.log(mse) + np.log(2*np.pi) + 1) + 2*k + 2*k*(k+1)/(n-k-1)
        scores.append(score)
        np.testing.assert_allclose(act.time[5], row[7], rtol=0, atol=.001)
        if i in (0, best):
            # A diagnostic replay on sparse times must locate the same crossing.
            for grid in (daily, np.r_[daily[::7], daily[-1]]):
                d = sw.spatialWavePatchDiagnostic(grid, y[0], 6, 0, theta, 1, 2, np.r_[params, 0., 0.])
                assert d.status == "ok" and d.capBinding
                np.testing.assert_allclose(d.nextOnset, row[8], rtol=0, atol=.001)
    np.testing.assert_allclose(scores, fits[:, 6], rtol=0, atol=.003)
    assert np.argmin(scores) == best and abs(fits[best, 0] - 41.73468766) < 1e-7


def test_capacity_is_only_approached_from_below():
    # Solver overshoot must not activate a successor at a finite time.
    for flag in range(1, 6):
        *_, act = sw.simulateSpatialWave(np.arange(0., 151., 10.), 1., 3, 0, 100.,
                                         flag, 1, .9, .85, 1.2, 100., .2)
        assert act.nActive == 1 and np.isnan(act.time[1:]).all()
    # Generalized growth ignores K, and a threshold met by the initial
    # seed is an immediate crossing even for a bounded model.
    for flag, initial, threshold, expected in [(0, 1., 100., 99.), (3, 100., 100., 0.)]:
        *_, act = sw.simulateSpatialWave(np.arange(0., 151., 10.), initial, 2, 0,
                                         threshold, flag, 1, 1., 0., 1., 101., 0.)
        assert abs(act.time[1] - expected) < 1.e-7
