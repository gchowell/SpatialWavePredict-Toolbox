"""Quantiles, weighted interval score, performance metrics, baseline, ensemble weights."""

import os

import numpy as np
import pytest
from conftest import identifier_of

import spatialwavepredict as sw
from spatialwavepredict import SpatialWaveError, SpatialWaveWarning
from spatialwavepredict.scores import WIS_ALPHAS

RNG = np.random.default_rng(3)
CURVES = RNG.poisson(80, (12, 300)).astype(float)
P = [0.0, 0.01, 0.025, 0.25, 0.5, 0.9, 0.975, 1.0]

# ---- quantiles ------------------------------------------------------------------


def test_matlab_quantile_definition():
    # quantile([1 2 3 4], p) in MATLAB
    assert sw.quantile([1, 2, 3, 4], 0.5) == 2.5
    assert np.allclose(sw.quantile([1, 2, 3, 4], [0.1, 0.25, 0.3, 0.75, 0.95]), [1, 1.5, 1.7, 3.5, 4])
    assert np.allclose(sw.quantile([[1, 10], [3, 30], [2, 20]], 0.5, axis=0), [2, 20])
    assert sw.quantile([1, np.nan, 3], 0.5) == 2


def test_weighted_quantile_with_equal_weights_is_the_plain_quantile():
    q = sw.spatialWaveWeightedQuantile(CURVES, P)
    assert q.shape == (12, len(P))
    assert np.allclose(q, sw.quantile(CURVES, P, axis=1).T, atol=1e-10)
    assert np.allclose(sw.spatialWaveWeightedQuantile(CURVES, P, np.full(300, 7.0)), q)


def test_weighted_quantile_definition_and_invariances():
    assert sw.spatialWaveWeightedQuantile([[1, 2, 3, 4]], [0.5], [1, 1, 1, 5])[0, 0] == pytest.approx(3.5)
    w = RNG.uniform(0.1, 2, 300)
    q = sw.spatialWaveWeightedQuantile(CURVES, P, w)
    order = RNG.permutation(300)
    assert np.allclose(sw.spatialWaveWeightedQuantile(CURVES[:, order], P, w[order]), q)  # order of the curves
    assert np.allclose(sw.spatialWaveWeightedQuantile(CURVES, P, 10 * w), q)  # scale of the weights
    # a curve of weight 2 counts as two copies of weight 1
    x = np.array([[5.0, 1.0, 9.0, 4.0]])
    doubled = sw.spatialWaveWeightedQuantile(np.array([[5.0, 1.0, 9.0, 4.0, 9.0]]), P)
    assert np.allclose(sw.spatialWaveWeightedQuantile(x, P, [1, 1, 2, 1]), doubled)
    # zero weights and NaN values are left out; nothing left gives NaN
    q0 = sw.spatialWaveWeightedQuantile([[1.0, 50.0, 3.0, np.nan]], [0.5], [1, 0, 1, 1])
    assert q0[0, 0] == 2.0
    assert np.isnan(sw.spatialWaveWeightedQuantile([[np.nan, 2.0]], [0.5], [1, 0])[0, 0])


def test_weighted_quantile_errors():
    for args in (([[1, 2]], [1.5]), ([[1, 2]], [0.5], [1]), ([[1, 2]], [0.5], [1, -1]), ([[1, 2]], [])):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWaveWeightedQuantile(*args)
        assert identifier_of(e) == "SpatialWave:WeightedQuantile"


def test_compute_quantiles_splits_calibration_and_forecast():
    data1 = np.column_stack([np.arange(9.0), np.ones(9)])
    curves = CURVES - 75  # some values below zero
    qc, qf, alphas = sw.computeQuantiles(data1, curves, 3)
    assert qc.shape == (9, 23) and qf.shape == (3, 23) and alphas.size == 23
    full = sw.quantile(curves, alphas, axis=1).T
    assert np.allclose(qc, np.where(full[:9] >= 0, full[:9], 0)) and np.allclose(qf, np.where(full[9:] >= 0, full[9:], 0))
    assert np.all(qc >= 0)
    qc0, qf0, _ = sw.computeQuantiles(data1, curves, 0)
    assert qf0.shape == (0, 23) and np.array_equal(qc0, qc)


# ---- weighted interval score ------------------------------------------------------


def manual_wis(y, samples):
    total = 0.5 * abs(y - np.median(samples))
    for alpha in WIS_ALPHAS:
        L, U = sw.quantile(samples, [alpha / 2, 1 - alpha / 2])
        IS = (U - L) + (2 / alpha) * (L - y) * (y < L) + (2 / alpha) * (y - U) * (y > U)
        total += (alpha / 2) * IS
    return total / (len(WIS_ALPHAS) + 0.5)


def test_wis_matches_its_definition():
    obs = np.array([70.0, 82, 95, 60, 81, 120, 79, 80, 77, 90, 150, 30])
    data1 = np.column_stack([np.arange(9.0), obs[:9]])
    latest = np.column_stack([np.arange(12.0), obs])
    WISC, WISFS, qc, qf = sw.computeWIS(data1, latest, CURVES, 3)
    each = np.array([manual_wis(obs[i], CURVES[i]) for i in range(12)])
    assert WISC == pytest.approx(each[:9].mean(), rel=1e-12)
    assert WISFS[:, 0].tolist() == [1, 2, 3]
    assert np.allclose(WISFS[:, 1], [each[9], each[9:11].mean(), each[9:12].mean()])
    assert qc.shape == (9, 23) and qf.shape == (3, 23)
    # no forecast period
    WISC0, WISFS0, _, _ = sw.computeWIS(data1, data1, CURVES[:9], 0)
    assert WISC0 == pytest.approx(WISC) and WISFS0.shape == (0, 2)
    # a point forecast: WIS reduces to a multiple of the absolute error
    point = np.full((9, 5), 100.0)
    w, _, _, _ = sw.computeWIS(data1, data1, point, 0)
    expected = np.mean((0.5 * np.abs(obs[:9] - 100) + np.sum([np.abs(obs[:9] - 100) for _ in WIS_ALPHAS], axis=0)) / 11.5)
    assert w == pytest.approx(expected)


def test_performance_metrics():
    obs = np.array([70.0, 82, 95, 60, 81, 120, 79, 80, 77, 90, 150, 30])
    data1 = np.column_stack([np.arange(9.0), obs[:9]])
    latest = np.column_stack([np.arange(12.0), obs])
    traj = CURVES[:, :40] + 0.5
    r = sw.computeforecastperformance(data1, latest, traj, CURVES, 3)
    RMSEc, MSEc, MAEc, PIc, MISc, RMSEF, MSEF, MAEF, PIF, MISF = r
    med = np.median(traj, axis=1)
    L = sw.quantile(CURVES, 0.025, axis=1)
    U = sw.quantile(CURVES, 0.975, axis=1)
    err = obs - med
    assert MSEc == pytest.approx(np.mean(err[:9] ** 2)) and RMSEc == pytest.approx(np.sqrt(MSEc))
    assert MAEc == pytest.approx(np.mean(np.abs(err[:9])))
    inside = (obs >= L) & (obs <= U)
    assert PIc == pytest.approx(100 * inside[:9].mean())
    IS = (U - L) + 40 * (L - obs) * (obs < L) + 40 * (obs - U) * (obs > U)
    assert MISc == pytest.approx(IS[:9].mean())
    for h in (1, 2, 3):
        assert MAEF[h - 1].tolist() == pytest.approx([h, np.mean(np.abs(err[9 : 9 + h]))])
        assert MSEF[h - 1, 1] == pytest.approx(np.mean(err[9 : 9 + h] ** 2))
        assert RMSEF[h - 1, 1] == pytest.approx(np.sqrt(MSEF[h - 1, 1]))
        assert PIF[h - 1, 1] == pytest.approx(100 * inside[9 : 9 + h].mean())
        assert MISF[h - 1, 1] == pytest.approx(IS[9 : 9 + h].mean())
    r0 = sw.computeforecastperformance(data1, data1, traj[:9], CURVES[:9], 0)
    assert r0[2] == pytest.approx(MAEc) and r0[7].shape == (0, 2)


def test_weights_enter_the_scores():
    obs = np.full(12, 80.0)
    data1 = np.column_stack([np.arange(12.0), obs])
    w = np.zeros(300)
    w[:150] = 1  # only the first half of the curves counts
    a = sw.computeWIS(data1, data1, CURVES, 0, w)[0]
    b = sw.computeWIS(data1, data1, CURVES[:, :150], 0)[0]
    assert a == pytest.approx(b, rel=1e-12)
    pa = sw.computeforecastperformance(data1, data1, CURVES, CURVES, 0, w, w)
    pb = sw.computeforecastperformance(data1, data1, CURVES[:, :150], CURVES[:, :150], 0)
    assert np.allclose(pa[:5], pb[:5])


# ---- baseline (the numbers of the README) ----------------------------------------


def test_baseline_of_the_quick_start(covid_series, input_dir):
    # The two deterministic checks of the README of the MATLAB toolbox.
    latest = np.loadtxt(os.path.join(input_dir, "cumulative-daily-coronavirus-cases-USA-05-31-2021.txt"), ndmin=2)[:, 51]
    later = np.diff(latest)[74:104]  # May 12 to June 10, 2020
    assert covid_series.size == 75 and np.sum(covid_series[-7:]) == 166615
    B = sw.spatialWaveBaselineForecast(covid_series, 30, 7)
    assert B.level == pytest.approx(23802.142857142857) and round(B.level, 2) == 23802.14
    assert np.all(B.point == B.level) and B.window == 7
    assert round(float(np.mean(np.abs(later - B.point))), 2) == 2956.69
    assert B.samples.shape == (30, 200) and np.all(B.samples >= 0)
    # the same observations through getData, as the forecast function reads them
    data2 = sw.getData(1, "daily", "coronavirus", "cases", "USA", 1, [2020, 2, 27], [2021, 5, 31], [2020, 5, 12], 52, 30,
                       input_dir)  # fmt: skip
    assert np.array_equal(data2, later)


def test_baseline_rules():
    y = np.array([3.0, 5, 4, 8, 7, 9, 12, 10])
    B = sw.spatialWaveBaselineForecast(y, 2, 1)
    assert B.level == 10 and B.nErrors.tolist() == [7, 6]
    e1 = np.diff(y)
    both = np.sort(np.concatenate([e1, -e1]))
    assert np.allclose(B.samples[0], np.maximum(10 + sw.quantile(both, (np.arange(200) + 0.5) / 200), 0))
    # too few errors at a long horizon: those of the longest shorter horizon are borrowed
    B = sw.spatialWaveBaselineForecast(y, 5, 1)
    assert B.nErrors.tolist() == [7, 6, 5, 5, 5] and B.borrowed.tolist() == [False, False, False, True, True]
    assert np.array_equal(B.samples[3], B.samples[2])
    # no horizon with five errors: the uncertainty is not defined
    B = sw.spatialWaveBaselineForecast(y[:4], 2, 1)
    assert np.all(np.isnan(B.samples)) and B.level == 8
    assert sw.spatialWaveBaselineForecast(y, 1, 50).window == 8
    for args in (([], 1, 1), (y, 0, 1), (y, 1, 0), (y, 1.5, 1)):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWaveBaselineForecast(*args)
        assert identifier_of(e) == "SpatialWave:Baseline"


# ---- ensemble weights ---------------------------------------------------------------

RMSES = np.array([[4, 18397.2, 1, 1343.27], [4, 18397.2, 2, 1345.32], [6, 220.7, 2, 1346.88], [6, 220.7, 1, 1353.92]])


def test_ensemble_weights():
    ranks = [1, 2, 3]
    AICc = RMSES[:3, 3]
    assert np.allclose(sw.spatialWaveEnsembleWeights(-1, RMSES, ranks), [1 / 3] * 3)
    w = sw.spatialWaveEnsembleWeights(1, RMSES, ranks)
    rel = np.exp(-(AICc - AICc.min()) / 2)
    assert np.allclose(w, rel / rel.sum()) and w[0] > w[1] > w[2] and w.sum() == pytest.approx(1)
    with pytest.warns(SpatialWaveWarning, match="WeightCodeZero"):
        assert np.allclose(sw.spatialWaveEnsembleWeights(0, RMSES, ranks), w)
    assert np.allclose(sw.spatialWaveEnsembleWeights(2, RMSES, ranks, [1.0, 2.0, 4.0]), np.array([4, 2, 1]) / 7)
    expected = np.exp(-np.array([1., 2., 4.]) / 2)
    result = sw.spatialWaveEnsembleWeights("softmax_calibration_wis", RMSES, ranks, [1., 2., 4.], [99., 2., 1.])
    np.testing.assert_allclose(result, expected / expected.sum())
    for args in ((5, RMSES, ranks), (2, RMSES, ranks, [1.0, 2.0]), (2, RMSES, ranks, [1.0, 0.0, 2.0]), (3, RMSES, ranks)):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWaveEnsembleWeights(*args)
        assert identifier_of(e) == "SpatialWave:EnsembleWeights"
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveEnsembleWeights(1, RMSES, [])
    assert identifier_of(e) == "SpatialWave:InvalidModelSelection"


def test_aicc_weights_of_selected_ranks():
    w = sw.getSpatialWaveAICcWeights(RMSES, [4, 2], 1)  # in the order of the selection
    a = RMSES[[3, 1], 3]
    rel = np.exp(-0.5 * (a - a.min()))
    assert np.allclose(w, rel / rel.sum()) and w[1] > w[0]
    w0 = sw.getSpatialWaveAICcWeights(RMSES, [1, 2, 3, 4], 0)  # legacy inverse-AICc weights
    assert np.allclose(w0, (1 / RMSES[:, 3]) / np.sum(1 / RMSES[:, 3]))
    negative = RMSES.copy()
    negative[:, 3] -= 2000
    assert sw.getSpatialWaveAICcWeights(negative, [1, 2], 1).sum() == pytest.approx(1)
    cases = [
        ((RMSES[:, :3], [1], 1), "SpatialWave:InvalidRankingMatrix"),
        ((RMSES, [], 1), "SpatialWave:InvalidModelSelection"),
        ((RMSES, [1, 1], 1), "SpatialWave:InvalidModelSelection"),
        ((RMSES, [0, 1], 1), "SpatialWave:InvalidModelSelection"),
        ((RMSES, [1.5], 1), "SpatialWave:InvalidModelSelection"),
        ((RMSES, [5], 1), "SpatialWave:InvalidModelSelection"),
        ((RMSES, [1], 2), "SpatialWave:InvalidAICcWeightType"),
        ((negative, [1, 2], 0), "SpatialWave:NonpositiveInverseAICc"),
    ]
    for args, identifier in cases:
        with pytest.raises(SpatialWaveError) as e:
            sw.getSpatialWaveAICcWeights(*args)
        assert identifier_of(e) == identifier
    infinite = RMSES.copy()
    infinite[1, 3] = np.inf
    with pytest.raises(SpatialWaveError) as e:
        sw.getSpatialWaveAICcWeights(infinite, [1, 2], 1)
    assert identifier_of(e) == "SpatialWave:NonfiniteAICc"
    assert sw.getSpatialWaveAICcWeights(infinite, [1, 3], 1).size == 2  # only selected rows must be finite


# ---- scores from quantiles; intervals for model error -----------------------------------


def test_quantile_scores_agree_with_computeWIS():
    rs = np.random.default_rng(11)
    nc, h, M = 12, 6, 400
    curves = np.abs(100 + 15 * rs.standard_normal((nc + h, M)))
    data1 = np.column_stack([np.arange(nc, dtype=float), 100 + rs.standard_normal(nc)])
    later = np.column_stack([np.arange(nc + h, dtype=float), np.concatenate([data1[:, 1], 100 + 20 * rs.standard_normal(h)])])
    WISC, WISFS, quantilesc, quantilesf = sw.computeWIS(data1, later, curves, h)
    perf = sw.computeforecastperformance(data1, later, curves, curves, h)
    wisStep, insideStep, levels = sw.spatialWaveQuantileScores(quantilesf, later[nc:, 1])
    assert levels.size == 23 and levels[11] == 0.5
    assert np.allclose(np.cumsum(wisStep) / np.arange(1, h + 1), WISFS[:, 1], rtol=1e-10)
    assert np.allclose(100 * np.cumsum(insideStep) / np.arange(1, h + 1), perf[8][:, 1], rtol=1e-10)
    # a step with a quantile that is not finite gets NaN
    broken = quantilesf.copy()
    broken[2, 5] = np.nan
    w2, i2, _ = sw.spatialWaveQuantileScores(broken, later[nc:, 1])
    assert np.isnan(w2[2]) and np.isnan(i2[2]) and np.allclose(np.delete(w2, 2), np.delete(wisStep, 2))
    for args in ((quantilesf[:, :22], later[nc:, 1]), (quantilesf, later[nc:-1, 1])):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWaveQuantileScores(*args)
        assert identifier_of(e) == "SpatialWave:QuantileScores"


def _rolling_forecasts(nDates=14, H=3, bias=25.0):
    """Quantile forecasts of one model and a baseline: median 100, 95% half-width 10, observations 'bias' away."""
    z = np.array([-2.3263, -1.96, -1.6449, -1.2816, -1.0364, -0.8416, -0.6745, -0.5244, -0.3853, -0.2533, -0.1257,
                  0, 0.1257, 0.2533, 0.3853, 0.5244, 0.6745, 0.8416, 1.0364, 1.2816, 1.6449, 1.96, 2.3263])  # fmt: skip
    rows = []
    for d in range(1, nDates + 1):
        for h in range(1, H + 1):
            y = 100 + bias * (-1) ** (d + h)
            rows.append(np.concatenate([[d, 0, h, y], 100 + (40 / 1.96) * z]))  # baseline: wide
            rows.append(np.concatenate([[d, 1, h, y], 100 + (10 / 1.96) * z]))  # model: too narrow
    return np.array(rows)


def test_forecast_scores_reproduce_the_scores_of_the_quantiles():
    fc = _rolling_forecasts()
    original = np.column_stack([fc[:, 0:3], np.full((fc.shape[0], 5), 7.0)])
    scores = sw.spatialWaveForecastScores(fc, original)
    assert np.all(scores[:, 3:5] == 7.0)  # MAE and MSE are copied
    model = scores[scores[:, 1] == 1]
    base = scores[scores[:, 1] == 0]
    assert np.all(model[:, 5] == 0) and np.all(base[:, 5] == 100)  # coverage of the 95% interval
    assert np.allclose(model[:, 7], base[:, 6]) and np.allclose(base[:, 7], base[:, 6])  # WIS of the baseline alongside
    one = fc[(fc[:, 0] == 3) & (fc[:, 1] == 1)]
    wisStep, _, _ = sw.spatialWaveQuantileScores(one[:, 4:], one[:, 3])
    mine = scores[(scores[:, 0] == 3) & (scores[:, 1] == 1)]
    assert np.allclose(mine[:, 6], np.cumsum(wisStep) / np.arange(1, 4))
    bad = fc[fc[:, 2] != 2]
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveForecastScores(bad, original)
    assert identifier_of(e) == "SpatialWave:ForecastScores"


def test_model_error_intervals_widen_only_with_enough_past_errors():
    fc = _rolling_forecasts()
    settings = dict(modelErrorWindow=0, modelErrorMinErrors=5, modelErrorMaxScale=20)
    wide, scales = sw.spatialWaveModelErrorIntervals(fc, 1, settings)
    model = fc[:, 1] == 1
    assert np.array_equal(wide[~model], fc[~model]) and np.all(scales[~model, 3] == 1)  # the baseline is left alone
    # step h of date D can use the dates d with d + h <= D: D - h past errors
    assert np.array_equal(scales[model, 4], np.maximum(fc[model, 0] - fc[model, 2], 0))
    widened = model & (scales[:, 4] >= 5)
    assert np.allclose(scales[widened, 3], 2.5) and np.all(scales[model & ~widened, 3] == 1)
    assert np.allclose(wide[widened, 4 + 11], 100)  # the median stays
    assert np.allclose(wide[widened, 4 + 21], 125) and np.allclose(wide[widened, 4 + 1], 75)
    assert np.array_equal(wide[model & ~widened], fc[model & ~widened])
    # the largest widening factor is respected, and quantiles do not go below 0
    capped, s2 = sw.spatialWaveModelErrorIntervals(fc, 1, dict(settings, modelErrorMaxScale=1.5))
    assert np.allclose(s2[widened, 3], 1.5)
    low = fc.copy()
    low[:, 4:] -= 95
    low[:, 3] -= 95
    assert np.min(sw.spatialWaveModelErrorIntervals(low, 1, settings)[0][:, 4:][widened]) == 0
    # weekly data: an observation is known DT days per step later
    _, weekly = sw.spatialWaveModelErrorIntervals(fc, 7, settings)
    assert np.array_equal(weekly[model, 4], np.maximum(fc[model, 0] - 7 * fc[model, 2], 0))
    for args in ((fc[:, :26], 1), (fc, 0)):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWaveModelErrorIntervals(*args)
        assert identifier_of(e) == "SpatialWave:ModelErrorIntervals"
