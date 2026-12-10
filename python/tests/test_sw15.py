"""Regressions for threshold-triggered growth, conditional NB fits and AICc."""
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import nbinom

import spatialwavepredict as sw


def ranked_fit(counts, flag, method, settings, bootstrap=2):
    data = np.column_stack((np.arange(len(counts)), counts))
    common = dict(method1=method, dist1=method, npatches_fixed=1, onset_fixed=0,
                  smoothfactor1=1, fit_settings=settings, plot=False, verbose=False)
    ranking, params, *_ = sw.fittingModifiedLogisticFunctionPatchABC(
        "fixture", data, 1, np.arange(1, len(data)+1), bootstrap, flag, [1], 2,
        calibrationperiod1=len(data), save=False, rng=np.random.default_rng(7), **common)
    return sw.fittingModifiedLogisticFunctionPatchMultiple(
        ranking, np.ones(1), params, data, 1, np.arange(1, len(data)+1), bootstrap, flag, 2, 1,
        rng=np.random.default_rng(17), **common)


def test_ggm_crosses_threshold_independently_of_capacity_and_decline():
    t = np.arange(13)
    for capacity, q, family in [(1, 0, 1), (100, 2, 2)]:
        _, _, cases, _, active = sw.simulateSpatialWave(t, 1, 3, 0, 5, 0, family, .9, 0, 1, capacity, q)
        assert active.nActive == 3
        np.testing.assert_allclose(active.time, [0, 4/.9, 8/.9], atol=1e-7)
        assert cases[-1] == pytest.approx(2.7)
        delayed = sw.simulateSpatialWave(t, 1, 2, 0, 5, 0, family, .9, 0, 1, capacity, q,
                                         extension=dict(extraPatches=1, unlockTime=10))[4]
        assert delayed.time[2] == pytest.approx(10)
    lo, hi, *_ = sw.spatialWaveSearchSpace(t + 1, 0, 0, dict(KLB=100, qUB=2))
    np.testing.assert_array_equal(lo[3:5], hi[3:5])


def test_nb_search_bootstrap_and_ranking_share_the_conditional_likelihood():
    y = np.array([10, 2, 18, 4, 16, 2, 18, 5, 15, 5])
    fits = ranked_fit(y, 0, 3, dict(rLB=10, rUB=10, pLB=0, pUB=0, useParallel=False))
    phat, curves, result, diag = fits[0], fits[4], fits[-2], fits[-1]
    alpha = result.parameters[5]
    assert alpha == pytest.approx(4.82287, abs=.002)
    def neg2log(rows, disp):
        return -2 * nbinom.logpmf(rows, 10 / disp, 1 / (1 + disp)).sum()
    assert result.numParameters == 1  # only alpha
    assert result.AICcFitTerm == pytest.approx(neg2log(y[1:], alpha))
    assert result.AICc == pytest.approx(result.searchAICc)
    assert result.AICc == pytest.approx(neg2log(y[1:], alpha) + 2 + 4/7)
    assert np.all(curves[0] == y[0])
    for b, pars in enumerate(phat):
        adj, _ = sw.spatialWaveAICcAdjustment(3, curves[:, b], 10, pars[5], 0, conditionNB=True)
        assert 2*(diag.fval[b] + adj) == pytest.approx(neg2log(curves[1:, b], pars[5]))


def test_logistic_and_glm_with_fixed_p_get_identical_scores_at_search_and_refit():
    cumulative = np.loadtxt(Path(sw.example_input_dir()) / "cumulative-daily-coronavirus-cases-USA-05-11-2020.txt")
    y = np.diff(cumulative[:, 51])[-30:]
    settings = dict(rLB=.01, rUB=10, pLB=1, pUB=1, useParallel=False)
    results = [ranked_fit(y, flag, 0, settings)[-2] for flag in (3, 1)]
    for result in results:
        assert result.AICc == pytest.approx(629.2974, abs=.001)
        assert result.numParameters == 3  # r, K, profiled Gaussian variance
        assert result.AICc == pytest.approx(result.searchAICc)
    np.testing.assert_allclose(results[0].parameters[[0, 3]], results[1].parameters[[0, 3]], rtol=2e-5)
    assert results[0].AICc == pytest.approx(results[1].AICc, abs=1e-5)


def test_short_window_remains_eligible_with_fixed_growth_parameters():
    y = np.array([10, 4, 7, 6, 9, 8])
    # Six rows give five informative observations. The nominal GRM count
    # would discard this candidate before fitting. Only the variance is free.
    settings = dict(rLB=.2, rUB=.2, pLB=1, pUB=1, aLB=1, aUB=1, KLB=200, KUB=200, useParallel=False)
    result = ranked_fit(y, 2, 0, settings)[-2]
    assert result.numParameters == 1 and np.isfinite(result.AICc)
