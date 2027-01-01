"""Spatial threshold regression checks shared with testSpatialWaveAdaptiveThreshold.m."""

from pathlib import Path
import numpy as np
import pytest
from scipy.special import gammaln

import spatialwavepredict as sw
from spatialwavepredict.io import load_mat, readtable
from spatialwavepredict.refinement import _minima, _midpoint, _Point, _refine_bracket

DATA = np.r_[1, 2, 2, 2, 3, np.full(11, 4)]
FIXED = dict(adaptiveMultiStart=False, rLB=2, rUB=2, pLB=0, pUB=0)


def screen(folder, y=DATA, cap=2, fixed=0, flag=0, method=1, overrides=None, rng=None, save=False):
    settings = dict(FIXED, adaptiveThreshold=True)
    settings.update(overrides or {})
    n = len(y)
    return sw.fittingModifiedLogisticFunctionPatchABC(
        "adaptive.txt", np.column_stack([np.arange(n), y]), 1, np.arange(1, n+1),
        1, flag, [1, 2], 2, method1=method, dist1=method if method in (3, 4, 5, 6) else 1, npatches_fixed=cap,
        onset_fixed=fixed, smoothfactor1=1, calibrationperiod1=n, fit_settings=settings,
        output_dir=folder, save=save, plot=False, verbose=False, rng=rng)


def test_refinement_replaces_one_parent_and_preserves_grid(tmp_path):
    rand = np.random.default_rng(42)
    ranks, params, active, threshold, family, p, result = screen(
        tmp_path, overrides=dict(plotThresholdSensitivity=True), rng=rand, save=True)
    later = rand.random(4)
    assert active == 2 and family == 1 and result.patchCap == 2
    assert threshold == pytest.approx(7.95625)
    assert ranks[0, 3] < result.coarseRMSES[0, 3]
    assert np.array_equal(p, params[0])
    assert np.all(ranks[:, 2] == 1)
    profile, summary = result.refinementProfile, result.refinementSummary
    assert summary[0, 6:8].tolist() == [5, 1]
    assert len(ranks) == len(result.coarseRMSES)
    assert np.all(profile[profile[:, 3] > 0, 4] > 1)
    assert np.isnan(profile[profile[:, 8] == 1][:, [6, 10]]).all()
    for record in summary:
        rows = profile[profile[:, 2] == record[2]]
        assert len(rows) <= 1 + 2*record[6]
        assert rows[0, 3] == 0 and rows[0, 4] == record[2]
        assert rows[:, 9].sum() == 1
        chosen = rows[rows[:, 9] == 1][0]
        assert chosen[5] == np.nanmin(rows[:, 5]) <= record[4]
        assert any(np.array_equal(r, chosen[[8, 4, 1, 5]]) for r in ranks)
    # Direct analytic likelihood after conditioning on the initial count.
    event = (threshold-1)/2
    mean = 2*(1+np.diff(np.maximum(np.arange(16)-event, 0)))
    score = 2*np.sum(mean-DATA[1:]*np.log(mean)+gammaln(DATA[1:]+1))+2+4/13
    assert ranks[0, 3] == pytest.approx(score, abs=1e-6)
    best = profile[(profile[:, 4] == threshold) & (profile[:, 9] == 1)][0]
    np.testing.assert_allclose(best[[6, 10, 11, 12, 13]], [event, event, 1, 2*event, 15-2*event])
    np.testing.assert_allclose(best[16:], [2, 0, 0, event])
    assert np.array_equal(rows[:, 17], rows[:, 8] != rows[0, 8])
    saved = load_mat(result.file)
    np.testing.assert_array_equal(saved.RMSES, ranks)
    np.testing.assert_array_equal(saved.PS, params)
    assert saved.fitSettings.adaptiveThreshold
    assert Path(result.sensitivityFile).read_bytes().startswith(b"\x89PNG")
    for name in ("refinementProfile", "refinementSummary"):
        keys, raw = readtable(result.file[:-4]+"-"+name+".csv")
        assert keys == list(result[name+"Columns"])
        np.testing.assert_array_equal(raw, result[name])
        np.testing.assert_array_equal(saved[name], result[name])
    rand = np.random.default_rng(42)
    off = screen(tmp_path, overrides=dict(adaptiveThreshold=False), rng=rand, save=True)
    np.testing.assert_array_equal(off[0], result.coarseRMSES)
    np.testing.assert_array_equal(off[1], result.coarsePS)
    np.testing.assert_array_equal(rand.random(4), later)
    assert not list(tmp_path.glob("*.csv")) and not list(tmp_path.glob("*.png"))


def test_free_rate_search_can_retain_grid_minimum(tmp_path):
    # Same fixture as testSpatialWaveAdaptiveThreshold(true) in MATLAB.
    ranks, _, active, theta, _, p, result = screen(
        tmp_path, overrides=dict(rLB=1.9, rUB=2.1), rng=np.random.default_rng(1))
    assert active == 2 and abs(p[0]-2) < .02 and np.any(result.fitDiagnostics[:, 10] > 0)
    assert ranks[0, 3] <= result.coarseRMSES[0, 3]
    profile = result.refinementProfile
    best, = profile[(profile[:, 9] == 1) & (profile[:, 4] == theta)]
    rows = profile[profile[:, 2] == best[2]]
    valid = rows[rows[:, 7] == 1]
    assert np.any(valid[:, 3] > 0)
    assert best[5] == ranks[0, 3] == np.min(valid[:, 5])
    if best[5] == rows[0, 5]:
        assert best[3] == 0 and theta == best[2]
    # Two fitted parameters, the threshold and growth rate. Condition on y[0].
    onset = (theta-1)/p[0]
    means = p[0]*(1+np.diff(np.maximum(np.arange(len(DATA))-onset, 0)))
    n, k = len(means), 2
    score = 2*np.sum(means-DATA[1:]*np.log(means)+gammaln(DATA[1:]+1)) + 2*k + 2*k*(k+1)/(n-k-1)
    assert best[5] == pytest.approx(score, abs=1e-6)


def test_partial_wave_and_disabled_diagnostics(tmp_path):
    y = np.array([1, 2, 2, 2, 2, 2, 3, 4, 4, 4])
    ranks, _, active, th, _, _, s = screen(tmp_path, y, cap=6, overrides=dict(checkPatchLimit=False))
    assert s.patchCap == 6 and active == 2 and th == pytest.approx(11.9375)
    assert ranks[0, 3] < s.coarseRMSES[0, 3]
    assert np.all(s.refinementProfile[:, 0] == 6)
    assert np.isnan(s.refinementProfile[:, 11:14]).all()
    best = s.refinementProfile[s.refinementProfile[:, 4] == th][0]
    assert best[16] == 2 and np.isnan(best[20:24]).all()


@pytest.mark.parametrize("cap,mode", [(1, 0), (3, 1)])
def test_single_and_synchronous_skip_probes(tmp_path, cap, mode):
    r = screen(tmp_path, cap=cap, fixed=mode, save=True, overrides=dict(plotThresholdSensitivity=True))
    np.testing.assert_array_equal(r[0], r[-1].coarseRMSES)
    assert r[-1].refinementProfile.shape == (0, 18)
    assert r[-1].refinementSummary.shape == (0, 10)
    assert len(list(tmp_path.iterdir())) == 1


def test_families_have_separate_budgets_and_pearson_headers(tmp_path):
    res = screen(tmp_path, [1, 1, 1, 2, 3, 4, 6, 7, 9, 11, 13, 15], cap=3, flag=3, method=2,
                 overrides=dict(rLB=.4, rUB=.4, pLB=1, pUB=1, KLB=100, KUB=100, qLB=.3, qUB=.3,
                                refineMaxMinima=1, refineMaxRounds=1), save=True)[-1]
    assert res.refinementSummary[:, 1].tolist() == [1, 2]
    assert np.all(res.refinementSummary[:, 6] == 1)
    assert res.refinementProfileColumns[5] == "penalized_pearson_chi2"
    assert res.refinementSummaryColumns[4] == "coarse_penalized_pearson_chi2"
    assert "AICc" not in "".join(res.refinementSummaryColumns)


def test_plateaus_boundaries_and_numerical_resolution():
    scores = np.array([2, 2, 3, np.inf, 1, 2, 1])
    assert _minima(scores, 3).tolist() == [4, 6, 0]
    assert _midpoint(0, 1.5, 1) == 1.25
    assert _midpoint(0, 7, 1) == 3.5  # preserve meaningful values even below I0
    assert _midpoint(7, np.nextafter(7., 8.), 1) is None


@pytest.mark.parametrize("change", ["failed", "active", "binding", "diagnostic", "tie", "stable"])
def test_stopping_and_no_replacement_on_ties(change):
    cfg = sw.spatialWaveFitSettings(dict(refineMaxRounds=1))
    ctx = sw.Struct(npatches=6, typedecline1=1, I0=10)
    def point(t):
        return _Point(t, np.ones(7), 5., n_active=3, last=1., binding=False, status="ok")
    def evaluate(q, starts):
        p = point(q)
        if change == "failed":
            return _Point(q)
        if change == "active":
            p.n_active = 4
        if change == "binding":
            p.binding = True
        if change == "diagnostic":
            p.status = "failed"
        if change == "stable":
            p.score = 4.999
        return p
    parent = point(4.)
    best, trace, record = _refine_bracket(_Point(0), parent, _Point(10), ctx, cfg, evaluate)
    assert len(trace) == 3
    assert record[7] == (1 if change in ("tie", "stable") else 2)
    assert (best is parent) == (change != "stable")
    assert sum(row[9] for row in trace) == 1


@pytest.mark.parametrize("key,value", [
    ("adaptiveThreshold", 3), ("plotThresholdSensitivity", -1), ("checkPatchLimit", np.nan),
    ("refineMaxMinima", 1.5), ("refineMaxRounds", 0), ("refineAICcTol", np.inf),
    ("refineOnsetTol", -.1), ("refineOnsetTol", np.nan)])
def test_bad_controls(key, value):
    with pytest.raises(sw.SpatialWaveError, match=key):
        sw.spatialWaveFitSettings({key: value})


def test_mutated_settings_are_validated():
    from spatialwavepredict.settings import resolve_fit_settings
    cfg = sw.spatialWaveFitSettings(dict(adaptiveThreshold=True))
    cfg.refineMaxRounds = 1.0
    assert type(resolve_fit_settings(cfg).refineMaxRounds) is int
    cfg.refineMaxRounds = 0
    with pytest.raises(sw.SpatialWaveError, match="refineMaxRounds"):
        resolve_fit_settings(cfg)


def test_cache_controls():
    saved = dict(fitRevision=sw.spatialWaveFitRevision(), fitSettings=sw.spatialWaveFitSettings(dict(adaptiveThreshold=False)))
    assert sw.spatialWaveFitSignature(saved, dict(adaptiveThreshold=False, plotThresholdSensitivity=True, refineMaxRounds=1))[0]
    assert not sw.spatialWaveFitSignature(saved, dict(adaptiveThreshold=True))[0]
    assert not sw.spatialWaveFitSignature(saved, dict(checkPatchLimit=False))[0]
    saved["fitSettings"].adaptiveThreshold = True
    assert not sw.spatialWaveFitSignature(saved, dict(adaptiveThreshold=True, refineMaxRounds=1))[0]
    assert sw.spatialWaveFitSignature(saved, dict(adaptiveThreshold=True, plotThresholdSensitivity=True))[0]
    assert not sw.spatialWaveFitSignature(dict(saved, fitRevision="SW-15"), dict(adaptiveThreshold=True))[0]
    del saved["fitSettings"].refineMaxRounds
    assert not sw.spatialWaveFitSignature(saved, dict(adaptiveThreshold=True))[0]


def test_adaptive_rank_bootstrap_and_forecast_roundtrip(tmp_path):
    from spatialwavepredict.ranking import load_rank_file
    for day, values in [(16, DATA), (19, np.r_[DATA, 5, 5, 6])]:
        np.savetxt(tmp_path/f"daily-demo-cases-Test-01-{day}-2020.txt", values)
    opts = sw.options().replace(cumulative1=0, outbreakx=1, cadregion="Test", caddisease="demo",
                                caddate1="01-16-2020", datevecfirst1=[2020, 1, 1], datevecend1=[2020, 1, 19],
                                calibrationperiod1=16, smoothfactor1=1, npatches_fixed=2, flag1=0,
                                numstartpoints=2, topmodelsx=2, B=8, method1=1)
    common = dict(options=opts, fit_settings=dict(FIXED, adaptiveThreshold=True), input_dir=str(tmp_path),
                  output_dir=str(tmp_path/"out"), plot=False, verbose=False)
    fit = sw.Run_SW_subepidemicFramework(1, "01-16-2020", **common)[0]
    assert len(fit.ranked) == 2
    assert fit.RMSES[0, 1] == pytest.approx(7.95625)
    stored = load_rank_file(fit.files[2])
    assert stored.fitResult.patchCap == 2
    assert stored.fitResult.patchDiagnostic.capBinding is True
    assert stored.fitResult.patchDiagnostic.nextOnset == pytest.approx(6.95625)
    assert stored.fitResult.modelSpec[1] == fit.RMSES[0, 1]
    assert stored.fitResult.AICc == pytest.approx(fit.RMSES[0, 3])
    assert stored.Phatss.shape == (8, 7)
    out = sw.plotForecast_SW_subepidemicFramework(1, "01-16-2020", 3, 1, **common)
    assert np.all(np.isfinite(out[3][:, 2:6]))
    assert np.any(out[3][:, 0] == 102)


@pytest.mark.parametrize("method", range(7))
def test_adaptive_search_by_estimation_method(tmp_path, method):
    y = np.array([1, 2, 1, 6, 1, 5, 0, 9, 3, 2, 10, 1, 4, 7, 2, 6])
    options = dict(refineMaxRounds=2, refineMaxMinima=1, thresholdLowPoints=0, polish=False)
    ranks, params, _, _, _, _, result = screen(tmp_path, y, method=method, overrides=options,
                                              rng=np.random.default_rng(1))
    assert len(result.refinementSummary) == 1 and np.isfinite(ranks).all()
    assert result.refinementSummary[0, 5] <= result.refinementSummary[0, 4]
    if method not in (3, 4, 5):
        return
    from scipy.stats import nbinom

    # Fixed linear growth, conditional on the first count. Independently
    # recompute each negative-binomial likelihood and its AICc penalty.
    for (active, theta, _, score), vector in zip(ranks, params):
        mu = np.full(len(y)-1, 2.)
        if active > 1:
            start = max(0., (theta-1)/2)
            mu += 2*np.diff(np.maximum(np.arange(len(y))-start, 0))
        exponent = vector[6] if method == 5 else method-2
        size = mu**(2-exponent)/vector[5]
        k = 1 + int(method == 5) + int(active > 1)
        expected = -2*nbinom.logpmf(y[1:], size, size/(size+mu)).sum() + 2*k + 2*k*(k+1)/(len(mu)-k-1)
        np.testing.assert_allclose(score, expected, atol=1e-5)
