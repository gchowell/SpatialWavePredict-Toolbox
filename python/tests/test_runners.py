"""End-to-end tests of the drivers on small configurations (marked slow).

One small quick-start fit (area 52, data to 05-11-2020, 45 calibration
points, 3 sub-epidemics, 10 bootstrap refits) is made once per test module
and read by the tests of the ranking files, the plots, the forecast and the
reproduction number. Other tests fit tiny configurations of their own.

The two numbers of the MATLAB README that depend on the data only are checked
here through the forecast function: the flat baseline of 23,802.14 cases per
day and its MAE of 2,956.69 over the 30 days after May 11, 2020.
"""

import csv
import glob
import math
import os
import shutil
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import stats

import spatialwavepredict as sw
from spatialwavepredict.io import load_mat, readtable, scalar
from spatialwavepredict.ranking import load_rank_file
from spatialwavepredict.utils import Struct, example_input_dir

pytestmark = pytest.mark.slow

AREA = 52
ORIGIN = "05-11-2020"
# Retain Gaussian-noise coverage independent of the quick-start example.
SMALL = dict(dist1=0, numstartpoints=2, B=10, npatches_fixed=3, topmodelsx=3, calibrationperiod1=45)
# Keep the grid and bootstrap fixtures independent of adaptive model selection.
GRID = dict(adaptiveMultiStart=False, adaptiveThreshold=False)
SMALL_SETTINGS = dict(GRID, thresholdLowPoints=2)
TINY = dict(numstartpoints=1, B=6, npatches_fixed=2, topmodelsx=2, calibrationperiod1=30, typedecline2=[1])
TINY_SETTINGS = dict(GRID, thresholdLowPoints=0, firstThresholdStartFactor=1)


def _fit(out, options, settings, area=AREA, origin=ORIGIN, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = sw.Run_SW_subepidemicFramework(
            area, origin, options=options, fit_settings=settings, output_dir=str(out), plot=False, verbose=False, **kw
        )
    return results, caught


def _identifiers(caught):
    return [getattr(w.message, "identifier", None) for w in caught]


# <============================================================================>
# <============================ The small quick start =========================>
# <============================================================================>
@pytest.fixture(scope="module")
def small(tmp_path_factory):
    out = tmp_path_factory.mktemp("small") / "output"
    options = sw.options().replace(**SMALL)
    sw.rng(1)
    results, caught = _fit(out, options, SMALL_SETTINGS)
    return Struct(out=str(out), options=options, settings=SMALL_SETTINGS, results=results, caught=caught)


@pytest.fixture(scope="module")
def small_forecast(small):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outputs = sw.plotForecast_SW_subepidemicFramework(
            AREA, ORIGIN, 30, 1, options=small.options, fit_settings=small.settings, output_dir=small.out,
            plot=True, verbose=False,
        )  # fmt: skip
        figures = sorted(plt.get_fignums())
    return Struct(outputs=outputs, caught=caught, figures=figures)


def _files(out, pattern):
    return sorted(glob.glob(os.path.join(out, pattern)))


def test_fit_returns_one_result_per_area(small):
    assert len(small.results) == 1
    r = small.results[0]
    assert r.outbreakx == AREA and r.caddate1 == ORIGIN
    assert r.RMSES.shape == (3, 4)
    assert r.PS.shape == (3, 7)
    assert np.all(np.diff(r.RMSES[:, 3]) >= 0)  # best first
    np.testing.assert_allclose(r.relativelik_i[0], 1.0)
    np.testing.assert_allclose(r.relativelik_i, np.exp(-0.5 * (r.RMSES[:, 3] - r.RMSES[0, 3])))
    np.testing.assert_allclose(r.evidenceRatio, 1.0 / r.relativelik_i)
    assert r.topmodelsx == 3
    # the search covers the single sub-epidemic and the waves of both families
    assert set(r.searchRMSES[:, 0]) <= {1.0, 2.0, 3.0}
    assert set(r.searchRMSES[:, 2]) == {1.0, 2.0}
    assert np.all(np.isfinite(r.searchRMSES[:, 3]))


def test_fit_writes_the_matlab_file_names(small):
    stem = (
        "npatchesfixed-3-onsetfixed-0-typedecline-3-smoothing-7-daily-coronavirus-cases-USA-state-52-05-11-2020"
        "-flag1-1-method-0-dist-0-calibrationperiod-45"
    )
    names = sorted(os.listdir(small.out))
    expected = ["ABC-original-%s.mat" % stem, "FinalFit-original-%s.mat" % stem] + [
        "modifiedLogisticPatch-original-%s-rank-%d.mat" % (stem, k) for k in (1, 2, 3)
    ]
    for name in expected:
        assert name in names
    # staging folders are removed once the ranking is published
    assert not [n for n in names if n.startswith("tp")]
    assert [os.path.basename(f) for f in small.results[0].files] == expected


def test_final_ranking_is_read_back(small):
    r = small.results[0]
    ranking = sw.loadSpatialWaveFinalRanking(r.search.file)
    assert ranking.schemaVersion == 2
    assert ranking.fitRunId.startswith("tp") and ranking.fitRunId == r.finalRanking.fitRunId
    assert ranking.numModels == 3 and len(ranking.fits) == 3
    np.testing.assert_array_equal(ranking.RMSES, r.RMSES)
    np.testing.assert_array_equal(ranking.PS, r.PS)
    assert sorted(ranking.sourceSelectionOrder) == [1, 2, 3]
    assert ranking.DT == 1
    for k, f in enumerate(ranking.fits, start=1):
        assert f.rank == k
        np.testing.assert_array_equal(f.parameters, r.PS[k - 1])
        np.testing.assert_array_equal(np.r_[f.modelSpec, f.AICc], r.RMSES[k - 1])


def test_rank_files_hold_the_accepted_fit_and_its_refits(small):
    r = small.results[0]
    ranking = sw.loadSpatialWaveFinalRanking(r.search.file)
    for k in (1, 2, 3):
        S = load_rank_file(r.files[1 + k])
        sw.assertSpatialWaveFitIdentity(S.raw, k, ranking)
        assert S.rank1 == k and S.topmodelsx == 3
        assert S.Phatss.shape == (10, 7)
        assert S.curves.shape == (45, 10)
        assert S.data1.shape == (45, 2)
        assert S.fitRevision == sw.spatialWaveFitRevision() == "SW-23"
        np.testing.assert_array_equal(S.P0, r.PS[k - 1])
        assert S.AICc_best == r.RMSES[k - 1, 3]
        assert [S.npatches, S.onset_thr, S.typedecline1] == list(r.RMSES[k - 1, :3])
        assert S.patchCap == sw.spatialWavePatchCap(S.npatches, S.onset_thr, 0, 3)
        # every refit is inside the search bounds
        d = S.bootstrapDiagnostics
        assert np.all(S.Phatss >= d.searchLB - 1e-12) and np.all(S.Phatss <= d.searchUB + 1e-12)
        np.testing.assert_array_equal(S.Phatss[:, 2], 1.0)  # a is fixed for the GLM
        np.testing.assert_array_equal(S.Phatss[:, 5:], 0.0)  # no dispersion for least squares
        # the fit settings are saved and are those of the run
        same, differences = sw.spatialWaveFitSignature(S.raw, sw.spatialWaveFitSettings(small.settings))
        assert same, differences
        assert S.fitSettings["thresholdLowPoints"] == 2


def test_saved_curve_score_and_parameters_agree(small):
    """The accepted curve is the simulation at the saved parameters, and its
    AICc follows from the saved objective value."""
    r = small.results[0]
    for k in (1, 2, 3):
        S = load_rank_file(r.files[1 + k])
        f = S.fitResult
        P = f.parameters
        t = S.data1[:, 0]
        _, _, totinc, _, activation = sw.simulateSpatialWave(
            t, S.data1[0, 1], S.patchCap, 0, S.onset_thr, 1, S.typedecline1, P[0], P[1], P[2], P[3], P[4]
        )
        np.testing.assert_allclose(totinc, f.bestfit, rtol=1e-9, atol=1e-9)
        assert activation.nActive == S.npatches
        # least squares on the 7-day moving average
        target = sw.movmean(S.data1[:, 1], 7)
        np.testing.assert_allclose(f.target, target, rtol=1e-12)
        sse = float(np.sum((target - totinc) ** 2))
        np.testing.assert_allclose(f.objectiveValue, sse, rtol=1e-9)
        # revision SW-12: the complete Gaussian likelihood of days 2 to 45. The curve starts at the first
        # observation and the moving average does not, so the first residual is a constant that is left out.
        assert totinc[0] == pytest.approx(S.data1[0, 1], rel=1e-12) and target[0] != S.data1[0, 1]
        k = sw.get_nparams(0, 0, S.npatches, 1, 1, 0)
        sd = math.sqrt(np.sum((target[1:] - totinc[1:]) ** 2) / 44)
        expected = -2 * stats.norm.logpdf(target[1:], totinc[1:], sd).sum() + 2 * k + 2 * k * (k + 1) / (44 - k - 1)
        np.testing.assert_allclose(f.AICc, expected, rtol=1e-9)
        adjust = sw.spatialWaveAICcAdjustment(0, target, totinc[0])[0]
        np.testing.assert_allclose(f.AICc, sw.getAICc(0, 0, S.npatches, 1, 1, sse, 45, 0, adjust)[0], rtol=1e-10)
        assert f.numParameters == sw.get_nparams(0, 0, S.npatches, 1, 1, 0)


def test_ranked_fit_is_no_worse_than_the_search_candidate(small):
    r = small.results[0]
    ranking = r.finalRanking
    for f in ranking.fits:
        assert f.AICc <= f.searchAICc + 1e-6


def test_fit_identity_guards(small):
    r = small.results[0]
    ranking = sw.loadSpatialWaveFinalRanking(r.search.file)
    S1 = load_mat(r.files[2])
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.assertSpatialWaveFitIdentity(S1, 2, ranking)  # the file of rank 1 is not rank 2
    assert e.value.identifier == "SpatialWave:StaleFinalFitResults"
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.assertSpatialWaveFitIdentity(S1, 4, ranking)
    assert e.value.identifier == "SpatialWave:InvalidModelSelection"
    other = Struct(S1)
    other["fitRunId"] = "tp" + "0" * 32
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.assertSpatialWaveFitIdentity(other, 1, ranking)
    assert e.value.identifier == "SpatialWave:StaleFinalFitResults"
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.assertSpatialWaveFitIdentity(dict(fitRunId=ranking.fitRunId), 1, ranking)
    assert e.value.identifier == "SpatialWave:StaleFinalFitResults"


def test_ranking_reader_guards(small, tmp_path):
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.loadSpatialWaveFinalRanking(str(tmp_path / "something.mat"))
    assert e.value.identifier == "SpatialWave:InvalidRankingFilename"
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.loadSpatialWaveFinalRanking(str(tmp_path / "ABC-original-nothing.mat"))
    assert e.value.identifier == "SpatialWave:FinalFitResultsRequired"
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.finalizeSpatialWaveFits([], [], str(tmp_path / "FinalFit-original-x.mat"))
    assert e.value.identifier == "SpatialWave:InvalidFinalFitFiles"
    # an incomplete manifest is refused
    r = small.results[0]
    bad = tmp_path / "ABC-original-bad.mat"
    shutil.copy(r.files[0], bad)
    manifest = load_mat(r.files[1])
    manifest.pop("fits")
    sw.save_mat(str(tmp_path / "FinalFit-original-bad.mat"), manifest)
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.loadSpatialWaveFinalRanking(str(bad))
    assert e.value.identifier == "SpatialWave:InvalidFinalFitRanking"


def test_finalize_reranks_staged_fits_without_refitting(small, tmp_path):
    """Publishing the three rank files again in another order gives the same
    ranking under a new run identifier."""
    r = small.results[0]
    staged = [r.files[4], r.files[2], r.files[3]]  # ranks 3, 1, 2
    final = [str(tmp_path / ("again-rank-%d.mat" % k)) for k in (1, 2, 3)]
    ranking = sw.finalizeSpatialWaveFits(staged, final, str(tmp_path / "FinalFit-original-again.mat"))
    np.testing.assert_array_equal(ranking.RMSES, r.RMSES)
    np.testing.assert_array_equal(ranking.PS, r.PS)
    np.testing.assert_array_equal(ranking.sourceSelectionOrder, [2, 3, 1])
    assert ranking.fitRunId != r.finalRanking.fitRunId
    again = sw.loadSpatialWaveFinalRanking(str(tmp_path / "ABC-original-again.mat"))
    for k in (1, 2, 3):
        S = load_rank_file(final[k - 1])
        sw.assertSpatialWaveFitIdentity(S.raw, k, again)
        np.testing.assert_array_equal(S.Phatss, load_rank_file(r.files[1 + k]).Phatss)
    # a file of the first run is refused by the second ranking
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.assertSpatialWaveFitIdentity(load_mat(r.files[2]), 1, again)
    assert e.value.identifier == "SpatialWave:StaleFinalFitResults"


def test_plotRankings(small):
    AICcs, RelLik = sw.plotRankings_SW_subepidemicFramework(
        AREA, ORIGIN, options=small.options, output_dir=small.out, verbose=False
    )
    r = small.results[0]
    np.testing.assert_array_equal(np.ravel(AICcs), r.RMSES[:, 3])
    np.testing.assert_allclose(np.ravel(RelLik), r.relativelik_i)
    assert {99, 100} <= set(plt.get_fignums())
    csv = _files(small.out, "AICc-topRanked-*.csv")
    assert len(csv) == 1
    names, table = readtable(csv[0])
    assert names == ["i_th-ranked model", "AICc", "RelativeLikelihood", "neg2_log_likelihood", "complexity_penalty"]
    np.testing.assert_allclose(table[:, 1], table[:, 3] + table[:, 4])
    assert table.shape[0] == 3 and len(names) == table.shape[1]


def test_plotFit(small):
    performance = sw.plotFit_SW_subepidemicFramework(
        AREA, ORIGIN, options=small.options, fit_settings=small.settings, output_dir=small.out, verbose=False
    )
    r = small.results[0]
    assert performance.shape == (3, 7)
    np.testing.assert_array_equal(performance[:, 0], [1, 2, 3])
    np.testing.assert_array_equal(performance[:, 5], r.RMSES[:, 3])
    assert np.all(performance[:, 1] > 0) and np.all(performance[:, 2] >= performance[:, 1])
    assert np.all((performance[:, 3] >= 0) & (performance[:, 3] <= 100))
    assert np.all(performance[:, 4] > 0)
    figures = set(plt.get_fignums())
    assert {101, 102, 103, 201, 202, 203, 300, 400, 500} <= figures
    for prefix in ("performance-calibration-topRanked", "parameters-topRanked", "MCSES-topRanked", "SCIs-topRanked"):
        assert len(_files(small.out, prefix + "-*.csv")) == 1, prefix
    assert len(_files(small.out, "doublingTimes-ranked(*)-*calibrationperiod-45-onsetfixed*.csv")) >= 3
    # the calibration scores of the CSV are those returned
    names, table = readtable(_files(small.out, "performance-calibration-topRanked-*.csv")[0])
    assert "MAE" in names
    np.testing.assert_allclose(table[:, names.index("MAE")], performance[:, 1], rtol=1e-12)


def test_plotForecast_scores_and_baseline(small, small_forecast):
    top, ens, base, scores, ident, quantiles = small_forecast.outputs
    assert top.shape == (3, 7) and ens.shape == (2, 5) and np.size(base) == 4
    # README check: the flat baseline and its MAE depend on the data only
    np.testing.assert_allclose(np.ravel(base)[0], 2956.69, atol=0.005)
    baseline = quantiles[quantiles[:, 0] == 0]
    assert baseline.shape == (30, 26)
    np.testing.assert_allclose(baseline[:, 3 + 11], 23802.14, atol=0.005)  # median of the 23 quantiles
    np.testing.assert_array_equal(baseline[:, 1], np.arange(1, 31))
    # one row per model and horizon; model 0 baseline, k ranked, 100+k ensembles
    assert set(scores[:, 0]) == {0, 1, 2, 3, 102, 103}
    assert scores.shape == (6 * 30, 7)
    full = scores[scores[:, 1] == 30]
    np.testing.assert_allclose(full[0, 2:6], np.ravel(base))
    np.testing.assert_allclose(full[1:4, 2:6], top[:, 1:5])
    np.testing.assert_allclose(full[4:, 2:6], ens[:, 1:5])
    np.testing.assert_allclose(full[:, 6], full[:, 5] / full[0, 5])
    assert full[0, 6] == 1
    # quantiles are ordered and nonnegative
    q = quantiles[:, 3:]
    assert np.all(np.diff(q, axis=1) >= -1e-9) and np.all(q >= 0)
    # the observations are the 30 days after May 11 of the verification file
    latest = np.loadtxt(os.path.join(example_input_dir(), "cumulative-daily-coronavirus-cases-USA-05-31-2021.txt"))
    increments = np.diff(latest[:, AREA - 1])
    observed = baseline[:, 2]
    start = np.flatnonzero(np.isclose(increments, observed[0]))
    assert any(np.allclose(increments[s : s + 30], observed) for s in start)
    # identifiability: [rank, estimated parameters, identified parameters]
    assert ident.shape == (3, 3)
    np.testing.assert_array_equal(ident[:, 0], [1, 2, 3])
    assert np.all(ident[:, 2] <= ident[:, 1])


def test_plotForecast_files_and_figures(small, small_forecast):
    for pattern, count in (
        ("identifiability-*.csv", 1),
        ("quantile-ranked(*)-*horizon-30-*.csv", 3),
        ("ranked(*)-*horizon-30-*.csv", 3),
        ("doublingTimes-ranked(*)-*horizon-30-*.csv", 3),
        ("quantile-Ensemble(*)-*.csv", 2),
        ("doublingTimes-Ensemble(*)-*.csv", 2),
        ("performance-forecasting-topRanked-*.csv", 1),
        ("performance-forecasting-Ensemble-*.csv", 1),
        ("performance-forecasting-byHorizon-*.csv", 1),
        ("Forecast-modifiedLogisticPatch-original-*-forecastingperiod-30-rank-*.mat", 3),
    ):
        assert len(_files(small.out, pattern)) == count, pattern
    assert {10, 11, 500} <= set(small_forecast.figures)
    # dated trajectory file of ranked model 1: calibration then forecast
    names, table = readtable([f for f in _files(small.out, "ranked(1)-*horizon-30-*.csv")][0])
    assert table.shape[0] == 45 + 30
    names, by = readtable(_files(small.out, "performance-forecasting-byHorizon-*.csv")[0])
    assert names == ["model", "horizon", "MAE", "MSE", "Coverage 95%PI", "WIS", "WIS relative to baseline", "baseline_window", "WIS_at_lead", "WIS_through_lead",
        "absolute_error_at_lead", "MAE_through_lead", "squared_error_at_lead", "MSE_through_lead", "coverage95_pct_at_lead", "coverage95_pct_through_lead"]
    np.testing.assert_array_equal(by[:, 7], 7)  # daily series
    np.testing.assert_allclose(by[:, :7], small_forecast.outputs[3], rtol=1e-12)
    for model in np.unique(by[:, 0]):
        group = by[by[:, 0] == model]
        np.testing.assert_allclose(group[:, 9], group[:, 5])
        np.testing.assert_allclose(group[:, 9], np.cumsum(group[:, 8]) / group[:, 1])
        if model:
            prefix = ("quantile-ranked(%d)" % model if model < 100 else
                      "quantile-Ensemble(%d)" % (model-100))
            quantile_file = _files(small.out, prefix + "-*.csv")[0]
            traj_prefix = "ranked(%d)" % model if model < 100 else "Ensemble(%d)" % (model-100)
            headers, trajectory = readtable(_files(small.out, traj_prefix + "-*horizon-30-*.csv")[0])
            forecast = trajectory[-len(group):]
            point = forecast[:, headers.index("point_forecast")]
            np.testing.assert_array_equal(point, forecast[:, headers.index("predictive_median")])
            assert np.all(forecast[:, headers.index("point_score_uses_model_median")] == 0)
            assert np.all(forecast[:, headers.index("predictive_mean")] >= 0)
            assert np.all(np.isfinite(forecast[:, headers.index("model_median")]))
            error = forecast[:, headers.index("data")]-point
            np.testing.assert_allclose(group[:, 2], np.cumsum(abs(error))/group[:, 1])
            np.testing.assert_allclose(group[:, 3], np.cumsum(error**2)/group[:, 1])
            _, quantile_rows = readtable(quantile_file)
            np.testing.assert_allclose(forecast[:, headers.index("predictive_median")], quantile_rows[-len(group):, 11])
            levels = np.array([.01,.025,.05,.10,.15,.20,.25,.30,.35,.40,.45,.50,
                               .55,.60,.65,.70,.75,.80,.85,.90,.95,.975,.99])
            err = small_forecast.outputs[5][small_forecast.outputs[5][:, 0] == model, 2][:, None] - quantile_rows[-len(group):, :23]
            independent = 2*np.mean(np.maximum(levels*err,(levels-1)*err),axis=1)
            np.testing.assert_allclose(group[:, 8], independent, rtol=1e-10, atol=1e-10)
        for single, running in [(10, 11), (12, 13), (14, 15)]:
            np.testing.assert_allclose(np.cumsum(group[:, single]) / group[:, 1], group[:, running])


def test_forecast_curves_extend_the_calibration_curves(small, small_forecast):
    # Request the forecast that writes the 30-step files even on an isolated test worker.
    r = small.results[0]
    for k in (1, 2, 3):
        F = load_mat(_files(small.out, "Forecast-*-forecastingperiod-30-rank-%d.mat" % k)[0])
        S = load_rank_file(r.files[1 + k])
        assert F["fitRunId"] == S.fitRunId
        names = [n for n in F if np.ndim(F[n]) == 2 and np.shape(F[n]) == (75, 10)]
        assert names, list(F)


def test_plotForecast_without_scores_and_with_horizon_zero(small):
    outputs = sw.plotForecast_SW_subepidemicFramework(
        AREA, ORIGIN, 14, -1, options=small.options, fit_settings=small.settings, output_dir=small.out, plot=False,
        verbose=False, options_forecast=sw.options_forecast().replace(getperformance=0),
    )  # fmt: skip
    top, ens, base, scores, ident, quantiles = outputs
    assert np.size(scores) == 0 and np.size(base) == 0
    assert ident.shape == (3, 3)
    assert len(_files(small.out, "quantile-ranked(*)-*horizon-14-*.csv")) == 3
    outputs = sw.plotForecast_SW_subepidemicFramework(
        AREA, ORIGIN, 0, 1, options=small.options, fit_settings=small.settings, output_dir=small.out, plot=False,
        verbose=False,
    )  # fmt: skip
    assert np.size(outputs[3]) == 0


def test_ensemble_weights_change_the_ensemble(small):
    args = dict(options=small.options, fit_settings=small.settings, output_dir=small.out, plot=False, verbose=False)
    akaike = sw.plotForecast_SW_subepidemicFramework(AREA, ORIGIN, 30, 1, **args)
    equal = sw.plotForecast_SW_subepidemicFramework(AREA, ORIGIN, 30, -1, **args)
    wis = sw.plotForecast_SW_subepidemicFramework(AREA, ORIGIN, 30, 2, **args)
    # the ranked models do not depend on the weights; the ensembles do
    np.testing.assert_allclose(akaike[0], equal[0])
    np.testing.assert_allclose(akaike[0], wis[0])
    assert not np.allclose(akaike[1][:, 1:], equal[1][:, 1:])
    soft = sw.plotForecast_SW_subepidemicFramework(AREA, ORIGIN, 30, "softmax_calibration_wis", **args)
    np.testing.assert_allclose(soft[0], wis[0])
    audit_path = _files(small.out, "ensemble-weights(3)-*weight_type-3-*.csv")[0]
    with open(audit_path, newline="") as handle:
        audit = list(csv.DictReader(handle))
    assert [row["member"] for row in audit] == ["1", "2", "3"]
    assert all(row["weight_rule"] == "softmax_calibration_wis" and row["weight_code"] == "3" for row in audit)
    scores = np.array([float(row["calibration_wis"]) for row in audit])
    expected = np.exp(-scores / np.median(scores))
    weights = [float(row["weight"]) for row in audit]
    np.testing.assert_allclose(weights, expected / expected.sum())
    assert not np.allclose(weights, (1/scores) / sum(1/scores))
    for weight in (-1, 1, 2):
        assert len(_files(small.out, "Ensemble(2)-*horizon-30-weight_type-%d-*.csv" % weight)) == 1


def test_forecast_is_reproducible(small):
    args = dict(options=small.options, fit_settings=small.settings, output_dir=small.out, plot=False, verbose=False)
    a = sw.plotForecast_SW_subepidemicFramework(AREA, ORIGIN, 30, 1, **args)
    b = sw.plotForecast_SW_subepidemicFramework(AREA, ORIGIN, 30, 1, **args)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)


def test_plotReproductionNumber(small):
    summary = sw.plotReproductionNumber_SW(AREA, ORIGIN, 30, options=small.options, output_dir=small.out, verbose=False)
    assert summary.shape == (3, 13)
    np.testing.assert_array_equal(summary[:, 0], [1, 2, 3])
    np.testing.assert_array_equal(summary[:, 1], 44)  # last time of the calibration period
    np.testing.assert_array_equal(summary[:, 7], 74)
    assert np.all(summary[:, 4] <= summary[:, 3] + 1e-12) and np.all(summary[:, 3] <= summary[:, 5] + 1e-12)
    assert np.all((summary[:, 6] >= 0) & (summary[:, 6] <= 1))
    assert 600 in plt.get_fignums()
    assert len(_files(small.out, "Rt-ranked(*)-*.csv")) == 3
    assert len(_files(small.out, "Rt-summary-*.csv")) == 1
    # another generation interval gives another Rt
    other = sw.plotReproductionNumber_SW(
        AREA, ORIGIN, 30, options=small.options, output_dir=small.out, verbose=False, plot=False,
        options_Rt=sw.options_Rt_sw().replace(mean_GI1=4.0, var_GI1=2.0),
    )  # fmt: skip
    assert not np.allclose(other[:, 2], summary[:, 2])


def test_reproduction_number_of_a_rank_file(small):
    r = small.results[0]
    S = load_rank_file(r.files[2])
    R = sw.spatialWaveReproductionNumber(S, 10)
    assert R.time.size == 44 + 10
    assert R.nRefits == 10 and R.nSkipped == 0
    assert np.sum(R.calibration) == 44
    valid = ~np.isnan(R.estimate)
    assert valid.any() and np.all(R.estimate[valid] > 0)
    assert np.all(R.LB[valid] <= R.UB[valid])


def test_missing_fit_is_reported_by_every_reader(small, tmp_path):
    empty = str(tmp_path / "output")
    os.makedirs(empty)
    for call in (
        lambda: sw.plotRankings_SW_subepidemicFramework(AREA, ORIGIN, options=small.options, output_dir=empty, verbose=False),
        lambda: sw.plotFit_SW_subepidemicFramework(AREA, ORIGIN, options=small.options, output_dir=empty, verbose=False),
        lambda: sw.plotForecast_SW_subepidemicFramework(
            AREA, ORIGIN, 30, 1, options=small.options, output_dir=empty, verbose=False
        ),
    ):
        with pytest.raises(sw.SpatialWaveError) as e:
            call()
        assert e.value.identifier == "SpatialWave:FinalFitResultsRequired"
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.plotReproductionNumber_SW(AREA, ORIGIN, 30, options=small.options, output_dir=empty, verbose=False)
    assert e.value.identifier in ("SpatialWave:RtFitNotFound", "SpatialWave:FinalFitResultsRequired")


def test_make_readme_figures(small, tmp_path):
    folder = str(tmp_path / "images")
    files = sw.make_readme_figures(
        AREA, ORIGIN, 30, 1, folder, options=small.options, fit_settings=small.settings, output_dir=small.out,
        include_rt=True
    )
    names = sorted(os.path.basename(f) for f in files)
    assert names == sorted(
        [
            "relativelikelihood.png", "rankings.png", "model_fit.png", "performance_calibration.png",
            "parameters.png", "forecasts.png", "ensembles.png", "ensemble_forecasts.png",
            "performance_forecast.png", "performance_ensemble.png", "reproductionnumber.png",
        ]
    )  # fmt: skip
    for f in files:
        assert os.path.getsize(f) > 5000, f


# <============================================================================>
# <=========================== Reproducibility ================================>
# <============================================================================>
def _tiny_fit(out, settings=None, **changes):
    options = sw.options().replace(**dict(TINY, **changes))
    merged = dict(TINY_SETTINGS, **(settings or {}))
    results, caught = _fit(out, options, merged)
    return results[0], options, merged, caught


def test_same_seed_same_results_and_parallel_equals_serial(tmp_path):
    a, _, _, _ = _tiny_fit(tmp_path / "a")
    b, _, _, _ = _tiny_fit(tmp_path / "b")
    np.testing.assert_array_equal(a.RMSES, b.RMSES)
    np.testing.assert_array_equal(a.PS, b.PS)
    for k in (1, 2):
        A = load_rank_file(a.files[1 + k])
        B = load_rank_file(b.files[1 + k])
        np.testing.assert_array_equal(A.Phatss, B.Phatss)
        np.testing.assert_array_equal(A.curves, B.curves)
    try:
        c, _, _, _ = _tiny_fit(tmp_path / "c", settings=dict(useParallel=True))
    finally:
        sw.shutdown_pool()
    np.testing.assert_allclose(c.RMSES, a.RMSES, rtol=1e-10)
    np.testing.assert_allclose(c.PS, a.PS, rtol=1e-8)
    for k in (1, 2):
        A = load_rank_file(a.files[1 + k])
        C = load_rank_file(c.files[1 + k])
        np.testing.assert_array_equal(A.curves, C.curves)  # same bootstrap datasets
        np.testing.assert_allclose(C.Phatss, A.Phatss, rtol=1e-8, atol=1e-10)
    # another seed gives other bootstrap datasets
    d, _, _, _ = _tiny_fit(tmp_path / "d", settings=dict(rngSeed=7))
    assert not np.array_equal(load_rank_file(d.files[2]).curves, load_rank_file(a.files[2]).curves)


def test_changed_fit_settings_are_noticed(tmp_path):
    a, options, settings, _ = _tiny_fit(tmp_path / "a")
    S = load_rank_file(a.files[2])
    same, differences = sw.spatialWaveFitSignature(S.raw, sw.spatialWaveFitSettings(settings))
    assert same and not differences
    changed = sw.spatialWaveFitSettings(dict(settings, polish=False))
    same, differences = sw.spatialWaveFitSignature(S.raw, changed)
    assert not same and any("polish" in d for d in differences)


# <============================================================================>
# <================= Other estimation methods and model choices ===============>
# <============================================================================>
@pytest.mark.parametrize(
    "method1, dist1, expected_dist, alpha_free, d_free",
    [
        (0, 1, 1, False, False),  # least squares, Poisson error structure
        (0, 2, 2, False, False),  # least squares, negative binomial error structure from the data
        (1, 0, 1, False, False),  # Poisson likelihood
        (3, 0, 3, True, False),  # NB, variance mean + alpha*mean
        (4, 0, 4, True, False),  # NB, variance mean + alpha*mean^2
        (5, 0, 5, True, True),  # NB, variance mean + alpha*mean^d
        (6, 0, 6, False, False),  # least absolute deviations (default Laplace)
        (6, 1, 1, False, False),  # same objective, explicit Poisson draws
    ],
)
def test_estimation_methods_run_end_to_end(tmp_path, method1, dist1, expected_dist, alpha_free, d_free):
    # the whole first wave (the series starts at the first case), as in the quick start
    r, options, settings, caught = _tiny_fit(
        tmp_path / "out", method1=method1, dist1=dist1, npatches_fixed=1, topmodelsx=1, calibrationperiod1=90,
        numstartpoints=3,
    )  # fmt: skip
    assert r.RMSES.shape == (1, 4)
    assert np.all(np.isfinite(r.RMSES))
    S = load_rank_file(r.files[2])
    if expected_dist is not None:
        assert S.dist1 == expected_dist
    assert (np.ptp(S.Phatss[:, 5]) > 0) == alpha_free
    assert (np.ptp(S.Phatss[:, 6]) > 0) == d_free
    if alpha_free:
        assert np.all(S.Phatss[:, 5] > 0)
    assert np.all(np.isfinite(S.curves))
    if S.dist1 not in (0, 6):  # only normal and Laplace noise can be negative
        assert np.all(S.curves >= 0)
        np.testing.assert_array_equal(S.curves[1:], np.round(S.curves[1:]))
    top, ens, base, scores, ident, quantiles = sw.plotForecast_SW_subepidemicFramework(
        AREA, ORIGIN, 7, 1, options=options, fit_settings=settings, output_dir=str(tmp_path / "out"), plot=False,
        verbose=False,
    )  # fmt: skip
    assert top.shape == (1, 7) and np.all(np.isfinite(top))
    # One component estimates r, p and K, plus any free dispersion parameters.
    assert ident[0, 1] == 3 + int(alpha_free) + int(d_free)
    performance = sw.plotFit_SW_subepidemicFramework(
        AREA, ORIGIN, options=options, fit_settings=settings, output_dir=str(tmp_path / "out"), plot=False,
        verbose=False,
    )  # fmt: skip
    assert performance.shape == (1, 7)


def test_pearson_method(tmp_path):
    """method1 = 2 (Pearson chi-squared) runs with the Poisson error structure
    (dist1 = 1). With dist1 = 0 or 2 nothing sets the noise scale ``factor1``
    of the bootstrap, so the settings are refused before the search starts."""
    changes = dict(method1=2, npatches_fixed=1, topmodelsx=1, calibrationperiod1=90, numstartpoints=3)
    r, _, _, _ = _tiny_fit(tmp_path / "poisson", dist1=1, **changes)
    assert np.all(np.isfinite(r.RMSES))
    assert load_rank_file(r.files[2]).dist1 == 1
    for dist1 in (0, 2):
        with pytest.raises(sw.SpatialWaveError) as e:
            _tiny_fit(tmp_path / ("dist%d" % dist1), dist1=dist1, **changes)
        assert e.value.identifier == "SpatialWave:InvalidSettings"


@pytest.mark.parametrize("flag1", [0, 2, 4, 5])
def test_growth_models_run_end_to_end(tmp_path, flag1):
    r, options, settings, _ = _tiny_fit(tmp_path / "out", flag1=flag1, npatches_fixed=2, topmodelsx=1, B=4)
    assert np.all(np.isfinite(r.RMSES))
    S = load_rank_file(r.files[2])
    assert S.flag1 == flag1
    assert S.fitResult.numParameters == sw.get_nparams(0, 0, S.npatches, flag1, 1, 0)
    if flag1 in (0, 2):
        assert np.all((S.Phatss[:, 1] >= 0) & (S.Phatss[:, 1] <= 1))


def test_fixed_onset_runs_end_to_end(tmp_path):
    r, options, settings, _ = _tiny_fit(tmp_path / "out", onset_fixed=1, npatches_fixed=3, topmodelsx=2)
    np.testing.assert_array_equal(r.RMSES[:, 1], 0)  # no threshold
    assert set(r.searchRMSES[:, 0]) == {1.0, 2.0, 3.0}
    top = sw.plotForecast_SW_subepidemicFramework(
        AREA, ORIGIN, 10, 1, options=options, fit_settings=settings, output_dir=str(tmp_path / "out"), plot=False,
        verbose=False,
    )[0]  # fmt: skip
    assert top.shape == (2, 7)
    S = load_rank_file(r.files[2])
    assert S.onset_fixed == 1 and S.patchCap == S.npatches


def test_weekday_adjustment_end_to_end(tmp_path):
    r, options, settings, _ = _tiny_fit(
        tmp_path / "out", settings=dict(weekdayAdjustment=True), smoothfactor1=1, npatches_fixed=1, topmodelsx=1
    )
    S = load_rank_file(r.files[2])
    assert S.fitSettings["weekdayAdjustment"]
    # the readers estimate the factors again from the saved data and settings
    weekday = sw.spatialWaveWeekdayFactors(S.data1[:, 1], S.fitSettings)
    assert weekday.applied
    factors = weekday.byPosition
    assert factors.size == 7 and abs(np.mean(factors) - 1) < 1e-12 and np.ptp(factors) > 0.01
    assert bool(scalar(load_mat(r.files[0])["weekday"]["applied"]))
    # the fitted curve is the model curve times the factors: it carries the weekly cycle
    P = S.fitResult.parameters
    curve = sw.spatialWaveWeekdayCurve(weekday, 30)
    _, _, totinc, _, _ = sw.simulateSpatialWave(
        S.data1[:, 0], S.data1[0, 1] / curve[0], S.patchCap, 0, S.onset_thr, 1, S.typedecline1, *P[:5]
    )
    np.testing.assert_allclose(S.bestfit, totinc * curve, rtol=1e-8)
    sw.plotRankings_SW_subepidemicFramework(options=options, output_dir=str(tmp_path / "out"), verbose=False)
    panel = plt.figure(100).axes[0]
    np.testing.assert_allclose(panel.lines[0].get_ydata(), S.bestfit, rtol=1e-8)
    plt.close("all")
    top = sw.plotForecast_SW_subepidemicFramework(
        AREA, ORIGIN, 14, 1, options=options, fit_settings=settings, output_dir=str(tmp_path / "out"), plot=False,
        verbose=False,
    )[0]  # fmt: skip
    assert np.all(np.isfinite(top))
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.Run_SW_subepidemicFramework(
            7, None, options=sw.options_mpx(), fit_settings=dict(weekdayAdjustment=True),
            output_dir=str(tmp_path / "weekly"), plot=False, verbose=False,
        )  # fmt: skip
    assert e.value.identifier == "SpatialWave:InvalidSettings"


def test_several_areas_are_fitted_one_by_one(tmp_path):
    options = sw.options().replace(**dict(TINY, npatches_fixed=1, topmodelsx=1, B=4))
    results, _ = _fit(tmp_path / "out", options, TINY_SETTINGS, area=[52, 33])
    assert [r.outbreakx for r in results] == [52, 33]
    names = os.listdir(tmp_path / "out")
    assert sum("state-52-" in n for n in names) == 3 and sum("state-33-" in n for n in names) == 3
    assert not np.allclose(results[0].PS, results[1].PS)


# <============================================================================>
# <=============================== Other datasets =============================>
# <============================================================================>
@pytest.mark.parametrize(
    "preset, area, changes",
    [
        ("options_mpx", 7, dict(B=6, numstartpoints=2)),  # weekly, cumulative file
        ("options_mpox", 1, dict(B=6, numstartpoints=2, npatches_fixed=2)),  # weekly
        ("options_yearly", 1, dict(B=6, numstartpoints=2, topmodelsx=2)),  # yearly placeholder dates
        ("options_SARS", 1, dict(B=6, numstartpoints=2)),  # daily incidence file
        ("options_fmd", 1, dict(B=6, numstartpoints=2, npatches_fixed=2, topmodelsx=2)),  # daily, cumulative file
    ],
)
def test_presets_run_end_to_end(tmp_path, preset, area, changes):
    options = getattr(sw, preset)().replace(**changes)
    out = str(tmp_path / "out")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = sw.Run_SW_subepidemicFramework(
            None, None, options=options, fit_settings=dict(GRID, thresholdLowPoints=1), output_dir=out, plot=False,
            verbose=False,
        )  # fmt: skip
        r = results[0]
        assert r.outbreakx == area
        assert np.all(np.isfinite(r.RMSES[:, 3])) and np.all(np.diff(r.RMSES[:, 3]) >= 0)
        horizon = 4
        outputs = sw.plotForecast_SW_subepidemicFramework(
            None, None, horizon, 1, options=options, fit_settings=dict(GRID, thresholdLowPoints=1), output_dir=out,
            verbose=False,
        )  # fmt: skip
        if preset == "options_SARS":
            for model in np.unique(outputs[5][:, 0]):
                assert outputs[5][outputs[5][:, 0] == model, 2].tolist() == [2, 1, 1, 1]
            partial = sw.plotForecast_SW_subepidemicFramework(
                None, None, 16, 1, options=options, fit_settings=dict(GRID, thresholdLowPoints=1),
                output_dir=out, plot=False, verbose=False)
            for model in np.unique(partial[3][:, 0]):
                scores = partial[3][partial[3][:, 0] == model]
                assert np.isfinite(scores[:14, 2:6]).all()
                assert np.isnan(scores[14:, 2:6]).all()
        if preset == "options_yearly":
            for prefix in ("ranked(1)-", "quantile-ranked(1)-", "Ensemble(2)-", "quantile-Ensemble(2)-"):
                header, rows = readtable(_files(out, prefix + "*.csv")[0])
                assert rows[-horizon:, header.index("year")].tolist() == [2050, 2051, 2052, 2053]
                assert "month" not in header
        assert outputs[0].shape[0] == r.RMSES.shape[0]
        performance = sw.plotFit_SW_subepidemicFramework(
            None, None, options=options, fit_settings=dict(GRID, thresholdLowPoints=1), output_dir=out, verbose=False
        )
        assert performance.shape[0] == r.RMSES.shape[0]
        sw.plotRankings_SW_subepidemicFramework(None, None, options=options, output_dir=out, verbose=False)
    tag = {7: "weekly", 365: "yearly", 1: "daily"}[options.DT]
    assert any(tag in n for n in os.listdir(out))


def test_missing_preset_file_is_reported(tmp_path):
    with pytest.raises((sw.SpatialWaveError, FileNotFoundError)) as e:
        sw.Run_SW_subepidemicFramework(
            None, None, options=sw.options_SARS().replace(caddate1="02-05-2003"), output_dir=str(tmp_path / "out"), plot=False,
            verbose=False,
        )  # fmt: skip
    assert "daily-SARS-cases-Singapore-02-05-2003.txt" in str(e.value)


def test_driver_guards(tmp_path):
    out = str(tmp_path / "out")
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.Run_SW_subepidemicFramework(
            AREA, ORIGIN, options=sw.options().replace(calibrationperiod1=3), output_dir=out, plot=False, verbose=False
        )
    assert e.value.identifier.startswith("SpatialWave:")
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.Run_SW_subepidemicFramework(
            AREA, ORIGIN, options=sw.options().replace(method1=9), output_dir=out, plot=False, verbose=False
        )
    assert e.value.identifier == "SpatialWave:InvalidSettings"
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.Run_SW_subepidemicFramework(
            999, ORIGIN, options=sw.options().replace(**TINY), output_dir=out, plot=False, verbose=False
        )
    assert e.value.identifier.startswith("SpatialWave:")
    assert not os.path.isdir(out) or not os.listdir(out)


# <============================================================================>
# <============================== Rolling forecasts ===========================>
# <============================================================================>
ROLLING = dict(TINY, calibrationperiod1=90, npatches_fixed=1, topmodelsx=1, numstartpoints=2, B=8)


@pytest.fixture(scope="module")
def rolling(tmp_path_factory):
    base = tmp_path_factory.mktemp("rolling")
    out = str(base / "output")
    inp = str(base / "input")  # dated files are written here, not into the repository
    options = sw.options().replace(**ROLLING)
    settings = dict(TINY_SETTINGS, modelErrorIntervals=True, modelErrorMinErrors=2)
    dates = ["04-27-2020", "05-04-2020", "05-11-2020", "05-20-2020"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        R = sw.spatialWaveRollingForecast(
            dates, 7, AREA, 1, options=options, fit_settings=settings, input_dir=inp, output_dir=out, plot=False,
            quiet=True,
        )  # fmt: skip
    return Struct(R=R, out=out, inp=inp, options=options, settings=settings, dates=dates)


def test_rolling_forecast_scores_every_date(rolling):
    R = rolling.R
    assert R.dates == rolling.dates
    assert R.horizon == 7 and R.DT == 1
    status = R.status
    assert status.shape == (4, 7) and len(R.statusColumns) == 7
    np.testing.assert_array_equal(status[:, 0], [sw.datenum(d) for d in rolling.dates])
    np.testing.assert_array_equal(np.diff(status[:, 1]), [7, 7, 9])  # data rows of each date
    # the examples hold a file for the first three dates; the fourth is written from the latest file
    np.testing.assert_array_equal(status[:, 2], [2, 2, 2, 1])
    written = os.path.join(rolling.inp, "cumulative-daily-coronavirus-cases-USA-05-20-2020.txt")
    assert os.listdir(rolling.inp) == [os.path.basename(written)]
    latest = np.loadtxt(os.path.join(example_input_dir(), "cumulative-daily-coronavirus-cases-USA-05-31-2021.txt"))
    np.testing.assert_array_equal(np.loadtxt(written), latest[: int(status[3, 1]), :])
    np.testing.assert_array_equal(status[:, 3], 1)  # new fits
    np.testing.assert_array_equal(status[:, 4], 1)  # all scored
    assert np.all(status[:, 6] > 0)
    # scores: one row per date, model (baseline and ranked 1) and horizon
    assert R.scores.shape == (4 * 2 * 7, 10) and len(R.scoresColumns) == 10
    assert set(R.scores[:, 1]) == {0.0, 1.0}
    assert R.identified.shape == (4, 4)
    assert R.forecasts.shape == (4 * 2 * 7, 27)
    for name in (R.scoresFile, R.summaryFile, R.adjustedScoresFile):
        assert os.path.isfile(name), name
    assert "rolling-forecast-scores-" in R.scoresFile and "04-27-2020-to-05-20-2020" in R.scoresFile
    assert len(_files(rolling.out, "rolling-log-*.txt")) == 4


def test_rolling_summary_averages_the_dates(rolling):
    R = rolling.R
    summary, columns = sw.spatialWaveRollingSummary(R.scores, 7)
    np.testing.assert_array_equal(summary, R.summary)
    assert summary.shape == (2 * 7, 16) and len(columns) == 16
    np.testing.assert_array_equal(summary[:, 13:], 4)
    np.testing.assert_array_equal(summary[:, 2], 4)  # dates with a score
    for model in (0, 1):
        for h in (1, 7):
            rows = R.scores[(R.scores[:, 1] == model) & (R.scores[:, 2] == h)]
            row = summary[(summary[:, 0] == model) & (summary[:, 1] == h)][0]
            np.testing.assert_allclose(row[3], rows[:, 3].mean())  # MAE
            np.testing.assert_allclose(row[4], rows[:, 5].mean())  # coverage
            np.testing.assert_allclose(row[5], rows[:, 6].mean())  # WIS
            np.testing.assert_allclose(row[6], rows[:, 6].mean() / rows[:, 7].mean())  # ratio of means
    base = summary[summary[:, 0] == 0]
    np.testing.assert_allclose(base[:, 6], 1.0)
    # by date: the baseline and, for the model, WIS relative to it and coverage
    assert R.byDate.shape == (4, 5) and len(R.byDateColumns) == 5
    full = R.scores[R.scores[:, 2] == 7]
    np.testing.assert_allclose(R.byDate[:, 1], full[full[:, 1] == 0, 6])
    np.testing.assert_allclose(R.byDate[:, 3], full[full[:, 1] == 1, 6] / full[full[:, 1] == 0, 6])
    # the baseline of May 11 over 7 days, from the data alone
    increments = np.diff(
        np.loadtxt(os.path.join(example_input_dir(), "cumulative-daily-coronavirus-cases-USA-05-31-2021.txt"))[:, 51]
    )
    k = int(R.status[2, 1]) - 1  # increments[k] is the first day after May 11
    flat = increments[k - 7 : k].mean()
    np.testing.assert_allclose(flat, 23802.14, atol=0.005)
    row = R.scores[(R.scores[:, 0] == sw.datenum("05-11-2020")) & (R.scores[:, 1] == 0) & (R.scores[:, 2] == 7)][0]
    np.testing.assert_allclose(row[3], np.mean(np.abs(increments[k : k + 7] - flat)), rtol=1e-9)


def test_rolling_intervals_widened_by_earlier_errors(rolling):
    R = rolling.R
    assert R.adjustedScores.shape == R.scores.shape
    assert R.adjustedSummary.shape == R.summary.shape
    assert R.intervalScales.shape[1] == 5
    scales = R.intervalScales[:, 3]
    assert np.all(scales >= 1) and np.all(scales <= rolling.R.intervalScales[:, 3].max())
    # the first date has no earlier errors: scored as forecast
    first = R.scores[:, 0] == R.status[0, 0]
    np.testing.assert_allclose(R.adjustedScores[first], R.scores[first])
    # the median forecast, and so the MAE, never changes
    np.testing.assert_allclose(R.adjustedScores[:, 3], R.scores[:, 3])
    # widening never lowers the coverage
    assert np.all(R.adjustedScores[:, 5] >= R.scores[:, 5] - 1e-9)


def test_rolling_forecast_reuses_and_replaces_fits(rolling):
    kwargs = dict(options=rolling.options, fit_settings=rolling.settings, input_dir=rolling.inp,
                  output_dir=rolling.out, plot=False, quiet=True)  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = sw.spatialWaveRollingForecast(rolling.dates[:2], 7, AREA, 1, **kwargs)
        np.testing.assert_array_equal(again.status[:, 3], 2)  # saved fits are used
        rows = np.isin(rolling.R.scores[:, 0], again.status[:, 0])
        np.testing.assert_array_equal(again.scores, rolling.R.scores[rows])
        # other fit settings: the saved fit is not reused
        changed = dict(kwargs, fit_settings=dict(rolling.settings, polish=False))
        other = sw.spatialWaveRollingForecast(rolling.dates[:1], 7, AREA, 1, **changed)
        assert other.status[0, 3] == 1
        folder = os.path.join(rolling.out, "replaced-by-rolling")
        assert len(os.listdir(folder)) == 3  # search, ranking and rank-1 files of that date
        # MATLAB name-value pairs
        refit = sw.spatialWaveRollingForecast(rolling.dates[:1], 7, AREA, 1, "refit", True, "quiet", True,
                                              **{k: v for k, v in changed.items() if k != "quiet"})  # fmt: skip
        assert refit.status[0, 3] == 1
        np.testing.assert_allclose(refit.scores, other.scores)  # same seed, same fit


def test_rolling_forecast_input_checks(rolling, tmp_path):
    kwargs = dict(options=rolling.options, fit_settings=rolling.settings, input_dir=str(tmp_path / "input"),
                  output_dir=str(tmp_path / "output"), plot=False)  # fmt: skip
    cases = [
        (lambda: sw.spatialWaveRollingForecast([], 7, AREA, 1, **kwargs)),
        (lambda: sw.spatialWaveRollingForecast(["05-11-2020"], 0, AREA, 1, **kwargs)),
        (lambda: sw.spatialWaveRollingForecast(["05-11-2020"], 7, [1, 2], 1, **kwargs)),
        (lambda: sw.spatialWaveRollingForecast(["05-11-2020"], 7, 999, 1, **kwargs)),
        (lambda: sw.spatialWaveRollingForecast(["05-11-2020"], 7, AREA, 1, "refit", **kwargs)),
        (lambda: sw.spatialWaveRollingForecast(["05-11-2020"], 7, AREA, 1, "nothing", True, **kwargs)),
        (lambda: sw.spatialWaveRollingForecast(["01-01-2020"], 7, AREA, 1, **kwargs)),  # before the series
        (lambda: sw.spatialWaveRollingForecast(
            ["05-11-2020"], 7, AREA, 1, options_forecast=sw.options_forecast().replace(getperformance=0), **kwargs)),
    ]  # fmt: skip
    for call in cases:
        with pytest.raises(sw.SpatialWaveError) as e:
            call()
        assert e.value.identifier == "SpatialWave:RollingInput"
    # a date without later data is skipped, not an error
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        R = sw.spatialWaveRollingForecast(["05-31-2021"], 7, AREA, 1, **kwargs)
    assert "SpatialWave:RollingDateSkipped" in _identifiers(caught)
    assert R.scores.shape == (0, 10) and R.status[0, 4] == 0 and R.notes[0].startswith("skipped")
    assert not os.path.isdir(str(tmp_path / "input")) or not os.listdir(str(tmp_path / "input"))


def test_final_sars_snapshot_is_unscored_and_legacy_file_rejected(tmp_path):
    options = sw.options_SARS().replace(B=4, numstartpoints=2, npatches_fixed=1, topmodelsx=1)
    settings = dict(GRID, useParallel=False, rngSeed=42)
    kwargs = dict(options=options, fit_settings=settings, output_dir=str(tmp_path), plot=False, verbose=False)
    with pytest.raises(sw.SpatialWaveError, match="SnapshotDateMismatch"):
        sw.Run_SW_subepidemicFramework(1, "02-25-2003", **kwargs)
    sw.Run_SW_subepidemicFramework(1, "05-05-2003", **kwargs)
    result = sw.plotForecast_SW_subepidemicFramework(1, "05-05-2003", 4, 1, **kwargs)
    assert result[3].size == 0
    for prefix in ("ranked(1)-", "quantile-ranked(1)-"):
        names, rows = readtable(_files(tmp_path, prefix + "*.csv")[0])
        assert rows[-4:, names.index("year")].tolist() == [2003]*4
        assert rows[-4:, names.index("month")].tolist() == [5]*4
        assert rows[-4:, names.index("day")].tolist() == [6, 7, 8, 9]
        if "data" in names:
            assert np.isnan(rows[-4:, names.index("data")]).all()


def test_predictive_mean_and_missing_outcome():
    from spatialwavepredict.forecast import _predictive_mean, _scores_at_lead
    from spatialwavepredict.scores import computeforecastperformance, computeQuantiles

    draws = np.array([[-5., 3.], [-2., 6.], [1., 2.], [1., 3.]])
    np.testing.assert_allclose(_predictive_mean(draws), [1.5, 3, 1.5, 2])
    np.testing.assert_allclose(_predictive_mean(draws, np.array([3, 1])), [.75, 1.5, 1.25, 1.5])
    actual = np.column_stack([np.arange(4), [0., 2., np.nan, 2.]])
    point = np.maximum(np.median(draws, axis=1), 0)
    scores = computeforecastperformance(actual[:1], actual, point, draws, 3)
    np.testing.assert_allclose(scores[8][:, 1], [100., np.nan, np.nan])
    _, quantiles, _ = computeQuantiles(actual[:1], draws, 3)
    direct = _scores_at_lead(quantiles, actual[1:, 1], point[1:])
    np.testing.assert_allclose(direct[:, 2], [100., np.nan, 100.])
