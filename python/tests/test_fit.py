"""The fit layer: fitSpatialWaveModel, the bootstrap refits, the accepted fit
and the ranking of accepted fits."""

import math

import numpy as np
import pytest
from scipy import stats

import spatialwavepredict as sw
from spatialwavepredict import fitting
from spatialwavepredict.utils import Struct

TRUTH = np.array([0.3, 0.9, 1, 1000, 0.3, 0, 0])


def _problem(method1=0, npatches=2, onset_fixed=1, onset_thr=0.0, typedecline1=1, n=41, noise=0.0):
    t = np.arange(float(n))
    _, x, clean, _, _ = sw.simulateSpatialWave(
        t, 5, npatches, onset_fixed, onset_thr, 1, typedecline1, TRUTH[0], TRUTH[1], TRUTH[2], TRUTH[3], TRUTH[4]
    )
    k = np.arange(1, n + 1.0)
    y = clean * (1 + noise * np.sin(1.7 * k))
    y[0] = clean[0]
    if method1 in (1, 3, 4, 5):
        y = np.round(y)
    S = sw.spatialWaveFitSettings(dict(rngSeed=None))
    LB, UB, isLog, z0 = sw.spatialWaveSearchSpace(y, 1, method1, S)
    context = Struct(
        timevect=t, ydata=y, I0=y[0], npatches=npatches, onset_fixed=onset_fixed, onset_thr=onset_thr, flag1=1,
        typedecline1=typedecline1, method1=method1, odeOptions=sw.spatialWaveOdeOptions(),
    )  # fmt: skip
    return Struct(t=t, y=y, clean=clean, x=x, S=S, LB=LB, UB=UB, isLog=isLog, z0=z0, context=context)


# <============================================================================>
# <============================ fitSpatialWaveModel ===========================>
# <============================================================================>
def test_fit_recovers_known_parameters():
    # the model curve with a fixed disturbance of 2%: the true parameters are nearly optimal
    q = _problem(noise=0.02)
    P, fval, info = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 3, q.S)
    assert info.success and info.exitflag > 0
    free = [0, 1, 3, 4]
    np.testing.assert_allclose(P[free], TRUTH[free], rtol=0.15)
    truthValue, _ = sw.spatialWaveObjective(TRUTH, q.context)
    assert fval <= truthValue * (1 + 1e-6)
    assert P[2] == 1 and P[5] == 0 and P[6] == 0  # fixed parameters keep their value
    assert info.nActive == 2
    assert info.nFree == 4 and list(info.freeIndex) == free
    assert info.nConvergedRuns >= 1 and info.nLocalRuns >= info.nConvergedRuns
    assert 0 < info.startAgreement <= 1
    assert np.all(P >= q.LB) and np.all(P <= q.UB)
    # the value returned is the objective in the units getAICc expects
    value, detail = sw.spatialWaveObjective(P, q.context)
    assert detail.success
    np.testing.assert_allclose(fval, value)


def test_fit_is_at_least_as_good_as_the_truth_on_noisy_data():
    q = _problem(noise=0.15)
    truthValue, _ = sw.spatialWaveObjective(TRUTH, q.context)
    P, fval, info = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 3, q.S)
    assert info.success
    assert fval <= truthValue * (1 + 1e-6)
    assert math.isfinite(info.gradientInfNorm)


def test_fit_is_reproducible_with_the_same_stream():
    q = _problem(noise=0.1)
    a = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 3, q.S, np.random.default_rng(3))
    b = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 3, q.S, np.random.default_rng(3))
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1]
    # the toolbox stream gives the same when seeded the same
    sw.rng(5)
    c = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 3, q.S)
    sw.rng(5)
    d = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 3, q.S)
    np.testing.assert_array_equal(c[0], d[0])


def test_given_start_points_are_used():
    q = _problem()
    seen = []
    original = fitting.runSpatialWaveMultiStart

    def spy(fs, U0, nFree, optim, penalty, pool=None):
        seen.append(np.array(U0))
        return original(fs, U0, nFree, optim, penalty, pool)

    starts = np.vstack([q.z0, TRUTH])
    fitting.runSpatialWaveMultiStart = spy
    try:
        settings = Struct(q.S, fitMaxAttempts=1)
        P, fval, info = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, starts, 0, settings)
    finally:
        fitting.runSpatialWaveMultiStart = original
    assert len(seen) == 1 and seen[0].shape == (2, 4)
    assert np.all((seen[0] >= 0) & (seen[0] <= 1))  # unit coordinates
    unitMap = sw.spatialWaveUnitMap("make", dict(z0=q.z0, LB=q.LB, UB=q.UB, isLog=q.isLog))
    np.testing.assert_allclose(sw.spatialWaveUnitMap("toZ", seen[0][1], unitMap), TRUTH, rtol=1e-12)
    assert info.success and info.nLocalRuns == 2
    np.testing.assert_allclose(P[[0, 1, 3, 4]], TRUTH[[0, 1, 3, 4]], rtol=1e-5)


def test_fixed_parameters_are_not_searched():
    q = _problem()
    LB, UB = q.LB.copy(), q.UB.copy()
    LB[1] = UB[1] = 0.9  # fix p at its true value
    z0 = q.z0.copy()
    z0[1] = 0.9
    P, fval, info = sw.fitSpatialWaveModel(q.context, z0, LB, UB, q.isLog, None, 2, q.S)
    assert info.success and info.nFree == 3
    assert P[1] == 0.9
    np.testing.assert_allclose(P[[0, 3, 4]], TRUTH[[0, 3, 4]], rtol=1e-4)


def test_bounds_reached_are_reported():
    q = _problem()
    UB = q.UB.copy()
    UB[3] = 800.0  # K cannot reach its true value of 1000
    z0 = q.z0.copy()
    z0[3] = 500.0
    P, fval, info = sw.fitSpatialWaveModel(q.context, z0, q.LB, UB, q.isLog, None, 2, q.S)
    assert info.success
    assert P[3] <= 800.0
    if abs(P[3] - 800.0) < 1e-6 * 800:
        assert 3 in list(info.atUpperBound)


@pytest.mark.parametrize("method1", [1, 3, 4, 5, 6])
def test_other_objectives_fit_the_same_curve(method1):
    q = _problem(method1=method1, noise=0.1)
    truth = TRUTH.copy()
    if method1 in (3, 4):
        truth[5] = 0.05
    if method1 == 5:
        truth[5], truth[6] = 0.05, 1.0
    truthValue, detail = sw.spatialWaveObjective(truth, q.context)
    assert detail.success
    sw.rng(2)
    P, fval, info = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 4, q.S)
    assert info.success, info.message
    assert fval <= truthValue + 1e-6 * abs(truthValue)
    assert (P[5] > 0) == (method1 in (3, 4, 5))
    assert (P[6] > 0) == (method1 == 5)
    np.testing.assert_allclose(P[[0, 1]], TRUTH[[0, 1]], rtol=0.5)


def test_wave_with_threshold_is_fitted():
    q = _problem(npatches=3, onset_fixed=0, onset_thr=300.0, n=61)
    P, fval, info = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 4, q.S)
    assert info.success
    assert info.nActive == 3
    truthValue, _ = sw.spatialWaveObjective(TRUTH, q.context)
    assert fval <= truthValue + 1e-3
    _, _, curve, _, _ = sw.simulateSpatialWave(q.t, 5, 3, 0, 300.0, 1, 1, *P[:5])
    np.testing.assert_allclose(curve, q.clean, atol=0.05)


def test_fit_input_checks():
    q = _problem()
    cases = [
        (lambda: sw.fitSpatialWaveModel(q.context, q.z0[:6], q.LB, q.UB, q.isLog), "SpatialWave:ParameterDimensionMismatch"),
        (lambda: sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, -1), "SpatialWave:InvalidStartCount"),
        (lambda: sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 1.5), "SpatialWave:InvalidStartCount"),
        (lambda: sw.fitSpatialWaveModel(Struct(q.context, method1=9), q.z0, q.LB, q.UB, q.isLog), "SpatialWave:InvalidMethod"),
        (lambda: sw.fitSpatialWaveModel(Struct(q.context, ydata=np.array([1.0])), q.z0, q.LB, q.UB, q.isLog),
         "SpatialWave:InvalidData"),
        (lambda: sw.fitSpatialWaveModel(Struct(q.context, ydata=np.r_[np.nan, q.y[1:]]), q.z0, q.LB, q.UB, q.isLog),
         "SpatialWave:InvalidData"),
    ]  # fmt: skip
    for call, identifier in cases:
        with pytest.raises(sw.SpatialWaveError) as e:
            call()
        assert e.value.identifier == identifier
    incomplete = {k: v for k, v in q.context.items() if k != "npatches"}
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.fitSpatialWaveModel(incomplete, q.z0, q.LB, q.UB, q.isLog)
    assert e.value.identifier == "SpatialWave:FitContext"


def test_a_fit_without_a_valid_minimum_is_not_accepted(monkeypatch):
    """No local run converges: the candidate is refused and never replaced by its seed."""
    q = _problem()
    calls = []

    def nothing_converges(fs, U0, nFree, optim, penalty, pool=None):
        calls.append(np.atleast_2d(U0).shape[0])
        return None, math.inf, -8, []

    monkeypatch.setattr(fitting, "runSpatialWaveMultiStart", nothing_converges)
    P, fval, info = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 1, q.S)
    assert not info.success
    assert np.all(np.isnan(P)) and fval == math.inf
    assert info.nConvergedRuns == 0
    assert len(calls) == q.S.fitMaxAttempts == info.attempts  # every pass was tried
    assert info.attemptExitflags == [-8] * len(calls)


def test_a_penalty_plateau_that_appears_to_converge_is_refused(monkeypatch):
    """A run can stop with a positive exit flag on the plateau of invalid
    parameter vectors. Every local minimum is evaluated again in original
    units and must be valid before it is accepted."""
    q = _problem(method1=1)  # Poisson likelihood
    unitMap = sw.spatialWaveUnitMap("make", dict(z0=q.z0, LB=q.LB, UB=q.UB, isLog=q.isLog))
    # K at its lower bound of 20 with 5 cases at the start: the curve is 0 after a few days
    invalid = q.z0.copy()
    invalid[3] = q.LB[3]
    invalid[0] = q.UB[0]
    value, detail = sw.spatialWaveObjective(invalid, q.context)
    if detail.success:
        pytest.skip("this parameter vector is valid for the count likelihood")
    u = sw.spatialWaveUnitMap("toU", invalid, unitMap)

    def plateau(fs, U0, nFree, optim, penalty, pool=None):
        run = Struct(X=np.asarray(u, dtype=float).ravel(), Fval=0.0, Exitflag=1)
        return run.X, run.Fval, 1, [run]

    monkeypatch.setattr(fitting, "runSpatialWaveMultiStart", plateau)
    P, fval, info = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 1, q.S)
    assert not info.success
    assert np.all(np.isnan(P)) and fval == math.inf


# <============================================================================>
# <============================== Bootstrap refits ============================>
# <============================================================================>
def _bootstrap_inputs(M=4, seed=11):
    q = _problem(noise=0.1)
    P, fval, info = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 2, q.S)
    _, x, best, _, _ = sw.simulateSpatialWave(q.t, 5, 2, 1, 0, 1, 1, *P[:5])
    generator = np.random.default_rng(seed)
    curves = np.column_stack([np.maximum(best + generator.normal(0, 2.0, best.size), 0) for _ in range(M)])
    curves[0, :] = best[0]
    startSets = [np.vstack([P]) for _ in range(M)]
    return q, P, curves, startSets


def test_bootstrap_refits_one_row_per_dataset():
    q, P, curves, startSets = _bootstrap_inputs()
    Phatss, diagnostics = sw.spatialWaveBootstrapRefits(q.context, curves, P, q.LB, q.UB, q.isLog, startSets, q.S)
    assert Phatss.shape == (4, 7)
    assert np.all(Phatss >= q.LB - 1e-12) and np.all(Phatss <= q.UB + 1e-12)
    for name in ("success", "usedFallback", "exitflag", "nActive", "startAgreement", "gradientInfNorm", "polishRun",
                 "polishImproved", "nAtBound", "fval"):  # fmt: skip
        assert np.size(diagnostics[name]) == 4, name
    assert np.all(np.asarray(diagnostics.success, dtype=bool) | np.asarray(diagnostics.usedFallback, dtype=bool))
    # every refit fits ITS dataset at least as well as the ranked fit does
    for b in range(4):
        context = Struct(q.context, ydata=curves[:, b])
        ranked, _ = sw.spatialWaveObjective(P, context)
        mine, _ = sw.spatialWaveObjective(Phatss[b], context)
        assert mine <= ranked * (1 + 1e-6)
        np.testing.assert_allclose(diagnostics.fval[b], mine, rtol=1e-9)
    # refits differ from one dataset to another, and stay near the ranked fit
    assert np.ptp(Phatss[:, 0]) > 0
    np.testing.assert_allclose(Phatss[:, [0, 1]], np.tile(P[[0, 1]], (4, 1)), rtol=0.2)


def test_bootstrap_refits_do_not_depend_on_the_order_of_work():
    q, P, curves, startSets = _bootstrap_inputs()
    a, _ = sw.spatialWaveBootstrapRefits(q.context, curves, P, q.LB, q.UB, q.isLog, startSets, q.S)
    order = [2, 0, 3, 1]
    b, _ = sw.spatialWaveBootstrapRefits(
        q.context, curves[:, order], P, q.LB, q.UB, q.isLog, [startSets[k] for k in order], q.S
    )
    np.testing.assert_array_equal(b, a[order])


@pytest.mark.slow
def test_bootstrap_refits_in_parallel_equal_serial():
    q, P, curves, startSets = _bootstrap_inputs()
    serial, _ = sw.spatialWaveBootstrapRefits(q.context, curves, P, q.LB, q.UB, q.isLog, startSets, q.S)
    try:
        parallel, _ = sw.spatialWaveBootstrapRefits(
            q.context, curves, P, q.LB, q.UB, q.isLog, startSets, q.S, useParallel=True
        )
    finally:
        sw.shutdown_pool()
    np.testing.assert_array_equal(parallel, serial)


# <============================================================================>
# <================================ Accepted fit ==============================>
# <============================================================================>
def _accepted(method1=0, dist1=0, npatches=2, patchCap=None, P=None, shift=0.0):
    q = _problem(noise=0.1)
    P = TRUTH.copy() if P is None else P
    _, x, best, _, _ = sw.simulateSpatialWave(q.t, 5, 2, 1, 0, 1, 1, *P[:5])
    best = best + shift
    data1 = np.column_stack([q.t, q.y])
    return q, sw.makeSpatialWaveAcceptedFit(
        P, q.z0, best, x[:, :npatches], data1, q.y, method1, dist1, npatches, 1, 0, 1, 1, 0.0, 1, None, 3, 123.4, 0.5,
        patchCap,
    ), best  # fmt: skip


def test_pearson_accepted_fit_uses_adjusted_statistic():
    q, fit, curve = _accepted(method1=2, dist1=1)
    assert np.all(curve > 0)
    expected = 2 * np.sum((q.y[1:] - curve[1:]) ** 2 / curve[1:])
    assert fit.ranking_criterion == "penalized_pearson_chi2"
    assert fit.twice_adjusted_pearson_chi2 == pytest.approx(expected)
    assert fit.ranking_score == pytest.approx(expected + fit.complexity_penalty)


def test_accepted_fit_is_scored_from_its_curve():
    q, f, best = _accepted()
    assert f.schemaVersion == 2
    np.testing.assert_array_equal(f.parameters, TRUTH)
    np.testing.assert_array_equal(f.initialParameters, q.z0)
    np.testing.assert_array_equal(f.modelSpec, [2, 0, 1])
    assert f.patchCap == 2 and f.method == 0 and f.distribution == 0 and f.growthModel == 1 and f.onsetFixed == 1
    sse = float(np.sum((q.y - best) ** 2))
    np.testing.assert_allclose(f.objectiveValue, sse)
    # revision SW-12: scored on the points after the first one, whose fitted value is the first observation
    adjust = sw.spatialWaveAICcAdjustment(0, q.y, best[0])[0]
    AICc, part1, part2, numparams, nEff = sw.getAICc(0, 0, 2, 1, 1, sse, q.y.size, 1, adjust)
    assert nEff == q.y.size - 1
    sd = math.sqrt(np.sum((q.y[1:] - best[1:]) ** 2) / nEff)
    assert part1 == pytest.approx(-2 * stats.norm.logpdf(q.y[1:], best[1:], sd).sum(), rel=1e-9, abs=1e-6)
    np.testing.assert_allclose(f.AICc, AICc)
    np.testing.assert_allclose(f.AICcFitTerm, part1)
    np.testing.assert_allclose(f.AICcPenaltyTerm, part2)
    assert f.numParameters == numparams and f.numObservations == q.y.size
    assert f.searchRank == 3 and f.searchAICc == 123.4 and f.searchRelativeLikelihood == 0.5
    assert math.isnan(f.rank) and math.isnan(f.relativeLikelihood)
    np.testing.assert_array_equal(f.bestfit, best)
    np.testing.assert_array_equal(f.target, q.y)


def test_accepted_fit_checks_its_inputs():
    with pytest.raises(sw.SpatialWaveError) as e:
        _accepted(patchCap=1)  # fewer than the active sub-epidemics
    assert e.value.identifier == "SpatialWave:InvalidPatchCount"
    bad = TRUTH.copy()
    bad[0] = np.nan
    q = _problem()
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.makeSpatialWaveAcceptedFit(
            bad, q.z0, q.clean, q.x, np.column_stack([q.t, q.y]), q.y, 0, 0, 2, 1, 0, 1, 1, 0.0, 1, None, 1, 1.0, 1.0
        )
    assert e.value.identifier == "SpatialWave:InvalidAcceptedParameters"
    _, f, _ = _accepted(patchCap=4)
    assert f.patchCap == 4 and f.modelSpec[0] == 2


# <============================================================================>
# <============================ Ranking accepted fits =========================>
# <============================================================================>
def _stage(tmp_path, shifts, DT=1.0, extra=None):
    staged = []
    for k, shift in enumerate(shifts):
        _, f, _ = _accepted(shift=shift)
        f.searchRank = k + 1
        content = dict(fitResult=f, DT=DT, RMSESx=np.zeros((len(shifts), 4)), PS=np.zeros((len(shifts), 7)),
                       Phatss=np.full((3, 7), float(k)), AICmin=1.0, stageDir="somewhere")  # fmt: skip
        if extra:
            content.update(extra(k))
        path = str(tmp_path / ("selected-%d.mat" % (k + 1)))
        sw.save_mat(path, content)
        staged.append(path)
    final = [str(tmp_path / ("final-rank-%d.mat" % (k + 1))) for k in range(len(shifts))]
    return staged, final, str(tmp_path / "FinalFit-original-test.mat")


def test_finalize_ranks_by_the_AICc_of_the_accepted_curves(tmp_path):
    # the second staged model has the best curve, the first the worst
    staged, final, manifest = _stage(tmp_path, [6.0, 0.0, 3.0])
    ranking = sw.finalizeSpatialWaveFits(staged, final, manifest)
    np.testing.assert_array_equal(ranking.sourceSelectionOrder, [2, 3, 1])
    assert np.all(np.diff(ranking.RMSES[:, 3]) > 0)
    np.testing.assert_allclose(ranking.relativelik_i, np.exp(-0.5 * (ranking.RMSES[:, 3] - ranking.RMSES[0, 3])))
    assert ranking.numModels == 3 and ranking.schemaVersion == 2 and ranking.DT == 1
    read = sw.loadSpatialWaveFinalRanking(str(tmp_path / "ABC-original-test.mat"))
    assert read.fitRunId == ranking.fitRunId
    np.testing.assert_array_equal(read.RMSES, ranking.RMSES)
    for k in range(3):
        s = sw.load_mat(final[k])
        sw.assertSpatialWaveFitIdentity(s, k + 1, read)
        assert int(np.ravel(s["rank1"])[0]) == k + 1
        # the bootstrap draws move with their own model
        assert np.all(np.asarray(s["Phatss"]) == ranking.sourceSelectionOrder[k] - 1)
        np.testing.assert_allclose(np.ravel(s["AICmin"])[0], ranking.RMSES[0, 3])
        np.testing.assert_allclose(np.ravel(s["AICmin_search"])[0], 1.0)
        assert "stageDir" not in s  # staging paths are not saved
        assert s["fitRunId"] == ranking.fitRunId


def test_finalize_keeps_selection_order_for_equal_scores(tmp_path):
    staged, final, manifest = _stage(tmp_path, [0.0, 0.0])
    ranking = sw.finalizeSpatialWaveFits(staged, final, manifest)
    np.testing.assert_array_equal(ranking.sourceSelectionOrder, [1, 2])
    np.testing.assert_allclose(ranking.relativelik_i, [1, 1])
    pairs = sw.spatialWaveSameCurveModels(ranking.fits)
    np.testing.assert_array_equal(pairs, [[1, 2]])


def test_finalize_refuses_incomparable_or_incomplete_fits(tmp_path):
    staged, final, manifest = _stage(tmp_path, [0.0, 1.0])
    # another time step
    content = sw.load_mat(staged[1])
    content["DT"] = 7.0
    sw.save_mat(staged[1], content)
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.finalizeSpatialWaveFits(staged, final, manifest)
    assert e.value.identifier == "SpatialWave:IncomparableFinalFits"
    # other calibration data
    content["DT"] = 1.0
    content["fitResult"]["data"] = np.asarray(content["fitResult"]["data"]) + 1
    sw.save_mat(staged[1], content)
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.finalizeSpatialWaveFits(staged, final, manifest)
    assert e.value.identifier == "SpatialWave:IncomparableFinalFits"
    # no accepted-fit record
    content.pop("fitResult")
    sw.save_mat(staged[1], content)
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.finalizeSpatialWaveFits(staged, final, manifest)
    assert e.value.identifier == "SpatialWave:MissingAcceptedFit"
    # no time step
    content = sw.load_mat(staged[0])
    content.pop("DT")
    sw.save_mat(staged[0], content)
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.finalizeSpatialWaveFits(staged[:1], final[:1], manifest)
    assert e.value.identifier == "SpatialWave:MissingFitTimeStep"
    # unequal lists
    with pytest.raises(sw.SpatialWaveError) as e:
        sw.finalizeSpatialWaveFits(staged, final[:1], manifest)
    assert e.value.identifier == "SpatialWave:InvalidFinalFitFiles"
    import os

    assert not os.path.isfile(manifest)  # nothing was published


def test_same_curve_models():
    a = Struct(bestfit=np.array([1.0, 10.0, 100.0]))
    b = Struct(bestfit=np.array([1.0, 10.0, 100.0 + 5e-5]))
    c = Struct(bestfit=np.array([1.0, 10.0, 101.0]))
    d = Struct(bestfit=np.array([1.0, 10.0]))
    np.testing.assert_array_equal(sw.spatialWaveSameCurveModels([a, b, c, d]), [[1, 2]])
    assert sw.spatialWaveSameCurveModels([a, c]).shape == (0, 2)
    np.testing.assert_array_equal(sw.spatialWaveSameCurveModels([a, c], 0.02), [[1, 2]])
    assert sw.spatialWaveSameCurveModels([a]).shape == (0, 2)


# <============================================================================>
# <========== generalized Richards, r C^p (1 - (C/K)^a) (SW-13) ===============>
# <============================================================================>
def _grm_problem(flag1):
    t = np.arange(40.0)
    y = sw.simulateSpatialWave(t, 4.0, 1, 0, 0, 2, 1, 0.8, 0.9, 1.8, 3000.0, 0.3)[2]
    S = sw.spatialWaveFitSettings(dict(rngSeed=None))
    LB, UB, isLog, z0 = sw.spatialWaveSearchSpace(y, flag1, 0, S)
    context = Struct(
        timevect=t, ydata=y, I0=y[0], npatches=1, onset_fixed=0, onset_thr=0.0, flag1=flag1, typedecline1=1, method1=0,
        odeOptions=sw.spatialWaveOdeOptions(),
    )  # fmt: skip
    return Struct(y=y, S=S, LB=LB, UB=UB, isLog=isLog, z0=z0, context=context)


def test_richards_fit_has_the_same_objective_under_generalized_richards():
    # Richards is the generalized Richards model with p = 1: the same parameters give the same objective
    q = _grm_problem(4)
    P, fval, info = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 4, q.S)
    assert info.success and P[1] == 1
    assert sw.spatialWaveObjective(P, _grm_problem(2).context)[0] == pytest.approx(fval, rel=1e-12)


@pytest.mark.slow
def test_fit_recovers_a_noise_free_generalized_richards_curve():
    q = _grm_problem(2)
    P, fval, info = sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 8, q.S)
    assert info.success
    np.testing.assert_allclose(P[:4], [0.8, 0.9, 1.8, 3000.0], rtol=1e-3)
    assert fval < 1e-9 * np.sum(q.y**2)
    # the Richards and generalized logistic models are special cases and cannot reproduce this curve
    for flag1 in (4, 1):
        q = _grm_problem(flag1)
        assert sw.fitSpatialWaveModel(q.context, q.z0, q.LB, q.UB, q.isLog, None, 4, q.S)[1] > 1e-4 * np.sum(q.y**2)


@pytest.mark.parametrize("method,span", [(0, 7), (0, 1), (1, 7)])
def test_bootstrap_uses_the_same_observation_preprocessing(method, span):
    q = _problem(method1=method)
    draws = np.column_stack([q.y, q.y + np.arange(len(q.y)) % 5])
    q.context.smoothingSpan = span
    P = TRUTH.copy()
    _, diag = sw.spatialWaveBootstrapRefits(q.context, draws, P, P, P, q.isLog, [[P], [P]], q.S)
    for j in range(2):
        target, _ = sw.spatialWaveFitSeries(draws[:, j], span, method, q.S)
        expected, detail = sw.spatialWaveObjective(P, Struct(q.context, ydata=target))
        assert detail.success
        assert diag.fval[j] == pytest.approx(expected)


def test_one_component_decline_is_not_applicable():
    rng = np.random.default_rng(124)
    draws = rng.uniform(1, 3, (30, 7))
    draws[:, 4] = draws[:, 0]
    lb = np.ones(7)
    ub = np.full(7, 4.)
    report = sw.spatialWaveIdentifiability(draws, lb, ub, patchCap=1)
    q = report.name.index("q")
    assert report.verdict[q] == "not applicable" and report.nFree == 6
    assert np.isnan(report.CI_LB[q]) and np.isnan(report.correlation[q]).all()
    other = sw.spatialWaveIdentifiability(draws, lb, ub, patchCap=2)
    assert other.nFree == 7 and other.correlation[0,q] == pytest.approx(1)
