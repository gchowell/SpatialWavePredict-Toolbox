"""Ports of the MATLAB test folder (``spatialWave_subepidemicFramework code/tests``).

* ``test_spatialWaveSelfCheck.m`` and ``test_spatialWaveEnsembleCheck.m``:
  the two self checks pass, with at least the number of checks MATLAB asks for.
* ``test_candidate_count_isolation.m``: control flow of the model search with
  the fit of one candidate and the simulator replaced by stand-ins.
* ``test_selected_decline_family_wiring.m``: the decline family of the fit
  context reaches the simulator.
* ``spatialWaveFitDiagnostic.m`` (slow): the fit layer converges on a small
  problem with known parameters.
"""

import numpy as np
import pytest

import spatialwavepredict as sw
from spatialwavepredict import fitting
from spatialwavepredict.io import scalar
from spatialwavepredict.utils import Struct


# <============================================================================>
# <============================== Self checks =================================>
# <============================================================================>
def test_spatialWaveSelfCheck_passes():
    report = sw.spatialWaveSelfCheck(verbose=False)
    assert len(report) >= 27
    assert len(set(report)) == len(report)


def test_spatialWaveEnsembleCheck_passes():
    report = sw.spatialWaveEnsembleCheck(verbose=False)
    assert len(report) >= 38


def test_self_checks_print_one_line_per_check(capsys):
    report = sw.spatialWaveEnsembleCheck(verbose=True)
    out = capsys.readouterr().out
    assert out.count("  ok  ") == len(report)
    assert "spatialWaveEnsembleCheck: %d checks passed." % len(report) in out


def test_a_failed_check_carries_the_matlab_identifier(monkeypatch):
    from spatialwavepredict import selfcheck

    monkeypatch.setattr(selfcheck, "spatialWaveWeightedQuantile", lambda *a, **k: np.array([[-1.0]]))
    with pytest.raises(sw.SpatialWaveError) as excinfo:
        sw.spatialWaveEnsembleCheck(verbose=False)
    assert excinfo.value.identifier == "SpatialWave:EnsembleCheck"


# <============================================================================>
# <====================== Candidate-count isolation ===========================>
# <============================================================================>
class _SearchLog:
    def __init__(self):
        self.fit = []  # [configured n, threshold, family, active]
        self.nStarts = []
        self.fval = []
        self.best = []


@pytest.fixture
def run_search(monkeypatch, tmp_path):
    """The actual search function with the fit of one candidate and the
    simulator replaced, as in test_candidate_count_isolation.m."""

    def run(configuredCount, onsetMode, families):
        log = _SearchLog()

        def fake_fit(context, z0, LB, UB, isLog, starts=None, numstartpoints=0, settings=None, rng=None):
            n = int(context.npatches)
            threshold = float(context.onset_thr)
            family = int(context.typedecline1)
            active = n
            if context.onset_fixed == 0 and family == 1 and threshold > 0:
                active = min(n, 2)
                if threshold >= 20:
                    active = 1
            P = np.asarray(z0, dtype=float).copy()
            fval = 100.0 if n == 1 else 100 + 6 * n + family + 0.01 * threshold
            nRuns = 0 if starts is None else np.atleast_2d(starts).shape[0]
            info = Struct(
                success=True, message="stand-in", exitflag=1, nActive=active, startAgreement=1.0,
                gradientInfNorm=0.0, nLocalRuns=nRuns, nConvergedRuns=nRuns, atLowerBound=np.array([]),
                atUpperBound=np.array([]), fallback=None, polish=Struct(run=False, improved=False),
            )  # fmt: skip
            log.fit.append([n, threshold, family, active])
            log.nStarts.append(nRuns)
            log.fval.append(fval)
            return P, fval, info

        def fake_simulate(timevect, I0, n, onsetFixed, threshold, flag1, family, *args, **kwargs):
            t = np.asarray(timevect, dtype=float).ravel()
            n = int(n)
            IC = np.r_[I0, np.ones(n - 1)] if onsetFixed == 0 else np.full(n, I0 / n)
            x = np.zeros((t.size, n))
            for k in range(n):
                x[:, k] = IC[k] + (t - t[0]) * (6 * n + family + k + 1)
            patchIncidence = np.vstack([x[0, :], np.diff(x, axis=0)])
            if onsetFixed == 0:
                patchIncidence[0, 1:] -= 1
            totinc = patchIncidence.sum(axis=1)
            activation = Struct(nActive=n, active=np.ones(n, dtype=bool))
            log.best.append([n, threshold, family, n])
            return t, x, totinc, patchIncidence, activation

        monkeypatch.setattr(fitting, "fitSpatialWaveModel", fake_fit)
        monkeypatch.setattr(fitting, "simulateSpatialWave", fake_simulate)

        data = np.column_stack([np.arange(12.0), 5 * np.ones(12)])
        # Zero random starts makes the harness deterministic; the seed remains.
        RMSES, PS, nBest, tBest, fBest, P, search = sw.fittingModifiedLogisticFunctionPatchABC(
            "candidate_count_regression.txt", data, 1, np.arange(1, 13), 1, 1, families, 0,
            method1=0, dist1=1, npatches_fixed=configuredCount, onset_fixed=onsetMode, smoothfactor1=1,
            calibrationperiod1=12,
            fit_settings=dict(adaptiveMultiStart=False, adaptiveThreshold=False, thresholdLowPoints=0, firstThresholdStartFactor=1, rngSeed=None),
            output_dir=str(tmp_path / "output"), save=True, plot=False, verbose=False,
        )  # fmt: skip
        import os

        name = (
            "ABC-original-npatchesfixed-%d-onsetfixed-%d-typedecline-%d-smoothing-1-candidate_count_regression"
            "-flag1-1-method-0-dist-1-calibrationperiod-12.mat" % (configuredCount, onsetMode, sum(families))
        )
        outputFile = os.path.join(str(tmp_path / "output"), name)
        assert os.path.isfile(outputFile)
        assert os.path.samefile(search.file, outputFile)
        saved = sw.load_mat(outputFile)
        return Struct(
            RMSES=RMSES, PS=PS, npatches=nBest, threshold=tBest, family=fBest, P=P, search=search,
            configuredCount=configuredCount, saved=saved,
            log=Struct(
                fit=np.array(log.fit, dtype=float).reshape(-1, 4), nStarts=np.array(log.nStarts),
                fval=np.array(log.fval), best=np.array(log.best, dtype=float).reshape(-1, 4),
            ),
        )  # fmt: skip

    return run


def _expectedDimensions(n, onsetMode, nFamilies):
    """Configured number of sub-epidemics of every fit, in search order."""
    if onsetMode == 1:
        counts = list(range(1, n + 1))
    elif n == 1:
        counts = [1]
    else:
        counts = [1, n]
    expected = []
    for count in counts:
        nThresholds = 12 if (onsetMode == 0 and count > 1) else 1
        familiesFitted = 1 if count == 1 else nFamilies  # one sub-epidemic is fitted once
        expected += [count] * (familiesFitted * nThresholds)
    return np.array(expected, dtype=float)


def _sortrows(a):
    a = np.asarray(a, dtype=float)
    return a[np.lexsort(a.T[::-1])]


def _canonicalResults(r):
    table = np.column_stack([r.RMSES, r.PS])
    single = (table[:, 0] == 1) & (table[:, 1] == 0)
    table[single, 2] = 0
    return _sortrows(table)


def _waveRows(fits):
    return fits[fits[:, 0] > 1]


def test_every_decline_family_uses_configured_count(run_search):
    r = run_search(3, 0, [1, 2])
    np.testing.assert_array_equal(r.log.fit[:, 0], _expectedDimensions(3, 0, 2))
    # In the controlled scenario, family 1 activates two components at Cthr=5;
    # family 2 at the same threshold must still be fitted with three.
    row = (r.log.fit[:, 1] == 5) & (r.log.fit[:, 2] == 2)
    assert row.sum() == 1
    assert r.log.fit[row, 0] == 3


def test_every_threshold_uses_configured_count(run_search):
    r = run_search(3, 0, [1])
    np.testing.assert_array_equal(r.log.fit[:, 0], _expectedDimensions(3, 0, 1))
    # The preceding candidate at threshold 5 activates only two components.
    row = r.log.fit[:, 1] == 10
    assert row.sum() == 1
    assert r.log.fit[row, 0] == 3


def test_reversing_families_preserves_candidate_results(run_search):
    forward = run_search(3, 0, [1, 2])
    reverse = run_search(3, 0, [2, 1])
    np.testing.assert_allclose(_canonicalResults(forward), _canonicalResults(reverse), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(_sortrows(_waveRows(forward.log.fit)), _sortrows(_waveRows(reverse.log.fit)))


def test_activated_counts_remain_in_ranking_and_AICc(run_search):
    r = run_search(3, 0, [1, 2])
    fits = r.log.fit
    expected = np.zeros((fits.shape[0], 4))
    for k in range(fits.shape[0]):
        nActive = int(fits[k, 3])
        expected[k, :] = [nActive, fits[k, 1], fits[k, 2], sw.getAICc(0, 1, nActive, 1, 1, r.log.fval[k], 12, 0)[0]]
    np.testing.assert_allclose(_sortrows(r.RMSES), _sortrows(expected), atol=1e-12, rtol=0)
    # Ensure the test covers both actual reductions, not just fully active fits.
    assert np.any((fits[:, 0] == 3) & (fits[:, 3] == 2))
    assert np.any((fits[:, 0] == 3) & (fits[:, 3] == 1))


def test_selected_model_and_saved_results_retain_interface(run_search):
    r = run_search(3, 0, [1, 2])
    # one single sub-epidemic candidate, and 12 thresholds for each of 2 families
    assert r.RMSES.shape == (25, 4)
    assert r.PS.shape == (25, 7)
    np.testing.assert_array_equal([r.npatches, r.threshold, r.family], r.RMSES[0, :3])
    np.testing.assert_array_equal(r.P, r.PS[0, :])
    assert r.configuredCount == 3
    np.testing.assert_array_equal(np.asarray(r.saved.RMSES), r.RMSES)
    np.testing.assert_array_equal(np.asarray(r.saved.PS), r.PS)
    assert int(scalar(r.saved.npatches)) == r.npatches
    # The final simulation uses the number of sub-epidemics the best candidate
    # was FITTED with, not the number that became active.
    assert r.log.best.shape == (1, 4)
    assert r.log.best[0, 0] == sw.spatialWavePatchCap(r.npatches, r.threshold, 0, 3)
    assert r.search.patchCap == r.log.best[0, 0]


def test_fixed_onset_retains_configured_counts(run_search):
    r = run_search(3, 1, [1, 2])
    np.testing.assert_array_equal(r.log.fit[:, 0], _expectedDimensions(3, 1, 2))
    np.testing.assert_array_equal(r.log.fit[:, 3], r.log.fit[:, 0])
    np.testing.assert_array_equal(r.log.fit[:, 1], np.zeros(5))
    assert r.RMSES.shape == (5, 4)


def test_single_component_configuration_stays_single(run_search):
    r = run_search(1, 0, [1, 2])
    # One sub-epidemic is one model: it is fitted once, whatever the number of
    # decline families (the family has no effect on a single sub-epidemic).
    np.testing.assert_array_equal(r.log.fit[:, 0], [1])
    np.testing.assert_array_equal(r.RMSES[:, 0], [1])
    assert r.npatches == 1


def test_single_sub_epidemic_candidate_is_fitted_once(run_search):
    r = run_search(3, 0, [1, 2])
    single = r.log.fit[:, 0] == 1
    assert single.sum() == 1
    assert r.log.fit[single, 1] == 0
    assert r.log.fit[single, 2] == 1  # labelled with the first family


def test_fully_activated_candidates_keep_configured_counts(run_search):
    r = run_search(3, 0, [2])
    np.testing.assert_array_equal(r.log.fit[:, 0], _expectedDimensions(3, 0, 1))
    np.testing.assert_array_equal(r.log.fit[:, 3], r.log.fit[:, 0])


def test_each_threshold_also_starts_from_the_previous_solution(run_search):
    r = run_search(3, 0, [1, 2])
    fits = r.log.fit
    starts = r.log.nStarts
    # no start points besides the seed were requested (numstartpoints = 0)
    np.testing.assert_array_equal(starts[fits[:, 0] == 1], [1])
    for family in (1, 2):
        rows = np.flatnonzero((fits[:, 0] == 3) & (fits[:, 2] == family))
        np.testing.assert_array_equal(fits[rows, 1], np.arange(0, 60, 5))  # thresholds in order
        assert starts[rows[0]] == 1  # first threshold: the seed
        np.testing.assert_array_equal(starts[rows[1:]], 2 * np.ones(11))  # then seed + previous solution


def test_search_diagnostics_list_every_candidate(run_search):
    """Python addition: the search returns the diagnostics MATLAB saves."""
    r = run_search(3, 0, [1, 2])
    d = r.search.fitDiagnostics
    assert d.shape == (25, len(fitting.FIT_DIAGNOSTICS_COLUMNS))
    np.testing.assert_array_equal(d[:, :3], r.log.fit[:, :3])
    np.testing.assert_array_equal(d[:, 5], r.log.fit[:, 3])
    assert r.search.rejectedCandidates == 0
    np.testing.assert_allclose(r.search.relativelik_i[0], 1.0)
    assert np.all(np.diff(r.RMSES[:, 3]) >= 0)


# <============================================================================>
# <===================== Selected decline family wiring =======================>
# <============================================================================>
def test_family_of_the_context_changes_the_curve():
    # Behaviour, not text: the same parameters with the other family in the
    # context give another objective value.
    t = np.arange(61.0)
    z = np.array([0.3, 0.9, 1, 1000, 0.5, 0, 0])
    _, _, curve, _, _ = sw.simulateSpatialWave(t, 5, 3, 0, 400, 1, 1, z[0], z[1], z[2], z[3], z[4])
    context = Struct(
        timevect=t, ydata=curve, I0=5, npatches=3, onset_fixed=0, onset_thr=400, flag1=1, typedecline1=1,
        method1=0, odeOptions=sw.spatialWaveOdeOptions(),
    )  # fmt: skip
    sameFamily, detail1 = sw.spatialWaveObjective(z, context)
    context.typedecline1 = 2
    otherFamily, detail2 = sw.spatialWaveObjective(z, context)
    assert detail1.success and detail2.success
    assert sameFamily < 1e-12
    assert otherFamily > 1


def test_selected_family_is_passed_to_the_refit(monkeypatch):
    """The ranked refit builds its context from the selected row of the
    ranking (number of sub-epidemics, threshold, decline family)."""
    seen = []
    original = fitting.fitSpatialWaveModel

    def spy(context, *args, **kwargs):
        seen.append((int(context.npatches), float(context.onset_thr), int(context.typedecline1)))
        return original(context, *args, **kwargs)

    monkeypatch.setattr(fitting, "fitSpatialWaveModel", spy)
    t = np.arange(40.0)
    _, _, curve, _, _ = sw.simulateSpatialWave(t, 5, 2, 0, 300, 1, 2, 0.3, 0.9, 1, 1000, 0.5)
    data1 = np.column_stack([t, np.round(curve)])
    RMSES = np.array([[2, 300, 2, 10.0], [2, 300, 1, 12.0]])
    PS = np.array([[0.3, 0.9, 1, 1000, 0.5, 0, 0], [0.3, 0.9, 1, 1000, 0.5, 0, 0]])
    rel = np.exp((RMSES[0, 3] - RMSES[:, 3]) / 2)
    for rank1, family in ((1, 2), (2, 1)):
        seen.clear()
        out = sw.fittingModifiedLogisticFunctionPatchMultiple(
            RMSES, rel, PS, data1, 1, np.arange(1, 41), 3, 1, 1, rank1,
            method1=0, dist1=0, npatches_fixed=2, onset_fixed=0, smoothfactor1=1,
            fit_settings=dict(rngSeed=None, useParallel=False), plot=False, verbose=False,
        )  # fmt: skip
        assert out[3] == family
        assert seen and all(row == (2, 300.0, family) for row in seen)


# <============================================================================>
# <=============================== Fit diagnostic =============================>
# <============================================================================>
def test_spatialWaveFitDiagnostic_preserves_failed_starts_and_rng(monkeypatch):
    """A valid trial at the iteration limit must still be reported as failed."""
    starts = []

    def exhausted(fs, U0, nFree, optim, penalty, pool=None):
        starts.append(U0.copy())
        return U0[-1], fs(U0[-1]), 0, []

    monkeypatch.setattr(fitting, "runSpatialWaveMultiStart", exhausted)
    caller = sw.rng(73)
    results = sw.spatialWaveFitDiagnostic(verbose=False)
    assert sw.get_rng() is caller
    np.testing.assert_array_equal(caller.random(8), sw.get_rng(73).random(8))
    # A and B compare polish settings on the very same LHS, jitter and seed.
    np.testing.assert_array_equal(starts[0], starts[1])
    assert starts[0].shape == (3, 4)
    for r in results[:2]:
        assert r.info.attemptExitflags == [0]
        assert not r.info.success and not r.info.polish.run
        assert np.isfinite(r.info.fallback.fval)
        assert np.isposinf(r.sse) and np.isnan(r.P).all()


@pytest.mark.slow
def test_spatialWaveFitDiagnostic_converges(capsys):
    results = sw.spatialWaveFitDiagnostic(verbose=True)
    out = capsys.readouterr().out
    assert "True [r p K q]" in out
    assert len(results) == 6
    assert out.count("n/a") == 3  # no SSE ratio when the reference SSE is zero
    assert results[0].info.attempts == 1 and not results[0].info.polish.run
    for r in results:
        assert r.info.success, (r.name, r.info.attemptExitflags, r.info.nConvergedRuns, r.info.nLocalRuns, r.info.fallback)
        assert r.info.exitflag > 0 and r.info.nConvergedRuns > 0, r.name
        if "no noise" in r.name:
            # the series is the model curve itself: the SSE of the truth is 0
            assert r.sseTruth < 1e-12
            assert r.info.optimizerOptions.FiniteDifferenceType == "central"
            assert r.sse < 1e-2, r.name
            if "polish on" in r.name:
                assert r.parameterError < 1e-6, r.name
        else:
            assert r.info.optimizerOptions.FiniteDifferenceType == "forward"
            # an optimizer that has converged does at least as well as the truth
            assert r.sse <= r.sseTruth * (1 + 1e-6), r.name
