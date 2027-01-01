"""SW-21. Refit stale calibration data, never silently score an old fit."""

import numpy as np
import pytest

import spatialwavepredict as sw
from spatialwavepredict import runners
from spatialwavepredict.io import load_mat, save_mat

ORIGIN = "01-20-2020"
HISTORY = [2, 3, 3, 5, 8, 10, 12, 15, 19, 24, 22, 20, 18, 16, 12, 8, 5, 3, 3, 2]
MARKER = "FinalFit-*.mat"
ABC = "ABC-*.mat"
MIDDLE = "modified*-rank-2.mat"


def snapshots(case, history=HISTORY, outcomes=(2, 2, 2)):
    prefix = "cumulative-" if case["options"].cumulative1 else ""
    filename = prefix + "daily-demo-cases-test-%s.txt"
    for date, counts in ((ORIGIN, history), ("01-23-2020", [*history, *outcomes])):
        np.savetxt(case["input_dir"] / (filename % date), counts, fmt="%d")


@pytest.fixture
def case(tmp_path):
    # Fixed parameters exercise the production screen and three ranked fits
    # quickly, with no optimizer-dependent assertions.
    opts = sw.options().replace(
        cumulative1=0, outbreakx=1, caddisease="demo", datatype="cases", cadregion="test",
        DT=1, datevecfirst1=[2020, 1, 1], datevecend1=[2020, 1, 23], caddate1=ORIGIN,
        smoothfactor1=1, calibrationperiod1=20, method1=0, dist1=0, flag1=1,
        npatches_fixed=2, onset_fixed=0, topmodelsx=3, numstartpoints=1, B=2,
    )
    settings = dict(useParallel=False, rngSeed=1, adaptiveThreshold=False, adaptiveMultiStart=False,
                    rLB=.4, rUB=.4, pLB=1, pUB=1, KLB=200, KUB=200, qLB=.1, qUB=.1,
                    thresholdLowPoints=0, modelErrorIntervals=False)
    example = dict(options=opts, fit_settings=settings, input_dir=tmp_path,
                   output_dir=tmp_path / "output", plot=False)
    snapshots(example)
    return example


def file_for(case, pattern):
    path, = case["output_dir"].glob(pattern)
    return path


def roll(case, expected_fit=1, refit=False):
    r = sw.spatialWaveRollingForecast([ORIGIN], 3, 1, -1, quiet=False, refit=refit, **case)
    assert r.status[0, 3:5].tolist() == [expected_fit, 1], r.notes
    assert len(r.scores) == 18  # 3 ranks, 2 ensembles and baseline at three leads
    return r


def test_calibration_changes_refit_but_verification_only_rescores(case):
    first = roll(case)
    run_id = load_mat(file_for(case, MARKER)).fitRunId
    snapshots(case, outcomes=(50, 60, 70))
    latest = roll(case, expected_fit=2)
    assert load_mat(file_for(case, MARKER)).fitRunId == run_id
    np.testing.assert_array_equal(first.forecasts[:, 4:], latest.forecasts[:, 4:])
    assert not np.allclose(first.scores[:, 6], latest.scores[:, 6])
    revised = HISTORY[:-2] + HISTORY[-2:][::-1]  # same length, sum and filenames
    snapshots(case, revised)
    with pytest.raises(sw.SpatialWaveError, match="IncompleteFit"):
        sw.plotForecast_SW_subepidemicFramework(1, ORIGIN, 3, -1, verbose=False, **case)
    fresh = roll(case)
    saved = load_mat(file_for(case, MIDDLE))
    assert saved.fitRunId != run_id
    np.testing.assert_array_equal(saved.data1[:, 1], revised)
    np.testing.assert_array_equal(roll(case, refit=True).scores, fresh.scores)


def test_cumulative_snapshot_includes_preceding_total_only(case):
    case["options"] = case["options"].replace(cumulative1=1, calibrationperiod1=18)
    totals = np.cumsum(HISTORY)
    snapshots(case, totals, (201, 202, 203))
    roll(case)
    totals[0] -= 1  # outside all retained differences
    snapshots(case, totals, (201, 202, 203))
    roll(case, expected_fit=2)
    totals[1] -= 1  # changes incidence on day 3
    snapshots(case, totals, (201, 202, 203))
    roll(case)
    assert load_mat(file_for(case, MIDDLE)).data1[0, 1] == HISTORY[2] + 1


@pytest.mark.parametrize("pattern", [ABC, MIDDLE, MARKER])
def test_mixed_runs_with_identical_inputs_are_rebuilt(case, pattern):
    original = roll(case)
    path = file_for(case, pattern)
    old = path.read_bytes()
    roll(case, refit=True)
    path.write_bytes(old)
    with pytest.raises(sw.SpatialWaveError, match="IncompleteFit"):
        sw.plotForecast_SW_subepidemicFramework(1, ORIGIN, 3, -1, verbose=False, **case)
    np.testing.assert_array_equal(roll(case).scores, original.scores)
    assert len({load_mat(file_for(case, p)).fitRunId for p in (ABC, MIDDLE, MARKER)}) == 1


@pytest.mark.parametrize("pattern,remove", [
    (MARKER, False), (MARKER, True), (ABC, False), (ABC, True),
    ("modified*-rank-1.mat", False), (MIDDLE, True), (MIDDLE, False),
])
def test_incomplete_or_corrupt_files_are_rebuilt(case, pattern, remove):
    original = roll(case)
    path = file_for(case, pattern)
    if remove:
        path.unlink()
    else:
        path.write_bytes(path.read_bytes()[:20])
    np.testing.assert_array_equal(roll(case).scores, original.scores)
    roll(case, expected_fit=2)


@pytest.mark.parametrize("pattern,key", [(MIDDLE, "P0"), (MARKER, "PS"), (ABC, "RMSES")])
def test_changed_parameters_or_screen_are_rebuilt_even_with_the_same_id(case, pattern, key):
    roll(case)
    path = file_for(case, pattern)
    saved = load_mat(path)
    saved[key][0, 0] += 1
    save_mat(path, saved)
    roll(case)
    assert load_mat(path).fitRunId != saved.fitRunId


def test_interrupted_publication_has_no_marker(case, monkeypatch):
    roll(case)
    original = runners.fittingModifiedLogisticFunctionPatchMultiple
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted refit")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(runners, "fittingModifiedLogisticFunctionPatchMultiple", interrupt)
        with pytest.raises(RuntimeError, match="interrupted refit"):
            sw.Run_SW_subepidemicFramework(1, ORIGIN, verbose=False, **case)
    assert not list(case["output_dir"].glob(MARKER))
    roll(case)


def test_skipped_refit_cannot_score_old_ranks(case):
    roll(case)
    snapshots(case, [0] * 13 + list(range(1, 8)))
    with pytest.warns(sw.SpatialWaveWarning, match="RollingDateSkipped"):
        skipped = sw.spatialWaveRollingForecast([ORIGIN], 3, 1, -1, quiet=True, refit=True, **case)
    assert skipped.status[0, 3:5].tolist() == [0, 0]
    assert "skipped" in skipped.notes[0] and "8" in skipped.notes[0]
    assert not skipped.scores.size and not skipped.summary.size and not skipped.forecasts.size
    assert not skipped.scoresFile and not skipped.summaryFile
    assert not list(case["output_dir"].glob(MARKER))
    snapshots(case)
    roll(case)


def test_changed_search_budget_requires_a_new_fit(case):
    case["fit_settings"].update(adaptiveMultiStart=True, enhancedStarts=1)
    roll(case)
    case["fit_settings"]["enhancedStarts"] = 2
    roll(case)
    assert load_mat(file_for(case, MIDDLE)).fitSettings.enhancedStarts == 2
    roll(case, expected_fit=2)


def test_archive_without_origin_still_checks_its_internal_identity(case):
    roll(case)
    file = case["input_dir"] / "daily-demo-cases-test-01-20-2020.txt"
    file.unlink()
    kwargs = dict(case, options=case["options"].replace(topmodelsx=1))
    scores = sw.plotForecast_SW_subepidemicFramework(1, ORIGIN, 3, -1, verbose=False, **kwargs)[3]
    assert len(scores) == 6
    file_for(case, MIDDLE).unlink()
    with pytest.raises(sw.SpatialWaveError, match="IncompleteFit"):
        sw.plotForecast_SW_subepidemicFramework(1, ORIGIN, 3, -1, verbose=False, **kwargs)


def test_interruption_during_commit_does_not_publish_completion(case, monkeypatch):
    from spatialwavepredict import ranking
    roll(case)
    original = ranking._writeMatAtomically
    marker = file_for(case, MARKER)

    def interrupt(filename, data):
        if str(filename) == str(marker):
            raise OSError("simulated publication failure")
        return original(filename, data)

    with monkeypatch.context() as patch:
        patch.setattr(ranking, "_writeMatAtomically", interrupt)
        with pytest.raises(OSError, match="publication failure"):
            sw.Run_SW_subepidemicFramework(1, ORIGIN, verbose=False, **case)
    assert not marker.exists()
    roll(case)


def test_reuse_of_adaptive_fits_and_enhanced_budget_change(case):
    # Exercise both revisions together through the production rolling driver.
    case["fit_settings"].update(adaptiveMultiStart=True, adaptiveThreshold=True,
                                enhancedStarts=3, refineMaxRounds=2, thresholdLowPoints=2)
    first = roll(case)
    screen = load_mat(file_for(case, ABC))
    record = load_mat(file_for(case, MARKER))
    assert screen.fitRunId == record.fitRunId
    assert screen.multiStartDiagnostics[-1, 0] == 2
    assert screen.multiStartDiagnostics[-1, -1] == 1
    assert len(screen.refinementProfile)
    repeated = roll(case, expected_fit=2)
    np.testing.assert_equal(repeated.scores, first.scores)
    case["fit_settings"]["enhancedStarts"] += 1
    roll(case, expected_fit=1)
    assert load_mat(file_for(case, MARKER)).fitRunId != record.fitRunId
