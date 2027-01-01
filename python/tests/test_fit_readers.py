"""SW-23. Diagnostic reports and forecasts must agree about the current fit."""

import numpy as np
import pytest

import spatialwavepredict as sw
from spatialwavepredict.io import load_mat, save_mat
from test_rolling_safeguards import ABC, HISTORY, MARKER, MIDDLE, ORIGIN, case as case, file_for, snapshots


def fit(case, top=3):
    return sw.Run_SW_subepidemicFramework(**dict(
        case, options=case["options"].replace(topmodelsx=top), verbose=False
    ))[0].finalRanking


def readers(case, top=3):
    opts = case["options"].replace(topmodelsx=top)
    kw = dict(options=opts, input_dir=case["input_dir"], output_dir=case["output_dir"], plot=False, verbose=False)
    return (
        lambda: sw.plotFit_SW_subepidemicFramework(**kw),
        lambda: sw.plotRankings_SW_subepidemicFramework(**kw)[0],
        lambda: sw.plotReproductionNumber_SW(1, ORIGIN, 3, **kw),
        lambda: sw.plotForecast_SW_subepidemicFramework(1, ORIGIN, 3, -1, **kw)[0],
    )


def ensemble(case):
    # Direct ensemble reads cannot bypass calibration checks. Validation must
    # precede access to temporary forecast files, which do not exist here.
    o = case["options"]
    return sw.getensemblesubepidemics(
        o.cumulative1, "daily-demo-cases-test-state-1-" + ORIGIN, o.datevecfirst1,
        o.npatches_fixed, o.onset_fixed, o.typedecline2, o.smoothfactor1, 1, o.cadregion,
        ORIGIN, o.caddisease, o.datatype, o.flag1, o.method1, o.dist1, o.calibrationperiod1,
        [1, 2], 3, 0, -1, None, None, 0, input_dir=case["input_dir"], output_dir=case["output_dir"],
    )


def test_old_surplus_ranks_never_reappear_in_reports(case):
    previous = fit(case)
    assert previous.numModels == 3
    current = fit(case, top=1)
    assert current.numModels == 1 and previous.fitRunId != current.fitRunId
    assert load_mat(file_for(case, MIDDLE)).fitRunId == previous.fitRunId
    for read in readers(case):
        assert len(read()) == 1


@pytest.mark.parametrize("damage", ["missing_marker", "corrupt_marker", "missing_rank", "old_rank",
                                    "old_screen", "history", "revision"])
def test_validate_all_ranks_and_input_before_any_export(case, damage):
    fit(case)
    marker = file_for(case, MARKER)
    if damage == "missing_marker":
        marker.unlink()
    elif damage == "corrupt_marker":
        marker.write_bytes(b"incomplete")
    elif damage == "missing_rank":
        file_for(case, MIDDLE).unlink()
    elif damage in ("old_rank", "old_screen"):
        target = file_for(case, MIDDLE if damage == "old_rank" else ABC)
        old = target.read_bytes()
        fit(case)
        target.write_bytes(old)
    elif damage == "history":
        counts = HISTORY.copy()
        counts[8] += 1
        snapshots(case, counts)
    else:
        record = load_mat(marker)
        record.fitRevision = "obsolete"
        save_mat(marker, record)

    for read in (*readers(case, top=1), lambda: ensemble(case)):
        with pytest.raises(sw.SpatialWaveError, match="IncompleteFit|FinalFitResultsRequired"):
            read()
    for prefix in ("Rt-", "performance-", "parameters-", "aicc-topRanked-", "ranked(", "ensemble-weights"):
        assert not list(case["output_dir"].glob(prefix + "*.csv"))


def test_archive_reports_check_identity_without_origin(case):
    fit(case)
    (case["input_dir"] / ("daily-demo-cases-test-%s.txt" % ORIGIN)).unlink()
    for read in readers(case, top=1):
        assert len(read()) == 1
    case["options"] = case["options"].replace(datevecfirst1=[2019, 12, 31])
    for read in readers(case, top=1):
        with pytest.raises(sw.SpatialWaveError, match="IncompleteFit"):
            read()


def test_report_reads_check_cumulative_predecessor_but_allow_rescoring(case):
    case["options"] = case["options"].replace(cumulative1=1, calibrationperiod1=18)
    totals = np.cumsum(HISTORY)
    snapshots(case, totals, (201, 202, 203))
    fit(case)
    totals[0] -= 1
    snapshots(case, totals, (301, 302, 303))
    for read in readers(case, top=1):
        assert len(read()) == 1
    totals[1] -= 1  # first retained difference changes
    snapshots(case, totals, (301, 302, 303))
    for read in readers(case, top=1):
        with pytest.raises(sw.SpatialWaveError, match="IncompleteFit"):
            read()


def test_check_paired_threshold_profiles(case):
    from matplotlib import pyplot as plt

    case["fit_settings"]["adaptiveThreshold"] = True
    record = fit(case)
    path = file_for(case, "ABC-*-refinementProfile.csv")
    archived = case["output_dir"] / "runs" / record.fitRunId / "fit" / path.name
    for profile in (path, archived):
        fig = sw.plotSpatialWaveThresholdSensitivity(profile, input_dir=case["input_dir"])
        assert fig is not None
        plt.close(fig)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines + [lines[1]]) + "\n")
    with pytest.raises(sw.SpatialWaveError, match="IncompleteFit"):
        sw.plotSpatialWaveThresholdSensitivity(path, input_dir=case["input_dir"])
    snapshots(case, HISTORY[::-1])
    with pytest.raises(sw.SpatialWaveError, match="IncompleteFit"):
        sw.plotSpatialWaveThresholdSensitivity(archived, input_dir=case["input_dir"])
    # A standalone CSV remains a supported independent input.
    standalone = case["input_dir"] / path.name
    standalone.write_bytes(archived.read_bytes())
    fig = sw.plotSpatialWaveThresholdSensitivity(standalone)
    assert fig is not None
    plt.close(fig)


def test_low_level_profile_without_driver_marker(tmp_path):
    from matplotlib import pyplot as plt
    from test_adaptive_threshold import screen

    screen(tmp_path, save=True)
    [path] = tmp_path.glob("ABC-*-refinementProfile.csv")
    fig = sw.plotSpatialWaveThresholdSensitivity(path)
    assert fig is not None
    plt.close(fig)
