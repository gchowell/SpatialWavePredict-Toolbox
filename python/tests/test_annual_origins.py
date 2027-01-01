"""SW-23. Annual calibration rows become available on their anniversary only."""

import numpy as np
import pytest

import spatialwavepredict as sw
from spatialwavepredict.io import getData, snapshot_rows

FIRST = [2000, 12, 31]
LATEST = [2020, 12, 31]
HISTORY = [2, 3, 3, 5, 8, 10, 12, 15, 19, 24, 22, 20, 18, 16, 12, 8, 5, 3, 3, 42]
STEM = "yearly-demo-cases-test-"


@pytest.fixture
def case(tmp_path):
    np.savetxt(tmp_path / (STEM + "12-31-2020.txt"), HISTORY + [99], fmt="%d")
    opts = sw.options().replace(
        cumulative1=0, outbreakx=1, caddisease="demo", datatype="cases", cadregion="test",
        DT=365, datevecfirst1=FIRST, datevecend1=LATEST, caddate1="12-31-2019",
        smoothfactor1=1, calibrationperiod1=20, method1=0, dist1=0, flag1=1,
        npatches_fixed=1, onset_fixed=0, topmodelsx=1, numstartpoints=1, B=2,
    )
    settings = dict(useParallel=False, rngSeed=1, adaptiveThreshold=False, adaptiveMultiStart=False,
                    rLB=.4, rUB=.4, pLB=1, pUB=1, KLB=200, KUB=200, thresholdLowPoints=0,
                    modelErrorIntervals=False)
    return dict(options=opts, fit_settings=settings, input_dir=tmp_path, output_dir=tmp_path / "out", plot=False)


@pytest.mark.parametrize("bad", [
    "01-01-2019", "12-30-2019", "02-29-2019", sw.datenum(2019, 1, 1), sw.datenum(2019, 12, 31) - .25,
])
def test_invalid_batch_writes_nothing(case, tmp_path, bad):
    with pytest.raises(sw.SpatialWaveError, match="RollingInput"):
        sw.spatialWaveRollingForecast(["12-31-2018", bad], 1, 1, -1, **case)
    assert len(list(tmp_path.glob("*.txt"))) == 1
    assert not list(tmp_path.rglob("*.mat"))


def test_one_annual_origin_and_one_target(case, tmp_path):
    dates = ["12-31-2019", sw.datenum(2019, 12, 31)]
    result = sw.spatialWaveRollingForecast(dates, 1, 1, -1, quiet=True, **case)
    assert result.status.shape[0] == 1 and result.status[0, 4] == 1, result.notes
    np.testing.assert_array_equal(np.loadtxt(tmp_path / (STEM + dates[0] + ".txt")), HISTORY)
    np.testing.assert_array_equal(np.unique(result.forecasts[:, 3]), [99])


def test_direct_fit_and_verification(case, tmp_path):
    with pytest.raises(sw.SpatialWaveError, match="SnapshotDateMismatch.*12-31-2019"):
        sw.Run_SW_subepidemicFramework(1, "01-01-2019", **case)
    with pytest.raises(sw.SpatialWaveError, match="SnapshotDateMismatch"):
        snapshot_rows(FIRST, 365, "12-31-2019", 21)
    with pytest.raises(sw.SpatialWaveError, match="SnapshotDateMismatch"):
        getData(0, "yearly", "demo", "cases", "test", 365, FIRST, LATEST, [2019, 1, 1], 1, 1, tmp_path)
    assert not list(tmp_path.rglob("*.mat"))


def test_late_publication_cannot_include_a_future_observation(case, tmp_path):
    # On 2020-01-01 only the 20 observations through 2019-12-31 have elapsed.
    lagged = [2020, 1, 1]
    path = tmp_path / (STEM + "01-01-2020.txt")
    np.savetxt(path, HISTORY, fmt="%d")
    y = getData(0, "yearly", "demo", "cases", "test", 365, FIRST, lagged, [2018, 12, 31], 1, 2, tmp_path)
    np.testing.assert_array_equal(y, [42, np.nan])
    np.savetxt(path, HISTORY + [99], fmt="%d")
    case["options"] = case["options"].replace(datevecend1=lagged)
    with pytest.raises(sw.SpatialWaveError, match="SnapshotDateMismatch"):
        sw.spatialWaveRollingForecast(["12-31-2018"], 1, 1, -1, **case)
    assert not (tmp_path / (STEM + "12-31-2018.txt")).exists()


def test_returns_to_leap_day_and_rejects_normalized_dates():
    anchor = [2020, 2, 29]
    assert snapshot_rows(anchor, 365, "02-28-2023") == 4
    assert snapshot_rows(anchor, 365, "02-29-2024") == 5
    assert snapshot_rows(anchor, 365, "02-28-2024", publication=True) == 4
    with pytest.raises(sw.SpatialWaveError, match="SnapshotDateMismatch.*02-29-2024"):
        snapshot_rows(anchor, 365, "02-28-2024")
    for invalid in ("02-29-2021", [2021, 2, 29], [2021, 3, 1, 6, 0, 0]):
        with pytest.raises(sw.SpatialWaveError, match="SnapshotDateMismatch"):
            snapshot_rows([2020, 3, 1], 365, invalid)
