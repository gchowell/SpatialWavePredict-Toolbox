"""Report the first new component from each existing forecast simulation."""

import numpy as np
import pytest

import spatialwavepredict as sw
from spatialwavepredict import forecast
from spatialwavepredict.utils import Struct


@pytest.mark.parametrize("times,cap,immediate,expected", [
    ([0, 2, 4, 6], 4, False, [4, 6, 0]),  # component 3 started at the cutoff
    ([0, 4, np.nan], 3, False, [np.nan, np.nan, 0]),
    ([0, 2, 4, 8], 2, True, [3, 4, 1]),  # cap-delayed activation
    ([0, 4.5, 8, np.nan], 4, False, [2, 4.5, 0]),  # partially active
    ([0, 8], 2, False, [2, 8, 0]),  # last time in horizon
    ([0, 8.1], 2, False, [np.nan, np.nan, 0]),
    ([0, 0, 0], 3, False, [np.nan, np.nan, 0]),
])
def test_first_activation_boundary_semantics(times, cap, immediate, expected):
    activation = Struct(time=times, immediateAtUnlock=immediate)
    np.testing.assert_allclose(forecast._first_activation(activation, cap, 4, 8), expected, equal_nan=True)


def test_ranked_activation_export_uses_original_draw_ids(tmp_path, monkeypatch):
    y = np.r_[1, 2, 2, 2, 3, np.full(11, 4)]
    for day, values in [(16, y), (19, np.r_[y, 5, 5, 6])]:
        np.savetxt(tmp_path / f"daily-demo-cases-Test-01-{day}-2020.txt", values)
    opts = sw.options().replace(cumulative1=0, outbreakx=1, cadregion="Test", caddisease="demo",
                                caddate1="01-16-2020", datevecfirst1=[2020, 1, 1], datevecend1=[2020, 1, 19],
                                calibrationperiod1=16, smoothfactor1=1, npatches_fixed=2, flag1=0,
                                numstartpoints=2, topmodelsx=1, B=20, method1=1)
    out = tmp_path / "out"
    common = dict(options=opts, fit_settings=dict(rLB=2, rUB=2, pLB=0, pUB=0), input_dir=str(tmp_path),
                  output_dir=str(out), plot=False, verbose=False)
    sw.Run_SW_subepidemicFramework(1, "01-16-2020", **common)
    calls = []
    simulate = forecast.simulateSpatialWave

    def skip_one(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3:
            raise sw.SpatialWaveError("SpatialWave:IncompleteIntegration", "test skip")
        return simulate(*args, **kwargs)

    monkeypatch.setattr(forecast, "simulateSpatialWave", skip_one)
    with pytest.warns(sw.SpatialWaveWarning, match="PatchLimitBinding"):
        sw.plotForecast_SW_subepidemicFramework(1, "01-16-2020", 3, 1, **common)
    assert len(calls) == 20
    quantile = next(out.glob("quantile-ranked(1)-*horizon-3-*.csv"))
    columns, rows = sw.readtable(out / quantile.name.replace("quantile-", "firstActivation-", 1))
    assert columns == ["realization", "simulationOK", "componentIndex", "activationTime", "immediateAtUnlock"]
    np.testing.assert_array_equal(rows[:, 0], np.arange(1, 21))
    assert rows[2, 1] == 0 and np.all(np.isnan(rows[2, 2:]))
    np.testing.assert_array_equal(np.delete(rows, 2, axis=0)[:, 1:], np.tile([1, 3, 15, 1], (19, 1)))
