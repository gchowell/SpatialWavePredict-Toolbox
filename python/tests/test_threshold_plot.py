"""Spatial wave plot selection, local scores, cap flags and noninteractive export."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spatialwavepredict.errors import SpatialWaveError, SpatialWaveWarning
from spatialwavepredict.io import writetable
from spatialwavepredict.threshold_plot import plotSpatialWaveThresholdSensitivity as plot
from spatialwavepredict.threshold_plot import write_threshold_sensitivity

N = np.nan
# Same local searches as testSpatialWaveThresholdSensitivity.m. The selected
# score ties across families and across caps. Parent threshold alone is ambiguous.
PROFILE = np.array([
    [6, 1, 8, 0, 8, 10, 6, 1, 3, 1, 3, 0, N, 0, .3, 1],
    [4, 2, 8, 0, 8, 10, 7, 1, 2, 1, 7, 0, N, 0, .3, 1],
    [4, 1, 8, 0, 8, 13, 6, 1, 3, 0, 2, 0, N, 0, .3, 1],
    [4, 1, 8, 1, 7, 10, 5, 1, 4, 1, 2, 1, 9, 3, .3, 1],
    [4, 1, 8, 1, 9, 12, N, 1, 1, 0, N, 0, N, 0, .3, 1],
    [4, 1, 8, 2, 6,  9, 3, 0, 4, 0, 1, 0, N, 0, .3, 0],
    [4, 1, 8, 2, 5,  N, N, 0, N, 0, N, N, N, N, N, -1],
    [4, 1, 0, 0, 0, 17, 0, 1, 4, 1, 0, N, N, N, .3, 1],
])
PROFILE = np.column_stack((PROFILE, PROFILE[:, 8], np.zeros(len(PROFILE))))


def points(ax):
    return {line.get_label(): line.get_xydata() for line in ax.lines if not line.get_label().startswith("_")}


def test_partial_activation_and_local_scoring():
    raw = PROFILE.copy()
    fig = plot(raw)
    np.testing.assert_equal(raw, PROFILE)
    a, b, c = fig.axes
    assert a.get_ylim() == b.get_ylim()
    np.testing.assert_equal(points(a)["Evaluated fit"], [[8, 3], [7, 0], [9, 2]])
    np.testing.assert_equal(points(b)["Evaluated fit"], [[6, 3], [5, 0]])
    np.testing.assert_equal(points(c)["Evaluated fit"], [[8, 3], [7, 4], [9, 1]])
    np.testing.assert_equal(points(c)["Limit delayed activation"], [[7, 4]])
    np.testing.assert_equal(points(a)["Grid fit"], [[8, 3]])
    np.testing.assert_equal(points(b)["Selected fit"], [[5, 0]])
    assert all(line.get_linestyle() == "None" for ax in fig.axes for line in ax.lines)
    assert a.get_ylabel() == "ΔAICc"


def test_selectors_zero_and_plateau():
    fig = plot(PROFILE, declineFamily=2, parentThreshold=8 + np.spacing(8.))
    np.testing.assert_equal(points(fig.axes[1])["Selected fit"], [[7, 0]])
    fig = plot(PROFILE, patchCap=6)
    np.testing.assert_equal(points(fig.axes[1])["Selected fit"], [[6, 0]])
    fig = plot(PROFILE, parentThreshold=0)
    for ax in fig.axes:
        np.testing.assert_equal(points(ax)["Grid fit"], points(ax)["Selected fit"])
    tied = PROFILE[[2, 3]].copy()
    tied[:, 5] = 10.
    tied[:, 9] = [1., 0.]
    fig = plot(tied)
    np.testing.assert_equal(points(fig.axes[0])["Selected fit"], [[8, 0]])


def test_no_decline_label_for_generalized_growth():
    fixed = PROFILE.copy()
    fixed[:, 14] = 0
    for family in (1, 2):
        generic = plot(fixed, declineFamily=family)
        assert any(text.get_text().startswith(f"Family {family} ") for text in generic.texts)
        named = plot(PROFILE, declineFamily=family)
        assert any("decline" in text.get_text() for text in named.texts)


def test_one_active_has_no_last_onset():
    one = PROFILE[[4]].copy()
    one[0, [3, 4, 6, 9]] = [0., 8., 0., 1.]
    fig = plot(one)
    assert not points(fig.axes[1])
    assert "No later activation" in [label.get_text() for label in fig.axes[1].texts]


def test_reversed_onsets_and_missing_trials_have_no_trace():
    trace = PROFILE[[2, 3, 4, 5]].copy()
    trace[:, 8] = 3
    trace[:, 6] = [6, 5, 4, 1]
    fig = plot(trace[:3])
    assert len(fig.axes[0].lines) == 4 and len(fig.axes[1].lines) == 3
    assert len(plot(trace).axes[0].lines) == 3


def test_csv_criterion_and_header(tmp_path):
    from spatialwavepredict.refinement import profile_columns
    path = tmp_path / "profile.csv"
    for method, label in [(0, "ΔAICc"), (2, "Δ penalized Pearson χ²")]:
        writetable(path, PROFILE, profile_columns(method))
        assert plot(path).axes[1].get_ylabel() == label
        assert plot(PROFILE, method).axes[0].get_ylabel() == label
        writetable(path, np.empty((0, 18)), profile_columns(method))
        assert plot(path) is None
    path.write_text("wrong,header\n")
    with pytest.raises(SpatialWaveError):
        plot(path)


def test_input_and_selection_errors():
    assert plot([]) is None and plot(np.empty((0, 18))) is None
    for raw in (np.ones((4, 9)), PROFILE[[3]], PROFILE[[2, 3, 3]]):
        with pytest.raises(SpatialWaveError):
            plot(raw)
    for kwargs in (dict(method1=7), dict(patchCap=1), dict(declineFamily=0),
                   dict(parentThreshold=-1), dict(patchCap=5), dict(parentThreshold=12)):
        with pytest.raises(SpatialWaveError):
            plot(PROFILE, **kwargs)
    assert not plt.get_fignums()


def test_headless_export_cleanup_and_failure(tmp_path, monkeypatch):
    user = plt.figure()
    stem = tmp_path / "ABC-example"
    path = Path(write_threshold_sensitivity(stem, PROFILE, True, 2))
    assert path.name == stem.name + "-thresholdSensitivity.png"
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert write_threshold_sensitivity(stem, PROFILE, False) is None and not path.exists()
    assert write_threshold_sensitivity(stem, [], True) is None

    def fail(*args, **kwargs):
        raise RuntimeError("simulated export failure")

    monkeypatch.setattr("spatialwavepredict.threshold_plot._draw", fail)
    with pytest.warns(SpatialWaveWarning, match="simulated export failure"):
        assert write_threshold_sensitivity(stem, PROFILE, True) is None
    assert plt.gcf() is user and len(plt.get_fignums()) == 1
