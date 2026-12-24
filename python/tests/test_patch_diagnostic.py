"""Calibration replay checks for the component limit."""

import numpy as np
import pytest

import spatialwavepredict as sw
from spatialwavepredict import model, patch_diagnostic
from spatialwavepredict.patch_diagnostic import spatialWavePatchDiagnostic


# Generalized growth with unit slope. Starting at 1, each wave reaches 5
# after four time units even though its unused capacity is set to 1.
P = np.array([1., 0., 1., 1., 0., 0., 0.])
T = np.arange(17., 30.)


def test_grid_aligned_onset_avoids_zero_length_solver_restart(monkeypatch):
    # Reproduce a tiny negative event-time roundoff, independently of LSODA version.
    def rounded_crossing(rhs, tA, cA, tB, thr, rtol, atol):
        return float(tB - 2 * np.spacing(tB))

    monkeypatch.setattr(model, "_crossing_time", rounded_crossing)
    times = sw.simulateSpatialWave(T, 1, 2, 0, 5, 0, 1, *P[:5])[-1].time
    assert times[1] == 21


def test_distinct_subinterval_event_is_not_rounded():
    times = sw.simulateSpatialWave(T, 1, 2, 0, 4.9999, 0, 1, *P[:5])[-1].time
    assert times[1] == pytest.approx(20.9999, abs=1e-8)


def test_replay_recovers_third_onset_on_original_time_axis():
    d = spatialWavePatchDiagnostic(T, 1, 2, 0, 5, 0, 1, P)
    assert d.status == "ok" and d.applicable and d.capBinding
    assert d.nextOnset == pytest.approx(25)
    assert d.delay == pytest.approx(4)


def test_us_quick_start_cap_sensitivity():
    # Archived US case fit in python/docs/validation/quickstart_vs_matlab.txt.
    params = [.5498815713, .9243431348, 1., 328101.7025, .2100302777, 0., 0.]
    d = spatialWavePatchDiagnostic(np.arange(75.), 17, 6, 0, 73.04063196, 1, 2, params)
    assert d.capBinding and d.nextOnset == pytest.approx(49.5726, abs=.001)
    assert d.delay == pytest.approx(24.4274, abs=.001)


def test_crossing_at_cutoff_or_later_is_not_binding():
    edge = spatialWavePatchDiagnostic(T[:9], 1, 2, 0, 5, 0, 1, P)
    assert edge.status == "ok" and edge.applicable and not edge.capBinding and edge.delay == 0
    # Roundoff may leave a threshold exactly at the boundary just unreached.
    assert np.isnan(edge.nextOnset) or edge.nextOnset == pytest.approx(25)
    later = spatialWavePatchDiagnostic(T, 1, 4, 0, 5, 0, 1, P)
    assert later.applicable and not later.capBinding and later.delay == 0 and np.isnan(later.nextOnset)


@pytest.mark.parametrize("cap,mode,threshold,flag", [(1, 0, 5, 0), (2, 1, 5, 0), (2, 0, 1, 0),
                                                   (2, 0, 0, 0), (2, 0, 5, 3)])
def test_replay_uses_the_same_eligibility_as_the_forecast(cap, mode, threshold, flag):
    d = spatialWavePatchDiagnostic(T, 1, cap, mode, threshold, flag, 1, P)
    assert d.status == "not_applicable" and not d.applicable and not d.capBinding
    assert np.isnan(d.nextOnset) and np.isnan(d.delay)


@pytest.mark.parametrize("family", [1, 2])
def test_declining_capacity_replay_matches_larger_model(family):
    t = np.arange(51.)
    p = np.array([.5, 1, 1, 1000, .3, 0, 0])
    a = sw.simulateSpatialWave(t, 1, 3, 0, 500, 3, family, *p[:5])[-1]
    d = spatialWavePatchDiagnostic(t, 1, 2, 0, 500, 3, family, p)
    assert d.capBinding and d.nextOnset == pytest.approx(a.time[2])
    assert d.delay == pytest.approx(t[-1] - a.time[2])


def test_replay_failure_is_explicit():
    d = spatialWavePatchDiagnostic(T, 1, 2, 0, 5, 0, 1, P, dict(Events="reserved"))
    assert d.status == "failed" and d.message and d.applicable
    assert np.isnan(d.capBinding) and np.isnan(d.nextOnset) and np.isnan(d.delay)


def _selected(check):
    y = np.array([1, 1, 2, 1, 1, 2, 2, 1, 2, 3, 2, 1, 2])
    return sw.fittingModifiedLogisticFunctionPatchMultiple(
        [[2, 5, 1, 45]], [1], P[None, :], np.column_stack((T, y)), 1, np.arange(1, len(y) + 1), 2, 0, 0, 1,
        method1=1, dist1=1, npatches_fixed=2, onset_fixed=0, smoothfactor1=1, plot=False, verbose=False,
        fit_settings=dict(checkPatchLimit=check, useParallel=False, rLB=1, rUB=1, pLB=0, pUB=0),
        rng=np.random.default_rng(32),
    )


def test_check_is_report_only_even_on_failure(monkeypatch):
    off = _selected(False)
    assert "patchDiagnostic" not in off[-2]
    with pytest.warns(sw.SpatialWaveWarning, match="PatchLimitBinding.*component 3"):
        on = _selected(True)
    assert on[-2].patchDiagnostic.capBinding

    def fail(*args, **kwargs):
        raise RuntimeError("forced replay failure")

    monkeypatch.setattr(patch_diagnostic, "simulateSpatialWave", fail)
    with pytest.warns(sw.SpatialWaveWarning, match="PatchDiagnosticFailed.*forced replay failure"):
        failed = _selected(True)
    assert failed[-2].patchDiagnostic.status == "failed"
    for run in (on, failed):
        assert run[-2].AICc == off[-2].AICc
        np.testing.assert_array_equal(run[-2].parameters, off[-2].parameters)
        np.testing.assert_array_equal(run[-2].bestfit, off[-2].bestfit)
        np.testing.assert_array_equal(run[4], off[4])  # same draws
        np.testing.assert_array_equal(run[0], off[0])  # same bootstrap fits
