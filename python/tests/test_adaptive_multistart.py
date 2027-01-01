"""SW-22. Check the actual screen, extra-start design and decision rules."""
import numpy as np
import pytest

import spatialwavepredict as sw
from spatialwavepredict import fitting
from spatialwavepredict.io import load_mat
from spatialwavepredict.multistart import MULTISTART_COLUMNS, _targets, _stable
from spatialwavepredict.refinement import _Point

DATA = np.r_[1, 2, 2, 2, 3, np.full(11, 4)]


def screen(folder, *, y=DATA, cap=2, mode=0, save=False, rng=None, **overrides):
    settings = dict(rLB=2., rUB=2., pLB=0., pUB=0., useParallel=False)
    settings.update(overrides)
    return sw.fittingModifiedLogisticFunctionPatchABC(
        "demo.txt", np.column_stack((np.arange(len(y)), y)), 1, np.arange(1, len(y)+1),
        2, 0, [1, 2], 1, method1=1, dist1=1, npatches_fixed=cap, onset_fixed=mode,
        smoothfactor1=1, calibrationperiod1=len(y), fit_settings=settings, rng=rng,
        save=save, output_dir=str(folder), plot=False, verbose=False,
    )


def test_coarse_grid_final_pairing_and_partial_activation(tmp_path):
    y = np.array([1, 2, 2, 2, 2, 2, 3, 4, 4, 4])
    ranks, ps, active, theta, family, p, s = screen(tmp_path, y=y, cap=6, save=True)
    assert s.patchCap == 6 and active == 2 and theta == pytest.approx(11.9375)
    assert ranks[0, 3] < s.coarseRMSES[0, 3]
    assert s.multiStartDiagnosticsColumns == MULTISTART_COLUMNS
    log = s.multiStartDiagnostics
    assert np.all(log[:-1, 0] == 1) and np.all(np.isnan(log[:-1, -1]))
    assert log[-1, :4].tolist() == [2, 6, family, theta]
    assert log[-1, 8:12].tolist() == [2, 2, 2, 2]
    assert log[-1, -3:].tolist() == [1, 0, 1]
    assert log[-1, 4] == log[-1, 5] == ranks[0, 3]
    np.testing.assert_allclose(log[-1, 6:8], (theta-1)/2)
    saved = load_mat(s.file)
    np.testing.assert_equal(saved.multiStartDiagnostics, log)
    np.testing.assert_equal(saved.PS, ps)
    np.testing.assert_equal(saved.RMSES, ranks)
    assert saved.fitRevision == sw.spatialWaveFitRevision()
    np.testing.assert_equal(ps[0], p)
    coarse = screen(tmp_path, y=y, cap=6, adaptiveThreshold=False, adaptiveMultiStart=False)
    np.testing.assert_equal(coarse[0], s.coarseRMSES)
    np.testing.assert_equal(coarse[1], s.coarsePS)
    assert coarse[-1].multiStartDiagnostics.shape == (0, 17)


def test_selection_covers_added_thresholds_and_separates_families():
    # Threshold 8 is a poor, non-minimal log-grid candidate. 30 lies
    # within six score units, but only for the first family's AICc.
    grid = [0, 2, 8, 10, 20, 30, 40, 50]
    trials = np.array([[6, t, f, 1] for f in [1, 2] for t in grid], float)
    trials[4, 3] = 0
    scores = [110, 105, 99, 85, 0, 53, 50, 70, 120, 115, 109, 101, 100, 90, 95, 110]
    rows = np.array([[2, t, f, score] for (_, t, f, ok), score in zip(trials, scores) if ok])
    regular = [0, 2, 10, 20, 30, 40, 50]
    def selected(method):
        return [tuple(v) for v in rows[_targets(trials, rows, regular, method), 1:3]]
    base = [(0, 1), (2, 1), (8, 1), (10, 1), (40, 1), (0, 2), (2, 2), (8, 2), (30, 2)]
    assert selected(2) == base
    assert selected(0) == base[:4] + [(30, 1)] + base[4:]


def test_actual_fresh_starts_and_isolated_rng(tmp_path, monkeypatch):
    original = fitting.fitSpatialWaveModel
    batches = []
    def capture(ctx, z, lb, ub, scale, starts, count, cfg, rng):
        if count == 4:
            assert starts.shape == (5, 7)
            np.testing.assert_equal(starts[-1], z)
            batches.append(starts.copy())
        return original(ctx, z, lb, ub, scale, starts, count, cfg, rng)
    monkeypatch.setattr(fitting, "fitSpatialWaveModel", capture)
    after = []
    for enabled in (True, True, False):
        rng = np.random.default_rng(123)
        ans = screen(tmp_path, cap=1, rng=rng, adaptiveMultiStart=enabled, enhancedStarts=4,
                     rLB=1., rUB=3., adaptiveThreshold=False)
        after.append(rng.random(5))
        if enabled:
            assert ans[-1].multiStartDiagnostics.shape == (2, 17)
            assert ans[-1].multiStartDiagnostics[-1, -1] == 1
    assert len(batches) == 4
    assert not np.array_equal(batches[0], batches[1])
    np.testing.assert_equal(batches[:2], batches[2:])
    np.testing.assert_equal(after[0], after[2])


@pytest.mark.parametrize("mode", [0, 1])
def test_failure_does_not_displace_valid_winner(tmp_path, monkeypatch, mode):
    original = fitting.fitSpatialWaveModel
    def fail_extra(ctx, z, lb, ub, scale, starts, count, cfg, rng):
        if count == 60:
            return z, -1e10, sw.Struct(success=False)
        return original(ctx, z, lb, ub, scale, starts, count, cfg, rng)
    monkeypatch.setattr(fitting, "fitSpatialWaveModel", fail_extra)
    with pytest.warns(sw.SpatialWaveWarning, match="UnstableOptimization"):
        result = screen(tmp_path, mode=mode, adaptiveThreshold=False)
    s = result[-1]
    np.testing.assert_equal(result[0], s.coarseRMSES)
    np.testing.assert_equal(result[1], s.coarsePS)
    assert s.multiStartDiagnostics[-1, -3:].tolist() == [0, 0, 0]
    assert np.all(s.multiStartDiagnostics[:, 14:16] == 0)


def test_better_verified_fit_is_paired_with_its_own_score(tmp_path, monkeypatch):
    original = fitting.fitSpatialWaveModel
    def controlled(ctx, z, lb, ub, scale, starts, count, cfg, rng):
        # Feed poor and good feasible solutions to the actual production scorer.
        p, _, info = original(ctx, z, lb, ub, scale, starts, count, cfg, rng)
        p[0] = next(values)
        objective, _ = sw.spatialWaveObjective(p, ctx)
        return p, objective, info
    values = iter([1., 2., 3.])
    monkeypatch.setattr(fitting, "fitSpatialWaveModel", controlled)
    with pytest.warns(sw.SpatialWaveWarning, match="UnstableOptimization"):
        ranks, ps, *_, s = screen(tmp_path, cap=1, rLB=1., rUB=4., enhancedStarts=2)
    a, b = s.multiStartDiagnostics
    assert a[15] == b[15] == 1 and b[16] == 0
    assert s.coarsePS[0, 0] == 1 and ps[0, 0] == 3
    assert a[4] == s.coarseRMSES[0, 3] and a[5] == b[4]
    assert b[5] == ranks[0, 3] < a[5] < a[4]


@pytest.mark.parametrize("change", [
    dict(score=10.11), dict(last=4.51), dict(n_active=3), dict(contributing=1),
    dict(binding=True), dict(status="failed"), dict(contributing=np.nan),
])
def test_instability(change):
    args = dict(threshold=9., score=10., last=4., n_active=2, contributing=2, binding=False, status="ok")
    p = _Point(**args)
    assert _stable(p, _Point(**dict(args, score=10.09, last=4.5)), 1)
    assert not _stable(p, _Point(**dict(args, **change)), 1)


@pytest.mark.parametrize("name,value", [("enhancedStarts", v) for v in (0, -1, np.inf, np.nan, 2.5, True)]
                         + [("adaptiveMultiStart", 3)])
def test_invalid_setting(name, value):
    with pytest.raises(sw.SpatialWaveError, match=name):
        sw.spatialWaveFitSettings({name: value})


def test_cache_signature():
    cfg = sw.spatialWaveFitSettings({})
    assert cfg.adaptiveThreshold and cfg.adaptiveMultiStart and cfg.enhancedStarts == 60
    saved = dict(fitRevision=sw.spatialWaveFitRevision(), fitSettings=cfg)
    assert not sw.spatialWaveFitSignature(saved, dict(enhancedStarts=12))[0]
    assert not sw.spatialWaveFitSignature(saved, dict(adaptiveMultiStart=False))[0]
    cfg.adaptiveMultiStart = False
    assert sw.spatialWaveFitSignature(saved, dict(adaptiveMultiStart=False, enhancedStarts=12))[0]


@pytest.mark.parametrize("method", [0, 6])
def test_verify_only_candidates_with_finite_scores(tmp_path, method):
    t = np.arange(12.)
    y = sw.simulateSpatialWave(t, 1, 1, 0, 0, 0, 1, 2, 0, 1, 1, 0)[2]
    def run(cap):
        return sw.fittingModifiedLogisticFunctionPatchABC(
            "perfect.txt", np.column_stack((t, y)), 1, np.arange(1, 13), 2, 0, [1], 1,
            method1=method, dist1=0, npatches_fixed=cap, onset_fixed=0, smoothfactor1=1,
            calibrationperiod1=12, fit_settings=dict(rLB=2., rUB=2., pLB=0., pUB=0.),
            save=False, output_dir=str(tmp_path), plot=False, verbose=False)
    with pytest.warns(sw.SpatialWaveWarning, match="CandidatesRejected"):
        ranks, _, n, th, family, _, s = run(3)
    assert np.isfinite(ranks[:, 3]).all() and np.isfinite(s.coarseRMSES[:, 3]).all()
    assert s.fitDiagnostics[0, 3] == 0 and s.rejectedCandidates > 0
    assert s.multiStartDiagnostics[-1, 1:4].tolist() == [3, family, th]
    assert s.multiStartDiagnostics[-1, 8] == n
    with pytest.warns(sw.SpatialWaveWarning, match="CandidatesRejected"):
        with pytest.raises(sw.SpatialWaveError, match="finite score"):
            run(1)


@pytest.mark.parametrize("swap", [False, True])
def test_activation_change_uses_recomputed_score(swap):
    # Crossing threshold 19 activates a second component. Here the tiny
    # gain in raw likelihood does not pay for the extra threshold parameter.
    from spatialwavepredict.multistart import _repeat
    y = np.r_[1., np.full(9, 2.)]
    cfg = sw.spatialWaveFitSettings(dict(pLB=0, pUB=0, rLB=1, rUB=3, enhancedStarts=2))
    space = sw.spatialWaveSearchSpace(y, 0, 1, cfg, y[0], npatches=6)
    lb, ub, _, z = space
    ctx = sw.Struct(timevect=np.arange(10.), ydata=y, I0=1., firstFitted=1.,
                    npatches=6, onset_fixed=0, onset_thr=19., flag1=0, typedecline1=1,
                    method1=1, dist1=1, odeOptions=sw.spatialWaveOdeOptions())
    def candidate(rate):
        p = z.copy()
        p[0] = rate
        obj, info = sw.spatialWaveObjective(p, ctx)
        info.activationTime = info.activation.time
        info.exitflag = 1
        info.nContributing = sw.spatialWaveStructuralDiagnostics(info).nContributing
        adj = sw.spatialWaveAICcAdjustment(1, y, 1.)[0]
        score = sw.getAICc(1, 1, info.nActive, 0, 1, obj, len(y), 0, adj, ub > lb)[0]
        return p, obj, info, score
    single, double = candidate(1.98), candidate(2.001)
    assert double[1] < single[1] and double[3] > single[3]
    old, new = (double, single) if swap else (single, double)
    rows = np.array([[old[2].nActive, 19., 1., old[3]]])
    params = np.array([old[0]])
    trace, _ = _repeat(1, 0, 6, space, ctx, rows, params, cfg, lambda *args: new[:3],
                       np.random.default_rng(42))
    assert bool(trace[15]) == swap
    assert rows[0, 0] == 1 and rows[0, 3] == single[3]
    np.testing.assert_equal(params[0], single[0])
