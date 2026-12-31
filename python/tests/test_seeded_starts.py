"""Regression tests for one-component starts and seeded bootstrap draws."""

import numpy as np
import pytest

import spatialwavepredict as toolbox
from spatialwavepredict.utils import _stage_rng


@pytest.mark.parametrize("flag", range(6))
def test_one_component_initial_guess(flag):
    y = np.array([4., 6., 9., 15., 30., 50., 41., 22.])
    lo, hi, _, initial = toolbox.spatialWaveSearchSpace(y, flag, 5, npatches=1)
    expected_r = 1 - y[0] / y.sum() if flag == 5 else 0.1
    assert initial[0] == pytest.approx(expected_r)
    assert initial[1] == (0.9 if flag <= 2 else 1)
    assert initial[2] == 1
    if flag != 0:
        assert initial[3] == y.sum()
    np.testing.assert_array_equal(initial[-2:], [1, 1])
    assert lo[4] == hi[4] == initial[4] == 0


def test_multiple_components_keep_decline_parameter():
    lo, hi, _, initial = toolbox.spatialWaveSearchSpace([4., 6., 9., 15.], 1, 0, npatches=2)
    assert lo[4] == 0 and hi[4] == 5
    assert initial[0] == 0.2 and initial[4] == 0.3


def test_fixed_coordinates_do_not_consume_random_draws():
    # Include both a zero and a nonzero free seed, then insert two fixed
    # coordinates. Neither multiplicative nor additive jitter may shift.
    def generate(z0, low, high):
        box = toolbox.spatialWaveUnitMap("make", dict(
            z0=z0, LB=low, UB=high, isLog=np.zeros(len(z0), dtype=bool),
        ))
        rng = np.random.default_rng(1307)
        starts = toolbox.spatialWaveStartPoints(box, 3, 2, rng=rng)
        return starts, rng.standard_normal(8)

    compact, after = generate([0., 2.], [-1., 0.], [1., 6.])
    padded, after_padded = generate([1., 0., 0., 2.], [1., -1., 0., 0.], [1., 1., 0., 6.])
    assert compact.shape == (6, 2)
    np.testing.assert_array_equal(padded[:, [1, 3]], compact)
    np.testing.assert_array_equal(padded[:, [0, 2]], np.tile([1., 0.], (6, 1)))
    np.testing.assert_array_equal(after_padded, after)


def test_random_streams_are_distinct_and_independent_of_call_order():
    keys = [(1307, stage, 1, 0) for stage in ("search", "data", "refit", "forecast")]
    keys += [(1307, "data", 1, 1), (1307, "data", 2, 0), (1308, "data", 1, 0)]
    draws = {key: _stage_rng(*key).random(8) for key in keys}
    assert len({tuple(x) for x in draws.values()}) == len(keys)
    for key in reversed(keys):
        np.testing.assert_array_equal(_stage_rng(*key).random(8), draws[key])


def test_changing_refit_starts_preserves_each_bootstrap_sample(tmp_path, input_dir):
    # One free growth parameter keeps this public-runner check inexpensive.
    opts = toolbox.options_SARS().replace(
        caddate1="04-21-2003", calibrationperiod1=16, npatches_fixed=1, topmodelsx=1,
        flag1=1, method1=1, dist1=1, numstartpoints=1, B=3,
    )
    settings = dict(rngSeed=1307, fitMaxAttempts=1, pLB=0, pUB=0,
                    rLB=0.01, rUB=30, KLB=10000, KUB=10000)
    fits = []
    for n in (0, 3):
        result = toolbox.Run_SW_subepidemicFramework(
            opts.outbreakx, opts.caddate1, options=opts, input_dir=input_dir,
            output_dir=str(tmp_path / str(n)), plot=False, verbose=False,
            fit_settings=dict(settings, bootstrapStarts=n),
        )[0]
        fit = result.ranked[0]
        assert np.all(fit.bootstrapDiagnostics.success)
        assert not np.any(fit.bootstrapDiagnostics.usedFallback)
        assert fit.P0[4] == 0 and np.all(fit.Phatss[:, 4] == 0)
        assert fit.bootstrapDiagnostics.searchLB[4] == fit.bootstrapDiagnostics.searchUB[4] == 0
        fits.append(fit)

    a, b = fits
    np.testing.assert_array_equal(a.bestfit, b.bestfit)
    np.testing.assert_array_equal(a.curves, b.curves)
    # Reconstruct each raw Poisson draw separately, including those after
    # the first refit would have consumed a different number of random draws.
    for j in range(opts.B):
        draw = toolbox.AddPoissonError(
            np.cumsum(a.bestfit), 1, 1, a.factor1, a.d, _stage_rng(1307, "data", 1, j),
        )
        np.testing.assert_array_equal(a.curves[:, j], draw[:, 0])


def test_mixed_synchronous_capacity():
    # K = 60 cannot fit the single seed 100. The two identical patches
    # each start at 50 and remain feasible.
    y = np.array([100., 3., 3., 2., 2., 2., 1., 1., 1., 1.])
    t = np.arange(y.size)
    def screen(n, cap):
        settings = dict(rLB=.1, rUB=.1, KLB=cap, KUB=cap, qLB=0, qUB=0)
        return toolbox.fittingModifiedLogisticFunctionPatchABC(
            "mixed", np.column_stack([t,y]), 1, t+1, 1, 3, [1], 0, method1=0, dist1=0,
            npatches_fixed=n, onset_fixed=1, smoothfactor1=1, calibrationperiod1=y.size,
            fit_settings=settings, plot=False, save=False, verbose=False)
    with pytest.warns(toolbox.SpatialWaveWarning,match="SingleCapacity"):
        result = screen(2,60)
    assert result[0].shape == (1,4)
    assert result[0][0,0] == 2
    for n,cap in ((1,60),(2,40)):
        with pytest.raises(toolbox.SpatialWaveError,match="KBounds"):
            screen(n,cap)
