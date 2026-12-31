"""Search space, unit map, start points and the grid of onset thresholds."""

import numpy as np
import pytest
from conftest import identifier_of

import spatialwavepredict as sw
from spatialwavepredict import SpatialWaveError

DATA = np.array([4.0, 6.0, 9.0, 15.0, 30.0, 50.0, 41.0, 22.0])  # sum 177, max 50


def test_earlier_bounds_of_the_generalized_logistic_model():
    LB, UB = sw.getSpatialWaveBounds(1, DATA, [1e-8, 0], [1e5, 0])
    # layout [r p a K q alpha d]; r from mean(first two)/200 to 5*max(first two)
    assert LB.tolist() == [0.025, 0, 1, 20, 0, 1e-8, 0]
    assert UB.tolist() == [30, 1, 1, 1e8, 5, 1e5, 0]


@pytest.mark.parametrize(
    "flag1, p, a",
    [(0, (0, 1), (1, 1)), (1, (0, 1), (1, 1)), (2, (0, 1), (0, 10)),
     (3, (1, 1), (1, 1)), (4, (1, 1), (0, 10)), (5, (1, 1), (1, 1))],
)  # fmt: skip
def test_bounds_of_every_growth_model(flag1, p, a):
    LB, UB, _, z0 = sw.spatialWaveSearchSpace(DATA, flag1, 0)
    K = (1, 1) if flag1 == 0 else (4.000004, 177000)
    q = (0, 0) if flag1 == 0 else (0, 5)
    assert (LB[1], UB[1]) == p and (LB[2], UB[2]) == a and (LB[3], UB[3]) == K and (LB[4], UB[4]) == q
    assert np.all(z0 >= LB) and np.all(z0 <= UB)
    assert LB[5:].tolist() == [0, 0] and UB[5:].tolist() == [0, 0]  # least squares: alpha and d fixed
    if flag1 in (3, 5):  # logistic and Gompertz use rRateBounds
        assert (LB[0], UB[0]) == (1e-3, 10)
    elif flag1 == 4:  # Richards: the lower end of the rate interval
        assert (LB[0], UB[0]) == (1e-3, 500)
    else:
        assert LB[0] == 1e-4 and UB[0] == 500
    with pytest.raises(SpatialWaveError) as e:
        sw.getSpatialWaveBounds(9, DATA, [0, 0], [0, 0])
    assert identifier_of(e) == "SpatialWave:InvalidModelFlag"


@pytest.mark.parametrize("method1, lb, ub", [(1, [0, 0], [0, 0]), (2, [0, 0], [0, 0]), (4, [1e-8, 0], [1e5, 0]),
                                             (5, [1e-8, 0.2], [1e5, 100]), (6, [0, 0], [0, 0])])  # fmt: skip
def test_bounds_of_the_error_parameters(method1, lb, ub):
    LB, UB, isLog, _ = sw.spatialWaveSearchSpace(DATA, 1, method1)
    assert LB[5:].tolist() == lb and UB[5:].tolist() == ub
    assert isLog.tolist() == [True, False, False, True, False, ub[0] > 0, False]  # r, K and alpha on a log scale


def test_seed_of_the_search():
    z0 = sw.spatialWaveSearchSpace(DATA, 1, 5)[3]
    assert z0.tolist() == [0.2, 0.9, 1, 177, 0.3, 1, 1]
    assert sw.spatialWaveSearchSpace(DATA, 3, 0)[3].tolist() == [0.2, 1, 1, 177, 0.3, 0, 0]  # projected into the bounds


def test_settings_replace_bounds_and_scales():
    S = sw.spatialWaveFitSettings(dict(rUpperBoundFactor=0, KUB=5e6, pLB=1, pUB=1, qUB=2, logScaleK=False))
    LB, UB, isLog, z0 = sw.spatialWaveSearchSpace(DATA, 1, 0, S)
    assert UB[0] == 300  # 50*max(first two observations) without the peak-based expansion
    assert UB[3] == 5e6 and UB[4] == 2
    assert LB[1] == UB[1] == z0[1] == 1
    assert not isLog[3] and isLog[0]
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveSearchSpace(DATA, 1, 0, sw.spatialWaveFitSettings(dict(rUB=1e-6)))
    assert identifier_of(e) == "SpatialWave:ReversedBounds"


def test_search_space_checks_its_inputs():
    for args, identifier in (
        (([], 1, 0), "SpatialWave:InvalidData"),
        (([1.0, np.nan], 1, 0), "SpatialWave:InvalidData"),
        ((DATA, 9, 0), "SpatialWave:InvalidModelFlag"),
        ((DATA, 1, 7), "SpatialWave:InvalidMethod"),
    ):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWaveSearchSpace(*args)
        assert identifier_of(e) == identifier


# ---- unit map -------------------------------------------------------------------


def _map(method1=3):
    LB, UB, isLog, z0 = sw.spatialWaveSearchSpace(DATA, 1, method1)
    return sw.spatialWaveUnitMap("make", dict(z0=z0, LB=LB, UB=UB, isLog=isLog))


def test_unit_map_round_trip_and_fixed_entries():
    m = _map()
    assert m.free.tolist() == [0, 1, 3, 4, 5] and m.nFree == 5 and m.nz == 7  # a and d are fixed
    z = np.array([2.0, 0.6, 1.0, 5000.0, 0.7, 0.3, 0.0])
    u = sw.spatialWaveUnitMap("toU", z, m)
    assert u.shape == (1, 5) and np.all((u >= 0) & (u <= 1))
    assert np.allclose(sw.spatialWaveUnitMap("toZ", u[0], m), z, rtol=1e-12)
    # log coordinates: the middle of the box is the geometric mean of the bounds
    middle = sw.spatialWaveUnitMap("toZ", np.full(5, 0.5), m)
    assert middle[0] == pytest.approx(np.sqrt(1e-4 * 500)) and middle[3] == pytest.approx(np.sqrt(4.000004 * 177000))
    assert middle[1] == pytest.approx(0.5) and middle[4] == pytest.approx(2.5)  # linear coordinates
    assert middle[2] == 1 and middle[6] == 0  # fixed entries keep the value of the seed
    # points outside the box are clipped
    corner = sw.spatialWaveUnitMap("toZ", np.full(5, 7.0), m)
    assert np.allclose(corner[m.free], m.UB[m.free]) and np.all(corner <= m.UB)
    several = sw.spatialWaveUnitMap("toU", np.vstack([z, m.LB, m.UB]), m)
    assert several.shape == (3, 5) and np.all(several[1] == 0) and np.all(several[2] == 1)


def test_unit_map_errors():
    m = _map()
    cases = [
        (("make", dict(z0=np.ones(7), LB=np.zeros(6), UB=np.ones(7), isLog=np.zeros(7))), "SpatialWave:ParameterDimensionMismatch"),
        (("make", dict(z0=np.ones(7), LB=np.ones(7) * 2, UB=np.ones(7), isLog=np.zeros(7))), "SpatialWave:ReversedBounds"),
        (("toU", np.ones(6), m), "SpatialWave:ParameterDimensionMismatch"),
        (("toZ", np.ones(4), m), "SpatialWave:ParameterDimensionMismatch"),
        (("other", np.ones(5), m), "SpatialWave:UnitMapAction"),
    ]
    for args, identifier in cases:
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWaveUnitMap(*args)
        assert identifier_of(e) == identifier


# ---- start points ---------------------------------------------------------------


def test_start_points_cover_the_box_and_end_with_the_seed():
    m = _map()
    sw.rng(3)
    starts = sw.spatialWaveStartPoints(m, 40, 2)
    assert starts.shape == (43, 7) and np.array_equal(starts[-1], m.z0)
    assert np.all(starts >= m.LB) and np.all(starts <= m.UB)
    assert np.all(starts[:, 2] == 1) and np.all(starts[:, 6] == 0)  # fixed parameters
    # Latin hypercube in unit coordinates: one point in each of the 40 strata of every free coordinate
    U = sw.spatialWaveUnitMap("toU", starts[:40], m)
    for j in range(m.nFree):
        assert sorted(np.floor(U[:, j] * 40).astype(int).tolist()) == list(range(40))
    # r is sampled log-uniformly: about half of the points below the geometric mean of its bounds
    assert np.sum(starts[:40, 0] < np.sqrt(1e-4 * 500)) == 20
    sw.rng(3)
    assert np.array_equal(sw.spatialWaveStartPoints(m, 40, 2), starts)


def test_start_points_special_cases():
    m = _map(0)
    assert np.array_equal(sw.spatialWaveStartPoints(m, 0, 0), m.z0.reshape(1, -1))  # the seed alone
    seed = np.array([3.0, 0.5, 1, 900.0, 1.0, 0, 0])
    starts = sw.spatialWaveStartPoints(m, 0, 3, seed)
    assert starts.shape == (4, 7) and np.array_equal(starts[-1], seed)
    assert np.all(np.abs(np.log10(starts[:3, 0] / 3.0)) < 0.6)  # jittered copies stay near the seed
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveStartPoints(m, 2, 0, np.ones(5))
    assert identifier_of(e) == "SpatialWave:InvalidSeed"


def test_lhsdesign_is_a_latin_hypercube():
    X = sw.lhsdesign(25, 3, np.random.default_rng(0))
    assert X.shape == (25, 3) and np.all((X > 0) & (X < 1))
    for j in range(3):
        assert sorted(np.floor(X[:, j] * 25).astype(int).tolist()) == list(range(25))


# ---- onset thresholds -----------------------------------------------------------


def test_threshold_grid_of_a_small_series():
    counts = np.array([3, 3, 5, 11, 18, 37, 43, 70, 61, 53, 39, 34, 40, 46, 45, 39, 43, 33, 20, 20], dtype=float)
    coarse = sw.spatialWaveThresholdGrid(counts, 1, 3, 0)
    C = np.cumsum(counts)
    assert coarse.size == 20 and coarse[0] == 0
    assert np.allclose(coarse[1:], np.linspace(C[0], C[-1], 20)[:-1])
    fine = sw.spatialWaveThresholdGrid(counts, 1, 3, 6)
    added = np.setdiff1d(fine, coarse)
    assert added.size == 6 and np.all((added > coarse[1]) & (added < coarse[2]))
    assert np.allclose(np.diff(np.log(added)), np.log(coarse[2] / coarse[1]) / 7)  # even on a log scale
    assert np.all(np.diff(fine) > 0)
    assert np.array_equal(sw.spatialWaveThresholdGrid(counts, 1, 3), coarse)  # no low points by default


def test_thresholds_met_by_a_seed_are_the_same_model_as_zero():
    y = np.array([0.5, 0.2, 0.1, 3.0, 6.0, 9.0])
    grid = sw.spatialWaveThresholdGrid(y, 1, 0.5, 0)
    assert grid[0] == 0 and np.all(grid[1:] > 0.5)  # the point at C(1) = 0.5 <= min(I0, 1) is dropped
    assert sw.spatialWaveThresholdGrid(np.array([1.0, 1.0, 1.0, 1.0]), 1, 1.0, 4).tolist() == [0, 2, 3]


def test_threshold_grid_of_the_quick_start(covid_series):
    grid = sw.spatialWaveThresholdGrid(covid_series, 7, covid_series[0], 6)
    assert grid.size == 81 and grid[0] == 0 and np.all(np.diff(grid) > 0)
    smoothed = np.cumsum(sw.movmean(covid_series, 7))
    regular = np.linspace(smoothed[0], smoothed[-1], 75)
    assert grid[1] == pytest.approx(regular[0]) and grid[-1] == pytest.approx(regular[-2])
    # the thresholds of the ranked models in the README figures of the MATLAB toolbox
    assert np.min(np.abs(grid - 18397.1632)) < 5e-5  # the first step of the regular grid
    assert np.min(np.abs(grid - 220.6997)) < 5e-5  # one of the six low points
    assert np.sum((grid > regular[0]) & (grid < regular[1])) == 6


# ---- r bounds by kernel (rBoundsByKernel, rRateBounds; revision SW-11) --------


def test_large_first_count_still_allows_slow_growth():
    y = np.array([21160.0, 17916.0, 25000.0, 40000.0])
    count_ub = max(50 * 21160.0, 10 * 40000.0)
    for flag1 in (3, 5):
        LB, UB, isLog, z0 = sw.spatialWaveSearchSpace(y, flag1, 0)
        assert (LB[0], UB[0]) == (1e-3, 10) and isLog[0] and LB[0] <= z0[0] <= UB[0]
    LB, UB, _, _ = sw.spatialWaveSearchSpace(y, 4, 0)  # Richards: lower end only
    assert (LB[0], UB[0]) == (1e-3, count_ub)
    for flag1 in (0, 1, 2):
        for settings in (None, dict(pLB=1, pUB=1)):
            LB, UB, _, _ = sw.spatialWaveSearchSpace(y, flag1, 0, settings)
            assert (LB[0], UB[0]) == (1e-4, count_ub)


@pytest.mark.parametrize("flag1", range(6))
def test_legacy_bounds_reproduce_the_previous_search_on_feasible_data(flag1):
    opts = dict(legacyBounds=True, rUpperBoundFactor=0)
    LB, UB, _, _ = sw.spatialWaveSearchSpace(DATA, flag1, 0, opts)
    rates = [(0.025, 30)] * 3 + [(1e-3, 10), (1e-3, 30), (1e-4, 1e3)]
    assert (LB[0], UB[0]) == rates[flag1]
    assert (LB[3], UB[3]) == ((1, 1) if flag1 == 0 else (20, 1e8))


@pytest.mark.parametrize("legacy", [False, True])
def test_capacity_must_exceed_the_initial_state_even_with_overrides(legacy):
    settings = dict(legacyBounds=legacy, KLB=0)
    lb, ub, _, seed = sw.spatialWaveSearchSpace([60, 4, 1], 1, 0, settings)
    assert lb[3] == 60.00006 and lb[3] <= seed[3] <= ub[3]
    assert ub[3] == (1e8 if legacy else 65000)
    # Three synchronous components can share the first count of 60.
    lb, _, _, _ = sw.spatialWaveSearchSpace([60, 4, 1], 1, 0, settings, initialSeed=20)
    assert lb[3] == 20.00002
    with pytest.raises(SpatialWaveError) as exc:
        sw.spatialWaveSearchSpace([60, 4, 1], 1, 0, dict(settings, KUB=60))
    assert identifier_of(exc) == "SpatialWave:KBounds"
    # The GGM ignores capacity overrides and keeps its unused placeholder.
    lb, ub, _, _ = sw.spatialWaveSearchSpace([60, 4, 1], 0, 0, dict(settings, KUB=0))
    assert lb[3] == ub[3] == 1


def test_capacity_and_rate_limits_at_extreme_scales():
    lb, ub, _, _ = sw.spatialWaveSearchSpace([0.25, 0.5], 1, 0)
    assert lb[3] == 0.250001 and ub[3] == 1000
    assert sw.spatialWaveSearchSpace([1, 2e6], 3, 0)[1][3] == 1e9
    assert sw.spatialWaveSearchSpace([0, 0], 1, 0)[1][0] == 10
    for seed in (-1, np.inf, np.nan, [1, 2]):
        with pytest.raises(SpatialWaveError) as exc:
            sw.spatialWaveSearchSpace(DATA, 1, 0, initialSeed=seed)
        assert identifier_of(exc) == "SpatialWave:InvalidI0"


def test_rate_bounds_settings():
    y = np.array([21160.0, 17916.0, 25000.0, 40000.0])
    S = sw.spatialWaveFitSettings(dict(rBoundsByKernel=False))
    for flag1 in (3, 4, 5):
        LB, UB, _, _ = sw.spatialWaveSearchSpace(y, flag1, 0, S)
        assert (LB[0], UB[0]) == (np.mean(y[:2]) / 200, 50 * 21160.0)
    LB, UB, _, _ = sw.spatialWaveSearchSpace(y, 3, 0, sw.spatialWaveFitSettings(dict(rRateBounds=[1e-4, 20])))
    assert (LB[0], UB[0]) == (1e-4, 20)
    LB, UB, _, _ = sw.spatialWaveSearchSpace(y, 3, 0, sw.spatialWaveFitSettings(dict(rLB=0.05, rUB=2)))
    assert (LB[0], UB[0]) == (0.05, 2)  # rLB and rUB take precedence
    for bad in (dict(rRateBounds=[0, 1]), dict(rRateBounds=[2, 1]), dict(rRateBounds=[1]),
                dict(rRateBounds=[1e-3, np.inf]), dict(rBoundsByKernel=2), dict(legacyBounds=2)):  # fmt: skip
        with pytest.raises(SpatialWaveError):
            sw.spatialWaveFitSettings(bad)


def test_fit_saved_before_rate_bounds_is_out_of_date():
    saved = dict(fitRevision=sw.spatialWaveFitRevision(), fitSettings=dict(sw.spatialWaveFitSettings()))
    del saved["fitSettings"]["rBoundsByKernel"], saved["fitSettings"]["rRateBounds"]
    same, why = sw.spatialWaveFitSignature(saved)
    assert not same and why == ["setting rBoundsByKernel was false, now true"]
    assert sw.spatialWaveFitSignature(saved, dict(rBoundsByKernel=False))[0]
