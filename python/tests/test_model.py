"""The spatial wave model: kernels, sizes, initial state, incidence, event-driven simulation."""

import math

import numpy as np
import pytest
from conftest import identifier_of
from reference_simulator import reference_simulation

import spatialwavepredict as sw
from spatialwavepredict import SpatialWaveError

T = np.arange(0, 91, dtype=float)

# ---- growth kernels ---------------------------------------------------------


def test_kernels_have_the_six_expressions():
    x, r, p, a, K = 37.0, 0.4, 0.8, 1.7, 500.0
    expected = {
        0: r * x**p,
        1: r * x**p * (1 - x / K),
        2: r * x**p * (1 - (x / K) ** a),
        3: r * x * (1 - x / K),
        4: r * x * (1 - (x / K) ** a),
        5: r * x * math.log(K / x),
    }
    for flag1, value in expected.items():
        dx = sw.modifiedLogisticGrowthPatch(0, [x], r, p, a, [K], flag1, [1])
        assert dx[0] == pytest.approx(value, rel=1e-14)


def test_kernel_shares_r_p_a_and_uses_one_size_per_sub_epidemic():
    Ks = [1000.0, 500.0, 250.0]
    dx = sw.modifiedLogisticGrowthPatch(0, [100.0, 100.0, 100.0], 0.3, 0.9, 1, Ks, 1, [1, 1, 0])
    assert dx[0] == pytest.approx(0.3 * 100**0.9 * 0.9) and dx[1] == pytest.approx(0.3 * 100**0.9 * 0.8)
    assert dx[2] == 0  # a dormant sub-epidemic does not grow
    # a dormant growth expression is not evaluated: NaN in its size does no harm
    dx = sw.modifiedLogisticGrowthPatch(0, [5.0, 1.0], 0.3, 0.9, 1, [100.0, np.nan], 1, [1, 0])
    assert dx[0] > 0 and dx[1] == 0
    assert sw.modifiedLogisticGrowthPatch(0, [5.0, 1.0], 0.3, 0.9, 1, [100.0, 50.0], 1, [0, 0]).tolist() == [0, 0]


def test_kernel_interface_and_flag():
    with pytest.raises(SpatialWaveError) as e:  # the earlier interface, with npatches and onset_thr
        sw.modifiedLogisticGrowthPatch(0, [1.0], [0.1], [1], [1], [10], 1, 0, 1, [1])
    assert identifier_of(e) == "SpatialWave:KernelInterface"
    with pytest.raises(SpatialWaveError) as e:
        sw.modifiedLogisticGrowthPatch(0, [1.0], 0.1, 1, 1, [10], 7, [1])
    assert identifier_of(e) == "SpatialWave:InvalidModelFlag"


# ---- initial state, incidence, sizes ------------------------------------------


def test_initial_state():
    IC, active0 = sw.spatialWaveInitialState(12, 3, 0)
    assert IC.tolist() == [12, 1, 1] and active0.tolist() == [True, False, False]
    IC, active0 = sw.spatialWaveInitialState(12, 3, 1)
    assert IC.tolist() == [4, 4, 4] and active0.tolist() == [True, True, True]


@pytest.mark.parametrize(
    "args, identifier",
    [
        ((-1, 2, 0), "SpatialWave:InvalidI0"),
        ((np.inf, 2, 0), "SpatialWave:InvalidI0"),
        ((1, 0, 0), "SpatialWave:InvalidPatchCount"),
        ((1, 2.5, 0), "SpatialWave:InvalidPatchCount"),
        ((1, 2, 2), "SpatialWave:InvalidOnsetMode"),
    ],
)
def test_initial_state_checks_its_inputs(args, identifier):
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveInitialState(*args)
    assert identifier_of(e) == identifier


def test_incidence_removes_the_seeds_of_later_sub_epidemics_once():
    x = np.array([[5.0, 1.0, 1.0], [9.0, 1.0, 1.0], [15.0, 4.0, 1.0]])
    totinc, patchIncidence = sw.spatialWaveIncidence(x, 0)
    assert patchIncidence.tolist() == [[5, 0, 0], [4, 0, 0], [6, 3, 0]]
    assert totinc.tolist() == [5, 4, 9]
    totinc, patchIncidence = sw.spatialWaveIncidence(x, 1)  # all start together: nothing to remove
    assert patchIncidence[0].tolist() == [5, 1, 1] and totinc[0] == 7
    for bad, identifier in ((np.zeros((0, 2)), "SpatialWave:InvalidTrajectory"), ("abc", "SpatialWave:InvalidTrajectory")):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWaveIncidence(bad, 0)
        assert identifier_of(e) == identifier
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveIncidence(x, 3)
    assert identifier_of(e) == "SpatialWave:InvalidOnsetMode"


def test_tiny_plateau_dips_cannot_create_rebound_cases():
    x = np.array([[5, 1], [10, 3], [10 - 5e-8, 3], [10, 4], [12, 7]])
    total, patch = sw.spatialWaveIncidence(x, 0)
    assert patch.tolist() == [[5, 0], [5, 2], [0, 0], [0, 1], [2, 3]]
    assert total.tolist() == [5, 7, 0, 1, 5]
    # At very small states, the absolute tolerance still applies.
    tiny = sw.spatialWaveIncidence([1e-6, 1e-6 - 5e-11, 1e-6], 1)[0]
    assert tiny.tolist() == [1e-6, 0, 0]


@pytest.mark.parametrize("states", [
    [1, np.nan], [1, np.inf], [1, 2 + 1j], [-1, 2], [[1, 0.5], [2, 1]],
    [10, 10 - 6e-8, 10 - 12e-8],  # each step small, total decline excessive
    [[1e9, 1], [1e9 + 1, 1 - 1e-6]],  # small patch falls while total rises
])
def test_bad_patch_trajectories_are_rejected(states):
    with pytest.raises(SpatialWaveError) as exc:
        sw.spatialWaveIncidence(states, 0)
    assert identifier_of(exc) == "SpatialWave:InvalidTrajectory"


def test_sizes_decline_exponentially_or_as_a_power_law():
    assert np.allclose(sw.spatialWaveSizes(1000, 0.5, 4, 1), 1000 * np.exp(-0.5 * np.arange(4)))
    assert np.allclose(sw.spatialWaveSizes(1000, 0.5, 4, 2), 1000 * np.arange(1, 5) ** -0.5)
    assert sw.spatialWaveSizes(1000, 0, 3, 1).tolist() == [1000, 1000, 1000]
    for args, identifier in (
        ((1000, 0.5, 0, 1), "SpatialWave:InvalidPatchCount"),
        ((np.nan, 0.5, 2, 1), "SpatialWave:InvalidGrowthParameters"),
        ((1000, 0.5, 2, 3), "SpatialWave:InvalidDeclineFamily"),
    ):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWaveSizes(*args)
        assert identifier_of(e) == identifier


def test_sizes_of_the_whole_wave():
    # exponential decline: K_j > C_thr for j < 1 + log(K0/C_thr)/q
    Ks, Ktot, n = sw.getsubepidemicsizesFinite(1000, 400, 0.3, 1)
    assert n == 5 and np.allclose(Ks, 1000 * np.exp(-0.3 * np.arange(5))) and Ktot == pytest.approx(Ks.sum())
    assert Ks[3] > 400 > Ks[4]  # the 4th can reach the threshold and starts the 5th, which cannot
    # power law: K_j > C_thr for j < (K0/C_thr)^(1/q)
    Ks, Ktot, n = sw.getsubepidemicsizesFinite(1000, 400, 0.5, 2)
    assert n == 7 and np.allclose(Ks, 1000 * np.arange(1, 8) ** -0.5) and Ks[5] > 400 > Ks[6]
    # a limit on the count
    Ks, Ktot, n = sw.getsubepidemicsizesFinite(1000, 400, 0.3, 1, 3)
    assert n == 3 and Ks.size == 3
    # a threshold above the first size: one sub-epidemic
    assert sw.getsubepidemicsizesFinite(1000, 1500, 0.3, 1)[2] == 1
    # no decline or a threshold met by a seed: the wave has no end
    Ks, Ktot, n = sw.getsubepidemicsizesFinite(1000, 400, 0, 1)
    assert Ks.size == 0 and math.isinf(Ktot) and math.isinf(n)
    assert sw.getsubepidemicsizesFinite(1000, 0.5, 0.3, 2, 14)[2] == 14
    assert sw.getsubepidemicsizesFinite(1000, 1000, 0, 1, 14)[2] == 1  # approached, never reached


def test_very_long_waves_are_summed_without_listing_the_sizes():
    # geometric series
    Ks, Ktot, n = sw.getsubepidemicsizesFinite(1e9, 2, 1e-5, 1)
    assert Ks.size == 0 and n > 1e6
    assert Ktot == pytest.approx(1e9 * (1 - math.exp(-1e-5 * n)) / (1 - math.exp(-1e-5)), rel=1e-12)
    # power law: 25^10 sub-epidemics for K0/C_thr = 25 and q = 0.1
    Ks, Ktot, n = sw.getsubepidemicsizesFinite(2500, 100, 0.1, 2)
    assert Ks.size == 0 and n == 25**10
    assert Ktot == pytest.approx(2500 * n**0.9 / 0.9, rel=1e-3)  # leading term of the sum


@pytest.mark.parametrize(
    "args, identifier",
    [
        ((1000, 400, 0.3, 1, 0), "SpatialWave:InvalidPatchCount"),
        ((1000, 400, 0.3, 1, 2.5), "SpatialWave:InvalidPatchCount"),
        ((0, 400, 0.3, 1), "SpatialWave:InvalidGrowthParameters"),
        ((1000, 400, -0.1, 1), "SpatialWave:InvalidGrowthParameters"),
        ((1000, -1, 0.3, 1), "SpatialWave:InvalidGrowthParameters"),
        ((1000, 400, 0.3, 3), "SpatialWave:InvalidDeclineFamily"),
    ],
)
def test_sizes_of_the_wave_check_their_inputs(args, identifier):
    with pytest.raises(SpatialWaveError) as e:
        sw.getsubepidemicsizesFinite(*args)
    assert identifier_of(e) == identifier


def test_patch_cap_is_the_number_the_model_was_fitted_with():
    assert sw.spatialWavePatchCap(4, 18397.2, 0, 6) == 6  # a wave candidate: the configured number
    assert sw.spatialWavePatchCap(1, 55175.5, 0, 6) == 6  # threshold not reached yet: still a wave
    assert sw.spatialWavePatchCap(1, 0, 0, 6) == 1  # the single sub-epidemic candidate
    assert sw.spatialWavePatchCap(3, 0, 1, 6) == 3  # fixed onsets: the fitted number
    assert sw.spatialWavePatchCap(8, 10, 0, 6) == 8
    for args in ((0, 0, 0, 6), (2, 0, 0, 0), (1.5, 0, 0, 6)):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWavePatchCap(*args)
        assert identifier_of(e) == "SpatialWave:InvalidPatchCount"


def test_small_definitions():
    assert sw.spatialWaveForecastExtraPatches() == 10
    o = sw.spatialWaveOdeOptions()
    assert o.RelTol == 1e-8 and o.AbsTol == 1e-10
    value, isterminal, direction = sw.spatialWaveActivationEvent(3.0, [450.0, 20.0, 1.0], 400.0, 1)
    assert value == 50 and isterminal == 1 and direction == 1
    assert sw.spatialWaveActivationEvent(3.0, [450.0, 20.0, 1.0], 400.0, 2)[0] == -380


# ---- simulation against closed forms ---------------------------------------------


def test_single_sub_epidemics_equal_their_closed_forms():
    I0, r, K = 5.0, 0.25, 1000.0
    x = sw.simulateSpatialWave(T, I0, 1, 0, 0, 3, 1, r, 1, 1, K, 0.3)[1][:, 0]  # logistic
    assert np.max(np.abs(x - K / (1 + (K / I0 - 1) * np.exp(-r * T))) / x) < 1e-6
    a = 0.6
    x = sw.simulateSpatialWave(T, I0, 1, 0, 0, 4, 1, r, 1, a, K, 0.3)[1][:, 0]  # Richards
    exact = K / (1 + ((K / I0) ** a - 1) * np.exp(-r * a * T)) ** (1 / a)
    assert np.max(np.abs(x - exact) / exact) < 1e-6
    x = sw.simulateSpatialWave(T, I0, 1, 0, 0, 5, 1, 0.1, 1, 1, K, 0.3)[1][:, 0]  # Gompertz
    exact = K * np.exp(math.log(I0 / K) * np.exp(-0.1 * T))
    assert np.max(np.abs(x - exact) / exact) < 1e-6
    p = 0.7
    t20 = np.arange(0, 21.0)
    x = sw.simulateSpatialWave(t20, I0, 1, 0, 0, 0, 1, 0.5, p, 1, 1, 0)[1][:, 0]  # GGM
    exact = (I0 ** (1 - p) + 0.5 * (1 - p) * t20) ** (1 / (1 - p))
    assert np.max(np.abs(x - exact) / exact) < 1e-6


def test_activation_time_of_a_logistic_wave_equals_its_closed_form():
    I0, r, K, thr, q = 5.0, 0.25, 1000.0, 400.0, 0.3
    _, x, totinc, patchIncidence, act = sw.simulateSpatialWave(np.arange(0, 61.0), I0, 3, 0, thr, 3, 1, r, 1, 1, K, q)
    first = math.log((K / I0 - 1) / (K / thr - 1)) / r
    assert act.time[0] == 0 and act.time[1] == pytest.approx(first, abs=1e-6)
    # the second sub-epidemic starts from one case and has size K*exp(-q)
    K2 = K * math.exp(-q)
    second = first + math.log((K2 - 1) / (K2 / thr - 1)) / r
    assert act.time[2] == pytest.approx(second, abs=1e-5)
    assert act.predecessorCount[1] == pytest.approx(thr) and np.isnan(act.predecessorCount[0])
    later = np.arange(0, 61.0) > first
    exact2 = K2 / (1 + (K2 - 1) * np.exp(-r * (np.arange(0, 61.0)[later] - first)))
    assert np.max(np.abs(x[later, 1] - exact2) / exact2) < 1e-6
    assert np.all(x[~later, 1] == 1)  # a seed of one case until it starts
    assert act.nActiveAt.tolist() == [float(np.sum(act.time <= t)) for t in np.arange(0, 61.0)]


# ---- simulation against the literal event-driven loop of the MATLAB file ----------

CASES = [
    # I0, n, onset_fixed, C_thr, flag1, family, r, p, a, K, q, extension
    (5, 6, 0, 300, 1, 1, 0.5, 0.85, 1, 2000, 0.3, None),
    (5, 6, 0, 300, 1, 2, 0.5, 0.85, 1, 2000, 0.6, None),
    (5, 3, 0, 300, 1, 1, 0.5, 0.85, 1, 2000, 0.1, dict(extraPatches=10, unlockTime=60)),
    (5, 2, 0, 300, 1, 1, 0.5, 0.85, 1, 2000, 0.1, dict(extraPatches=10, unlockTime=60.5)),
    (5, 6, 0, 0, 1, 1, 0.5, 0.85, 1, 2000, 0.3, dict(extraPatches=10, unlockTime=60)),
    (5, 6, 0, 0.5, 2, 1, 0.5, 0.85, 1.5, 2000, 0.3, None),
    (0.4, 4, 0, 0.8, 1, 1, 0.5, 0.85, 1, 2000, 0.3, None),
    (5, 6, 1, 300, 1, 1, 0.5, 0.85, 1, 2000, 0.3, None),
    (5, 6, 0, 3000, 1, 1, 0.5, 0.85, 1, 2000, 0.3, dict(extraPatches=10, unlockTime=60)),
    (5, 6, 0, 300, 3, 2, 0.3, 1, 1, 2000, 0.5, None),
    (5, 6, 0, 300, 4, 1, 0.3, 1, 0.7, 2000, 0.2, dict(extraPatches=3, unlockTime=50)),
    (5, 6, 0, 300, 5, 1, 0.1, 1, 1, 2000, 0.2, None),
    (5, 6, 0, 0.5, 0, 1, 0.5, 0.6, 1, 1, 0, None),
    (5, 4, 0, 300, 2, 1, 0.5, 0.9, 1.6, 2000, 0.0, dict(extraPatches=10, unlockTime=70)),
    (5, 6, 0, 5, 1, 1, 0.5, 0.85, 1, 2000, 0.3, None),
    (5, 3, 0, 300, 1, 1, 0.5, 0.85, 1, 2000, 0.1, dict(extraPatches=4, unlockTime=-5)),
    (5, 3, 0, 300, 1, 1, 0.5, 0.85, 1, 2000, 0.1, dict(extraPatches=4, unlockTime=500)),
]


@pytest.mark.parametrize("case", CASES)
def test_simulation_equals_the_event_driven_reference(case):
    I0, n, onset_fixed, thr, flag1, family, r, p, a, K, q, extension = case
    grid = np.arange(0, 101.0)
    _, x, totinc, patchIncidence, act = sw.simulateSpatialWave(
        grid, I0, n, onset_fixed, thr, flag1, family, r, p, a, K, q, None, extension
    )
    xr, ar = reference_simulation(grid, I0, n, onset_fixed, thr, flag1, family, r, p, a, K, q, extension)
    assert x.shape == xr.shape
    assert np.max(np.abs(x - xr) / np.maximum(1, np.abs(xr))) < 5e-6
    assert act.nActive == ar["nActive"] and act.active.tolist() == ar["active"].tolist()
    assert act.nActiveAt.tolist() == ar["nActiveAt"].tolist()
    assert act.extraPatches == ar["extraPatches"] and act.immediateAtUnlock == ar["immediateAtUnlock"]
    assert act.nSegments == ar["nSegments"]
    assert np.array_equal(np.isnan(act.time), np.isnan(ar["time"]))
    started = ~np.isnan(ar["time"])
    assert np.allclose(act.time[started], ar["time"][started], atol=1e-5)
    counted = ~np.isnan(ar["predecessorCount"])
    assert np.array_equal(np.isnan(act.predecessorCount), ~counted)
    assert np.allclose(act.predecessorCount[counted], ar["predecessorCount"][counted], rtol=1e-6)
    assert np.allclose(patchIncidence.sum(axis=1), totinc)


# ---- rules of the activation ---------------------------------------------------


def test_unit_grid_and_fine_grid_give_the_same_states():
    args = (5, 4, 0, 400, 1, 1, 0.3, 0.9, 1, 1000, 0.3)
    xUnit, actUnit = [sw.simulateSpatialWave(T, *args)[k] for k in (1, 4)]
    xFine, actFine = [sw.simulateSpatialWave(np.arange(0, 9001) / 100.0, *args)[k] for k in (1, 4)]
    assert np.max(np.abs(xUnit - xFine[::100])) / np.max(xUnit) < 1e-6
    assert actUnit.nActive == 3 and actFine.nActive == 3
    # the reference values written into the self-check of the MATLAB toolbox
    assert actFine.time[1] == pytest.approx(24.364377, abs=1e-4)
    assert actFine.time[2] == pytest.approx(56.068874, abs=1e-4)
    assert np.allclose(actUnit.time[:3], actFine.time[:3], atol=1e-5) and np.isnan(actUnit.time[3])


def test_incidence_conventions_of_a_wave():
    _, x, totinc, patchIncidence, _ = sw.simulateSpatialWave(T, 5, 4, 0, 400, 1, 1, 0.3, 0.9, 1, 1000, 0.3)
    assert totinc[0] == pytest.approx(5)  # the first incidence is the first observation
    assert np.all(x[:, 3] == 1) and np.all(patchIncidence[:, 3] == 0)  # never started: its seed, no cases
    assert np.sum(totinc) == pytest.approx(np.sum(x[-1, :]) - 3)  # cumulative cases without the three seeds


def test_a_threshold_met_by_the_seeds_starts_every_sub_epidemic_at_once():
    _, x, _, _, act = sw.simulateSpatialWave(T, 5, 4, 0, 0, 1, 1, 0.3, 0.9, 1, 1000, 0.3)
    assert act.nActive == 4 and act.time.tolist() == [0, 0, 0, 0] and act.nSegments == 1
    assert x[0].tolist() == [5, 1, 1, 1] and act.predecessorCount[1:].tolist() == [5, 1, 1]
    assert sw.simulateSpatialWave(T, 5, 4, 0, 1, 1, 1, 0.3, 0.9, 1, 1000, 0.3)[4].time.tolist() == [0, 0, 0, 0]
    # a first observation below a threshold that the seeds meet: all start when the first one gets there
    act = sw.simulateSpatialWave(T, 0.4, 4, 0, 0.8, 1, 1, 0.5, 0.85, 1, 2000, 0.3)[4]
    assert act.time[0] == 0 and act.time[1] > 0 and np.all(act.time[1:] == act.time[1])


def test_a_wave_stops_when_a_sub_epidemic_cannot_reach_the_threshold():
    assert sw.simulateSpatialWave(T, 5, 4, 0, 1500, 1, 1, 0.3, 0.9, 1, 1000, 0.3)[4].nActive == 1  # C_thr > K
    assert sw.simulateSpatialWave(np.arange(0, 21.0), 5, 3, 0, 20, 0, 1, 0.3, 0.6, 1, 1, 0)[4].nActive == 2  # GGM crosses once within the observation window
    # sizes 1000, 549, 301: the third cannot reach 400, so there is no fourth
    act = sw.simulateSpatialWave(np.arange(0, 400.0), 5, 6, 0, 400, 3, 1, 0.6, 1, 1, 1000, 0.6)[4]
    assert act.nActive == 3
    # the reported wave is the wave the dynamics produce
    Ks, Ktot, n = sw.getsubepidemicsizesFinite(1000, 400, 0.3, 1, 14)
    _, x, _, _, act = sw.simulateSpatialWave(np.arange(0, 1501, 5.0), 5, 14, 0, 400, 3, 1, 0.6, 1, 1, 1000, 0.3)
    assert act.nActive == n == 5 and np.sum(x[-1, :n]) == pytest.approx(Ktot, rel=1e-6)


@pytest.mark.parametrize("flag", [1, 2, 3, 4, 5])
def test_active_capacity_must_exceed_the_seed(flag):
    for capacity in (4.5, 5.0):
        with pytest.raises(SpatialWaveError) as exc:
            sw.simulateSpatialWave([0, 1], 5, 1, 0, 0, flag, 1, 0.3, 1, 1, capacity, 0)
        assert identifier_of(exc) == "SpatialWave:InvalidTrajectory"
    # In synchronous mode I0 is split across patches, and every size is checked.
    valid = sw.simulateSpatialWave([0, 1], 6, 2, 1, 0, flag, 1, 0.3, 1, 1, 4, 0)
    assert valid[4].nActive == 2 and valid[2][0] == 6
    with pytest.raises(SpatialWaveError) as exc:
        sw.simulateSpatialWave([0, 1], 6, 2, 1, 0, flag, 1, 0.3, 1, 1, 4, 1)
    assert identifier_of(exc) == "SpatialWave:InvalidTrajectory"


def test_dormant_capacity_is_checked_only_when_activated():
    # K2 = 10 exp(-3) < 1. The first logistic reaches 5 at log(4)/0.5.
    args = (2, 2, 0, 5, 3, 1, 0.5, 1, 1, 10, 3)
    short = sw.simulateSpatialWave([0, 1, 2], *args)
    assert short[4].nActive == 1 and np.all(short[3][:, 1] == 0)
    with pytest.raises(SpatialWaveError) as exc:
        sw.simulateSpatialWave([0, 1, 2, 3], *args)
    assert identifier_of(exc) == "SpatialWave:InvalidTrajectory"
    # The GGM has no capacity constraint, including at a later onset.
    unbounded = sw.simulateSpatialWave([0, 1, 2, 3], 2, 2, 0, 5, 0, 1, 0.5, 1, 1, 1, 0)
    assert unbounded[4].nActive == 2


def test_invalid_capacity_at_forecast_unlock():
    # K1, K2, K3 = 20, 4, 0.8. Patch 2 reaches the threshold before unlock.
    args = (3, 2, 0, 2, 3, 1, 0.5, 1, 1, 20, math.log(5))
    extension = dict(extraPatches=1, unlockTime=5)
    assert sw.simulateSpatialWave(np.arange(5), *args, extension=extension)[4].nActive == 2
    with pytest.raises(SpatialWaveError) as exc:
        sw.simulateSpatialWave(np.arange(7), *args, extension=extension)
    assert identifier_of(exc) == "SpatialWave:InvalidTrajectory"


def test_synchronous_start():
    _, x, totinc, _, act = sw.simulateSpatialWave(np.arange(0, 31.0), 6, 3, 1, 0, 1, 2, 0.3, 0.9, 1, 1000, 0.7)
    assert np.allclose(x[0], 2) and totinc[0] == pytest.approx(6)
    assert act.nActive == 3 and act.time.tolist() == [0, 0, 0] and act.nSegments == 1
    Ks = sw.spatialWaveSizes(1000, 0.7, 3, 2)
    assert np.all(x[-1] < Ks) and x[-1, 0] > x[-1, 1] > x[-1, 2]


def test_forecast_extension_keeps_the_fitted_curve_and_unlocks_further_sub_epidemics():
    fit = (5, 2, 0, 200, 1, 1, 0.3, 0.9, 1, 1000, 0.1)
    xFit = sw.simulateSpatialWave(np.arange(0, 61.0), *fit)[1]
    extension = dict(extraPatches=10, unlockTime=60)
    _, xForecast, _, _, act = sw.simulateSpatialWave(np.arange(0, 151.0), *fit, None, extension)
    assert xForecast.shape[1] == 12 and act.extraPatches == 10
    assert np.max(np.abs(xForecast[:61, :2] - xFit)) / np.max(xFit) < 1e-9
    assert np.all(xForecast[:61, 2:] == 1)  # dormant until the unlock time
    assert act.immediateAtUnlock and act.time[2] == 60  # the fitted limit was binding
    assert act.predecessorCount[2] == pytest.approx(xForecast[60, 1], rel=1e-6)
    assert act.nActive > 3 and np.all(np.diff(act.time[: act.nActive]) > 0)
    # without the extension the wave stays with its two sub-epidemics
    assert sw.simulateSpatialWave(np.arange(0, 151.0), *fit)[4].nActive == 2
    # a limit that was not binding: the next one starts at its crossing, after the unlock time
    late = sw.simulateSpatialWave(np.arange(0, 151.0), 5, 2, 0, 700, 1, 1, 0.3, 0.9, 1, 1000, 0.1, None, extension)[4]
    assert not late.immediateAtUnlock and late.time[2] > 60


@pytest.mark.parametrize(
    "fit",
    [(5, 3, 1, 200, 1, 1, 0.3, 0.9, 1, 1000, 0.1),  # all start together
     (5, 1, 0, 200, 1, 1, 0.3, 0.9, 1, 1000, 0.1),  # a single sub-epidemic model
     (5, 3, 0, 1, 1, 1, 0.3, 0.9, 1, 1000, 0.1),  # every sub-epidemic starts at once
     (5, 3, 0, 5000, 1, 1, 0.3, 0.9, 1, 1000, 0.1)],  # no wave possible
)  # fmt: skip
def test_extension_is_not_applied_where_it_has_no_meaning(fit):
    extension = dict(extraPatches=10, unlockTime=30)
    _, x, _, _, act = sw.simulateSpatialWave(np.arange(0, 61.0), *fit, None, extension)
    assert act.extraPatches == 0 and x.shape[1] == fit[1] and not act.immediateAtUnlock
    assert np.array_equal(x, sw.simulateSpatialWave(np.arange(0, 61.0), *fit)[1])


# Generalized Richards, r C^p (1 - (C/K)^a): the exponent a is on C/K (revision SW-13), as in GrowthPredict


@pytest.mark.parametrize("a", [0.5, 1.7])
def test_generalized_richards_saturates_at_K(a):
    # the curve rises to K and stays there; with the exponent on C/K nothing is complex for a fractional a
    _, x, totinc, _, _ = sw.simulateSpatialWave(np.arange(0, 400.0), 5, 1, 0, 0, 2, 1, 0.9, 0.95, a, 300, 0.3)
    assert np.all(np.isfinite(x)) and np.all(np.diff(x[:, 0]) >= 0) and x[:, 0].max() <= 300 * (1 + 1e-6)
    assert x[-1, 0] == pytest.approx(300, rel=1e-6) and np.all(totinc >= 0)
    np.testing.assert_allclose(np.cumsum(totinc), x[:, 0], rtol=1e-12)


@pytest.mark.parametrize("npatches, thr", [(1, 0), (3, 400)])
@pytest.mark.parametrize("a", [0.4, 1.0, 2.5])
def test_generalized_richards_reduces_to_richards_at_p_1(a, npatches, thr):
    grm = sw.simulateSpatialWave(T, 5, npatches, 0, thr, 2, 1, 0.3, 1.0, a, 2000, 0.4)
    rich = sw.simulateSpatialWave(T, 5, npatches, 0, thr, 4, 1, 0.3, 1.0, a, 2000, 0.4)
    assert np.allclose(grm[1], rich[1], rtol=1e-8, atol=1e-8) and np.allclose(grm[2], rich[2], rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("npatches, thr", [(1, 0), (3, 400)])
@pytest.mark.parametrize("p", [0.6, 0.85, 1.0])
def test_generalized_richards_reduces_to_generalized_logistic_at_a_1(p, npatches, thr):
    grm = sw.simulateSpatialWave(T, 5, npatches, 0, thr, 2, 1, 0.6, p, 1.0, 2000, 0.4)
    glm = sw.simulateSpatialWave(T, 5, npatches, 0, thr, 1, 1, 0.6, p, 1.0, 2000, 0.4)
    assert np.allclose(grm[1], glm[1], rtol=1e-8, atol=1e-8) and np.allclose(grm[2], glm[2], rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("r, p, a, K", [(0.9, 0.9, 0.5, 300.0), (0.7, 0.8, 1.7, 4000.0), (1.2, 0.65, 4.0, 900.0)])
def test_generalized_richards_matches_an_independent_solution(r, p, a, K):
    from scipy.integrate import solve_ivp

    t = np.arange(0, 121.0)
    x = sw.simulateSpatialWave(t, 5, 1, 0, 0, 2, 1, r, p, a, K, 0.3)[1][:, 0]
    ref = solve_ivp(lambda _, c: r * c**p * (1 - (c / K) ** a), (0, 120), [5.0], t_eval=t, method="Radau",
                    rtol=1e-11, atol=1e-11).y[0]  # fmt: skip
    assert np.allclose(x, ref, rtol=2e-6, atol=1e-6)


# ---- input checks ------------------------------------------------------------------

GOOD = dict(timevect=T, I0=5, npatches=3, onset_fixed=0, onset_thr=400, flag1=1, typedecline1=1, r=0.3, p=0.9, a=1,
            K=1000, q=0.3)  # fmt: skip


@pytest.mark.parametrize(
    "change, identifier",
    [
        (dict(timevect=[0, 1, 1, 2]), "SpatialWave:InvalidTimeGrid"),
        (dict(timevect=[]), "SpatialWave:InvalidTimeGrid"),
        (dict(timevect=[0, np.nan]), "SpatialWave:InvalidTimeGrid"),
        (dict(onset_thr=-1), "SpatialWave:InvalidThreshold"),
        (dict(onset_thr=np.inf), "SpatialWave:InvalidThreshold"),
        (dict(flag1=6), "SpatialWave:InvalidModelFlag"),
        (dict(flag1=1.5), "SpatialWave:InvalidModelFlag"),
        (dict(r=np.nan), "SpatialWave:InvalidGrowthParameters"),
        (dict(K=np.inf), "SpatialWave:InvalidGrowthParameters"),
        (dict(q=[0.1, 0.2]), "SpatialWave:InvalidGrowthParameters"),
        (dict(I0=-2), "SpatialWave:InvalidI0"),
        (dict(npatches=0), "SpatialWave:InvalidPatchCount"),
        (dict(onset_fixed=2), "SpatialWave:InvalidOnsetMode"),
        (dict(typedecline1=3), "SpatialWave:InvalidDeclineFamily"),
        (dict(odeOptions="fast"), "SpatialWave:InvalidOdeOptions"),
        (dict(odeOptions=dict(Events=lambda t, x: 0)), "SpatialWave:ReservedEventsOption"),
        (dict(extension=5), "SpatialWave:InvalidExtension"),
        (dict(extension=dict(unlockTime=3)), "SpatialWave:InvalidExtension"),
        (dict(extension=dict(extraPatches=-1)), "SpatialWave:InvalidExtension"),
        (dict(extension=dict(extraPatches=2.5)), "SpatialWave:InvalidExtension"),
        (dict(extension=dict(extraPatches=2, unlockTime=np.nan)), "SpatialWave:InvalidExtension"),
    ],
)
def test_simulation_checks_its_inputs(change, identifier):
    with pytest.raises(SpatialWaveError) as e:
        sw.simulateSpatialWave(**dict(GOOD, **change))
    assert identifier_of(e) == identifier


def test_a_curve_that_cannot_be_integrated_is_an_error_of_the_toolbox():
    # finite-time blow-up of the generalized-growth model with p > 1
    with pytest.raises(SpatialWaveError) as e:
        sw.simulateSpatialWave(np.arange(0, 400.0), 5, 1, 0, 0, 0, 1, 5.0, 3.0, 1, 1, 0)
    assert identifier_of(e) in ("SpatialWave:IncompleteIntegration", "SpatialWave:InvalidTrajectory")


def test_looser_tolerances_are_used_when_given():
    tight = sw.simulateSpatialWave(T, 5, 2, 0, 400, 1, 1, 0.3, 0.9, 1, 1000, 0.3)[1]
    loose = sw.simulateSpatialWave(T, 5, 2, 0, 400, 1, 1, 0.3, 0.9, 1, 1000, 0.3, dict(RelTol=1e-3, AbsTol=1e-3))[1]
    difference = np.max(np.abs(tight - loose) / tight)
    assert 1e-9 < difference < 1e-2
