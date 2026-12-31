"""Negative-binomial likelihood and the fitting objective."""

import math

import numpy as np
import pytest
from conftest import identifier_of
from scipy.special import gammaln
from scipy.stats import nbinom, poisson

import spatialwavepredict as sw
from spatialwavepredict import SpatialWaveError

RNG = np.random.default_rng(7)
Y = RNG.integers(0, 3000, 60).astype(float)
MU = RNG.uniform(0.01, 3000, 60)


def reference_nll(y, mu, alpha, d, method):
    var = {3: mu + alpha * mu, 4: mu + alpha * mu**2, 5: mu + alpha * mu**d}[method]
    p = mu / var
    r = mu * p / (1 - p)
    return -(nbinom.logpmf(y, r, p).sum() + gammaln(y + 1).sum())


@pytest.mark.parametrize(
    "method, alpha, d",
    [(3, 0.5, 1), (3, 30.0, 1), (3, 1e5, 1), (4, 0.02, 1), (4, 50, 1), (5, 0.3, 1.4), (5, 2, 3), (5, 0.4, 0.5)],
)
def test_matches_the_negative_binomial_of_scipy(method, alpha, d):
    value = sw.spatialWaveNegativeBinomialNLL(Y, MU, alpha, d, method)
    assert value == pytest.approx(reference_nll(Y, MU, alpha, d, method), rel=1e-11)


def test_small_dispersion_approaches_the_poisson_limit():
    poissonValue = -(poisson.logpmf(Y, MU).sum() + gammaln(Y + 1).sum())
    assert sw.spatialWaveNegativeBinomialNLL(Y, MU, 0, 1, 3) == pytest.approx(poissonValue, rel=1e-13)
    assert sw.spatialWaveNegativeBinomialNLL(Y, MU, 1e-10, 1, 4) == pytest.approx(poissonValue, rel=1e-6)


def test_row_and_column_inputs_and_large_counts():
    a = sw.spatialWaveNegativeBinomialNLL(Y.reshape(-1, 1), MU.reshape(1, -1), 0.7, 1, 3)
    assert a == sw.spatialWaveNegativeBinomialNLL(Y, MU, 0.7, 1, 3)
    big = sw.spatialWaveNegativeBinomialNLL([1e7, 3e8], [1.1e7, 2.9e8], 1e-3, 1, 3)
    assert math.isfinite(big)


def test_fractional_data_keep_the_floor_product_convention():
    y, mu, alpha = np.array([2.6]), np.array([3.0]), 0.5
    r = mu / alpha
    beta = alpha
    expected = -(gammaln(r + 2) - gammaln(r) + y * np.log(beta / (1 + beta)) - r * np.log(1 + beta))[0]
    assert sw.spatialWaveNegativeBinomialNLL(y, mu, alpha, 1, 3) == pytest.approx(expected, rel=1e-12)
    # at alpha = 0 fractional data have no finite legacy objective
    assert sw.spatialWaveNegativeBinomialNLL(y, mu, 0, 1, 3) == math.inf


@pytest.mark.parametrize(
    "y, mu, alpha, d",
    [([1, 2], [0, 2], 0.5, 1), ([1, -2], [1, 2], 0.5, 1), ([1, 2], [1, np.nan], 0.5, 1), ([1, 2], [1, 2], -0.1, 1),
     ([1, 2], [1, 2], np.inf, 1), ([1, 2], [1, 2], 0.5, np.nan)],
)
def test_invalid_numbers_give_infinity(y, mu, alpha, d):
    assert sw.spatialWaveNegativeBinomialNLL(y, mu, alpha, d, 5) == math.inf


def test_shape_and_method_errors():
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveNegativeBinomialNLL([1, 2, 3], [1, 2], 0.5, 1, 3)
    assert identifier_of(e) == "SpatialWave:NBInputShape"
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveNegativeBinomialNLL([1, 2], [1, 2], 0.5, 1, 2)
    assert identifier_of(e) == "SpatialWave:NBMethod"


# ---- objective ----------------------------------------------------------------

T = np.arange(0, 30, dtype=float)
Z = np.array([0.4, 0.9, 1.0, 2000.0, 0.3, 0.8, 1.2])  # r p a K q alpha d
CURVE = sw.simulateSpatialWave(T, 3, 1, 0, 0, 1, 1, 0.4, 0.9, 1.0, 2000.0, 0.3)[2]
DATA = np.round(CURVE * (1 + 0.2 * np.sin(T)))


def context(method1, ydata=DATA, **changes):
    c = sw.Struct(timevect=T, ydata=ydata, I0=3.0, npatches=1, onset_fixed=0, onset_thr=0.0, flag1=1, typedecline1=1,
                  method1=method1, odeOptions=sw.spatialWaveOdeOptions())  # fmt: skip
    c.update(changes)
    return c


def test_objective_values_of_every_method():
    v, detail = sw.spatialWaveObjective(Z, context(0))
    assert detail.success and v == pytest.approx(np.sum((DATA - CURVE) ** 2), rel=1e-10)
    assert np.allclose(detail.curve, CURVE) and detail.nActive == 1
    v, _ = sw.spatialWaveObjective(Z, context(1))
    assert v == pytest.approx(-np.sum(DATA * np.log(CURVE) - CURVE), rel=1e-10)
    v, _ = sw.spatialWaveObjective(Z, context(2))  # Pearson chi-squared
    assert v == pytest.approx(np.sum((DATA - CURVE) ** 2 / CURVE), rel=1e-10)
    v, _ = sw.spatialWaveObjective(Z, context(6))
    assert v == pytest.approx(np.sum(np.abs(DATA - CURVE)), rel=1e-10)
    for method1 in (3, 4, 5):
        v, _ = sw.spatialWaveObjective(Z, context(method1))
        assert v == pytest.approx(sw.spatialWaveNegativeBinomialNLL(DATA[1:], CURVE[1:], Z[-2], Z[-1], method1), rel=1e-12)


def test_getSpatialWaveObjective_conventions():
    y = np.array([3.0, 0.0, 5.0])
    v, curve = sw.getSpatialWaveObjective(y, [2.0, 0.0, 4.0], 0)
    assert curve.tolist() == [2.0, 0.0, 4.0] and v == 2
    assert sw.getSpatialWaveObjective(y, np.zeros(3), 0)[0] == 34
    assert sw.getSpatialWaveObjective(y, np.zeros(3), 6)[0] == 8
    with pytest.raises(SpatialWaveError) as e:
        sw.getSpatialWaveObjective(y, [1.0, 1.0, 1.0], 9)
    assert identifier_of(e) == "SpatialWave:InvalidMethod"


@pytest.mark.parametrize("method", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("alpha", [0.0, 0.7])
def test_exact_zero_count_contribution(method, alpha):
    args = (method, alpha, 1.4)
    ref = sw.getSpatialWaveObjective([2], [3], *args)[0]
    v, curve = sw.getSpatialWaveObjective([0, 2, 0], [0, 3, 0], *args)
    assert np.isfinite(ref) and v == ref and curve.tolist() == [0, 3, 0]
    assert sw.getSpatialWaveObjective([0], [0], *args)[0] == 0
    assert sw.getSpatialWaveObjective([1], [0], *args)[0] == math.inf
    assert sw.getSpatialWaveObjective([-1], [2], *args)[0] == math.inf


@pytest.mark.parametrize("method", range(7))
def test_plateau_scores_and_penalties_in_the_fitting_objective(method):
    # r=0 holds cumulative incidence at I0, with zero later increments.
    z = [0, 1, 1, 100, 0, 0.5, 1.4]
    y = np.zeros_like(T)
    y[0] = 3
    v, detail = sw.spatialWaveObjective(z, context(method, ydata=y, flag1=3))
    assert detail.success and np.array_equal(detail.curve, y)
    assert v == pytest.approx(3 - 3 * np.log(3) if method == 1 else 0)
    y[-1] = 4
    v, detail = sw.spatialWaveObjective(z, context(method, ydata=y, flag1=3))
    if method in (0, 6):
        assert detail.success and v == (16 if method == 0 else 4)
    else:
        assert not detail.success and v == 1e10
    v, detail = sw.spatialWaveObjective(z, context(method, ydata=np.zeros_like(T), I0=0, flag1=3))
    assert detail.success and v == 0 and np.all(detail.curve == 0)


def test_objective_marks_invalid_vectors_with_the_penalty():
    v, detail = sw.spatialWaveObjective(Z[:-1], context(0))
    assert v == 1e10 and not detail.success and "7 finite real values" in detail.message
    bad = Z.copy()
    bad[0] = np.nan
    assert sw.spatialWaveObjective(bad, context(0))[0] == 1e10
    # A fit with K equal to the starting count cannot be accepted.
    bad = Z.copy()
    bad[3] = 3
    v, detail = sw.spatialWaveObjective(bad, context(0))
    assert v == 1e10 and not detail.success and "InvalidTrajectory" in detail.message
    # a trajectory that cannot be integrated (finite-time blow-up of the GGM with p > 1)
    v, detail = sw.spatialWaveObjective([5.0, 3.0, 1, 1, 0, 0, 0], context(0, flag1=0, timevect=np.arange(0, 400.0),
                                                                           ydata=np.ones(400)))  # fmt: skip
    assert v == 1e10 and not detail.success and detail.message.startswith("SpatialWave:")
    # unknown estimation method
    v, detail = sw.spatialWaveObjective(Z, context(9))
    assert v == 1e10 and "InvalidMethod" in detail.message


def test_objective_rejects_an_identically_zero_trajectory():
    v, detail = sw.spatialWaveObjective([0.0, 1, 1, 100, 0, 0, 0], context(0, I0=0.0))
    assert v == 1e10 and not detail.success and "identically zero" in detail.message


def test_a_valid_poor_fit_is_not_penalized():
    v, detail = sw.spatialWaveObjective(Z, context(0, ydata=DATA * 1e6))
    assert detail.success and v > 1e10


def test_weekday_factor_multiplies_the_curve():
    factor = 1 + 0.3 * np.sin(2 * np.pi * np.arange(T.size) / 7)
    v, detail = sw.spatialWaveObjective(Z, context(0, ydata=CURVE * factor, weekdayFactor=factor))
    assert detail.success and v < 1e-12 * np.sum(CURVE**2)
    assert sw.spatialWaveObjective(Z, context(0, ydata=CURVE * factor, weekdayFactor=None))[0] > 1


def test_legacy_objective_with_keyword_settings():
    settings = dict(flag1=1, method1=0, timevect=T, ydata=DATA, I0=3.0, npatches=1, onset_thr=0.0, typedecline1=1,
                    onset_fixed=0)  # fmt: skip
    assert sw.plotModifiedLogisticGrowthPatchMethods1(Z, **settings) == pytest.approx(
        sw.spatialWaveObjective(Z, context(0))[0], rel=1e-12
    )
    bad = Z.copy()
    bad[3] = np.inf
    assert sw.plotModifiedLogisticGrowthPatchMethods1(bad, **settings) == 1e10
