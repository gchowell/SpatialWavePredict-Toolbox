"""AICc, the number of parameters, and the error structures."""

import math

import numpy as np
import pytest
from conftest import identifier_of
from scipy import special, stats

import spatialwavepredict as sw
from spatialwavepredict import SpatialWaveError, SpatialWaveWarning

# ---- number of parameters and AICc --------------------------------------------


@pytest.mark.parametrize("flag1, growth", [(0, 2), (1, 3), (2, 4), (3, 2), (4, 3), (5, 2)])
def test_growth_parameters_are_counted_once(flag1, growth):
    # The growth parameters are shared by all sub-epidemics of a wave.
    assert sw.get_nparams(1, 1, 1, flag1, 1, 0) == growth
    assert sw.get_nparams(1, 1, 6, flag1, 1, 1) == growth + (flag1 != 0)  # q for capacity-limited kernels
    assert sw.get_nparams(1, 1, 6, flag1, 1, 0) == growth + (flag1 != 0) + 1  # q, when applicable, and C_thr
    assert sw.get_nparams(1, 1, 2, flag1, 1, 0) == sw.get_nparams(1, 1, 9, flag1, 1, 0)
    assert sw.get_nparams(1, 1, 1, flag1, 0, 0) == growth + 1  # initial value estimated


@pytest.mark.parametrize("method1, dist1, extra", [(0, 0, 1), (0, 1, 1), (0, 2, 1), (1, 1, 0), (2, 0, 0), (3, 3, 1),
                                                   (4, 4, 1), (5, 5, 2), (6, 6, 1)])  # fmt: skip
def test_parameters_of_the_error_structure(method1, dist1, extra):
    assert sw.get_nparams(method1, dist1, 6, 1, 1, 0) == 5 + extra


@pytest.mark.parametrize("flag1", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("npatches, onset_fixed", [(1, 0), (4, 0), (4, 1)])
def test_least_squares_counts_the_variance_whatever_dist1_is(flag1, npatches, onset_fixed):
    # dist1 only selects the noise of the bootstrap; the fit and its AICc are the same.
    counts = [sw.get_nparams(0, dist1, npatches, flag1, 1, onset_fixed) for dist1 in (0, 1, 2)]
    assert counts[0] == counts[1] == counts[2]
    assert counts[0] == sw.get_nparams(1, 1, npatches, flag1, 1, onset_fixed) + 1  # Poisson + the variance
    results = [sw.getAICc(0, dist1, npatches, flag1, 1, 1234.5, 60, onset_fixed) for dist1 in (0, 1, 2)]
    assert results[0] == results[1] == results[2]
    k = counts[0]
    assert results[0][0] == pytest.approx(
        59 * math.log(1234.5 / 59) + 59 * math.log(2 * math.pi) + 59 + 2 * k + 2 * k * (k + 1) / (59 - k - 1)
    )


# ---- AICc: -2 log L of the points after the first one, plus the penalty -------------
# Every expected value comes from scipy.stats, not from the formulas of the package.

Y = np.array([12.0, 15, 22, 31, 47, 60, 84, 95, 120, 133, 140, 151, 149, 160, 138, 122, 101, 90, 71, 55])  # counts
F = Y * (1 + 0.12 * np.sin(np.arange(Y.size)))  # a fitted curve; F[0] = Y[0], as for every fit of the toolbox
G = Y * (1 + 0.08 * np.cos(1.7 * np.arange(Y.size)) - 0.08)  # another candidate, also with G[0] = Y[0]
N, NEFF, K1 = Y.size, Y.size - 1, 3  # one GLM sub-epidemic: r, p, K


def penalty(k, nEff):
    return 2 * k + 2 * k * (k + 1) / (nEff - k - 1)


def negbin_logpmf(y, mu, alpha, d, method1):
    variance = {3: mu + alpha * mu, 4: mu + alpha * mu**2, 5: mu + alpha * mu**d}[method1]
    r = mu**2 / (variance - mu)
    return stats.nbinom.logpmf(y, r, r / (r + mu))


def test_the_first_fitted_value_is_the_first_observation_for_every_parameter_vector():
    # The premise of nEff = n - 1: the first point cannot tell two parameter vectors apart.
    t = np.arange(30.0)
    for npatches, onset_fixed, onset_thr in ((1, 0, 0.0), (3, 0, 60.0), (5, 0, 25.0), (3, 1, 0.0)):
        for I0 in (1.0, 7.0, 40.0):
            for scale in (0.6, 1.0, 1.7):
                for weekday in (None, 0.5 + np.arange(30.0) % 7 / 6):
                    z = [0.4 * scale, 0.9, 1.0, 500.0 * scale, 0.3, 1.0, 1.0]
                    context = sw.Struct(timevect=t, ydata=np.ones(30), I0=I0, npatches=npatches,
                                        onset_fixed=onset_fixed, onset_thr=onset_thr, flag1=1, typedecline1=1,
                                        method1=0, odeOptions=sw.spatialWaveOdeOptions(), weekdayFactor=weekday)  # fmt: skip
                    _, detail = sw.spatialWaveObjective(z, context)
                    first = I0 if weekday is None else I0 * weekday[0]
                    assert detail.success and detail.curve[0] == pytest.approx(first, rel=1e-12)


def test_least_squares_aicc_is_the_complete_gaussian_likelihood():
    fval = float(np.sum((Y - F) ** 2))
    adjust, info = sw.spatialWaveAICcAdjustment(0, Y, F[0])
    assert adjust == 0 and info.firstPointTerm == 0 and info.logFactorialTerm == 0 and info.nInformative == NEFF
    AICc, part1, part2, k, nEff = sw.getAICc(0, 0, 1, 1, 1, fval, N, 0, adjust)
    assert (k, nEff) == (K1 + 1, NEFF)  # the variance is a parameter; the first point is not counted
    sd = math.sqrt(fval / NEFF)  # maximum-likelihood standard deviation of the 19 informative residuals
    assert part1 == pytest.approx(-2 * stats.norm.logpdf(Y[1:], F[1:], sd).sum(), rel=1e-12)
    assert part2 == pytest.approx(penalty(k, NEFF)) and AICc == pytest.approx(part1 + part2)
    # the same value without the fifth input of the adjustment: nothing to take out
    assert sw.getAICc(0, 0, 1, 1, 1, fval, N, 0)[0] == AICc


@pytest.mark.parametrize("method1", [0, 6])
def test_a_moving_average_does_not_start_at_the_first_observation(method1):
    # Least squares and absolute deviations are fitted to the moving average; the curve still
    # starts at the first observation, so the first residual is a constant that is not zero.
    target = sw.movmean(Y, 7)
    assert target[0] != Y[0]
    residual = target - F
    fval = float(np.sum(residual**2)) if method1 == 0 else float(np.sum(np.abs(residual)))
    adjust, info = sw.spatialWaveAICcAdjustment(method1, target, F[0])
    first = (target[0] - Y[0]) ** 2 if method1 == 0 else abs(target[0] - Y[0])
    assert info.firstPointTerm == pytest.approx(first) and adjust == pytest.approx(-first) and first > 0
    part1 = sw.getAICc(method1, method1, 1, 1, 1, fval, N, 0, adjust)[1]
    if method1 == 0:
        sd = math.sqrt(np.sum(residual[1:] ** 2) / NEFF)
        expected = -2 * stats.norm.logpdf(target[1:], F[1:], sd).sum()
    else:
        scale = np.sum(np.abs(residual[1:])) / NEFF  # maximum-likelihood scale of the Laplace distribution
        expected = -2 * stats.laplace.logpdf(target[1:], F[1:], scale).sum()
    assert part1 == pytest.approx(expected, rel=1e-12)


def test_absolute_deviations_aicc_is_the_complete_laplace_likelihood():
    fval = float(np.sum(np.abs(Y - F)))
    adjust, _ = sw.spatialWaveAICcAdjustment(6, Y, F[0])
    AICc, part1, part2, k, nEff = sw.getAICc(6, 6, 1, 1, 1, fval, N, 0, adjust)
    assert adjust == 0 and (k, nEff) == (K1 + 1, NEFF)
    assert part1 == pytest.approx(-2 * stats.laplace.logpdf(Y[1:], F[1:], fval / NEFF).sum(), rel=1e-12)
    assert part2 == pytest.approx(penalty(k, NEFF))  # the penalty alone: 2*nEff is part of -2 log L


def test_poisson_aicc_is_the_complete_poisson_likelihood():
    fval = float(-np.sum(Y * np.log(F) - F))  # what the objective returns: no sum(log(y!))
    adjust, info = sw.spatialWaveAICcAdjustment(1, Y, F[0])
    assert info.logFactorialTerm == pytest.approx(special.gammaln(Y[1:] + 1).sum())
    assert info.firstPointTerm == pytest.approx(F[0] - Y[0] * math.log(F[0]))
    AICc, part1, part2, k, nEff = sw.getAICc(1, 1, 1, 1, 1, fval, N, 0, adjust)
    assert (k, nEff) == (K1, NEFF)
    assert part1 == pytest.approx(-2 * stats.poisson.logpmf(Y[1:], F[1:]).sum(), rel=1e-12)
    assert part1 > 0 and AICc == pytest.approx(part1 + penalty(K1, NEFF))


@pytest.mark.parametrize("method1, extra", [(3, 1), (4, 1), (5, 2)])
def test_negative_binomial_aicc_is_the_complete_likelihood(method1, extra):
    alpha, d = 0.7, 1.4
    fval = sw.spatialWaveNegativeBinomialNLL(Y[1:], F[1:], alpha, d, method1)
    adjust, info = sw.spatialWaveAICcAdjustment(method1, Y, F[0], alpha, d)
    assert info.firstPointTerm == 0
    all_rows = sw.spatialWaveNegativeBinomialNLL(Y, F, alpha, d, method1)
    legacy, _ = sw.spatialWaveAICcAdjustment(method1, Y, F[0], alpha, d, conditionNB=False)
    assert all_rows + legacy == pytest.approx(fval + adjust)
    AICc, part1, part2, k, nEff = sw.getAICc(method1, method1, 1, 1, 1, fval, N, 0, adjust)
    assert (k, nEff) == (K1 + extra, NEFF)
    assert part1 == pytest.approx(-2 * negbin_logpmf(Y[1:], F[1:], alpha, d, method1).sum(), rel=1e-11)
    assert AICc == pytest.approx(part1 + penalty(k, NEFF))


def test_pearson_statistic_leaves_out_the_first_point_too():
    # Method 2 is not a likelihood; its "AICc" is twice the statistic of the informative points.
    target = sw.movmean(Y, 7)
    fval = float(np.sum((target - F) ** 2 / F))
    adjust, info = sw.spatialWaveAICcAdjustment(2, target, F[0])
    assert info.logFactorialTerm == 0 and info.firstPointTerm == pytest.approx((target[0] - F[0]) ** 2 / F[0])
    AICc, part1, part2, k, nEff = sw.getAICc(2, 0, 1, 1, 1, fval, N, 0, adjust)
    assert part1 == pytest.approx(2 * np.sum((target[1:] - F[1:]) ** 2 / F[1:])) and (k, nEff) == (K1, NEFF)


def test_the_data_term_does_not_change_the_comparison_of_two_candidates():
    # It is the same for every candidate of a run, so the difference is that of the objectives.
    fvalF = float(-np.sum(Y * np.log(F) - F))
    fvalG = float(-np.sum(Y * np.log(G) - G))
    adjust = sw.spatialWaveAICcAdjustment(1, Y, Y[0])[0]
    difference = (
        sw.getAICc(1, 1, 1, 1, 1, fvalF, N, 0, adjust)[0] - sw.getAICc(1, 1, 1, 1, 1, fvalG, N, 0, adjust)[0]
    )
    assert difference == pytest.approx(2 * (fvalF - fvalG), rel=1e-10)
    # the complete Gaussian likelihood differs from the earlier n*log(SSE) by a constant as well,
    # apart from the sample size: nEff*log(SSE_F/SSE_G) instead of n*log(SSE_F/SSE_G)
    sseF, sseG = float(np.sum((Y - F) ** 2)), float(np.sum((Y - G) ** 2))
    difference = sw.getAICc(0, 0, 1, 1, 1, sseF, N, 0)[0] - sw.getAICc(0, 0, 1, 1, 1, sseG, N, 0)[0]
    assert difference == pytest.approx(NEFF * math.log(sseF / sseG), rel=1e-10)


def test_aicc_adjustment_conventions_and_input_checks():
    # The initial zero has exactly zero cost, even with the full count likelihood.
    adjust, info = sw.spatialWaveAICcAdjustment(1, [0.0, 3, 5], 0.0)
    assert info.firstPointTerm == 0 and info.logFactorialTerm == pytest.approx(math.log(6 * 120))
    assert adjust == info.logFactorialTerm
    for method in range(7):
        _, info = sw.spatialWaveAICcAdjustment(method, [0, 3, 5], 0, 0.5, 1.4, conditionNB=False)
        assert info.firstPointTerm == 0
    # the data term uses floor(y), as the optimizer does: log(3!) + log(5!) for 3.9 and 5.2
    assert sw.spatialWaveAICcAdjustment(1, [4.0, 3.9, 5.2], 4.0)[1].logFactorialTerm == pytest.approx(math.log(6 * 120))
    # least squares and absolute deviations have no data term
    assert sw.spatialWaveAICcAdjustment(0, Y, Y[0])[0] == 0 and sw.spatialWaveAICcAdjustment(6, Y, Y[0])[0] == 0
    for bad in (lambda: sw.spatialWaveAICcAdjustment(7, Y, Y[0]), lambda: sw.spatialWaveAICcAdjustment(0, [], 1.0),
                lambda: sw.spatialWaveAICcAdjustment(0, [1.0, np.nan], 1.0), lambda: sw.spatialWaveAICcAdjustment(0, Y, np.inf),
                lambda: sw.spatialWaveAICcAdjustment(3, Y, -1), lambda: sw.spatialWaveAICcAdjustment(1, Y, 0),
                lambda: sw.getAICc(0, 0, 1, 1, 1, 10.0, 20, 0, -11.0)):  # fmt: skip
        with pytest.raises(SpatialWaveError) as e:
            bad()
        assert identifier_of(e) == "SpatialWave:AICcAdjustment"
    # rounding may leave a sum of squares a hair below zero: it is zero, a perfect fit
    assert sw.getAICc(0, 0, 1, 1, 1, 10.0, 20, 0, -10.0 - 1e-12)[0] == -math.inf


def test_aicc_sample_size_and_data_requirement():
    # fixI0 = 1 (every fit of the toolbox): the first point does not count
    assert sw.getAICc(1, 1, 1, 1, 1, 100.0, 30, 0)[4] == 29
    # fixI0 = 0: the initial value is a parameter and every point counts
    AICc, part1, part2, k, nEff = sw.getAICc(1, 1, 1, 1, 0, 100.0, 30, 0)
    assert (k, nEff) == (K1 + 1, 30) and part2 == pytest.approx(penalty(4, 30)) and part1 == 200.0
    # without the adjustment a count likelihood is 2*fval, with the new sample size
    assert sw.getAICc(3, 3, 1, 1, 1, -545989.6316, 75, 0)[:3] == pytest.approx(
        (2 * -545989.6316 + penalty(4, 74), 2 * -545989.6316, penalty(4, 74))
    )


def test_least_squares_data_requirement_is_the_same_for_every_dist1():
    # GLM wave with least squares: 6 parameters. The first point does not count, so 9 points are needed
    # (7 informative points are not more than k + 1 = 7).
    for dist1 in (0, 1, 2):
        assert sw.getAICc(0, dist1, 3, 1, 1, 50.0, 8, 0)[0] == math.inf
        assert math.isfinite(sw.getAICc(0, dist1, 3, 1, 1, 50.0, 8 + 1, 0)[0])


def test_aicc_is_infinite_when_the_data_cannot_support_the_model():
    assert sw.get_nparams(0, 0, 3, 1, 1, 0) == 6
    for n in (8 - 2, 8):
        AICc, part1, part2, k, nEff = sw.getAICc(0, 0, 3, 1, 1, 50.0, n, 0)
        assert AICc == math.inf and math.isnan(part1) and part2 == math.inf and (k, nEff) == (6, n - 1)
    assert math.isfinite(sw.getAICc(0, 0, 3, 1, 1, 50.0, 8 + 1, 0)[0])


def test_quick_start_model_has_six_parameters():
    # GLM wave, least squares with normal errors: r, p, K, q, C_thr and the variance
    assert sw.get_nparams(0, 0, 6, 1, 1, 0) == 6
    assert sw.get_nparams(0, 0, 1, 1, 1, 0) == 4


@pytest.mark.parametrize("method1, given, expected", [(0, 0, 0), (0, 1, 1), (0, 2, 2), (2, 1, 1), (1, 0, 1),
                                                      (3, 0, 3), (4, 0, 4), (5, 1, 5), (6, 0, 6), (6, 6, 6), (6, 1, 1)])  # fmt: skip
def test_error_structure_follows_the_method(method1, given, expected):
    assert sw.spatialWaveErrorStructure(method1, given) == expected


@pytest.mark.parametrize("method1, dist1", [(0, 3), (2, 6), (2, 0), (2, 2), (7, 0), (-1, 0), (0, None)])
def test_error_structure_refuses_pairs_that_cannot_run(method1, dist1):
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveErrorStructure(method1, dist1)
    assert identifier_of(e) == "SpatialWave:InvalidSettings"


# ---- error structures -----------------------------------------------------------

CUM = np.cumsum(np.array([5.0, 20, 60, 150, 300, 420, 380, 200]))
MEAN = np.diff(CUM)
M = 40000


def draws(dist1, factor1=None, d=None, seed=11):
    return sw.AddPoissonError(CUM, M, dist1, factor1, d, rng=np.random.default_rng(seed))


def test_first_row_is_not_perturbed_and_shape():
    c = draws(1)
    assert c.shape == (CUM.size, M) and np.all(c[0] == CUM[0])
    assert sw.AddPoissonError(CUM, 0, 1).shape == (CUM.size, 0)
    assert sw.AddPoissonError([7.0], 3, 3, 0.5).tolist() == [[7.0, 7.0, 7.0]]


@pytest.mark.parametrize(
    "dist1, factor1, d, variance",
    [
        (0, 12.0, None, lambda m: np.full(m.shape, 144.0)),
        (1, None, None, lambda m: m),
        (2, 4.0, None, lambda m: 4.0 * m),
        (3, 2.5, None, lambda m: m + 2.5 * m),
        (4, 0.05, None, lambda m: m + 0.05 * m**2),
        (5, 0.3, 1.5, lambda m: m + 0.3 * m**1.5),
        (6, 9.0, None, lambda m: np.full(m.shape, 2 * 81.0)),
    ],
)
def test_mean_and_variance_of_every_error_structure(dist1, factor1, d, variance):
    c = draws(dist1, factor1, d)[1:]
    expected = variance(MEAN)
    se = np.sqrt(expected / M)
    assert np.all(np.abs(c.mean(axis=1) - MEAN) < 6 * se)
    assert np.allclose(c.var(axis=1, ddof=1), expected, rtol=0.08)
    if dist1 in (1, 2, 3, 4, 5):
        assert np.all(c >= 0) and np.all(c == np.round(c))


def test_zero_mean_and_zero_dispersion():
    flat = np.array([3.0, 3.0, 10.0, 10.0])
    for dist1, factor1 in ((1, None), (2, 3.0), (3, 2.0), (4, 0.1), (5, 0.1)):
        c = sw.AddPoissonError(flat, 50, dist1, factor1, 1.3)
        assert np.all(c[1] == 0) and np.all(c[3] == 0) and np.all(np.isfinite(c))
    # zero overdispersion is the Poisson limit
    for dist1, factor1 in ((2, 1.0), (3, 0.0), (4, 0.0), (5, 0.0)):
        c = sw.AddPoissonError(CUM, 20000, dist1, factor1, 1.3, rng=np.random.default_rng(2))[1:]
        assert np.allclose(c.var(axis=1, ddof=1), MEAN, rtol=0.1)


def test_same_seed_same_curves():
    sw.rng(5)
    a = sw.AddPoissonError(CUM, 7, 3, 1.5)
    sw.rng(5)
    assert np.array_equal(sw.AddPoissonError(CUM, 7, 3, 1.5), a)
    assert not np.array_equal(sw.AddPoissonError(CUM, 7, 3, 1.5), a)


def test_warning_for_underdispersion():
    with pytest.warns(SpatialWaveWarning, match="UnderdispersedFactor"):
        c = sw.AddPoissonError(CUM, 5000, 2, 0.4, rng=np.random.default_rng(1))
    assert np.allclose(c[1:].var(axis=1, ddof=1), MEAN, rtol=0.2)  # Poisson instead


@pytest.mark.parametrize("dist", range(7))
def test_every_error_structure_uses_monotone_cumulative_counts(dist):
    # A material decrease is invalid even if later totals are very large.
    with pytest.raises(SpatialWaveError) as exc:
        sw.AddPoissonError([10, 30, 29, 1e9], 20, dist, 2, 1.4)
    assert identifier_of(exc) == "SpatialWave:InvalidTrajectory"
    # Replaying the same draws must give the result for a flat plateau,
    # including the first increment after the dip.
    noisy = [10, 1000, 1000 - 1e-6, 1000, 1010]
    flat = [10, 1000, 1000, 1000, 1010]
    draws1 = sw.AddPoissonError(noisy, 20, dist, 2, 1.4, rng=np.random.default_rng(17))
    draws2 = sw.AddPoissonError(flat, 20, dist, 2, 1.4, rng=np.random.default_rng(17))
    np.testing.assert_array_equal(draws1, draws2)


@pytest.mark.parametrize(
    "args",
    [([], 1, 1), ([1, np.nan], 1, 1), ([1, 2], -1, 1), ([1, 2], 1.5, 1), ([1, 2], 1, 7), ([1, 2], 1, 3),
     ([1, 2], 1, 3, -0.5), ([1, 2], 1, 0, np.nan), ([1, 2], 1, 5, 0.5, 0), ([1, 2], 1, 3, [1, 2])],
)
def test_error_generator_checks_its_inputs(args):
    with pytest.raises(SpatialWaveError) as e:
        sw.AddPoissonError(*args)
    assert identifier_of(e) == "SpatialWave:ErrorGenerator"


def test_mean_variance_ratio():
    data = np.array([2.0, 4, 6, 8, 10, 12, 14, 16, 18])
    ratios, bins = sw.getMeanVarianceRatio(data, 3, 2)  # moving windows starting at every point
    assert ratios.shape == (6, 3) and bins.tolist() == [1, 2, 3, 4, 5, 6]
    assert ratios[0].tolist() == [1.0, 4.0, 4.0]  # var([2 4 6]) = 4, mean 4
    ratios, bins = sw.getMeanVarianceRatio(data, 3, 1)  # consecutive windows
    assert ratios[:, 1].tolist() == [4.0, 10.0] and bins.tolist() == [2.0, 5.0]
