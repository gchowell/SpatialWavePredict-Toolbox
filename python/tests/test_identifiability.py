"""Identifiability report: PII, bound hits, Monte Carlo error, verdicts, trade-offs, files."""

import math

import numpy as np
import pytest
from conftest import identifier_of

import spatialwavepredict as sw
from spatialwavepredict import SpatialWaveError

LB = np.array([1e-3, 0, 1, 20, 0, 1, 1.0])
UB = np.array([500, 1, 1, 1e8, 5, 1, 1.0])


def refits(M=200):
    k = np.arange(1, M + 1.0)
    ridge = np.linspace(-1, 1, M)
    return np.column_stack([
        0.3 * np.exp(0.02 * np.sin(7 * k)), 0.9 + 0.005 * np.cos(11 * k), np.ones(M), 1e4 * 10.0**ridge,
        1.5 + 1.4 * ridge, np.ones(M), np.ones(M),
    ])  # fmt: skip


def test_pii_definitions():
    PII, rangeFrac, scale, PIIbox, ratio = sw.spatialWavePII([10, 0.2, 5, 0], [1000, 0.5, 5, 3], [1, 0, 5, 0], [1e4, 1, 5, 4])
    assert PII[0] == pytest.approx(2) and PIIbox[0] == pytest.approx(4) and ratio[0] == pytest.approx(0.5)
    assert scale.tolist() == [1, 0, 1, 0]  # log scale where the lower bound is positive
    assert rangeFrac[1] == pytest.approx(0.3) and ratio[1] == pytest.approx(0.3) and math.isnan(PIIbox[1])
    assert math.isnan(rangeFrac[2]) and math.isnan(ratio[2])  # a fixed parameter
    assert math.isnan(PII[3]) and ratio[3] == pytest.approx(0.75)  # CI_LB <= 0: no PII, the range fraction counts
    # the scale can be chosen
    _, _, scale, _, ratio = sw.spatialWavePII([10, 0.2], [1000, 0.5], [1, 0], [1e4, 1], [0, np.nan])
    assert scale.tolist() == [0, 0] and ratio[0] == pytest.approx(990 / 9999)
    for args, identifier in (
        (([1, 2], [3], [0, 0], [5, 5]), "SpatialWave:PIISize"),
        (([1], [3], [0], [5], [2]), "SpatialWave:PIIScale"),
    ):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWavePII(*args)
        assert identifier_of(e) == identifier


def test_bound_hit_fractions():
    P = np.array([[1.0, 5.0, 2.0], [1.0005, 9.999, 2.0], [3.0, 10.0, 2.0], [np.nan, 7.0, 2.0]])
    fracLB, fracUB, hitLB, hitUB = sw.spatialWaveBoundHitFractions(P, [1, 0, 2], [5, 10, 2])
    assert fracLB[0] == pytest.approx(2 / 3) and fracUB[0] == 0  # NaN rows are left out
    assert fracLB[1] == 0 and fracUB[1] == pytest.approx(0.5)  # within 0.1% of the bound
    assert math.isnan(fracLB[2]) and math.isnan(fracUB[2])  # a fixed column
    assert hitLB[:, 0].tolist() == [True, True, False, False]
    # a lower bound of exactly 0 must be hit exactly
    assert sw.spatialWaveBoundHitFractions(np.array([[0.0], [1e-9]]), [0], [1])[0][0] == 0.5
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveBoundHitFractions(P, [1, 0], [5, 10])
    assert identifier_of(e) == "SpatialWave:BoundHitSizeMismatch"


def test_quantile_mcse_reference_values_of_the_matlab_self_check():
    seLow, seHigh, sePII = sw.spatialWaveQuantileMCSE(np.arange(1, 51.0).reshape(-1, 1), 20)
    assert seLow[0] == pytest.approx(1.4078609194167768, abs=1e-9)
    assert seHigh[0] == pytest.approx(1.1323589722809915, abs=1e-9)
    assert sePII[0] == pytest.approx(0.25366590555870855, abs=1e-9)


def test_quantile_mcse_is_repeatable_and_does_not_touch_the_stream():
    sw.rng(9)
    before = sw.get_rng().bit_generator.state["state"]["pos"]
    P = refits(120)
    a = sw.spatialWaveQuantileMCSE(P)
    b = sw.spatialWaveQuantileMCSE(P)
    assert all(np.array_equal(u, v, equal_nan=True) for u, v in zip(a, b))
    assert sw.get_rng().bit_generator.state["state"]["pos"] == before
    assert np.isnan(a[0][2]) and np.isnan(a[2][5])  # columns without spread
    assert a[0][3] > 0 and a[2][3] > 0
    assert all(np.all(np.isnan(v)) for v in sw.spatialWaveQuantileMCSE(P[:1]))  # one refit: nothing to resample
    # more refits, smaller Monte Carlo error of the same distribution
    rs = np.random.default_rng(1)
    small = sw.spatialWaveQuantileMCSE(rs.lognormal(0, 1, (60, 1)))[2][0]
    large = sw.spatialWaveQuantileMCSE(rs.lognormal(0, 1, (2000, 1)))[2][0]
    assert large < small / 2


def test_identifiability_report_and_verdicts():
    P = refits()
    settings = dict(PIIscale=None, notIdentifiedRatio=0.5, weaklyIdentifiedPII=1, tradeoffCorrelation=0.9)
    pii = sw.spatialWaveIdentifiability(P, LB, UB, np.median(P, axis=0), settings)
    assert pii.name == ["r", "p", "a", "K", "q"] and pii.column.tolist() == [0, 1, 2, 3, 4]  # alpha and d are fixed
    assert pii.verdict == ["identified", "identified", "fixed", "weakly identified", "not identified"]
    assert pii.nFree == 4 and pii.nIdentified == 2 and pii.M == 200 and pii.B2 == 500
    assert pii.PII[3] == pytest.approx(1.9, abs=0.02) and pii.PII_ratio[4] == pytest.approx(0.532, abs=0.005)
    assert pii.CI_LB[3] == pytest.approx(sw.quantile(P[:, 3], 0.025)) and pii.median[3] == pytest.approx(np.median(P[:, 3]))
    assert pii.fixed.tolist() == [False, False, True, False, False]
    # K and q move together over the refits
    assert pii.tradeoffs == ["K-q (+1.00)"] and pii.tradeoffPairs.tolist() == [[4, 5, pytest.approx(1.0)]]
    assert pii.correlation[3, 4] == pytest.approx(1) and abs(pii.correlation[0, 3]) < 0.5
    assert np.all(np.isnan(pii.correlation[2, :])) and np.allclose(np.diag(pii.correlation)[[0, 1, 3, 4]], 1)
    # other limits, other verdicts
    lenient = sw.spatialWaveIdentifiability(P, LB, UB, None, dict(settings, notIdentifiedRatio=np.inf, weaklyIdentifiedPII=np.inf))
    assert lenient.verdict == ["identified", "identified", "fixed", "identified", "identified"]
    assert np.all(np.isnan(lenient.estimate))
    strict = sw.spatialWaveIdentifiability(P, LB, UB, None, dict(settings, notIdentifiedRatio=0.25))
    assert strict.verdict[3] == "not identified"
    # the headline scale of K as a share of its range: the interval is a tiny part of 20 to 1e8
    ranged = sw.spatialWaveIdentifiability(P, LB, UB, None, dict(settings, PIIscale=[np.nan, np.nan, np.nan, 0, np.nan, np.nan, np.nan]))
    assert ranged.PII_scale[3] == 0 and ranged.verdict[3] == "identified"


def test_refits_at_a_bound_and_estimated_error_parameters():
    P = refits()
    P[:30, 1] = 1.0  # p at its upper bound in 15% of the refits
    P[:, 5] = np.linspace(0.5, 0.6, 200)
    lb, ub = LB.copy(), UB.copy()
    lb[5], ub[5] = 1e-8, 1e5  # alpha estimated (a negative-binomial method)
    pii = sw.spatialWaveIdentifiability(P, lb, ub, P[0], dict(notIdentifiedRatio=0.5, weaklyIdentifiedPII=1, tradeoffCorrelation=0.9))
    assert pii.name == ["r", "p", "a", "K", "q", "alpha"] and pii.column.tolist() == [0, 1, 2, 3, 4, 5]
    assert pii.verdict[1] == "at a bound" and pii.fracUB[1] == pytest.approx(0.15)
    assert pii.verdict[5] == "identified"
    few = sw.spatialWaveIdentifiability(P[:8], lb, ub, P[0], dict(tradeoffCorrelation=0.9))
    assert np.all(np.isnan(few.correlation)) and few.tradeoffs == []  # fewer than 10 refits: no correlations
    for args, identifier in (
        ((P[:, :6], lb, ub), "SpatialWave:ParameterDimensionMismatch"),
        ((P, lb, ub, np.ones(5)), "SpatialWave:ParameterDimensionMismatch"),
        ((P, lb, ub, None, dict(PIIscale=[1, 0])), "SpatialWave:PIIScale"),
    ):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWaveIdentifiability(*args)
        assert identifier_of(e) == identifier


def test_report_of_a_saved_fit_needs_its_search_bounds():
    P = refits()
    P0 = np.median(P, axis=0)
    assert sw.spatialWaveSavedIdentifiability(P, P0, dict(nActive=1)) is None
    assert sw.spatialWaveSavedIdentifiability(P, P0, None) is None
    assert sw.spatialWaveSavedIdentifiability(P[:, :6], P0, dict(searchLB=LB, searchUB=UB)) is None
    saved = sw.spatialWaveSavedIdentifiability(P, P0, dict(searchLB=LB, searchUB=UB), dict(notIdentifiedRatio=0.25))
    assert saved.verdict[3] == "not identified" and saved.notIdentifiedRatio == 0.25  # the settings in force now


def test_print_and_write_pii(tmp_path, capsys):
    P = refits()
    pii = sw.spatialWaveIdentifiability(P, LB, UB, np.median(P, axis=0), dict(tradeoffCorrelation=0.9))
    sw.spatialWavePrintPII(pii, "Report")
    text = capsys.readouterr().out
    assert "Report (200 bootstrap refits):" in text and "weakly identified" in text and "  fixed" in text
    assert "Identified: 2 of 4 estimated parameter(s)" in text and "K-q (+1.00)" in text
    assert "NaN" in text and "nan" not in text  # numbers as MATLAB prints them
    sw.spatialWavePrintPII(sw.spatialWaveIdentifiability(P[:8], LB, UB), None)
    text = capsys.readouterr().out
    assert "Only 8 refits" in text and "need at least 10 refits" in text

    one = tmp_path / "one.csv"
    sw.spatialWaveWritePII(str(one), pii)
    lines = one.read_text().splitlines()
    assert lines[0].startswith("parameter,estimate,median,CI_LB,CI_UB,PII,PII_rangeFrac,PII_scale,PII_box,PII_ratio,")
    assert lines[0].endswith("bound_LB,bound_UB,fixed,verdict,most_correlated_with,rank_correlation")
    assert len(lines) == 6 and lines[4].startswith("K,") and lines[4].endswith(",0,weakly identified,q,1")
    assert lines[3].startswith("a,1,1,1,1,0,NaN,") and lines[3].endswith(",1,fixed,,NaN")
    both = tmp_path / "both.csv"
    sw.spatialWaveWritePII(str(both), [pii, pii], [1, 2])
    lines = both.read_text().splitlines()
    assert lines[0].startswith("ranked_model,parameter,") and len(lines) == 11
    assert lines[1].startswith("1,r,") and lines[6].startswith("2,r,")
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveWritePII(str(both), [pii, pii], [1])
    assert identifier_of(e) == "SpatialWave:PIIRanks"
