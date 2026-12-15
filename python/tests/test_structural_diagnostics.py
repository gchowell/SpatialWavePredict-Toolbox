"""Decline support in a calibration window, in parallel with testStructuralDiagnostics.m."""
import csv
import io

import numpy as np
import pytest

import spatialwavepredict as sw


LB = np.array([.001, 1, 1, 20, 0, 0, 0])
UB = np.array([10, 1, 1, 1e8, 2, 0, 0])
P = np.array([.5, 1., 1., 1000., np.log(2), 0., 0.])


@pytest.fixture(scope="module")
def curves():
    return [sw.simulateSpatialWave(np.arange(41), 1, 6, 0, 350, 3, f, *P[:4], q)
            for f, q in [(1, P[4]), (2, 1.)]]


def fit(curves, n, family=1):
    data = curves[family-1][1][:{1: 11, 2: 24, 3: 41}[n], :n].copy()
    params = P.copy()
    if family == 2:
        params[4] = 1.
    return sw.Struct(componentCurves=data, modelSpec=[n, 350, family], patchCap=6, growthModel=3,
                     onsetFixed=0, parameters=params)


def draws(family=1):
    d = np.tile(P, (24, 1))
    d[:, 0] = np.linspace(.48, .52, len(d))
    d[:, 4] = np.linspace(.6, .8, len(d)) / (1 if family == 1 else np.log(2))
    return d


def report(f):
    return sw.spatialWaveIdentifiability(draws(f.modelSpec[2]), LB, UB, f.parameters, B2=30, fitResult=f)


def test_one_wave_disables_spurious_precision_and_correlations(curves):
    f = fit(curves, 1)
    legacy = sw.spatialWaveIdentifiability(draws(), LB, UB, P, B2=30, patchCap=6, flag1=3)
    assert legacy.verdict[4] == 'identified' and legacy.correlation[0, 4] == pytest.approx(1)
    a = report(f)
    assert a.structural.nContributing == 1 and np.isnan(a.structural.rho)
    assert a.structural.qStatus == a.structural.familyStatus == a.verdict[4] == "uninformed"
    assert a.nFree == a.nIdentified == 2 and a.tradeoffPairs.size == 0
    for key in ('estimate', 'median', 'CI_LB', 'CI_UB', 'PII', 'fracLB', 'MCSE_CI_LB', 'bound_LB'):
        assert np.isnan(a[key][4])
    assert np.isnan(a.correlation[4]).all()
    assert f.parameters[4] == P[4]  # preserve simulator inputs
    f.componentCurves = np.column_stack((f.componentCurves, np.ones(11)))
    f.modelSpec[0] = 2
    for epsilon in (0, 1e-11):
        f.componentCurves[-1, 1] = 1 + epsilon
        assert report(f).verdict[4] == 'uninformed'


def test_ggm_and_cap_one_are_inapplicable(curves):
    f = fit(curves, 1)
    f.patchCap = 1
    a = report(f)
    assert a.verdict[4] == a.structural.qStatus == "not applicable"
    assert np.isnan(a.structural.rho) and a.verdict[3] == 'identified'
    f.patchCap, f.growthModel = 6, 0
    a = report(f)
    assert a.verdict[3] == a.verdict[4] == a.structural.familyStatus == 'not applicable'
    assert np.isnan(a.structural.rho) and a.nFree == 1


def test_matched_laws_agree_then_diverge(curves):
    e, w = curves[0][2], curves[1][2]
    np.testing.assert_allclose(e[:24], w[:24], atol=1e-6, rtol=0)
    assert max(abs(e-w)) > 1
    a = report(fit(curves, 2))
    b = report(fit(curves, 2, 2))
    for rpt, other_q in [(a, 1), (b, P[4])]:
        s = rpt.structural
        assert s.nContributing == 2 and s.qStatus == "conditional"
        assert s.familyStatus == "equivalent" and s.matchInBounds
        assert s.rho == pytest.approx(.5) and s.matchedQ == pytest.approx(other_q)
        assert rpt.nFree == 3 and rpt.verdict[4] == 'identified'
        assert s.rhoLower < s.rho < s.rhoUpper
        assert s.rhoLower == pytest.approx(np.exp(-a.CI_UB[4]))
        assert s.rhoUpper == pytest.approx(np.exp(-a.CI_LB[4]))
    for family in (1, 2):
        f = fit(curves, 3, family)
        s = report(f).structural
        assert s.nContributing == 3 and s.familyStatus == "assess" and np.isnan(s.matchedQ)
        f.parameters[4] = 0
        s = sw.spatialWaveStructuralDiagnostics(f, LB, UB)
        assert s.familyStatus == "equivalent" and s.rho == 1 and s.matchedQ == 0


def test_bounds_and_metadata(curves):
    f = fit(curves, 2)
    lo, hi = LB.copy(), UB.copy()
    hi[4] = .9
    s = sw.spatialWaveStructuralDiagnostics(f, lo, hi)
    assert s.familyStatus == 'bounds restricted' and s.matchInBounds == 0 and s.matchedQ == 1.
    g = fit(curves, 2, 2)
    lo[4] = .8
    assert sw.spatialWaveStructuralDiagnostics(g, lo, UB).familyStatus == 'bounds restricted'
    lo[4] = P[4]
    assert sw.spatialWaveStructuralDiagnostics(g, lo, UB).familyStatus == 'equivalent'
    f.parameters[4] = -.2
    s = sw.spatialWaveStructuralDiagnostics(f)
    assert s.rho > 1 and s.matchedQ < 0 and s.familyStatus == 'equivalent'
    for x in (None, [[1, 1], [1, 2]], [[1, 1], [2, .5]], [[1, np.nan], [2, 2]]):
        f.componentCurves = x
        s = sw.spatialWaveStructuralDiagnostics(f)
        assert s.qStatus == "unknown" and np.isnan(s.rho) and np.isnan(s.nContributing)
    del f.componentCurves
    assert sw.spatialWaveStructuralDiagnostics(f).qStatus == "unknown"


def test_equilibrium_cannot_be_treated_as_dormant(curves):
    f = fit(curves, 2)
    f.componentCurves[:, 1] = 1.
    # Wave one crossed 350 well before the end. A flat second component
    # might be at equilibrium, in which case q can affect the observations.
    a = report(f)
    assert a.verdict[4] == a.structural.qStatus == "unknown" and np.isnan(a.estimate[4])
    f.onsetFixed, f.modelSpec[1] = 1, 900
    assert report(f).verdict[4] == "unknown"
    f.componentCurves = [[1., 1.], [2., .5]]
    assert report(f).verdict[4] == "unknown"


def test_saved_reports_and_csv(curves, tmp_path):
    a = report(fit(curves, 1))
    boot = dict(searchLB=LB, searchUB=UB, growthModel=3, patchCap=6, identifiability=a)
    sw.save_mat(tmp_path/'boot.mat', dict(bootstrapDiagnostics=boot))
    saved = sw.load_mat(tmp_path/'boot.mat').bootstrapDiagnostics
    cached = sw.spatialWaveSavedIdentifiability(draws(), P, saved)
    assert cached.verdict[4] == 'uninformed' and cached.nFree == a.nFree
    b = sw.spatialWaveSavedIdentifiability(draws(), P, saved, fitResult=fit(curves, 2))
    assert b.structural.familyStatus == 'equivalent' and b.nFree == 3
    legacy = sw.spatialWaveSavedIdentifiability(draws(), P, dict(searchLB=LB, searchUB=UB))
    assert "structural" not in legacy
    text = io.StringIO()
    for rpt in [a, b]:
        sw.spatialWavePrintPII(rpt, file=text)
    assert "uninformed" in text.getvalue() and "K2/K1" in text.getvalue()
    path = tmp_path/'diagnosis.csv'
    sw.spatialWaveWritePII(path, legacy)
    assert 'q_status' not in path.read_text()
    sw.spatialWaveWritePII(path, [a, b, legacy], [1, 2, 3])
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['parameter'] == 'q']
    assert [r['q_status'] for r in rows] == ['uninformed', 'conditional', 'unknown']
    assert rows[0]['estimate'] == 'NaN' and rows[0]['most_correlated_with'] == ''
    assert float(rows[1]['rho']) == .5 and rows[1]['family_status'] == 'equivalent'


@pytest.mark.slow
def test_fresh_bootstrap_has_structural_context():
    t = np.arange(15)
    p = P.copy()
    p[4] = .3
    _, _, y, _, activation = sw.simulateSpatialWave(t, 1, 6, 0, 900, 3, 1, *p[:5])
    assert activation.nActive == 1
    result = sw.fittingModifiedLogisticFunctionPatchMultiple(
        [[1, 900, 1, 0]], [1.], p[None, :], np.column_stack([t, np.rint(y)]),
        1, t+1, 4, 3, 1, 1, method1=1, dist1=1, npatches_fixed=6,
        onset_fixed=0, smoothfactor1=1, fit_settings=dict(bootstrapStarts=1, useParallel=False),
        plot=False, verbose=False, rng=np.random.default_rng(123))
    accepted, boot = result[-2:]
    assert accepted.patchCap == 6 and accepted.parameters[4] == .3
    assert boot.identifiability.verdict[4] == 'uninformed'
    assert boot.identifiability.structural.nContributing == 1
    assert sw.spatialWaveSavedIdentifiability(result[0], p, boot).verdict[4] == 'uninformed'
