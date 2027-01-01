"""SW-23. Unused bounds must not change the fit or its reported precision."""

import csv

import numpy as np
import pytest

import spatialwavepredict as sw
from spatialwavepredict.ranking import load_rank_file


Y = np.array([2, 3, 3, 5, 8, 10, 12, 15, 19, 24, 22, 20, 18, 16, 12, 8, 5, 3, 3, 2])
GROWTH = ("rp", "rpKq", "rpaKq", "rKq", "raKq", "rKq")


@pytest.mark.parametrize("flag", range(6))
@pytest.mark.parametrize("cap", [1, 3])
def test_equation_determines_the_box_starts_and_count(flag, cap):
    active = GROWTH[flag].replace("q", "") if cap == 1 else GROWTH[flag]
    extra = {c + end: v for c in "rpaKq" if c not in active for end, v in (("LB", .2), ("UB", .8))}
    for method in range(7):
        expected = [c in active for c in "rpaKq"] + [method in (3, 4, 5), method == 5]
        lb, ub, log, z = sw.spatialWaveSearchSpace(Y, flag, method, extra, npatches=cap)
        np.testing.assert_array_equal(ub > lb, expected)
        default = sw.spatialWaveSearchSpace(Y, flag, method, npatches=cap)
        for a, b in zip((lb, ub, log, z), default):
            np.testing.assert_array_equal(a, b)
        # Profiled Gaussian variance / Laplace scale. Synchronous onset has no fitted threshold.
        assert sw.get_nparams(method, 0, cap, flag, 1, 1, ub > lb) == sum(expected) + (method in (0, 6))

    def starts(settings):
        lb, ub, log, z = sw.spatialWaveSearchSpace(Y, flag, 0, settings, npatches=cap)
        mapping = sw.spatialWaveUnitMap("make", dict(z0=z, LB=lb, UB=ub, isLog=log))
        return sw.spatialWaveStartPoints(mapping, 4, 2, z, np.random.default_rng(12))

    np.testing.assert_array_equal(starts({}), starts(extra))


def test_fixed_applicable_parameter_and_unused_legacy_columns(tmp_path):
    # Legacy samples may vary even on axes absent from the logistic equation.
    samples = np.tile(np.linspace(.4, .7, 20)[:, None], (1, 7))
    lb = np.array([.4, .2, .3, 20, 0, 0, 0])
    ub = np.array([.4, .8, 2., 200, 2, 0, 0])
    samples[:, 0] = .4
    samples[:, 3] *= 100
    pii = sw.spatialWaveIdentifiability(samples, lb, ub, samples[0], patchCap=1, flag1=3)
    assert pii.verdict[0] == "fixed" and pii.nFree == 1
    assert not pii.tradeoffs
    path = tmp_path / "pii.csv"
    sw.spatialWaveWritePII(path, pii)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for j in (1, 2, 4):
        assert rows[j]["verdict"] == "not applicable"
        assert rows[j]["fixed"] == "0" and rows[j]["most_correlated_with"] == ""
        assert np.isnan([float(rows[j][c]) for c in ("estimate", "CI_LB", "CI_UB", "PII", "bound_LB")]).all()
        assert np.isnan(pii.correlation[j]).all()
    assert sw.spatialWaveSearchSpace(Y, 2, 0, dict(aLB=.5, aUB=.5))[3][2] == .5
    with pytest.raises(sw.SpatialWaveError, match="ReversedBounds"):
        sw.spatialWaveSearchSpace(Y, 2, 0, dict(aLB=1, aUB=.2))


def test_logistic_fit_bootstrap_and_exports(tmp_path):
    origin = "01-20-2020"
    np.savetxt(tmp_path / ("daily-demo-cases-test-" + origin + ".txt"), Y, fmt="%d")
    opts = sw.options().replace(
        cumulative1=0, outbreakx=1, caddisease="demo", datatype="cases", cadregion="test",
        DT=1, datevecfirst1=[2020, 1, 1], datevecend1=[2020, 1, 20], caddate1=origin,
        smoothfactor1=1, calibrationperiod1=20, method1=0, dist1=0, flag1=3,
        npatches_fixed=1, onset_fixed=0, topmodelsx=1, numstartpoints=2, B=4,
    )
    settings = dict(useParallel=False, rngSeed=17, adaptiveThreshold=False, adaptiveMultiStart=False,
                    rLB=.1, rUB=1., KLB=50., KUB=1000.)

    def run(name, **extra):
        folder = tmp_path / name
        cfg = dict(options=opts, fit_settings=dict(settings, **extra), input_dir=tmp_path,
                   output_dir=folder, plot=False, verbose=False)
        sw.Run_SW_subepidemicFramework(**cfg)
        sw.plotFit_SW_subepidemicFramework(**cfg)
        file, = folder.glob("modified*-rank-1.mat")
        return load_rank_file(file)

    base = run("standard")
    other = run("custom", pLB=.2, pUB=.8, aLB=.3, aUB=2, qLB=.5, qUB=.6)
    assert other.fitResult.numParameters == 3 and base.fitResult.AICc == other.fitResult.AICc
    for attr in ("P0", "Phatss", "bestfit", "curves"):
        np.testing.assert_array_equal(other[attr], base[attr])
    pii = sw.spatialWaveSavedIdentifiability(other.Phatss, other.P0, other.bootstrapDiagnostics,
                                            fitResult=other.fitResult)
    assert pii.nFree == 2 and all(pii.verdict[k] == "not applicable" for k in (1, 2, 4))
    for prefix in ("parameters", "MCSES", "SCIs"):
        path, = (tmp_path / "custom").glob(prefix + "-topRanked-*.csv")
        with path.open() as f:
            row, = csv.DictReader(f)
        for key, value in row.items():
            if key.split()[0] in ("p", "a", "q"):
                assert np.isnan(float(value))
            elif key.split()[0] in ("r", "K0"):
                assert np.isfinite(float(value))


def test_direct_bootstrap_ignores_unused_growth_and_dispersion_bounds():
    # The public low-level routines may also receive a hand-built search box.
    context = sw.Struct(
        timevect=np.arange(len(Y)), I0=Y[0], ydata=Y, flag1=3, method1=0,
        npatches=1, onset_fixed=0, onset_thr=0, typedecline1=1, odeOptions=sw.spatialWaveOdeOptions(),
    )
    lb = np.array([.4, .2, .3, 200, .1, .05, .1])
    ub = np.array([.4, .8, 2., 200, 1., 1., 1.])
    seed = (lb + ub) / 2
    log = np.zeros(7, dtype=bool)
    fit, _, info = sw.fitSpatialWaveModel(context, seed, lb, ub, log, [seed])
    assert info.success and info.nFree == 0
    np.testing.assert_array_equal(fit, [.4, 1, 1, 200, 0, 0, 0])
    draws, diag = sw.spatialWaveBootstrapRefits(context, np.column_stack([Y, Y+1]), seed,
                                              lb, ub, log, [[seed], [seed]])
    assert np.all(diag.success) and not np.any(diag.nAtBound)
    np.testing.assert_array_equal(draws, [fit, fit])
