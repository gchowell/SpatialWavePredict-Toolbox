"""Self-checks of the toolbox: the simulation layer, the fit layer and the ensemble layer.

Ports of ``tests/spatialWaveSelfCheck.m``, ``tests/spatialWaveEnsembleCheck.m``
and ``tests/spatialWaveFitDiagnostic.m``. Each check function stops with an
error at the first check that fails and otherwise prints one line per check
and returns the list of the checks passed. No files and no figures are
involved.
"""

from __future__ import annotations

import io
import math
import time
import warnings
from contextlib import redirect_stdout

import numpy as np

from .errors import SpatialWaveError, lastwarn
from .fitting import fitSpatialWaveModel
from .identifiability import (
    spatialWaveIdentifiability,
    spatialWavePII,
    spatialWaveQuantileMCSE,
    spatialWaveSavedIdentifiability,
)
from .likelihood import getSpatialWaveObjective, spatialWaveObjective
from .model import getsubepidemicsizesFinite, simulateSpatialWave, spatialWaveOdeOptions
from .plotting import spatialWaveReproductionNumber
from .rolling import spatialWaveRollingSummary
from .rt import spatialWaveRt
from .scores import (
    computeforecastperformance,
    computeQuantiles,
    computeWIS,
    spatialWaveBaselineForecast,
    spatialWaveEnsembleWeights,
    spatialWaveForecastScores,
    spatialWaveModelErrorIntervals,
    spatialWaveQuantileScores,
    spatialWaveWeightedQuantile,
)
from .search import spatialWaveSearchSpace, spatialWaveThresholdGrid, spatialWaveUnitMap
from .settings import spatialWaveFitRevision, spatialWaveFitSettings, spatialWaveFitSignature
from .utils import Struct, mat2str, quantile
from .weekday import spatialWaveWeekdayCurve, spatialWaveWeekdayFactors


def spatialWaveSelfCheck(verbose=True):
    """Quick checks of the simulation layer and the fit layer.

    Port of ``tests/spatialWaveSelfCheck.m``. One small model is fitted (the
    last check). Returns the list of the labels of the checks passed; a check
    that fails raises ``SpatialWave:SelfCheckFailed``.
    """
    eventTol = 1e-6
    stateTol = 1e-6
    report = []

    def check(condition, label):
        if not condition:
            raise SpatialWaveError("SpatialWave:SelfCheckFailed", "Check failed: %s" % label)
        report.append(label)
        if verbose:
            print("  ok  %s" % label)

    # 1. one logistic sub-epidemic against its closed form
    r, K, I0 = 0.25, 1000.0, 5.0
    t = np.arange(0, 91, dtype=float)
    _, x, _, _, _ = simulateSpatialWave(t, I0, 1, 0, 0, 3, 1, r, 1, 1, K, 0.3)
    exact = K / (1 + (K / I0 - 1) * np.exp(-r * t))
    check(np.max(np.abs(x[:, 0] - exact) / exact) < 1e-6, "logistic sub-epidemic equals its closed form")

    # 2. activation time on the unit grid against its closed form
    thr = 400.0
    _, _, _, _, act = simulateSpatialWave(np.arange(0, 61.0), I0, 3, 0, thr, 3, 1, r, 1, 1, K, 0.3)
    expected = math.log((K / I0 - 1) / (K / thr - 1)) / r
    check(
        abs(act.time[1] - expected) < eventTol,
        "activation time on the unit grid (error %.2g, limit %.0g)" % (abs(act.time[1] - expected), eventTol),
    )

    # 3. the unit grid and a grid 100 times finer give the same states
    args = (5, 4, 0, 400, 1, 1, 0.3, 0.9, 1, 1000, 0.3)
    _, xUnit, _, _, actUnit = simulateSpatialWave(np.arange(0, 91.0), *args)
    _, xFine, _, _, actFine = simulateSpatialWave(np.arange(0, 9001) / 100.0, *args)
    difference = np.max(np.abs(xUnit - xFine[::100, :])) / np.max(xUnit)
    check(difference < stateTol, "unit grid equals fine grid (difference %.2g, limit %.0g)" % (difference, stateTol))
    check(actUnit.nActive == 3 and actFine.nActive == 3, "three sub-epidemics active after 90 time units")
    check(
        abs(actFine.time[1] - 24.364377) < 1e-4 and abs(actFine.time[2] - 56.068874) < 1e-4,
        "activation times 24.3644 and 56.0689 (the values in the MATLAB self-check)",
    )

    # 4. incidence conventions
    _, x, totinc, patchIncidence, _ = simulateSpatialWave(np.arange(0, 91.0), *args)
    check(abs(totinc[0] - 5) < 1e-12, "first incidence is the first observation")
    check(np.max(np.abs(patchIncidence.sum(axis=1) - totinc)) < 1e-9, "sub-epidemic incidences add up to the total")
    check(bool(np.all(x[:, 3] == 1)), "a sub-epidemic that has not started keeps its seed")

    # 5. a forecast curve equals the fitted curve over the calibration period
    extension = dict(extraPatches=10, unlockTime=60)
    _, xFit, _, _, _ = simulateSpatialWave(np.arange(0, 61.0), 5, 2, 0, 200, 1, 1, 0.3, 0.9, 1, 1000, 0.1)
    _, xForecast, _, _, actForecast = simulateSpatialWave(
        np.arange(0, 151.0), 5, 2, 0, 200, 1, 1, 0.3, 0.9, 1, 1000, 0.1, None, extension
    )
    check(
        np.max(np.abs(xForecast[:61, :2] - xFit)) / np.max(xFit) < max(1e-9, stateTol * 1e-3),
        "forecast equals fit over the calibration period",
    )
    check(
        xForecast.shape[1] == 12 and bool(np.all(xForecast[:61, 2:] == 1)),
        "extra sub-epidemics dormant until the unlock time",
    )
    check(
        actForecast.immediateAtUnlock and actForecast.time[2] == 60,
        "a binding limit is reported at the unlock time",
    )

    # 6. synchronous start
    _, x, totinc, _, _ = simulateSpatialWave(np.arange(0, 31.0), 6, 3, 1, 0, 1, 2, 0.3, 0.9, 1, 1000, 0.7)
    check(bool(np.all(np.abs(x[0, :] - 2) < 1e-12)) and abs(totinc[0] - 6) < 1e-12, "synchronous start from I0/n each")

    # 7. a threshold above K never starts a second sub-epidemic
    _, _, _, _, act = simulateSpatialWave(np.arange(0, 91.0), 5, 4, 0, 1500, 1, 1, 0.3, 0.9, 1, 1000, 0.3)
    check(act.nActive == 1, "threshold above K: one sub-epidemic")
    _, _, _, _, act = simulateSpatialWave(np.arange(0, 21.0), 5, 3, 0, 20, 0, 1, 0.3, 0.6, 1, 1, 0)
    check(act.nActive == 2, "GGM with a threshold above 1: two sub-epidemic")

    # 8. the reported wave is the wave the dynamics produce
    Ks, Ktot, n = getsubepidemicsizesFinite(1000, 400, 0.3, 1, 14)
    _, x, _, _, act = simulateSpatialWave(np.arange(0, 1501, 5.0), 5, 14, 0, 400, 3, 1, 0.6, 1, 1, 1000, 0.3)
    check(act.nActive == n, "wave of %d sub-epidemics, as getsubepidemicsizesFinite says" % n)
    check(abs(np.sum(x[-1, :n]) - Ktot) / Ktot < 1e-6 and Ks.size == n, "wave size equals the sum of the sizes")

    # 9. negative-binomial objective against the original loops
    y = np.array([0, 3, 7, 12, 40, 5], dtype=float)
    mu = np.array([0.4, 2.5, 9, 10, 33, 6.5])
    for method in (3, 4, 5):
        alpha, d, sum1 = 0.7, 1.3, 0.0
        for i in range(y.size):
            for j in range(int(y[i])):
                if method == 3:
                    sum1 += math.log(j + (1 / alpha) * mu[i])
                elif method == 4:
                    sum1 += math.log(j + (1 / alpha))
                else:
                    sum1 += math.log(j + (1 / alpha) * mu[i] ** (2 - d))
            if method == 3:
                sum1 += y[i] * math.log(alpha) - (y[i] + (1 / alpha) * mu[i]) * math.log(1 + alpha)
            elif method == 4:
                sum1 += y[i] * math.log(alpha * mu[i]) - (y[i] + (1 / alpha)) * math.log(1 + alpha * mu[i])
            else:
                sum1 += y[i] * math.log(alpha * mu[i] ** (d - 1)) - (y[i] + (1 / alpha) * mu[i] ** (2 - d)) * math.log(
                    1 + alpha * mu[i] ** (d - 1)
                )
        value, _ = getSpatialWaveObjective(y, mu, method, alpha, d)
        check(abs(value + sum1) < 1e-9 * max(1, abs(sum1)), "negative-binomial objective, method %d" % method)

    # ---- the fit layer ---------------------------------------------------------
    # 10. unit coordinates: every free parameter maps to [0,1] and back
    settings = Struct(spatialWaveFitSettings())
    settings.useParallel = False
    settings.polish = False
    settings.fitMaxAttempts = 1
    t = np.arange(0, 41.0)
    truth = np.array([0.3, 0.9, 1, 1000, 0.3, 0, 0])
    _, _, y, _, _ = simulateSpatialWave(t, 5, 2, 1, 0, 1, 1, truth[0], truth[1], truth[2], truth[3], truth[4])
    LB, UB, isLog, z0 = spatialWaveSearchSpace(y, 1, 0, settings)
    map_ = spatialWaveUnitMap("make", dict(z0=z0, LB=LB, UB=UB, isLog=isLog))
    u = spatialWaveUnitMap("toU", truth, map_)
    back = spatialWaveUnitMap("toZ", u, map_)
    check(
        map_.nFree == 4 and bool(np.all((u >= 0) & (u <= 1)))
        and np.max(np.abs(back - truth) / np.maximum(1, np.abs(truth))) < 1e-10,
        "unit coordinates: four free parameters, there and back",
    )  # fmt: skip
    check(
        bool(isLog[0] and isLog[3] and not isLog[1] and UB[0] >= 10 * np.max(y)),
        "r and K on a log scale; upper bound of r follows the counts",
    )

    # 11. the objective with an explicit context is zero at the true parameters
    context = Struct(
        timevect=t, ydata=y, I0=5, npatches=2, onset_fixed=1, onset_thr=0, flag1=1, typedecline1=1, method1=0,
        odeOptions=spatialWaveOdeOptions(),
    )  # fmt: skip
    value, detail = spatialWaveObjective(truth, context)
    check(detail.success and value < 1e-12 and detail.nActive == 2, "context objective is zero at the true parameters")

    # 12. thresholds: the low end of the grid is filled, on a log scale
    counts = np.array([3, 3, 5, 11, 18, 37, 43, 70, 61, 53, 39, 34, 40, 46, 45, 39, 43, 33, 20, 20], dtype=float)
    coarse = spatialWaveThresholdGrid(counts, 1, 3, 0)
    fine = spatialWaveThresholdGrid(counts, 1, 3, 6)
    added = np.setdiff1d(fine, coarse)
    check(
        coarse.size == 20 and added.size == 6 and bool(np.all((added > coarse[1]) & (added < coarse[2])))
        and np.max(np.abs(np.diff(np.log(added)) - np.mean(np.diff(np.log(added))))) < 1e-9,
        "six thresholds added below the first step of the grid",
    )  # fmt: skip

    # ---- flat baseline, rolling summary, fit signature ---------------------------
    base = spatialWaveBaselineForecast(np.arange(1, 21.0), 2, 1)
    check(
        base.level == 20 and np.array_equal(np.ravel(base.nErrors), [19, 18])
        and abs(np.median(base.samples[0, :]) - 20) < 1e-12
        and abs(np.min(base.samples[0, :]) - 19) < 1e-12 and abs(np.max(base.samples[0, :]) - 21) < 1e-12
        and abs(np.min(base.samples[1, :]) - 18) < 1e-12 and abs(np.max(base.samples[1, :]) - 22) < 1e-12,
        "flat baseline: last value, with the past errors of the same rule in both directions",
    )  # fmt: skip
    base = spatialWaveBaselineForecast(np.concatenate([np.zeros(10) + 4, [6, 8]]), 3, 7)
    check(
        abs(base.level - (5 * 4 + 6 + 8) / 7) < 1e-12 and bool(np.all(base.samples >= 0))
        and bool(np.all(np.diff(base.samples, axis=1) >= 0)),
        "flat baseline: mean of the last 7 values, samples in order and not below 0",
    )  # fmt: skip
    # two dates, three steps; the model has half the WIS of the baseline at every step
    rollScores = []
    for rollDate in (1, 2):
        for rollStep in (1, 2, 3):
            baseWIS = 10 * rollDate  # the same at every step, so also over the first h steps
            rollScores.append([rollDate, 0, rollStep, 2 * baseWIS, 0, 100, baseWIS, baseWIS])
            rollScores.append([rollDate, 1, rollStep, baseWIS, 0, 100, baseWIS / 2, baseWIS])
    rollSummary, rollColumns = spatialWaveRollingSummary(np.array(rollScores, dtype=float), 3)
    rowModel = rollSummary[(rollSummary[:, 0] == 1) & (rollSummary[:, 1] == 3), :][0]
    check(
        len(rollColumns) == 13 and rollSummary.shape[0] == 6 and rowModel[2] == 2 and abs(rowModel[5] - 7.5) < 1e-12
        and abs(rowModel[6] - 0.5) < 1e-12 and abs(rowModel[7] - 0.5) < 1e-12 and rowModel[8] == 1
        and abs(rowModel[9] - 0.5) < 1e-12 and abs(rowModel[10] - 7.5) < 1e-12 and abs(rowModel[11] - 0.5) < 1e-12,
        "rolling summary: a model with half the WIS of the baseline gets ratio 0.5 and share 1",
    )  # fmt: skip
    savedFit = Struct(fitRevision=spatialWaveFitRevision(), fitSettings=Struct(spatialWaveFitSettings()))
    sameA, _ = spatialWaveFitSignature(savedFit)
    savedFit.fitSettings.useParallel = not savedFit.fitSettings.useParallel
    sameB, _ = spatialWaveFitSignature(savedFit)
    savedFit.fitSettings.thresholdLowPoints = savedFit.fitSettings.thresholdLowPoints + 1
    sameC, whyC = spatialWaveFitSignature(savedFit)
    sameD, _ = spatialWaveFitSignature(dict(M=300))
    check(
        sameA and sameB and not sameC and len(whyC) == 1 and not sameD,
        "fit signature: same settings reuse a fit, another setting or an unrecorded fit does not",
    )

    # ---- day-of-week factors -----------------------------------------------------
    cycle = np.array([1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7])
    weekdayOn = dict(weekdayAdjustment=True)
    wd = spatialWaveWeekdayFactors(100 * np.tile(cycle, 4), weekdayOn)
    wdOff = spatialWaveWeekdayFactors(100 * np.tile(cycle, 4), dict(weekdayAdjustment=False))
    wdCurve = spatialWaveWeekdayCurve(wd, 16)
    check(
        wd.applied and np.max(np.abs(wd.byPosition - cycle)) < 1e-12
        and np.array_equal(wd.nRatios, [3, 3, 3, 4, 3, 3, 3])
        and np.array_equal(wdCurve, cycle[[0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1]])
        and not wdOff.applied and spatialWaveWeekdayCurve(wdOff, 16) is None,
        "day-of-week factors of an exact weekly cycle; none when switched off",
    )  # fmt: skip
    holiday = 100 * np.tile(cycle, 6)
    holiday[17] = 5  # one day far too low
    wdHoliday = spatialWaveWeekdayFactors(holiday, weekdayOn)
    check(
        np.max(np.abs(wdHoliday.byPosition - cycle)) < 0.02, "day-of-week factors: one unusual day does not move them"
    )
    # the curve of check 11 with a weekly cycle on it: the objective with the factors is zero at the truth
    weekCurve = spatialWaveWeekdayCurve(wd, y.size)
    contextWeek = Struct(context)
    contextWeek.ydata = y * weekCurve
    contextWeek.weekdayFactor = weekCurve
    valueWeek, detailWeek = spatialWaveObjective(truth, contextWeek)
    contextPlain = Struct(contextWeek)
    contextPlain.weekdayFactor = None
    valuePlain, _ = spatialWaveObjective(truth, contextPlain)
    check(
        detailWeek.success and valueWeek < 1e-12 * np.sum(y**2) and valuePlain > 1e-3 * np.sum(y**2),
        "objective with day-of-week factors is zero at the true parameters",
    )
    older = Struct(spatialWaveFitSettings())
    del older["weekdayAdjustment"]
    savedFit = Struct(fitRevision=spatialWaveFitRevision(), fitSettings=older)
    nowOn = spatialWaveFitSettings()
    check(
        spatialWaveFitSignature(savedFit)[0] == (not nowOn.weekdayAdjustment),
        "a fit saved before the day-of-week setting existed is usable exactly while the setting is off",
    )

    # ---- identifiability report (PII) ----------------------------------------------
    piiA, fracA, scaleA, boxA, ratioA = spatialWavePII([10, 0.2], [1000, 0.5], [1, 0], [1e4, 1])
    check(
        abs(piiA[0] - 2) < 1e-12 and abs(boxA[0] - 4) < 1e-12 and abs(ratioA[0] - 0.5) < 1e-12
        and np.array_equal(scaleA, [1, 0]) and abs(fracA[1] - 0.3) < 1e-12 and abs(ratioA[1] - 0.3) < 1e-12
        and math.isnan(boxA[1]),
        "PII: 10 to 1000 is 2 decades, half of what bounds 1 to 1e4 allow; a lower bound of 0 uses the range",
    )  # fmt: skip
    seLow, seHigh, sePII = spatialWaveQuantileMCSE(np.arange(1, 51.0).reshape(-1, 1), 20)
    check(
        abs(seLow[0] - 1.4078609194167768) < 1e-9 and abs(seHigh[0] - 1.1323589722809915) < 1e-9
        and abs(sePII[0] - 0.25366590555870855) < 1e-9,
        "Monte Carlo error of the interval (the values in the MATLAB self-check)",
    )  # fmt: skip
    k200 = np.arange(1, 201.0)
    ridge = np.linspace(-1, 1, 200)
    wobble = np.sin(7 * k200)
    refits = np.column_stack([
        0.3 * np.exp(0.02 * wobble), 0.9 + 0.005 * np.cos(11 * k200), np.ones(200), 1e4 * 10.0**ridge,
        1.5 + 1.4 * ridge, np.ones(200), np.ones(200),
    ])  # fmt: skip
    reportSettings = dict(PIIscale=None, notIdentifiedRatio=0.5, weaklyIdentifiedPII=1, tradeoffCorrelation=0.9)
    boundsLB = [1e-3, 0, 1, 20, 0, 1, 1]
    boundsUB = [500, 1, 1, 1e8, 5, 1, 1]
    piiReport = spatialWaveIdentifiability(refits, boundsLB, boundsUB, np.median(refits, axis=0), reportSettings)
    check(
        piiReport.name == ["r", "p", "a", "K", "q"]
        and piiReport.verdict == ["identified", "identified", "fixed", "weakly identified", "not identified"]
        and piiReport.nFree == 4 and piiReport.nIdentified == 2 and abs(piiReport.PII[3] - 1.9) < 0.02
        and abs(piiReport.PII_ratio[4] - 0.532) < 0.005,
        "identifiability: K over 2 decades is weakly identified, q over half its range is not",
    )  # fmt: skip
    check(
        len(piiReport.tradeoffs) == 1 and piiReport.tradeoffs[0] == "K-q (+1.00)"
        and abs(piiReport.correlation[3, 4] - 1) < 1e-12 and abs(piiReport.correlation[0, 3]) < 0.5
        and bool(np.all(np.isnan(piiReport.correlation[2, :]))),
        "identifiability: K and q, which move together over the refits, are reported as a pair",
    )  # fmt: skip
    check(
        spatialWaveSavedIdentifiability(refits, np.median(refits, axis=0), dict(nActive=1)) is None
        and spatialWaveSavedIdentifiability(
            refits, np.median(refits, axis=0), dict(searchLB=boundsLB, searchUB=boundsUB)
        ) is not None,
        "identifiability of a saved fit: from its refits and search bounds, none without the bounds",
    )  # fmt: skip

    # ---- effective reproduction number -----------------------------------------------
    rtTimes = np.arange(0, 61.0)
    rtFlat, _, rtCover = spatialWaveRt(rtTimes, 100 + np.zeros(61), 1, 5, 4)
    check(
        math.isnan(rtFlat[99]) and rtCover[99] < 0.99 and abs(rtFlat[-1] - 1) < 0.011
        and bool(np.all(np.isnan(rtFlat[rtCover < 0.99 - 1e-9]))),
        "Rt of a constant incidence is 1, and blank until the curve covers the generation interval",
    )  # fmt: skip
    rtUp, _, _ = spatialWaveRt(rtTimes, 50 * np.exp(0.08 * rtTimes), 1, 5, 4)
    rtDown, _, _ = spatialWaveRt(rtTimes, 50 * np.exp(-0.05 * rtTimes), 3, 6, None)
    closedUp = (1 + 0.08 * 0.8) ** (5 / 0.8)
    check(
        abs(rtUp[-1] - closedUp) < 5e-3 * closedUp and abs(rtDown[-1] - math.exp(-0.05 * 6)) < 2e-3,
        "Rt of exponential growth equals its closed form (gamma and fixed generation interval)",
    )
    rtTruth = np.array([0.6, 0.9, 1, 3000, 0.4, 1, 1])
    _, _, rtCurve, _, _ = simulateSpatialWave(
        np.arange(0, 40.0), 4, 1, 0, 1e6, 1, 1, rtTruth[0], rtTruth[1], rtTruth[2], rtTruth[3], rtTruth[4]
    )
    k40 = np.arange(1, 41.0)
    rtRefits = np.tile(rtTruth, (40, 1))
    rtRefits[:, 0] = rtTruth[0] * (1 + 0.05 * np.sin(k40))
    rtRefits[:, 3] = rtTruth[3] * (1 + 0.1 * np.cos(k40))
    rtFit = dict(
        Phatss=rtRefits, P0=rtTruth, data1=np.column_stack([np.arange(0, 40.0), rtCurve]), patchCap=1, onset_fixed=0,
        onset_thr=1e6, flag1=1, typedecline1=1,
    )  # fmt: skip
    rtOut = spatialWaveReproductionNumber(rtFit, 10, dict(type=1, mean=3, variance=2, minCoverage=0.99))
    rtShown = np.isfinite(rtOut.median)
    check(
        rtOut.time.size == 49 and int(np.sum(rtOut.calibration)) == 39 and rtOut.nRefits == 40 and rtOut.nSkipped == 0
        and rtOut.firstTime == 8 and bool(np.all(rtOut.LB[rtShown] <= rtOut.median[rtShown] + 1e-12))
        and bool(np.all(rtOut.median[rtShown] <= rtOut.UB[rtShown] + 1e-12)) and rtOut.estimate[7] > 1
        and rtOut.atEnd[1] < 1 and rtOut.atCalibrationEnd[0] == 39 and bool(np.all(np.diff(rtOut.estimate[rtShown]) < 0)),
        "Rt of a fitted wave: above 1 while it grows, below 1 after it has turned, interval around the median",
    )  # fmt: skip

    # ---- quantile scores and intervals that allow for model error ---------------------
    _, _, qLevels = spatialWaveQuantileScores(np.zeros((1, 23)), 0)
    qAlphas = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    wisIn, insideIn, _ = spatialWaveQuantileScores(100 * qLevels, 50)  # quantiles of a uniform forecast on 0 to 100
    wisOut, insideOut, _ = spatialWaveQuantileScores(100 * qLevels, 200)
    wisInHand = np.sum((qAlphas / 2) * (100 * (1 - qAlphas))) / 11.5
    wisOutHand = (
        0.5 * 150 + np.sum((qAlphas / 2) * (100 * (1 - qAlphas) + (2 / qAlphas) * (200 - 100 * (1 - qAlphas / 2))))
    ) / 11.5
    check(
        qLevels.size == 23 and insideIn[0] == 1 and insideOut[0] == 0 and abs(wisIn[0] - wisInHand) < 1e-10
        and abs(wisOut[0] - wisOutHand) < 1e-10,
        "WIS and coverage from quantiles: an observation inside and one outside the forecast",
    )  # fmt: skip
    # one model, 12 daily forecast dates, one step: intervals of 100 +/- 10, observations 30 away
    qNormal = np.array([-2.3263, -1.96, -1.6449, -1.2816, -1.0364, -0.8416, -0.6745, -0.5244, -0.3853, -0.2533,
                        -0.1257, 0, 0.1257, 0.2533, 0.3853, 0.5244, 0.6745, 0.8416, 1.0364, 1.2816, 1.6449, 1.96,
                        2.3263])  # fmt: skip
    errFc = np.zeros((12, 27))
    for errDate in range(1, 13):
        errFc[errDate - 1, :] = np.concatenate([[errDate, 1, 1, 100 + 30 * (-1) ** errDate], 100 + (10 / 1.96) * qNormal])
    errFc[10:12, 3] = [80, 120]  # the last two observations 20 away: clear of the widened limits of 70 and 130
    errWide, errScales = spatialWaveModelErrorIntervals(
        errFc, 1, dict(modelErrorWindow=3, modelErrorMinErrors=10, modelErrorMaxScale=20)
    )
    check(
        np.array_equal(errScales[:, 4], np.arange(12)) and bool(np.all(errScales[:10, 3] == 1))
        and bool(np.all(np.abs(errScales[10:12, 3] - 3) < 1e-9)) and np.array_equal(errWide[:10, :], errFc[:10, :])
        and abs(errWide[11, 4 + 1] - 70) < 1e-6 and abs(errWide[11, 4 + 21] - 130) < 1e-6 and errWide[11, 4 + 11] == 100,
        "model-error intervals: errors 3 times the half-width widen the interval 3 times, from 10 past errors on",
    )  # fmt: skip
    original = np.column_stack([errFc[:, 0:3], np.zeros((12, 5))])
    errBefore = spatialWaveForecastScores(errFc, original)
    errAfter = spatialWaveForecastScores(errWide, original)
    check(
        bool(np.all(errBefore[:, 5] == 0)) and bool(np.all(errAfter[10:12, 5] == 100))
        and bool(np.all(errAfter[10:12, 6] < errBefore[10:12, 6]))
        and np.array_equal(errAfter[:10, 5:7], errBefore[:10, 5:7]),
        "model-error intervals: coverage rises from 0 to 100% and the WIS falls where the interval was widened",
    )  # fmt: skip

    # 13. the fit layer finds a fit at least as good as the true parameters.
    #     The series is the model curve with a fixed +/-15% disturbance, like
    #     real data. The criterion is the objective, not the parameters: an
    #     optimizer that has converged does at least as well as the truth on
    #     the series it was given.
    k = np.arange(1, t.size + 1.0)
    noisy = y * (1 + 0.15 * np.sin(1.7 * k))
    noisy[0] = y[0]
    fitContext = Struct(context)
    fitContext.ydata = noisy
    fitSettings = Struct(spatialWaveFitSettings())
    fitSettings.useParallel = False
    nRandomStarts = 5
    objectiveLimit = 1 + 1e-6
    LBn, UBn, isLogn, z0n = spatialWaveSearchSpace(noisy, 1, 0, fitSettings)
    sseTruth, _ = spatialWaveObjective(truth, fitContext)
    P, fval, fitInfo = fitSpatialWaveModel(fitContext, z0n, LBn, UBn, isLogn, None, nRandomStarts, fitSettings)
    check(
        fitInfo.success and fitInfo.nActive == 2,
        "fit accepted (%d local runs, %d converged)" % (fitInfo.nLocalRuns, fitInfo.nConvergedRuns),
    )
    check(
        fval <= objectiveLimit * sseTruth,
        "fit at least as good as the true parameters (SSE %.5g against %.5g, limit %.7g times)"
        % (fval, sseTruth, objectiveLimit),
    )
    check(P[2] == 1 and P[5] == 0 and P[6] == 0, "fixed parameters keep their value")
    if verbose:
        print("      fitted [r p K q] = %s, true %s" % (mat2str(P[[0, 1, 3, 4]], 4), mat2str(truth[[0, 1, 3, 4]], 4)))
        print("spatialWaveSelfCheck: %d checks passed." % len(report))
    return report


# <============================================================================>
# <============================== Ensemble layer ==============================>
# <============================================================================>


def _maxdiff(a, b):
    """Largest absolute difference; inf when the sizes differ or a NaN is not matched."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return math.inf
    difference = np.abs(a - b)
    difference = difference[~np.isnan(difference)]
    return float(np.max(difference)) if difference.size else 0.0


def _fails(call, identifier):
    """True when the call stops with the given error identifier."""
    try:
        call()
    except SpatialWaveError as problem:
        return problem.identifier == identifier
    return False


def _quiet(f, *args):
    """Calls f without its console output."""
    with redirect_stdout(io.StringIO()):
        return f(*args)


def _warningOf(call):
    """Value of the call and the identifier of the warning it gave ('' when none)."""
    lastwarn("")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = call()
    return value, lastwarn()[1]


def spatialWaveEnsembleCheck(verbose=True):
    """Quick checks of the ensemble layer.

    Port of ``tests/spatialWaveEnsembleCheck.m``. It checks the weighted
    quantile (:func:`spatialWaveWeightedQuantile`), the weights of the member
    models (:func:`spatialWaveEnsembleWeights`) and the weighted scores
    (:func:`computeQuantiles`, :func:`computeWIS`,
    :func:`computeforecastperformance`), which together make the ensemble of
    :func:`getensemblesubepidemics`: every curve of member k carries the
    weight (weight of member k)/(number of curves of member k).

    Returns the list of the labels of the checks passed; a check that fails
    raises ``SpatialWave:EnsembleCheck``.
    """
    report = []

    def check(condition, name):
        if not condition:
            raise SpatialWaveError("SpatialWave:EnsembleCheck", "Check failed: %s." % name)
        report.append(name)
        if verbose:
            print("  ok  %s" % name)

    def rowq(X, p):
        return np.asarray(quantile(X, p, axis=1)).T

    wq = spatialWaveWeightedQuantile
    p = np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99])

    # deterministic numbers, the same in MATLAB and here (no random generator)
    T, N = 9, 40
    tt, nn = np.meshgrid(np.arange(1, T + 1.0), np.arange(1, N + 1.0), indexing="ij")
    X = 100 + 50 * np.sin(1.7 * tt + 0.37 * nn**1.3) + 7 * np.cos(0.11 * tt * nn) + 0.01 * nn

    # 1. equal weights give quantile()
    q0 = rowq(X, p)
    check(_maxdiff(wq(X, p, np.ones(N)), q0) < 1e-10, "equal weights give quantile()")
    check(_maxdiff(wq(X, p), q0) < 1e-10, "omitted weights give quantile()")
    check(_maxdiff(wq(X, p, None), q0) < 1e-10, "empty weights give quantile()")

    # 2. the result does not depend on the scale of the weights or the order of the curves
    w = 1 + np.mod(7 * np.arange(1, N + 1.0), 11)
    q1 = wq(X, p, w)
    check(_maxdiff(wq(X, p, 5 * w), q1) < 1e-10, "the scale of the weights does not matter")
    order = np.concatenate([np.arange(N, 0, -2), np.arange(1, N + 1, 2)]) - 1
    check(
        np.array_equal(np.sort(order), np.arange(N)) and _maxdiff(wq(X[:, order], p, w[order]), q1) < 1e-10,
        "the order of the curves does not matter",
    )

    # 3. the weighted quantile against an independent calculation (no equal values in X)
    q2 = np.zeros((T, p.size))
    for i in range(T):
        k = np.argsort(X[i, :], kind="stable")
        xs = X[i, k]
        ws = w[k] / np.sum(w)
        P = np.cumsum(ws) - ws / 2
        q2[i, :] = np.interp(np.minimum(np.maximum(p, P[0]), P[-1]), P, xs)
    check(_maxdiff(q1, q2) < 1e-10, "weighted quantile equals the interpolated weighted distribution")

    # 4. curves of weight 0 and NaN values are left out
    w0 = w.copy()
    w0[2::5] = 0
    check(_maxdiff(wq(X, p, w0), wq(X[:, w0 > 0], p, w0[w0 > 0])) < 1e-10, "curves of weight 0 are left out")
    Xn = X.copy()
    Xn[1, 6] = np.nan
    qn = wq(Xn, p, w)
    keep = np.array([j for j in range(N) if j != 6])
    others = np.array([i for i in range(T) if i != 1])
    check(
        _maxdiff(qn[1:2, :], wq(X[1:2, keep], p, w[keep])) < 1e-10 and _maxdiff(qn[others, :], q1[others, :]) < 1e-10,
        "NaN values are left out, row by row",
    )

    # 5. equal values (counts repeat): the order of the curves still does not matter
    C = np.floor(X / 10 + 0.5)  # MATLAB round
    qc = wq(C, p, w)
    check(_maxdiff(wq(C[:, order], p, w[order]), qc) < 1e-10, "equal values: the order of the curves does not matter")
    check(_maxdiff(wq(C, p, np.ones(N)), rowq(C, p)) < 1e-10, "equal values and equal weights give quantile()")
    check(
        bool(np.all((qc >= C.min(axis=1, keepdims=True) - 1e-12) & (qc <= C.max(axis=1, keepdims=True) + 1e-12)))
        and bool(np.all(np.diff(qc, axis=1) >= -1e-12)),
        "quantiles stay within the curves and increase with the probability",
    )  # fmt: skip

    # 6. the ensemble as a mixture: all curves of member k with weight W(k)/M(k)
    A = X[:, :25]  # member 1, 25 curves
    B = X[:, 25:40] + 60  # member 2, 15 curves, higher, overlapping member 1

    def perCurve(W):
        return np.concatenate([np.full(25, W[0] / 25), np.full(15, W[1] / 15)])

    AB = np.hstack([A, B])

    def mix(W):
        return wq(AB, p, perCurve(W))

    check(_maxdiff(mix([1, 0]), rowq(A, p)) < 1e-10, "weight 1 on a member gives that member")
    check(_maxdiff(mix([0, 1]), rowq(B, p)) < 1e-10, "weight 1 on the other member gives the other member")
    qm = mix([0.5, 0.5])
    check(
        _maxdiff(qm, rowq(AB, p)) > 1e-3,
        "members with different numbers of curves: equal weights are not the pooled curves",
    )
    # equal weights: half the probability on each member, whatever its number of curves
    median = qm[:, p == 0.5][:, 0]
    below = np.array([0.5 * np.mean(A[i, :] <= median[i]) + 0.5 * np.mean(B[i, :] <= median[i]) for i in range(T)])
    check(bool(np.all(np.abs(below - 0.5) <= 0.5 / 15 + 1e-12)), "the weighted median splits the mixture in halves")
    # same number of curves and equal weights: simply all curves together
    A15B = np.hstack([X[:, :15], B])
    check(
        _maxdiff(wq(A15B, p, np.full(30, 0.5 / 15)), rowq(A15B, p)) < 1e-10,
        "equal weights and equal numbers of curves give the pooled curves",
    )
    # a member above the other: every quantile rises with its weight
    Bhigh = X[:, 25:40] + 200
    ABhigh = np.hstack([A, Bhigh])
    m1 = wq(ABhigh, p, perCurve([0.9, 0.1]))
    m2 = wq(ABhigh, p, perCurve([0.5, 0.5]))
    m3 = wq(ABhigh, p, perCurve([0.1, 0.9]))
    check(
        bool(np.all((m1 <= m2 + 1e-10) & (m2 <= m3 + 1e-10))) and _maxdiff(m1, m3) > 1,
        "more weight on the higher member raises every quantile",
    )
    # a member with a very small weight is kept
    ends = wq(ABhigh, [0, 1], perCurve([1 - 1e-6, 1e-6]))
    check(
        _maxdiff(ends, np.column_stack([A.min(axis=1), Bhigh.max(axis=1)])) < 1e-10,
        "a member with a very small weight still enters the ensemble",
    )

    # 7. weights of the member models
    RMSES = np.array([[3, 100, 1, -1500.2], [4, 80, 1, -1498.7], [2, 150, 2, -1490.1], [4, 200, 3, -1481.0]])
    ranks = [1, 2, 3, 4]
    check(_maxdiff(spatialWaveEnsembleWeights(-1, RMSES, ranks), np.ones(4) / 4) < 1e-12, "code -1: equal weights")
    a = RMSES[:, 3]
    rl = np.exp(-(a - np.min(a)) / 2)
    wA = spatialWaveEnsembleWeights(1, RMSES, ranks)
    check(_maxdiff(wA, rl / np.sum(rl)) < 1e-12 and abs(np.sum(wA) - 1) < 1e-12, "code 1: Akaike weights")
    shifted = RMSES.copy()
    shifted[:, 3] += 5000
    check(
        _maxdiff(spatialWaveEnsembleWeights(1, shifted, ranks), wA) < 1e-9,
        "code 1: a constant added to AICc changes nothing",
    )
    w31 = spatialWaveEnsembleWeights(1, RMSES, [3, 1])
    a31 = a[[2, 0]]
    rl31 = np.exp(-(a31 - np.min(a31)) / 2)
    check(_maxdiff(w31, rl31 / np.sum(rl31)) < 1e-12, "weights follow the order of the selected ranks")
    w00, warningId = _warningOf(lambda: spatialWaveEnsembleWeights(0, RMSES, ranks))
    check(_maxdiff(w00, wA) < 1e-12, "code 0: Akaike weights (AICc below zero no longer stops the run)")
    check(warningId == "SpatialWave:WeightCodeZero", "code 0 warns")
    _, warningId = _warningOf(lambda: spatialWaveEnsembleWeights(1, RMSES, ranks))
    check(warningId == "", "code 1 does not warn")
    score = np.array([2.0, 4, 4, 8])
    expected = np.array([4.0, 2, 2, 1]) / 9
    check(
        _maxdiff(spatialWaveEnsembleWeights(2, RMSES, ranks, score, None), expected) < 1e-12,
        "code 2: proportional to 1/WISC",
    )
    check(
        _maxdiff(spatialWaveEnsembleWeights(3, RMSES, ranks, score, None), np.exp(-score/4)/np.exp(-score/4).sum()) < 1e-12,
        "code 3: softmax calibration WIS",
    )
    weightsError = "SpatialWave:EnsembleWeights"
    check(
        _fails(lambda: spatialWaveEnsembleWeights(2, RMSES, ranks, [2, 0, 4, 8], None), weightsError),
        "code 2: a score of 0 is an error (scoring off)",
    )
    check(
        _fails(lambda: spatialWaveEnsembleWeights(2, RMSES, ranks, [2, np.nan, 4, 8], None), weightsError),
        "code 2: a NaN score is an error",
    )
    check(
        _fails(lambda: spatialWaveEnsembleWeights(2, RMSES, ranks, [2, 4, 8], None), weightsError),
        "code 2: one score per member",
    )
    check(_fails(lambda: spatialWaveEnsembleWeights(4, RMSES, ranks), weightsError), "an unknown code is an error")
    check(
        _fails(lambda: spatialWaveEnsembleWeights(1, RMSES, [1, 9]), "SpatialWave:InvalidModelSelection"),
        "a rank outside the ranking is an error",
    )

    # 8. scores: equal weights give the scores of the unweighted call
    tc = 6  # calibration points; T-tc forecast points
    curves1 = np.abs(X)  # model trajectories
    curves2 = np.abs(X + 3 * np.cos(2.3 * tt + nn))  # predictive curves
    data1 = np.column_stack([np.arange(tc, dtype=float), 100 + 10 * np.arange(1, tc + 1.0)])
    datalatest = np.column_stack([np.arange(T, dtype=float), 100 + 10 * np.arange(1, T + 1.0)])
    h = T - tc
    equal = np.ones(N) / N
    a1, a2, a3 = computeQuantiles(data1, curves2, h)
    b1, b2, b3 = computeQuantiles(data1, curves2, h, equal)
    check(
        _maxdiff(a1, b1) < 1e-9 and _maxdiff(a2, b2) < 1e-9 and np.array_equal(a3, b3),
        "computeQuantiles: equal weights give the unweighted quantiles",
    )
    sa = _quiet(computeWIS, data1, datalatest, curves2, h)
    sb = _quiet(computeWIS, data1, datalatest, curves2, h, equal)
    check(
        all(_maxdiff(u, v) < 1e-9 for u, v in zip(sa, sb)), "computeWIS: equal weights give the unweighted scores"
    )
    sa = _quiet(computeforecastperformance, data1, datalatest, curves1, curves2, h)
    sb = _quiet(computeforecastperformance, data1, datalatest, curves1, curves2, h, equal, equal)
    check(
        all(_maxdiff(u, v) < 1e-9 for u, v in zip(sa, sb)),
        "computeforecastperformance: equal weights give the unweighted scores",
    )

    # 9. scores: all the weight on a member gives the scores of that member alone
    wm = np.concatenate([np.ones(25) / 25, np.zeros(15)])
    sm = _quiet(computeWIS, data1, datalatest, curves2, h, wm)
    s1 = _quiet(computeWIS, data1, datalatest, curves2[:, :25], h)
    check(
        _maxdiff(sm[0], s1[0]) < 1e-9 and _maxdiff(sm[1], s1[1]) < 1e-9,
        "computeWIS: all the weight on a member gives the WIS of that member",
    )
    sm = _quiet(computeforecastperformance, data1, datalatest, curves1, curves2, h, wm, wm)
    s1 = _quiet(computeforecastperformance, data1, datalatest, curves1[:, :25], curves2[:, :25], h)
    check(
        all(_maxdiff(u, v) < 1e-9 for u, v in zip(sm, s1)),
        "computeforecastperformance: all the weight on a member gives the scores of that member",
    )

    # 10. scores: a weighted ensemble scores differently from the pooled curves
    wu = perCurve([0.8, 0.2])
    su = _quiet(computeWIS, data1, datalatest, AB, h, wu)
    sp = _quiet(computeWIS, data1, datalatest, AB, h)
    check(
        _maxdiff(su[0], sp[0]) > 1e-6 and _maxdiff(su[1], sp[1]) > 1e-6, "computeWIS: the weights reach the score"
    )
    if verbose:
        print("spatialWaveEnsembleCheck: %d checks passed." % len(report))
    return report


# <============================================================================>
# <=============================== Fit diagnostic =============================>
# <============================================================================>


def spatialWaveFitDiagnostic(verbose=True):
    """How the fit layer converges on one small problem.

    Port of ``tests/spatialWaveFitDiagnostic.m``. Fits a two-sub-epidemic
    model (all start at the first time point) to a series made from known
    parameters, under several settings, and prints one line per fit. Two
    series: the model curve itself, and the same curve with a fixed +/-15%
    disturbance. Compare the noisy fit's sum of squared errors (SSE) with
    the SSE of the true parameters. For the exact curve the reference SSE
    is zero, so use absolute SSE and parameter error. Check ``info.success``
    separately in both cases.

    Each case starts from its own copy of the same random stream. The
    noiseless cases use a smaller, symmetric difference step to resolve
    the steep log(SSE) objective near an exact fit.

    Returns a list of Structs: ``name``, ``P``, ``sse``, ``sseTruth``,
    ``parameterError``, ``info``.
    """
    t = np.arange(0, 41.0)
    truth = np.array([0.3, 0.9, 1, 1000, 0.3, 0, 0])
    _, _, clean, _, _ = simulateSpatialWave(t, 5, 2, 1, 0, 1, 1, truth[0], truth[1], truth[2], truth[3], truth[4])
    k = np.arange(1, t.size + 1.0)
    noisy = clean * (1 + 0.15 * np.sin(1.7 * k))
    noisy[0] = clean[0]
    base = Struct(spatialWaveFitSettings())
    base.useParallel = False
    cases = [
        ("A  no noise, polish off, 1 random start, 1 pass", clean, False, 1, 1),
        ("B  no noise, polish on,  1 random start, 1 pass", clean, True, 1, 1),
        ("C  noise,    polish off, 1 random start, 1 pass", noisy, False, 1, 1),
        ("D  noise,    polish on,  1 random start, 1 pass", noisy, True, 1, 1),
        ("E  noise,    polish on,  5 random starts, default passes", noisy, True, 5, base.fitMaxAttempts),
        ("F  no noise, polish on,  5 random starts, default passes", clean, True, 5, base.fitMaxAttempts),
    ]
    if verbose:
        print("%-58s %11s %11s %9s %8s %7s %6s %9s %7s %6s"
              % ("case", "SSE fit", "SSE truth", "ratio", "par.err", "runs", "agree", "gradient", "polish", "sec"))  # fmt: skip
    results = []
    free = [0, 1, 3, 4]
    for name, y, polish, nStarts, attempts in cases:
        S = Struct(base)
        S.polish = polish
        S.fitMaxAttempts = attempts
        LB, UB, isLog, z0 = spatialWaveSearchSpace(y, 1, 0, S)
        context = Struct(
            timevect=t, ydata=y, I0=5, npatches=2, onset_fixed=1, onset_thr=0, flag1=1, typedecline1=1, method1=0,
            odeOptions=spatialWaveOdeOptions(),
        )  # fmt: skip
        sseTruth, _ = spatialWaveObjective(truth, context)
        if sseTruth == 0:
            # The usual forward step can straddle the minimum as SSE tends
            # to zero. Keep this change local to the exact-curve diagnostic.
            S.optimOptions = dict(
                base.optimOptions, FiniteDifferenceType="central",
                FiniteDifferenceStepSize=math.sqrt(np.finfo(float).eps),
            )
        start = time.time()
        P, fval, info = fitSpatialWaveModel(context, z0, LB, UB, isLog, None, nStarts, S, rng=1)
        seconds = time.time() - start
        parameterError = float(np.max(np.abs(P[free] - truth[free]) / truth[free])) if info.success else math.nan
        polishText = "no"
        if info.polish.run and info.polish.improved:
            polishText = "better"
        elif info.polish.run:
            polishText = "ran"
        if verbose:
            ratio = "%.3g" % (fval / sseTruth) if sseTruth > 0 else "n/a"
            print("%-58s %11.4g %11.4g %9s %8.2g %3d/%-3d %6.2f %9.2g %7s %6.1f"
                  % (name, fval, sseTruth, ratio, parameterError,
                     info.nConvergedRuns, info.nLocalRuns, info.startAgreement, info.gradientInfNorm, polishText,
                     seconds))  # fmt: skip
            print("     [r p K q] = %s   exit flag %g" % (mat2str(P[free], 5), info.exitflag))
        results.append(Struct(name=name, P=P, sse=fval, sseTruth=sseTruth, parameterError=parameterError, info=info))
    if verbose:
        print("True [r p K q] = %s" % mat2str(truth[free], 5))
    return results
