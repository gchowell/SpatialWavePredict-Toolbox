"""Plots and tables of a saved fit: model fit, rankings, reproduction number,
and the standalone curve plotters.

Ports of ``plotFit_SW_subepidemicFramework.m``,
``plotRankings_SW_subepidemicFramework.m``, ``plotReproductionNumber_SW.m``,
``spatialWaveReproductionNumber.m``, ``plot_SW_subepidemic.m``,
``plot_SW_illustrate_profiles.m`` and
``plotModifiedLogisticGrowthPatchMethods1.m``.

Figures are numbered as in MATLAB and are never shown by the functions: call
``matplotlib.pyplot.show()`` or save them (``plt.figure(101).savefig(...)``).
"""

from __future__ import annotations

import numpy as np

from ._exports import RunExport

from .aicc import criterion_labels, spatialWaveErrorStructure
from .errors import SpatialWaveError, spatialWaveWarning
from .figures import (
    COMPONENT_COLORS,
    FONT_SIZE,
    GRAY7,
    fitted_line,
    histogram,
    plot_curves,
    spatialWavePanelGrid,
)
from .fit_guard import read_completed_fit
from .forecast import DOUBLING_NAMES, _doubling_summary, _load_rank, _score_figure
from .identifiability import spatialWavePrintPII, spatialWaveSavedIdentifiability, spatialWaveStructuralDiagnostics
from .io import OutputNames, writetable
from .likelihood import getSpatialWaveObjective
from .parameters import parameter_mask
from .model import (
    getsubepidemicsizesFinite,
    simulateSpatialWave,
    spatialWaveForecastExtraPatches,
    spatialWaveIncidence,
)
from .optionsets import options as default_options
from .optionsets import options_forecast as default_options_forecast
from .optionsets import options_Rt_sw as default_options_Rt
from .optionsets import resolve_options
from .ranking import assertSpatialWaveFitIdentity
from .rt import spatialWaveRt
from .scores import _clip0, computeforecastperformance, computeWIS
from .settings import resolve_fit_settings
from .utils import Struct, cadtemporal_of, mat2str, num2ordinal, num2str, quantile
from .weekday import spatialWaveWeekdayCurve, spatialWaveWeekdayFactors


def _area_and_date(opts, outbreakx_pass, caddate1_pass):
    outbreakx = opts.outbreakx if outbreakx_pass is None or np.size(outbreakx_pass) == 0 else outbreakx_pass
    outbreakx = int(np.asarray(outbreakx).ravel()[0])
    caddate1 = opts.caddate1 if caddate1_pass is None or caddate1_pass == "" else caddate1_pass
    return outbreakx, caddate1


def _ci(values):
    """[mean, 2.5% quantile, 97.5% quantile] of a sample."""
    return [float(np.mean(values)), quantile(values, 0.025), quantile(values, 0.975)]


def _label(name, ci, digits):
    """``name=mean(95%CI:LB,UB)`` with MATLAB's ``num2str(x, digits)``."""
    return "%s=%s(95%%CI:%s,%s)" % (name, num2str(ci[0], digits), num2str(ci[1], digits), num2str(ci[2], digits))


# <============================================================================>
# <================================ Model fit =================================>
# <============================================================================>


def plotFit_SW_subepidemicFramework(
    outbreakx_pass=None,
    caddate1_pass=None,
    options=None,
    fit_settings=None,
    output_dir="./output",
    plot=True,
    verbose=True,
    *,
    input_dir="./input",
):
    """Plot the fit of the ranked models and write their parameter tables.

    Use the same ``input_dir`` as the fit to check for corrections to the
    calibration counts. The saved calibration is used if the file is absent.

    Port of ``plotFit_SW_subepidemicFramework.m``. Run
    :func:`Run_SW_subepidemicFramework` with the same options first.

    Figures: 100+k for ranked model k: the bootstrap distributions of r, p, K
    and q (red dashed line: 95% interval; black dashed line: the fitted
    estimate), the fit with the bootstrap data, the sub-epidemics of every
    refit and the residuals; 200+k, the number of sub-epidemics and the size
    of the wave the refits imply; 300, the calibration scores; 400, the
    parameter estimates across the ranked models; 500, the number of
    sub-epidemics and the wave size across the ranked models.

    Files (names as in MATLAB): ``doublingTimes-ranked(k)-...csv`` for each
    ranked model, ``performance-calibration-topRanked-``,
    ``parameters-topRanked-``, ``MCSES-topRanked-`` and
    ``SCIs-topRanked-...csv``.

    Returns ``performance``: one row per ranked model, ``[rank, MAE, MSE,
    coverage of the 95% PI, WIS, ranking score, relative support]`` over the
    calibration period.
    """
    opts = resolve_options(options, default_options)
    fitSettings = resolve_fit_settings(fit_settings)
    # The error structure that goes with the estimation method, as in the fit
    # driver, so the file names below match those of the fit.
    opts = opts.replace(dist1=spatialWaveErrorStructure(opts.method1, opts.dist1))
    outbreakx, caddate1 = _area_and_date(opts, outbreakx_pass, caddate1_pass)

    caddisease = opts.caddisease
    datatype = opts.datatype
    DT = opts.DT
    method1 = opts.method1
    labels = criterion_labels(method1)
    onset_fixed = opts.onset_fixed
    flag1 = opts.flag1

    names = OutputNames(opts, outbreakx, caddate1, output_dir)
    finalRanking = read_completed_fit(names, opts, input_dir)
    archive = RunExport(output_dir, "fit-report", finalRanking.fitRunId)
    issued = OutputNames(opts, outbreakx, caddate1, archive.folder)
    topmodels1 = list(range(1, min(opts.topmodelsx, finalRanking.numModels) + 1))

    MAES, MSES, PIS, WISS = [], [], [], []
    AICc_rank1, relativelik_rank1 = [], []
    param_rows = {name: [] for name in ("r", "p", "a", "K0", "q", "alpha", "d")}
    MCSES = []
    numsubepidemicss, totepisizess = [], []

    if plot:
        import matplotlib.pyplot as plt

        plt.close("all")
        fs = FONT_SIZE

    for rank1 in topmodels1:
        S = _load_rank(names, rank1)
        assertSpatialWaveFitIdentity(S.raw, rank1, finalRanking)
        data1 = S.data1
        Phatss = S.Phatss
        curves = S.curves
        P0 = S.P0
        bestfit = S.bestfit
        onset_thr = S.onset_thr
        typedecline1 = S.typedecline1
        M = Phatss.shape[0]
        patchCap = S.fitResult.patchCap

        # Day-of-week factors of the fit (None settings: a fit saved before they existed).
        weekdayCurve = spatialWaveWeekdayCurve(
            spatialWaveWeekdayFactors(data1[:, 1], S.fitSettings), data1.shape[0]
        )

        # Identifiability report of this ranked model, from the saved refits
        # and search bounds, with the report settings in force now.
        piiOne = spatialWaveSavedIdentifiability(Phatss, P0, S.bootstrapDiagnostics, fitSettings, S.fitResult.patchCap, fitResult=S.fitResult)
        if piiOne is not None and verbose:
            spatialWavePrintPII(piiOne, "Parameter identifiability (PII) of ranked model %d" % rank1)

        AICc_rank1.append([rank1, S.AICc_best])
        relativelik_rank1.append([rank1, S.relativelik_i[rank1 - 1]])

        timevect = data1[:, 0]

        support = piiOne.structural if piiOne is not None else spatialWaveStructuralDiagnostics(S.fitResult)
        used = parameter_mask(flag1, method1, patchCap)
        used[4] = used[4] and support.qStatus == "conditional"
        cis = [_ci(Phatss[:, k]) if used[k] else [np.nan] * 3 for k in range(7)]
        for name, ci in zip(param_rows, cis):
            param_rows[name].append([rank1] + ci)
        # Keep the same CSV columns, without reporting simulator placeholders.
        mcse = np.std(Phatss, axis=0, ddof=1) / np.sqrt(M) if M > 1 else np.zeros(7)
        mcse[~used] = np.nan
        MCSES.append([rank1] + mcse.tolist())

        titles = []
        for k, name in enumerate(("r", "p", "a", "K", "q")):
            status = support.qStatus if k == 4 else "not applicable"
            titles.append(_label(name, cis[k], 2 if k < 3 else 3) if used[k] else "%s (%s)" % (name, status))
        cad1, cad2, _, cad4, cad5 = titles
        if verbose:
            print("Ranked model %d: %s" % (rank1, "  ".join(titles)))
            if used[5]:
                print("  %s" % _label("alpha", cis[5], 3))
            if used[6]:
                print("  %s" % _label("d", cis[6], 3))

        # <========================================================================================>
        # <======================= Simulate the curve of every bootstrap refit ====================>
        # <========================================================================================>
        I0fit = data1[0, 1] if weekdayCurve is None else data1[0, 1] / weekdayCurve[0]
        fittedcurves = np.zeros((timevect.size, M))
        components = [[] for _ in range(patchCap)]
        for realization in range(M):
            r_hat, p_hat, a_hat, K_hat, q_hat = (float(v) for v in Phatss[realization, :5])
            _, x, totinc, patchIncidence, _ = simulateSpatialWave(
                timevect, I0fit, patchCap, onset_fixed, onset_thr, flag1, typedecline1, r_hat, p_hat, a_hat, K_hat,
                q_hat,
            )  # fmt: skip
            if weekdayCurve is not None:  # the curves on the scale of the data
                totinc = totinc * weekdayCurve
                patchIncidence = patchIncidence * weekdayCurve[:, None]
            for j in range(patchCap):
                components[j].append(patchIncidence[:, j])
            fittedcurves[:, realization] = totinc

        calibration_point = _clip0(quantile(curves, 0.5, axis=1))
        LB1 = _clip0(quantile(curves, 0.025, axis=1))
        UB1 = _clip0(quantile(curves, 0.975, axis=1))
        resid1 = bestfit - data1[:, 1]

        if plot:
            fig = plt.figure(100 + rank1, figsize=(19, 9.5))
            for k, (column, label, top, letter) in enumerate(
                ((0, cad1, 120, "r"), (1, cad2, 120, "p"), (3, cad4, 120, "K"), (4, cad5, 200, "q"))
            ):
                ax = fig.add_subplot(2, 4, k + 1)
                if not used[column]:
                    ax.set_title(label)
                    ax.set_axis_off()
                    continue
                histogram(ax, Phatss[:, column])
                ax.set_xlabel(letter, fontsize=fs)
                ax.set_ylabel("Frequency", fontsize=fs)
                ax.set_title(label, fontsize=fs - 1, fontweight="bold")
                ci = cis[column]
                ax.plot([ci[1], ci[2]], [10, 10], "r--", linewidth=2)
                fitted_line(ax, P0, column, top)
                ax.tick_params(labelsize=fs - 2)

            ax = fig.add_subplot(2, 4, 5)
            plot_curves(ax, timevect, curves, "c")
            ax.plot(timevect, calibration_point, "r--", linewidth=2)
            ax.plot(timevect, LB1, "r--", linewidth=2)
            ax.plot(timevect, UB1, "r--", linewidth=2)
            ax.plot(timevect, data1[:, 1], "ko", markerfacecolor="none", markeredgewidth=1.5)
            ax.set_xlabel("Time", fontsize=fs)
            ax.set_ylabel("%s %s" % (caddisease, datatype), fontsize=fs)
            ax.set_xlim(timevect[0], timevect[-1])
            ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=fs - 2)

            ax = fig.add_subplot(2, 4, 6)
            for j in range(min(patchCap, 35)):
                plot_curves(ax, timevect, np.column_stack(components[j]), COMPONENT_COLORS[j % 7])
            plot_curves(ax, timevect, fittedcurves, GRAY7)
            ax.plot(timevect, data1[:, 1], "ko", markerfacecolor="none", markeredgewidth=1.5)
            ax.set_xlabel("Time", fontsize=fs)
            ax.set_ylabel("%s %s" % (caddisease, datatype), fontsize=fs)
            ax.set_xlim(timevect[0], timevect[-1])
            ax.set_ylim(bottom=0)
            ax.set_title("%s Selected Refit" % num2ordinal(rank1), fontsize=fs, fontweight="bold")
            ax.tick_params(labelsize=fs - 2)

            ax = fig.add_subplot(2, 4, (7, 8))
            markerline, _, _ = ax.stem(timevect, resid1, linefmt="b-", markerfmt="bo", basefmt="k-")
            markerline.set_markerfacecolor("none")
            ax.set_xlabel("Time", fontsize=fs)
            ax.set_ylabel("Residuals", fontsize=fs)
            ax.set_xlim(timevect[0], timevect[-1])
            ax.tick_params(labelsize=fs - 2)
            fig.set_facecolor("white")
            fig.tight_layout()

        # <========================================================================================>
        # <=========================== Calibration performance ====================================>
        # <========================================================================================>
        r = computeforecastperformance(data1, data1, calibration_point, curves, 0)
        WISC, _, _, _ = computeWIS(data1, data1, curves, 0)
        MSES.append(r[1])
        MAES.append(r[2])
        PIS.append(r[3])
        WISS.append(WISC)

        # <========================================================================================>
        # <================================ Doubling times ========================================>
        # <========================================================================================>
        seq_doublingtimes, param_doubling = _doubling_summary(fittedcurves, DT, M)
        if verbose:
            print(
                "Doubling time of ranked model %d, mean (95%% CI): %.4g (%.4g, %.4g)"
                % (rank1, param_doubling[0], param_doubling[1], param_doubling[2])
            )
        writetable(issued.csv("doublingTimes-ranked(%s)" % num2str(rank1)), seq_doublingtimes, DOUBLING_NAMES)

        # <========================================================================================>
        # <================= Number of sub-epidemics and size of the epidemic wave ================>
        # <========================================================================================>
        # What the refits imply for the whole wave, with the limit the forecast uses.
        if flag1 == 0:
            numsubepidemicss.append([rank1, np.nan, np.nan, np.nan])
            totepisizess.append([rank1, np.nan, np.nan, np.nan])
            continue  # capacity-based final-size summaries do not apply to generalized growth
        numsubepidemics1 = np.zeros(M)
        totepisize1 = np.zeros(M)
        for i in range(M):
            maxPatches1 = patchCap
            if onset_fixed == 0 and maxPatches1 > 1 and onset_thr > 1:
                maxPatches1 = maxPatches1 + spatialWaveForecastExtraPatches()
            Ks, _, n = getsubepidemicsizesFinite(Phatss[i, 3], onset_thr, Phatss[i, 4], typedecline1, maxPatches1)
            numsubepidemics1[i] = n
            totepisize1[i] = float(np.sum(Ks))
        param1 = [float(np.median(numsubepidemics1)), quantile(numsubepidemics1, 0.025), quantile(numsubepidemics1, 0.975)]
        param2 = [float(np.median(totepisize1)), quantile(totepisize1, 0.025), quantile(totepisize1, 0.975)]
        numsubepidemicss.append([rank1] + param1)
        totepisizess.append([rank1] + param2)
        if verbose:
            print(
                "  number of sub-epidemics, median (95%% CI): %g (%g, %g); epidemic wave size: %.4g (%.4g, %.4g)"
                % (param1[0], param1[1], param1[2], param2[0], param2[1], param2[2])
            )

        if plot:
            fig = plt.figure(200 + rank1, figsize=(13, 5))
            for k, (values, param, label) in enumerate(
                ((numsubepidemics1, param1, "Number of sub-epidemics"), (totepisize1, param2, "Epidemic wave size"))
            ):
                ax = fig.add_subplot(1, 2, k + 1)
                histogram(ax, values)
                ax.plot([param[1], param[2]], [20, 20], "r--", linewidth=2)
                yl = ax.get_ylim()
                ax.plot([param[0], param[0]], [0, 250], "r--", linewidth=2)
                ax.set_ylim(yl)
                ax.set_xlabel(label, fontsize=fs)
                ax.set_ylabel("Frequency", fontsize=fs)
                ax.tick_params(labelsize=fs - 2)
                if k == 0:
                    ax.set_title("%s Selected Refit" % num2ordinal(rank1), fontsize=fs, fontweight="bold")
                else:
                    ax.set_title(
                        "Epidemic wave size=%s(95%%CI:%s,%s)"
                        % (num2str(param2[0], 2), num2str(param2[1], 2), num2str(param2[2], 2)),
                        fontsize=fs - 1, fontweight="bold",
                    )  # fmt: skip
            fig.set_facecolor("white")
            fig.tight_layout()

    ranks = np.array(topmodels1, dtype=float)
    AICc_rank1 = np.array(AICc_rank1, dtype=float).reshape(-1, 2)
    relativelik_rank1 = np.array(relativelik_rank1, dtype=float).reshape(-1, 2)
    P = {name: np.array(rows, dtype=float).reshape(-1, 4) for name, rows in param_rows.items()}
    MCSES = np.array(MCSES, dtype=float).reshape(-1, 8)
    numsubepidemicss = np.array(numsubepidemicss, dtype=float).reshape(-1, 4)
    totepisizess = np.array(totepisizess, dtype=float).reshape(-1, 4)

    if plot:
        _score_figure(300, ranks, [MAES, MSES, PIS, WISS], "Rank among selected refits")

    # <=============================================================================================>
    # <============= Save file with top-ranked models' performance metrics (calibration) ===========>
    # <=============================================================================================>
    performance = np.column_stack([ranks, MAES, MSES, PIS, WISS, AICc_rank1[:, 1], relativelik_rank1[:, 1]])
    writetable(issued.csv("performance-calibration-topRanked"), performance,
               ["i_th-ranked model", "MAE", "MSE", "Coverage 95%PI", "WIS", labels.score, labels.support])  # fmt: skip

    if plot:
        fig = plt.figure(400, figsize=(12, 10))
        fig.clf()
        for k, (name, label) in enumerate((("r", "r"), ("p", "p"), ("a", "a"), ("K0", "$K_0$"), ("q", "q"))):
            ax = fig.add_subplot(3, 2, k + 1)
            if not np.isfinite(P[name][:, 1]).any():
                ax.set_axis_off()
                ax.set_title("q (unavailable)" if name == "q" else "%s (not applicable)" % label)
                continue
            ax.plot(P[name][:, 0], P[name][:, 1:], "-o", linewidth=2)
            ax.set_xlabel("Rank among selected refits", fontsize=fs)
            ax.set_ylabel(label, fontsize=fs)
            ax.tick_params(labelsize=fs - 2)
            if k == 0:
                ax.legend(["mean", "95% CI LB", "95% CI UB"], fontsize=fs - 3)
        fig.set_facecolor("white")
        fig.tight_layout()

        fig = plt.figure(500, figsize=(12, 5))
        fig.clf()
        for k, (block, label) in enumerate(((numsubepidemicss, "Number of sub-epidemics"), (totepisizess, "Epidemic wave size"))):
            ax = fig.add_subplot(1, 2, k + 1)
            ax.plot(block[:, 0], block[:, 1:], "-o", linewidth=2)
            ax.set_xlabel("Rank among selected refits", fontsize=fs)
            ax.set_ylabel(label, fontsize=fs)
            ax.tick_params(labelsize=fs - 2)
        fig.set_facecolor("white")
        fig.tight_layout()

    # <=============================================================================================>
    # <========== Save files with the parameters, their Monte Carlo errors and their SCIs ==========>
    # <=============================================================================================>
    blocks = ["r", "p", "a", "K0", "q"]
    if method1 in (3, 4):  # save parameter alpha. VAR=mean+alpha*mean; VAR=mean+alpha*mean^2
        blocks += ["alpha"]
    elif method1 == 5:
        blocks += ["alpha", "d"]
    rollparams = np.column_stack([ranks] + [P[name][:, 1:] for name in blocks])
    parameterNames = ["i_th-ranked model"] + ["%s %s" % (name, what) for name in blocks for what in ("mean", "LB", "UB")]
    writetable(issued.csv("parameters-topRanked"), rollparams, parameterNames)
    writetable(issued.csv("MCSES-topRanked"), MCSES[:, : 1 + len(blocks)],
               ["i_th-ranked model"] + ["%s MCSE" % name for name in blocks])  # fmt: skip
    with np.errstate(divide="ignore", invalid="ignore"):
        SCIs = np.column_stack([ranks] + [np.log10(P[name][:, 3] / P[name][:, 2]) for name in blocks])
    writetable(issued.csv("SCIs-topRanked"), SCIs, ["i_th-ranked model"] + ["%s SCI" % name for name in blocks])

    archive.publish(area=outbreakx, origin=caddate1, calibrationWIS="bootstrap fit")
    return performance


# <============================================================================>
# <================================= Rankings =================================>
# <============================================================================>


def plotRankings_SW_subepidemicFramework(
    outbreakx_pass=None,
    caddate1_pass=None,
    options=None,
    output_dir="./output",
    plot=True,
    verbose=True,
    *,
    input_dir="./input",
):
    """Plot the ranked models with their sub-epidemic profiles.

    Use the same ``input_dir`` as the fit to check for corrections to the
    calibration counts. The saved calibration is used if the file is absent.

    Port of ``plotRankings_SW_subepidemicFramework.m``. Run
    :func:`Run_SW_subepidemicFramework` with the same options first.

    Figures: 99, the ranking score, relative support and its inverse of the
    ranked models; 100, one panel per ranked model with the sub-epidemics of
    its accepted fit (colors), their sum (black) and the data.

    The ranking CSV is prefixed with the criterion name. It includes rank, score,
    relative support, fit term and complexity penalty. Pearson runs also flag invalid denominators.

    Returns ``(AICcs, RelLik)`` of the ranked models.
    """
    opts = resolve_options(options, default_options)
    opts = opts.replace(dist1=spatialWaveErrorStructure(opts.method1, opts.dist1))
    outbreakx, caddate1 = _area_and_date(opts, outbreakx_pass, caddate1_pass)
    names = OutputNames(opts, outbreakx, caddate1, output_dir)

    finalRanking = read_completed_fit(names, opts, input_dir)
    archive = RunExport(output_dir, "ranking", finalRanking.fitRunId)
    issued = OutputNames(opts, outbreakx, caddate1, archive.folder)
    labels = criterion_labels(finalRanking.fits[0].method)
    RMSES = finalRanking.RMSES
    relativelik_i = finalRanking.relativelik_i
    topmodels1 = list(range(1, min(opts.topmodelsx, finalRanking.numModels) + 1))
    index = np.array(topmodels1) - 1

    data1 = finalRanking.fits[0].data
    data = data1[:, 1]
    timevect = data1[:, 0]

    AICcs = RMSES[index, 3].copy()
    RelLik = relativelik_i[index].copy()

    if plot:
        import matplotlib.pyplot as plt

        plt.close("all")
        fs = FONT_SIZE
        ranks = np.array(topmodels1)
        fig = plt.figure(99, figsize=(15, 4.5))
        for k, (values, label) in enumerate(
            ((AICcs, labels.score_title), (RelLik, labels.support_title), (1.0 / RelLik, labels.ratio_title))
        ):
            ax = fig.add_subplot(1, 3, k + 1)
            ax.plot(ranks, values, "ko-", linewidth=2)
            ax.set_xlabel("Rank among selected refits", fontsize=fs)
            ax.set_ylabel(label, fontsize=fs)
            ax.tick_params(labelsize=fs)
        fig.set_facecolor("white")
        fig.tight_layout()

        rows, cols = spatialWavePanelGrid(len(topmodels1))
        fig = plt.figure(100, figsize=(7.5 * cols, 4.5 * rows))
        # Match the reporting scale of the accepted total on weekday-adjusted fits.
        weekday = spatialWaveWeekdayFactors(data, _load_rank(names, 1).fitSettings)
        factors = spatialWaveWeekdayCurve(weekday, len(data))
        for rank in topmodels1:
            ax = fig.add_subplot(rows, cols, rank)
            npatches = int(RMSES[rank - 1, 0])
            onset_thr = float(RMSES[rank - 1, 1])
            AICc_best = float(RMSES[rank - 1, 3])
            # The exact component trajectories of the accepted score: incidence
            # without the one-case seeds of the sub-epidemics that start later.
            acceptedFit = finalRanking.fits[rank - 1]
            _, patchIncidence = spatialWaveIncidence(acceptedFit.componentCurves, acceptedFit.onsetFixed)
            if factors is not None:
                patchIncidence = patchIncidence * factors[:, None]
            for j in range(min(patchIncidence.shape[1], 35)):
                ax.plot(timevect, patchIncidence[:, j], COMPONENT_COLORS[j % 7] + "-", linewidth=2)
            ax.plot(timevect, data, "bo", markerfacecolor="none", markeredgewidth=1.5, markersize=7)
            ax.plot(timevect, acceptedFit.bestfit, "k", linewidth=3,
                    label="Sub-epidemics=%s; $C_{thr}$=%s" % (num2str(npatches), num2str(onset_thr)))  # fmt: skip
            ax.set_ylabel("Cases", fontsize=fs)
            ax.tick_params(labelsize=fs - 2)
            ax.set_title("%s Selected Refit; %s=%s" % (num2ordinal(rank), labels.score_title, num2str(AICc_best, 6)),
                         fontsize=fs, fontweight="bold")  # fmt: skip
            ax.legend(fontsize=fs - 3, loc="upper left")
            if rank > len(topmodels1) - cols:
                ax.set_xlabel("Time", fontsize=fs)
        fig.set_facecolor("white")
        fig.tight_layout()

    if verbose:
        for rank in topmodels1:
            print(
                "Ranked model %d: %d active sub-epidemic(s), C_thr = %s, decline family %d, %s = %s, "
                "%s = %.4g"
                % (rank, RMSES[rank - 1, 0], num2str(RMSES[rank - 1, 1]), RMSES[rank - 1, 2],
                   labels.score_title, num2str(RMSES[rank - 1, 3], 8), labels.support_title, relativelik_i[rank - 1])
            )  # fmt: skip

    # <=====================================================================================================>
    # <============================== Save file with top-ranked models' AICc metrics =======================>
    # <=====================================================================================================>
    performanceTop = np.column_stack([np.array(topmodels1, dtype=float), AICcs, RelLik])
    fits = finalRanking.fits[:len(index)]
    components = [(fit.AICcFitTerm, fit.AICcPenaltyTerm) for fit in fits]
    columns = ["i_th-ranked model", labels.score, labels.support, labels.fit_term, "complexity_penalty"]
    table = np.column_stack((performanceTop, components))
    if finalRanking.fits[0].method == 2:
        columns.append("pearson_denominators_valid")
        valid = [
            np.isfinite(getSpatialWaveObjective(fit.target, fit.scoringCurve, 2)[0])
            if "target" in fit else np.all(np.isfinite(fit.scoringCurve) & (fit.scoringCurve > 0))
            for fit in fits
        ]
        table = np.column_stack((table, valid))
    writetable(issued.csv(labels.score + "-topRanked"), table, columns)
    archive.publish(area=outbreakx, origin=caddate1)
    return AICcs, RelLik


# <============================================================================>
# <============================ Reproduction number ===========================>
# <============================================================================>


def _localQuantile(A, p):
    """Row-wise quantile that leaves a row of NaN as NaN."""
    q = np.full(A.shape[0], np.nan)
    for k in range(A.shape[0]):
        x = A[k, np.isfinite(A[k, :])]
        if x.size:
            q[k] = quantile(x, p)
    return q


def spatialWaveReproductionNumber(S, forecastingperiod=None, rt=None):
    """Rt of one ranked model, with uncertainty.

    Port of ``spatialWaveReproductionNumber.m``.

    ``S``  the contents of the file of a ranked model (a dict). Used:
        ``Phatss``, ``P0``, ``data1``, ``patchCap``, ``onset_fixed``,
        ``onset_thr``, ``flag1``, ``typedecline1``, and ``fitSettings`` if
        present.
    ``forecastingperiod``  time units beyond the calibration period (0 = none)
    ``rt``  dict with the fields ``type`` (1 gamma, 2 exponential, 3 delta),
        ``mean``, ``variance`` and ``minCoverage``; None reads
        :func:`options_Rt_sw`.

    The curve of every bootstrap refit is simulated over the calibration and
    forecast periods exactly as the forecast simulates it, and its Rt is
    computed by the renewal equation (:func:`spatialWaveRt`). The spread over
    the refits is the uncertainty of Rt that comes from the parameter
    estimates. Rt is computed from the model curve, without observation noise
    and without day-of-week factors.

    Returns a Struct: ``time`` (whole times 1..T), ``calibration`` (True for
    the times of the calibration period), ``estimate`` (Rt of the ranked
    fit), ``median``, ``LB``, ``UB`` (over the refits), ``aboveOne`` (share
    of the refits with Rt above 1), ``nRefits``, ``nSkipped``,
    ``firstSkipMessage``, ``firstTime`` (first time with an Rt value; NaN if
    none), ``atCalibrationEnd`` and ``atEnd`` (``[time, estimate, median, LB,
    UB, aboveOne]``), ``ts`` and ``Rss`` (the fine grid of step 0.01 and the
    Rt of every refit on it) and ``rt``. Times before ``firstTime`` hold NaN.
    """
    if forecastingperiod is None or np.size(forecastingperiod) == 0:
        forecastingperiod = 0
    ok = isinstance(forecastingperiod, (int, float, np.integer, np.floating)) and not isinstance(forecastingperiod, bool)
    if not (ok and forecastingperiod >= 0 and forecastingperiod == int(forecastingperiod)):
        raise SpatialWaveError("SpatialWave:InvalidRtSettings", "forecastingperiod must be a whole number, 0 or more.")
    forecastingperiod = int(forecastingperiod)
    if rt is None or (isinstance(rt, dict) and len(rt) == 0):
        o = default_options_Rt()
        rt = Struct(type=o.type_GId1, mean=o.mean_GI1, variance=o.var_GI1, minCoverage=o.minGIcoverage)
    rt = Struct(rt)
    for name in ("Phatss", "P0", "data1", "patchCap", "onset_fixed", "onset_thr", "flag1", "typedecline1"):
        if name not in S:
            raise SpatialWaveError(
                "SpatialWave:InvalidRtInput",
                "The fit does not hold %s. Rt needs the file of a ranked model saved by revision SW-1 or later." % name,
            )
    data1 = np.asarray(S["data1"], dtype=float).reshape(-1, 2)
    nCal = data1.shape[0]
    if nCal < 2:
        raise SpatialWaveError("SpatialWave:InvalidRtInput", "The calibration period has fewer than 2 observations.")
    timevect2 = np.arange(0, nCal + forecastingperiod, dtype=float)
    Phatss = np.asarray(S["Phatss"], dtype=float).reshape(-1, 7)
    P0 = np.asarray(S["P0"], dtype=float).ravel()
    patchCap = int(np.ravel(S["patchCap"])[0])
    onset_fixed = int(np.ravel(S["onset_fixed"])[0])
    onset_thr = float(np.ravel(S["onset_thr"])[0])
    flag1 = int(np.ravel(S["flag1"])[0])
    typedecline1 = int(np.ravel(S["typedecline1"])[0])

    # the model without the day-of-week factors (see above)
    fitSettings = S.get("fitSettings") if isinstance(S, dict) else None
    weekdayCurve = spatialWaveWeekdayCurve(spatialWaveWeekdayFactors(data1[:, 1], fitSettings), 1)
    I0 = data1[0, 1] if weekdayCurve is None else data1[0, 1] / weekdayCurve[0]
    waveExtension = dict(extraPatches=spatialWaveForecastExtraPatches(), unlockTime=float(data1[-1, 0]))

    M = Phatss.shape[0]
    columns = []
    ts = np.zeros(0)
    Rfit = None
    nSkipped = 0
    firstSkipMessage = ""
    for b in range(M + 1):
        z = P0 if b == 0 else Phatss[b - 1, :]  # b = 0: the ranked fit
        try:
            _, _, totinc, _, _ = simulateSpatialWave(
                timevect2, I0, patchCap, onset_fixed, onset_thr, flag1, typedecline1, float(z[0]), float(z[1]),
                float(z[2]), float(z[3]), float(z[4]), None, waveExtension,
            )  # fmt: skip
        except SpatialWaveError as simulationError:
            if b == 0:
                raise
            nSkipped += 1
            if not firstSkipMessage:
                firstSkipMessage = simulationError.message
            continue
        Rs, ts, _ = spatialWaveRt(timevect2, totinc, rt.type, rt.mean, rt.get("variance"), rt.get("minCoverage"))
        if b == 0:
            Rfit = Rs
        else:
            columns.append(Rs)
    Rss = np.column_stack(columns) if columns else np.zeros((Rfit.size, 0))

    # one row per whole time 1, 2, ..., T: the value at whole time j is entry 100*j
    T = timevect2.size - 1
    rowsRt = np.round(np.arange(1, T + 1) * 100).astype(int) - 1
    out = Struct()
    out.time = np.arange(1, T + 1, dtype=float)
    out.calibration = out.time <= nCal - 1
    out.estimate = Rfit[rowsRt]
    if Rss.shape[1] == 0:
        out.median = np.full(T, np.nan)
        out.LB = np.full(T, np.nan)
        out.UB = np.full(T, np.nan)
        out.aboveOne = np.full(T, np.nan)
    else:
        whole = Rss[rowsRt, :]
        out.median = _localQuantile(whole, 0.5)
        out.LB = _localQuantile(whole, 0.025)
        out.UB = _localQuantile(whole, 0.975)
        with np.errstate(invalid="ignore"):
            out.aboveOne = np.sum(whole > 1, axis=1) / np.maximum(np.sum(np.isfinite(whole), axis=1), 1)
        out.aboveOne[~np.any(np.isfinite(whole), axis=1)] = np.nan
    out.nRefits = Rss.shape[1]
    out.nSkipped = nSkipped
    out.firstSkipMessage = firstSkipMessage
    first = np.flatnonzero(np.isfinite(out.estimate))
    out.firstTime = float(out.time[first[0]]) if first.size else float("nan")
    rowCal = nCal - 2  # zero-based row of the last calibration time
    for name, row in (("atCalibrationEnd", rowCal), ("atEnd", T - 1)):
        out[name] = np.array(
            [out.time[row], out.estimate[row], out.median[row], out.LB[row], out.UB[row], out.aboveOne[row]]
        )
    out.ts = ts
    out.Rss = Rss
    out.rt = rt
    return out


def plotReproductionNumber_SW(
    outbreakx_pass=None,
    caddate1_pass=None,
    forecastingperiod_pass=None,
    options=None,
    options_forecast=None,
    options_Rt=None,
    output_dir="./output",
    plot=True,
    verbose=True,
    *,
    input_dir="./input",
):
    """Effective reproduction number of the ranked models.

    Use the same ``input_dir`` as the fit to check for corrections to the
    calibration counts. The saved calibration is used if the file is absent.

    Port of ``plotReproductionNumber_SW.m``. Reads the fit that
    :func:`Run_SW_subepidemicFramework` saved and computes, for every ranked
    model, the effective reproduction number Rt over the calibration period
    and ``forecastingperiod`` time units beyond it, with a 95% interval from
    the bootstrap refits (:func:`spatialWaveReproductionNumber`). The
    generation interval is set in ``options_Rt`` (:func:`options_Rt_sw`):
    SET IT FOR YOUR PATHOGEN.

    Files: ``Rt-ranked(k)-...csv`` (one row per time unit: time, whether it
    is in the calibration period, Rt of the ranked fit, median and 95%
    interval over the refits, share of refits with Rt above 1) and
    ``Rt-summary-...csv`` (one row per ranked model). Figure 600: one panel
    per ranked model.

    Returns ``summary``, one row per ranked model: ``[rank, time of the
    calibration end, estimate, median, LB, UB, share above 1, last time,
    estimate, median, LB, UB, share above 1]``.

    No fit is repeated. Rt comes from the model curve, so it is only as good
    as the fit, and beyond the calibration period only as good as the
    forecast; the interval reflects parameter uncertainty given the model.
    """
    opts = resolve_options(options, default_options)
    fopts = resolve_options(options_forecast, default_options_forecast)
    ropts = resolve_options(options_Rt, default_options_Rt)
    rt = Struct(type=ropts.type_GId1, mean=ropts.mean_GI1, variance=ropts.var_GI1, minCoverage=ropts.minGIcoverage)

    outbreakx, caddate1 = _area_and_date(opts, outbreakx_pass, caddate1_pass)
    forecastingperiod = fopts.forecastingperiod if forecastingperiod_pass is None else forecastingperiod_pass
    forecastingperiod = int(forecastingperiod)
    if opts.DT not in (1, 7, 365):
        raise SpatialWaveError(
            "SpatialWave:InvalidRtSettings",
            "DT = %s in options.m; the toolbox reads daily (1), weekly (7) and yearly (365) data." % mat2str(opts.DT),
        )
    cadtemporal_of(opts.DT)
    opts = opts.replace(dist1=spatialWaveErrorStructure(opts.method1, opts.dist1))
    names = OutputNames(opts, outbreakx, caddate1, output_dir)

    finalRanking = read_completed_fit(names, opts, input_dir)
    archive = RunExport(output_dir, "rt", finalRanking.fitRunId)
    issued = OutputNames(opts, outbreakx, caddate1, archive.folder)

    if verbose:
        print(
            "\nEffective reproduction number, area %d, data to %s, %d time unit(s) beyond the calibration period."
            % (outbreakx, caddate1, forecastingperiod)
        )
        generationName = {1: "gamma", 2: "exponential", 3: "fixed"}.get(rt.type, str(rt.type))
        if rt.type == 1:
            print(
                "Generation interval (options_Rt_sw.m): %s, mean %g, variance %g, in the time unit of the data."
                % (generationName, rt.mean, rt.variance)
            )
        else:
            print(
                "Generation interval (options_Rt_sw.m): %s, mean %g, in the time unit of the data."
                % (generationName, rt.mean)
            )

    summary = []
    results = []
    for rank1 in range(1, min(opts.topmodelsx, finalRanking.numModels) + 1):
        S = _load_rank(names, rank1)
        assertSpatialWaveFitIdentity(S.raw, rank1, finalRanking)
        fit = dict(
            Phatss=S.Phatss, P0=S.P0, data1=S.data1, patchCap=S.fitResult.patchCap if "fitResult" in S else S.patchCap,
            onset_fixed=S.get("onset_fixed", opts.onset_fixed), onset_thr=S.onset_thr,
            flag1=S.get("flag1", opts.flag1), typedecline1=S.typedecline1, fitSettings=S.fitSettings,
        )  # fmt: skip
        out = spatialWaveReproductionNumber(fit, forecastingperiod, rt)
        results.append(out)
        summary.append(np.concatenate([[rank1], out.atCalibrationEnd, out.atEnd]))
        table = np.column_stack(
            [out.time, out.calibration.astype(float), out.estimate, out.median, out.LB, out.UB, out.aboveOne]
        )
        writetable(
            issued.csv("Rt-ranked(%s)" % num2str(rank1), forecastingperiod), table,
            ["time", "calibration period (1/0)", "Rt of the ranked fit", "Rt median", "Rt 95% LB", "Rt 95% UB",
             "share of refits with Rt above 1"],
        )  # fmt: skip
        if np.isnan(out.firstTime):
            spatialWaveWarning(
                "SpatialWave:RtNotEstimable",
                "Ranked model %d: the curve is shorter than the generation interval needs (coverage below %g "
                "everywhere), so no Rt value is reported. Check the units and values in options_Rt_sw.m.",
                rank1, rt.minCoverage,
            )  # fmt: skip
        elif verbose:
            print(
                "Ranked model %d: Rt from time %g on (earlier values are blank: the curve does not yet cover %g "
                "of the generation interval)." % (rank1, out.firstTime, rt.minCoverage)
            )
        if out.nSkipped > 0:
            spatialWaveWarning(
                "SpatialWave:RtSkippedRefits",
                "Ranked model %d: %d of %d refits could not be simulated and are left out. First reason: %s",
                rank1, out.nSkipped, out.nSkipped + out.nRefits, out.firstSkipMessage,
            )  # fmt: skip

    summary = np.array(summary, dtype=float).reshape(-1, 13)
    writetable(
        issued.csv("Rt-summary", forecastingperiod), summary,
        ["ranked model", "calibration end (time)", "Rt fit", "Rt median", "Rt 95% LB", "Rt 95% UB", "share above 1",
         "last time", "Rt fit (last)", "Rt median (last)", "Rt 95% LB (last)", "Rt 95% UB (last)",
         "share above 1 (last)"],
    )  # fmt: skip

    if verbose and summary.shape[0]:
        print("\nRt at the end of the calibration period (time %g):" % summary[0, 1])
        print("  %-8s %10s %10s %22s %16s" % ("model", "fit", "median", "95% interval", "share above 1"))
        for row in summary:
            print("  %-8s %10.3f %10.3f %22s %16.2f"
                  % ("ranked %d" % row[0], row[2], row[3], "%.3f to %.3f" % (row[4], row[5]), row[6]))  # fmt: skip
        if forecastingperiod > 0:
            print("Rt at the end of the forecast (time %g):" % summary[0, 7])
            for row in summary:
                print("  %-8s %10.3f %10.3f %22s %16.2f"
                      % ("ranked %d" % row[0], row[8], row[9], "%.3f to %.3f" % (row[10], row[11]), row[12]))  # fmt: skip
        print(
            "Rt is computed from the fitted model curve under the generation interval above. The interval reflects "
            "the uncertainty of the parameter estimates given the model; beyond the calibration period Rt is only "
            "as good as the forecast."
        )

    # ---- figure: one panel per ranked model
    if plot and results:
        import matplotlib.pyplot as plt

        rows, cols = spatialWavePanelGrid(len(results))
        fig = plt.figure(600, figsize=(7.5 * cols, 4.2 * rows))
        fig.clf()
        for k, out in enumerate(results):
            ax = fig.add_subplot(rows, cols, k + 1)
            shown = np.isfinite(out.median)
            if np.any(shown):
                ax.plot(out.time[shown], out.UB[shown], "r--", linewidth=1)
                ax.plot(out.time[shown], out.LB[shown], "r--", linewidth=1)
                ax.plot(out.time[shown], out.median[shown], "r-", linewidth=2)
                ax.plot(out.time[shown], out.estimate[shown], "k-")
                ax.plot([out.time[0], out.time[-1]], [1, 1], "k:")
                ax.plot([out.atCalibrationEnd[0]] * 2, [0, max(float(np.max(out.UB[shown])), 1.0)], "k--")
            ax.set_xlabel("Time", fontsize=FONT_SIZE)
            ax.set_ylabel("$R_t$", fontsize=FONT_SIZE)
            ax.set_title("Ranked model %d" % (k + 1), fontsize=FONT_SIZE, fontweight="bold")
            ax.tick_params(labelsize=FONT_SIZE - 2)
        fig.set_facecolor("white")
        fig.tight_layout()

    archive.publish(area=outbreakx, origin=caddate1, horizon=forecastingperiod, generationInterval=rt)
    return summary


# <============================================================================>
# <============================ Standalone plotters ===========================>
# <============================================================================>

_MODEL_NAMES = {
    0: "Generalized Growth Model",
    1: "Generalized Logistic Growth Model",
    2: "Generalized Richards Model",
    3: "Logistic Growth Model",
    4: "Richards Model",
    5: "Gompertz Model",
}


def plot_SW_subepidemic(
    flag1_pass=None, r_pass=None, p_pass=None, a_pass=None, K_pass=None, q_pass=None, npatches_pass=None,
    onset_thr_pass=None, typedecline1_pass=None, I0_pass=None, windowsize1_pass=None, plot=True, ax=None,
):  # fmt: skip
    """Simulate and plot a spatial wave with parameter values given by the user.

    Port of ``plot_SW_subepidemic.m``.

    ``flag1_pass``  growth model (1 GLM needs r, p, K, q; 2 GRM needs r, p,
        a, K, q; 3 logistic needs r, K, q; 4 Richards needs r, a, K, q)
    ``npatches_pass``  largest number of sub-epidemics
    ``onset_thr_pass``  onset threshold C_thr
    ``typedecline1_pass``  1 exponential, 2 power-law decline of the sizes
    ``I0_pass``  initial value C(0)
    ``windowsize1_pass``  duration of the simulation (time units)
    ``plot``, ``ax``  draw the curves (into ``ax``, default the current axes)

    The sub-epidemics start one after another (``onset_fixed = 0``). Returns
    ``totinc``, the incidence of the wave at the times 0, 1, ...,
    ``windowsize1``.

    MATLAB prints a note and returns nothing when a required value is
    missing, and has no case for the GGM (0) and Gompertz (5) models; here a
    missing value raises ``SpatialWave:PlotInput`` and those two models are
    simulated like the others (0 needs r, p, q and has K = 1; 5 needs r, K, q).
    """

    def given(v):
        return v is not None and np.size(v) > 0

    def need(v, text):
        if not given(v):
            raise SpatialWaveError("SpatialWave:PlotInput", "%s is required" % text)
        return float(np.ravel(v)[0])

    if not given(flag1_pass):
        raise SpatialWaveError("SpatialWave:PlotInput", "flag1 value is required")
    flag1 = int(np.ravel(flag1_pass)[0])
    if flag1 not in _MODEL_NAMES:
        raise SpatialWaveError("SpatialWave:InvalidModelFlag", "flag1 must be an integer from 0 to 5.")
    a1, p1, K1 = 1.0, 1.0, 1.0
    r1 = need(r_pass, "r value")
    if flag1 in (0, 1, 2):
        p1 = need(p_pass, "p value")
    if flag1 in (2, 4):
        a1 = need(a_pass, "a value")
    if flag1 != 0:
        K1 = need(K_pass, "K value")
    q1 = need(q_pass, "q value")
    npatches = int(need(npatches_pass, "npatches value"))
    onset_thr = need(onset_thr_pass, "onset_thr value")
    typedecline1 = int(need(typedecline1_pass, "typedecline1 value"))
    I0 = need(I0_pass, "Initial value C(0)")
    windowsize1 = need(windowsize1_pass, "Simulation duration")

    timevect = np.arange(0, int(windowsize1) + 1, dtype=float)
    # The simulator of the fit and the forecast, with sub-epidemics that start
    # one after another. The incidence of each sub-epidemic does not show its
    # one-case seed at the first time point.
    _, x, totinc, patchIncidence, _ = simulateSpatialWave(
        timevect, I0, npatches, 0, onset_thr, flag1, typedecline1, r1, p1, a1, K1, q1
    )

    if plot:
        import matplotlib.pyplot as plt

        if ax is None:
            ax = plt.gca()
        for j in range(npatches):
            ax.plot(timevect, patchIncidence[:, j], COMPONENT_COLORS[j % 7] + "-", linewidth=2)
        ax.plot(timevect, totinc, "k", linewidth=3)
        ax.set_ylabel("dC(t)/dt", fontsize=FONT_SIZE)
        ax.set_xlabel("Time", fontsize=FONT_SIZE)
        ax.tick_params(labelsize=FONT_SIZE - 2)
        ax.set_xlim(0, timevect[-1])
        ax.set_ylim(0, float(np.max(totinc)) + 10)
        ax.figure.set_facecolor("white")
    return totinc


def plot_SW_illustrate_profiles(plot=True):
    """Four spatial wave profiles that differ in the onset threshold.

    Port of ``plot_SW_illustrate_profiles.m``: a generalized logistic wave
    (r = 0.18, p = 0.9, K = 1000, q = 0.24, exponential decline, up to 8
    sub-epidemics, C(0) = 5, 200 time units) for C_thr = 50, 250, 450 and
    650, in the four panels of figure 1. Returns the four curves (columns).
    """
    legends = ["A", "B", "C", "D"]
    onset_thr = [50, 250, 450, 650]  # 50:200:4*200
    curves = []
    if plot:
        import matplotlib.pyplot as plt

        plt.close("all")
        fig = plt.figure(1, figsize=(13, 9))
    for cc1 in range(4):
        ax = fig.add_subplot(2, 2, cc1 + 1) if plot else None
        curve = plot_SW_subepidemic(1, 0.18, 0.9, None, 1000, 0.24, 8, onset_thr[cc1], 1, 5, 200, plot=plot, ax=ax)
        curves.append(curve)
        if plot:
            ax.set_title("$C_{thr}$=%s" % num2str(onset_thr[cc1]), fontsize=FONT_SIZE, fontweight="bold")
            ax.text(5, float(np.max(curve)) - 1, legends[cc1], fontsize=FONT_SIZE + 6, verticalalignment="top")
    if plot:
        fig.tight_layout()
    return np.column_stack(curves)


def plotModifiedLogisticGrowthPatchMethods1(
    z, *, flag1, method1, timevect, ydata, I0, npatches, onset_thr, typedecline1, onset_fixed
):
    """Fitting objective of the spatial wave model for a parameter vector.

    Port of ``plotModifiedLogisticGrowthPatchMethods1.m``:
    ``z = [r, p, a, K, q, alpha, d]``. The model settings and the data, which
    MATLAB reads from global variables, are keyword arguments. A parameter
    vector whose curve cannot be simulated gets the penalty 1e10.
    (:func:`spatialWaveObjective` is the objective the fit uses.)
    """
    z = np.asarray(z, dtype=float).ravel()
    try:
        _, _, totinc, _, _ = simulateSpatialWave(
            timevect, I0, npatches, onset_fixed, onset_thr, flag1, typedecline1, float(z[0]), float(z[1]),
            float(z[2]), float(z[3]), float(z[4]),
        )  # fmt: skip
    except SpatialWaveError as simulationError:
        if simulationError.identifier in (
            "SpatialWave:IncompleteIntegration", "SpatialWave:InvalidSegment", "SpatialWave:InvalidTrajectory",
            "SpatialWave:InvalidGrowthParameters", "SpatialWave:ActivationProgressFailure",
        ):  # fmt: skip
            return 1e10
        raise
    objfunction, _ = getSpatialWaveObjective(ydata, totinc, method1, float(z[-2]), float(z[-1]), conditionNB=True)
    if not np.isfinite(objfunction):
        objfunction = 1e10
    return objfunction

