"""Forecasts of the ranked models and of their ensembles, with scores.

Ports of ``plotForecast_SW_subepidemicFramework.m``,
``getensemblesubepidemics.m`` and ``spatialWaveSkippedRefits.m``.
"""

from __future__ import annotations

import os

import numpy as np

from ._exports import RunExport

from .weight_rules import ensemble_weight_rule, write_ensemble_weights

from .aicc import criterion_labels, spatialWaveErrorStructure
from .doubling import getDoublingTimeCurve
from .errors import SpatialWaveError, spatialWaveWarning
from .figures import COMPONENT_COLORS, FONT_SIZE, GRAY7, date_ticks, plot_curves, series_dates, spatialWavePanelGrid
from .fit_guard import read_completed_fit
from .identifiability import spatialWaveSavedIdentifiability, spatialWaveWritePII, structural_summary
from .io import QUANT_NAMES_RANKED, OutputNames, snapshot_rows, getData, load_mat, save_mat, writetable
from .model import simulateSpatialWave, spatialWaveForecastExtraPatches
from .noise import AddPoissonError
from .optionsets import Options, resolve_options
from .optionsets import options as default_options
from .optionsets import options_forecast as default_options_forecast
from .ranking import (
    assertSpatialWaveFitIdentity,
    load_rank_file,
    normalize_fit,
)
from .scores import (
    _clip0,
    computeforecastperformance,
    computeQuantiles,
    computeWIS,
    wis_from_quantiles,
    spatialWaveBaselineForecast,
    spatialWaveEnsembleWeights,
    spatialWaveWeightedQuantile,
)
from .settings import getSpatialWaveVerificationDate, resolve_fit_settings, spatialWaveSeed
from .utils import _stage_rng, cadtemporal_of, datevec, num2ordinal, num2str, quantile
from .weekday import spatialWaveWeekdayCurve, spatialWaveWeekdayFactors

DOUBLING_NAMES = ["i_th doubling", "db mean", "db 95%CI LB", "db 95% CI UB", "prob. i_th doubling"]
MEDIAN_COLUMNS = ["predictive_median", "model_median", "point_forecast", "point_score_uses_model_median", "predictive_mean"]
FORECAST_NAMES = ["data", "median", "LB", "UB"] + MEDIAN_COLUMNS
ACTIVATION_NAMES = ["realization", "simulationOK", "componentIndex", "activationTime", "immediateAtUnlock"]


# <============================================================================>
# <================================ Small helpers =============================>
# <============================================================================>


def _first_activation(activation, patch_cap, unlock, end):
    """First new component in this draw. Ordinary starts at the cutoff are in the fit."""
    times = np.asarray(activation.time, dtype=float).ravel()
    immediate = bool(activation.immediateAtUnlock)
    # An additional component released at unlock was unavailable in calibration.
    released = immediate & (np.arange(times.size) >= patch_cap) & (times == unlock)
    new = np.flatnonzero(((times > unlock) | released) & (times <= end))
    if not new.size:
        return np.nan, np.nan, float(immediate)
    j = new[0]  # the simulator activates components in sequence
    return j + 1, times[j], float(immediate)


def spatialWaveSkippedRefits(label, rank1, nSkipped, nRefits, firstMessage=None):
    """Report bootstrap refits whose curve could not be simulated.

    Port of ``spatialWaveSkippedRefits.m``. Nothing happens when
    ``nSkipped`` is 0. When every refit was skipped, or more than 5% of
    them, the run stops (``SpatialWave:NoForecastCurves``,
    ``SpatialWave:TooManyRefitsSkipped``); otherwise a warning
    (``SpatialWave:ForecastCurvesSkipped``) names the first failure.
    """
    maxFraction = 0.05
    if nSkipped == 0:
        return
    if not firstMessage:
        firstMessage = "(no message)"
    if nSkipped >= nRefits:
        raise SpatialWaveError(
            "SpatialWave:NoForecastCurves",
            "%s, ranked model %d: none of the %d bootstrap refits could be simulated. First failure: %s"
            % (label, rank1, nRefits, firstMessage),
        )
    if nSkipped / nRefits > maxFraction:
        raise SpatialWaveError(
            "SpatialWave:TooManyRefitsSkipped",
            "%s, ranked model %d: %d of %d bootstrap refits could not be simulated, more than %g%%. First failure: %s"
            % (label, rank1, nSkipped, nRefits, 100 * maxFraction, firstMessage),
        )
    spatialWaveWarning(
        "SpatialWave:ForecastCurvesSkipped",
        "%s, ranked model %d: %d of %d bootstrap refits could not be simulated and were left out. First failure: %s",
        label, rank1, nSkipped, nRefits, firstMessage,
    )  # fmt: skip


def _load_rank(names, rank):
    path = names.ranked_mat(rank)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "The saved fit %s was not found. Run Run_SW_subepidemicFramework with the same options first." % path
        )
    return load_rank_file(path)


def _doubling_summary(curves1, DT, M, weights=None):
    """Sequence of doubling times over the curves (columns) and their mean.

    Returns ``(seq_doublingtimes, param_doubling)``: rows ``[i, mean, 95% LB,
    95% UB, share of curves with an i-th doubling]`` and ``[mean, LB, UB]`` of
    the mean doubling time of a curve. With ``weights`` every curve enters
    with its weight (ensembles); the share is then a share of the weight.
    """
    n = curves1.shape[1]
    meandoublingtime = np.full(n, np.nan)
    doublingtimess = np.full((30, n), np.nan)
    maxd = 1
    for j in range(n):
        _, _, _, doublingtimes = getDoublingTimeCurve(np.maximum(curves1[:, j], 0), DT, 0)
        doublingtimess[: doublingtimes.size, j] = doublingtimes
        maxd = max(maxd, doublingtimes.size)
        if doublingtimes.size:
            meandoublingtime[j] = np.mean(doublingtimes)
    doublingtimess = doublingtimess[:maxd, :]

    seq = []
    for j in range(maxd):
        index1 = np.flatnonzero(~np.isnan(doublingtimess[j, :]))
        if weights is None:
            if index1.size == 0:
                seq.append([j + 1, np.nan, np.nan, np.nan, 0.0])
            else:
                v = doublingtimess[j, index1]
                seq.append([j + 1, np.mean(v), quantile(v, 0.025), quantile(v, 0.975), index1.size / M])
        else:
            if index1.size == 0:
                seq.append([j + 1, np.nan, np.nan, np.nan, 0.0])
            else:
                wj = weights[index1]
                v = doublingtimess[j, index1]
                lim = spatialWaveWeightedQuantile(v, [0.025, 0.975], wj)[0]
                seq.append([j + 1, np.sum(wj * v) / np.sum(wj), lim[0], lim[1], np.sum(wj) / np.sum(weights)])
    seq = np.array(seq, dtype=float).reshape(-1, 5)

    index1 = np.flatnonzero(~np.isnan(meandoublingtime))
    if index1.size == 0:  # no curve doubled
        param_doubling = np.array([np.nan, np.nan, np.nan])
    elif weights is None:
        v = meandoublingtime[index1]
        param_doubling = np.array([np.mean(v), quantile(v, 0.025), quantile(v, 0.975)])
    else:
        wj = weights[index1]
        v = meandoublingtime[index1]
        lim = spatialWaveWeightedQuantile(v, [0.025, 0.975], wj)[0]
        param_doubling = np.array([np.sum(wj * v) / np.sum(wj), lim[0], lim[1]])
    return seq, param_doubling


def _target_keys(first, skipped, DT, n):
    if DT == 365:
        years = int(first[0]) + skipped + np.arange(n)
        return years.reshape(-1, 1), ["year"]
    dates = series_dates(first, skipped, DT, n)
    return np.array([datevec(v) for v in dates]), ["year", "month", "day"]


def _forecast_table(first, skipped, DT, observed, median, lower, upper, model_median, predictive_mean):
    keys, names = _target_keys(first, skipped, DT, len(median))
    point = _clip0(median)
    data = np.column_stack([keys, observed, median, lower, upper, point,
                            model_median, point, np.zeros(len(median)), predictive_mean])
    return data, names + FORECAST_NAMES


def _quantile_table(first, skipped, DT, calibration, forecast):
    values = np.vstack([calibration, forecast])
    keys, names = _target_keys(first, skipped, DT, len(values))
    return np.column_stack([values, keys]), QUANT_NAMES_RANKED + names


def _predictive_mean(draws, weights=None):
    """Mean of nonnegative predictive draws, renormalizing over available draws."""
    x = np.maximum(np.asarray(draws, dtype=float), 0)
    if weights is None:
        return np.nanmean(x, axis=1)
    available = ~np.isnan(x)
    totals = available @ weights
    return np.divide(np.where(available, x, 0) @ weights, totals,
                     out=np.full(x.shape[0], np.nan), where=totals > 0)


def _interval_panel(ax, timevect2, LB1, UB1, median, data1, timevect_end, fs):
    """Gray 95% band, median, limits, data and the line at the end of the calibration period."""
    ax.fill_between(timevect2, LB1, UB1, color=(0.8, 0.8, 0.8))
    ax.plot(timevect2, median, "r-", linewidth=2)
    ax.plot(timevect2, LB1, "k--", linewidth=2)
    ax.plot(timevect2, UB1, "k--", linewidth=2)
    ax.plot(data1[:, 0], data1[:, 1], "ko", markerfacecolor="none", markeredgewidth=1.5)
    top = float(np.nanmax(UB1)) * 1.2 if np.nanmax(UB1) > 0 else 1.0
    ax.set_xlim(0, len(timevect2) - 1)
    ax.set_ylim(0, top)
    ax.plot([timevect_end, timevect_end], [0, top], "k--", linewidth=2)
    ax.tick_params(labelsize=fs - 3)


# <============================================================================>
# <================================= Ensembles ================================>
# <============================================================================>


def _scores_at_lead(issued, actual, point):
    """WIS, point forecast absolute error and 95% interval coverage per target."""
    lower, upper = issued[:, 1], issued[:, 21]
    valid = np.isfinite(actual) & np.isfinite(lower) & np.isfinite(upper)
    coverage = np.where(valid, 100.0 * ((actual >= lower) & (actual <= upper)), np.nan)
    return np.column_stack((wis_from_quantiles(issued, actual), abs(actual-point), coverage))


def getensemblesubepidemics(
    cumulative1, cadfilename1, datevecfirst1, npatches_fixed, onset_fixed, typedecline2, smoothfactor1, outbreakx,
    cadregion, caddate1, caddisease, datatype, flag1, method1, dist1, calibrationperiod1, topmodels1,
    forecastingperiod, getperformance, weight_type1, WISC_hash, WISF_hash, printscreen1, ensemblePanelGrid=None, *,
    input_dir="./input", output_dir="./output", return_point_median=False,
    forecast_dir=None, _validated_ranking=None,
):  # fmt: skip
    """Ensemble forecast of the ranked models ``topmodels1`` and its scores.

    Port of ``getensemblesubepidemics.m``. The ensemble is the mixture of its
    members: member k with weight ``w(k)``
    (:func:`spatialWaveEnsembleWeights`) gives ALL its curves, each with
    weight ``w(k)/M``; medians, intervals, quantiles and scores of the
    ensemble are weighted quantiles (:func:`spatialWaveWeightedQuantile`).

    The function reads the final ranking (``FinalFit-original-...mat``) and
    the forecast curves of the members
    (``Forecast-modifiedLogisticPatch-original-...-rank-<k>.mat``, written by
    :func:`plotForecast_SW_subepidemicFramework`). Direct calls use
    ``output_dir`` for the fit files and default to that same folder for
    ``forecast_dir``, the folder of the forecast MAT and CSV files.
    A forecast file that belongs to another fit run is refused. It writes
    ``quantile-Ensemble(k)-``, ``doublingTimes-Ensemble(k)-`` and
    ``Ensemble(k)-...csv``.

    The arguments are those of the MATLAB function; ``topmodels1`` holds the
    ONE-BASED ranks of the members, ``WISC_hash`` supplies calibration scores for codes 2 and 3.

    Returns ``(RMSECS, MSECS, MAECS, PICS, MISCS, WISC, RMSEFS, MSEFS, MAEFS,
    PIFS, MISFS, WISFS, forecast1, quantilesc, quantilesf)``; ``forecast1``
    has the columns median, upper and lower 95% limit.
    """
    # The driver already validated the complete fit once. A direct ensemble
    # call must perform the same checks before reading any prediction files.
    DT = {"daily": 1, "weekly": 7, "yearly": 365}.get(cadfilename1.partition("-")[0])
    if DT is None:
        raise SpatialWaveError("SpatialWave:IncompleteFit", "Unknown origin frequency in the fit name.")
    opts = Options(
        cumulative1=cumulative1, cadregion=cadregion, caddisease=caddisease, datatype=datatype, DT=DT,
        smoothfactor1=smoothfactor1, calibrationperiod1=calibrationperiod1, method1=method1, dist1=dist1,
        npatches_fixed=npatches_fixed, flag1=flag1, onset_fixed=onset_fixed, typedecline2=typedecline2,
        datevecfirst1=datevecfirst1,
    )
    names = OutputNames(opts, outbreakx, caddate1, output_dir)
    if names.cadfilename2 != cadfilename1:
        raise SpatialWaveError("SpatialWave:IncompleteFit", "Ensemble inputs refer to different origins.")
    finalRanking = _validated_ranking
    if finalRanking is None:
        finalRanking = read_completed_fit(names, opts, input_dir)
    if forecast_dir is not None:
        names = OutputNames(opts, outbreakx, caddate1, forecast_dir)
    RMSES = finalRanking.RMSES

    try:
        members = np.asarray(topmodels1, dtype=float).ravel()
    except (TypeError, ValueError):
        members = np.zeros(0)
    if members.size == 0 or np.any((members < 1) | (members > finalRanking.numModels) | (members != np.trunc(members))):
        raise SpatialWaveError(
            "SpatialWave:InvalidModelSelection", "Ensemble ranks must exist in the accepted-fit ranking."
        )
    topmodels1 = [int(k) for k in members]
    last = topmodels1[-1]
    index = np.array(topmodels1) - 1

    weight_type1, _ = ensemble_weight_rule(weight_type1)
    calibration_wis = np.full(len(index), np.nan)
    if WISC_hash is not None and np.size(WISC_hash):
        calibration_wis = np.asarray(WISC_hash, dtype=float).ravel()[index]
    aicc = RMSES[index, 3]
    weights1 = spatialWaveEnsembleWeights(weight_type1, RMSES, topmodels1, calibration_wis)

    ens1, ens2, w1, w2 = [], [], [], []
    timevect = None
    timevect2 = None
    timelags = 0
    data1 = None
    datevecend1 = None
    for position, rank1 in enumerate(topmodels1):
        forecastName = names.forecast_mat(forecastingperiod, rank1)
        forecastData = load_mat(forecastName)
        assertSpatialWaveFitIdentity(
            dict(fitRunId=forecastData.get("fitRunId"), fitResult=normalize_fit(forecastData.get("fitResult", {}))),
            rank1, finalRanking,
        )  # fmt: skip
        data1 = np.asarray(forecastData.data1, dtype=float).reshape(-1, 2)
        nRows = int(data1.shape[0] + forecastingperiod)
        curvesforecasts1 = np.asarray(forecastData.curvesforecasts1, dtype=float).reshape(nRows, -1)
        curvesforecasts2 = np.asarray(forecastData.curvesforecasts2, dtype=float).reshape(nRows, -1)
        datevecfirst1 = [int(v) for v in np.asarray(forecastData.datevecfirst1).ravel()]
        datevecend1 = [int(v) for v in np.asarray(forecastData.datevecend1).ravel()]
        timevect = np.asarray(forecastData.timevect, dtype=float).ravel()
        timevect2 = np.asarray(forecastData.timevect2, dtype=float).ravel()
        timelags = int(np.asarray(forecastData.timelags).ravel()[0])
        M1 = curvesforecasts1.shape[1]
        M2 = curvesforecasts2.shape[1]
        if weights1[position] > 0 and (M1 == 0 or M2 == 0):
            raise SpatialWaveError("SpatialWave:EnsembleEmpty", "A positive-weight member has no forecast curves.")
        if weights1[position] > 0:
            ens1.append(curvesforecasts1)
            w1.append(np.full(M1, weights1[position] / M1))
            ens2.append(curvesforecasts2)
            w2.append(np.full(M2, weights1[position] / M2))

    if not ens1 or not ens2:
        raise SpatialWaveError(
            "SpatialWave:EnsembleEmpty",
            "Ensemble of %d models: no member with a positive weight has forecast curves." % len(topmodels1),
        )
    curvesforecasts1 = np.hstack(ens1)
    curvesforecasts2 = np.hstack(ens2)
    ensWeights1 = np.concatenate(w1)
    ensWeights2 = np.concatenate(w2)
    ensWeights1 = ensWeights1 / np.sum(ensWeights1)
    ensWeights2 = ensWeights2 / np.sum(ensWeights2)

    ensLimits = spatialWaveWeightedQuantile(curvesforecasts2, [0.025, 0.5, 0.975], ensWeights2)
    ensMedian = ensLimits[:, 1]
    ensemble_point = _clip0(ensMedian)
    predictive_mean = _predictive_mean(curvesforecasts2, ensWeights2)
    model_median = spatialWaveWeightedQuantile(curvesforecasts1, [0.5], ensWeights1)[:, 0]
    LB1 = _clip0(ensLimits[:, 0])
    UB1 = _clip0(ensLimits[:, 2])

    cadtemporal = cadtemporal_of(DT)
    forecast1 = np.column_stack([ensemble_point, UB1, LB1])

    n_snapshot = snapshot_rows(datevecfirst1, DT, caddate1, timelags + len(data1))
    if getperformance and snapshot_rows(datevecfirst1, DT, datevecend1, publication=True) <= n_snapshot:
        getperformance = 0
    quantilesc, quantilesf, _ = computeQuantiles(data1, curvesforecasts2, forecastingperiod, ensWeights2)
    write_ensemble_weights(
        names.csv("ensemble-weights(%s)" % num2str(last), forecastingperiod, weight_type1),
        topmodels1, weight_type1, weights1, aicc, calibration_wis, method1,
    )
    writetable(
        names.csv("quantile-Ensemble(%s)" % num2str(last), forecastingperiod, weight_type1),
        *_quantile_table(datevecfirst1, timelags, DT, quantilesc, quantilesf),
    )  # fmt: skip

    ax = None
    if printscreen1:
        import matplotlib.pyplot as plt

        fig = plt.figure(500) if plt.fignum_exists(500) else plt.figure(500, figsize=(16, 9))
        if ensemblePanelGrid is None or np.size(ensemblePanelGrid) == 0:
            ensemblePanelGrid = [1, max(3, last - 1)]
        ensemblePanelGrid = [int(v) for v in ensemblePanelGrid]
        if ensemblePanelGrid[0] * ensemblePanelGrid[1] < last - 1:
            ensemblePanelGrid = [int(np.ceil((last - 1) / 3)), 3]
        ax = fig.add_subplot(ensemblePanelGrid[0], ensemblePanelGrid[1], max(last - 1, 1))
        _interval_panel(ax, timevect2, LB1, UB1, ensemble_point, data1, timevect[-1], FONT_SIZE)
        ax.set_xlabel("Time", fontsize=FONT_SIZE)
        ax.set_ylabel("%s %s" % (caddisease, datatype), fontsize=FONT_SIZE)
        date_ticks(ax, datevecfirst1, timelags, DT, timevect2.size)
        ax.set_title("Ensemble(%s)" % num2str(last), fontsize=FONT_SIZE, fontweight="bold")
        fig.set_facecolor("white")

    # <=============================================================================================>
    # <================================== Doubling times ==========================================>
    # <=============================================================================================>
    seq_doublingtimes, _ = _doubling_summary(curvesforecasts1, DT, curvesforecasts1.shape[1], ensWeights1)
    writetable(
        names.csv("doublingTimes-Ensemble(%s)" % num2str(last), forecastingperiod, weight_type1),
        seq_doublingtimes, DOUBLING_NAMES,
    )  # fmt: skip

    nan = float("nan")
    if getperformance:
        datenum1 = getSpatialWaveVerificationDate(caddate1, DT)
        data2 = np.atleast_1d(
            getData(cumulative1, cadtemporal, caddisease, datatype, cadregion, DT, datevecfirst1, datevecend1,
                    datevec(datenum1), outbreakx, forecastingperiod, input_dir)
        )  # fmt: skip
        timevectF = data1[-1, 0] + 1 + np.arange(int(forecastingperiod))
        if printscreen1 and ax is not None and np.size(data2):
            ax.plot(timevectF, data2, "ro", markerfacecolor="none", markeredgewidth=1.5)
        forecastdata = _forecast_table(
            datevecfirst1, timelags, DT, np.concatenate([data1[:, 1], data2]), ensMedian, LB1, UB1, model_median, predictive_mean
        )
        writetable(names.csv("Ensemble(%s)" % num2str(last), forecastingperiod, weight_type1), *forecastdata)  # fmt: skip
        datalatest2 = np.vstack([data1, np.column_stack([timevectF, data2])])
        (RMSECS, MSECS, MAECS, PICS, MISCS, RMSEFS, MSEFS, MAEFS, PIFS, MISFS) = computeforecastperformance(
            data1, datalatest2, ensemble_point, curvesforecasts2, forecastingperiod, None, ensWeights2
        )
        WISC, WISFS, _, _ = computeWIS(data1, datalatest2, curvesforecasts2, forecastingperiod, ensWeights2)
    else:
        RMSECS = MSECS = MAECS = PICS = MISCS = nan
        RMSEFS = MSEFS = MAEFS = PIFS = MISFS = np.array([[nan]])
        WISC = nan
        WISFS = np.array([[nan]])
        forecastdata = _forecast_table(
            datevecfirst1, timelags, DT, np.concatenate([data1[:, 1], np.full(int(forecastingperiod), nan)]),
            ensMedian, LB1, UB1, model_median, predictive_mean,
        )  # fmt: skip
        writetable(names.csv("Ensemble(%s)" % num2str(last), forecastingperiod, weight_type1), *forecastdata)  # fmt: skip

    result = (RMSECS, MSECS, MAECS, PICS, MISCS, WISC, RMSEFS, MSEFS, MAEFS, PIFS, MISFS, WISFS, forecast1,
            quantilesc, quantilesf)  # fmt: skip
    if return_point_median:
        if not getperformance or forecastingperiod == 0:
            return result + (np.empty(0),)
        forecast_rows = slice(data1.shape[0], data1.shape[0] + forecastingperiod)
        return result + (ensemble_point[forecast_rows],)
    return result


# <============================================================================>
# <============================ The forecast function =========================>
# <============================================================================>


def plotForecast_SW_subepidemicFramework(
    outbreakx_pass=None,
    caddate1_pass=None,
    forecastingperiod_pass=None,
    weight_type1_pass=None,
    options=None,
    options_forecast=None,
    fit_settings=None,
    input_dir="./input",
    output_dir="./output",
    plot=True,
    verbose=True,
    *,
    include_lead_scores=False,
    _archive_info=None,
):
    """Forecast with the ranked models and their ensembles, and score the forecasts.

    Port of ``plotForecast_SW_subepidemicFramework.m``. Run
    :func:`Run_SW_subepidemicFramework` with the same options first.

    Parameters
    ----------
    outbreakx_pass, caddate1_pass : area and date stamp (None = the options)
    forecastingperiod_pass : forecast horizon (None = ``options_forecast``)
    weight_type1_pass : ensemble weights: -1 equal, 1 exponential score weights (Akaike for likelihood fits), 2 inverse
        calibration WIS, 3 softmax calibration WIS, 0 as 1. Canonical names are also accepted.
    options, options_forecast : option objects or functions returning them
    fit_settings : fit settings (random seed, baseline window, report settings)
    input_dir, output_dir : folders of the data and of the results
    plot : draw the figures (10 ranked forecasts with sub-epidemics, 11 ranked
        forecasts with intervals, 500 ensembles, 400 and 401 scores)

    include_lead_scores : append WIS and 95% coverage (%) at the individual
        lead to the fourth return value. The default keeps its seven columns.

    Every bootstrap parameter vector of a ranked model gives one model
    trajectory over the calibration and forecast period and 20 simulated
    observation series around it. Over the calibration period the model is
    the fitted one; after it, the wave may start up to 10 further
    sub-epidemics (:func:`spatialWaveForecastExtraPatches`). Ensemble(k)
    combines ranked models 1 to k. With ``getperformance = 1`` the forecasts
    are scored against the later observations of the data file dated
    ``datevecend1``, next to a flat baseline
    (:func:`spatialWaveBaselineForecast`).

    Returns
    -------
    ``(performanceTop, performanceEns, performanceBaseline, scoresByHorizonOut, identifiabilityOut, forecastQuantilesOut)``
        ``performanceTop``: one row per ranked model, ``[rank, MAE, MSE,
        coverage of the 95% PI, WIS, ranking score, relative support]``.
        ``performanceEns``: one row per ensemble, ``[size, MAE, MSE, coverage,
        WIS]``. ``performanceBaseline``: ``[MAE, MSE, coverage, WIS]`` of the
        baseline over the full horizon. ``scoresByHorizonOut``: one row per
        model and horizon, ``[model, horizon, MAE, MSE, coverage, WIS, WIS
        relative to the baseline]``; model 0 is the baseline, k ranked model
        k, 100+k Ensemble(k); the scores of horizon h average the first h
        time units. ``identifiabilityOut``: one row per ranked model,
        ``[rank, estimated parameters, identified parameters]``.
        ``forecastQuantilesOut``: the quantile forecasts that were scored,
        rows ``[model, step, observation, 23 quantiles]``. The score outputs
        are empty when ``getperformance = 0`` or the horizon is 0.

    Files (names as in MATLAB): ``identifiability-``, ``quantile-ranked(k)-``,
    ``doublingTimes-ranked(k)-``, ``ranked(k)-``, ``quantile-Ensemble(k)-``,
    ``doublingTimes-Ensemble(k)-``, ``Ensemble(k)-``,
    ``performance-forecasting-topRanked-``, ``performance-forecasting-Ensemble-``
    and ``performance-forecasting-byHorizon-...csv``, and the forecast curves
    ``Forecast-modifiedLogisticPatch-original-...mat``.
    """
    opts = resolve_options(options, default_options)
    fopts = resolve_options(options_forecast, default_options_forecast)
    fitSettings = resolve_fit_settings(fit_settings)

    performanceTop = np.zeros((0, 7))
    performanceEns = np.zeros((0, 5))
    performanceBaseline = np.zeros(0)
    scoresByHorizonOut = np.zeros((0, 9 if include_lead_scores else 7))
    identifiabilityOut = np.zeros((0, 3))
    piiRanked, piiRanks = [], []
    forecastQuantilesOut = np.zeros((0, 26))
    scoresByHorizon = []

    # The error structure that goes with the estimation method, as in the fit
    # driver, so the file names below match those of the fit.
    dist1 = spatialWaveErrorStructure(opts.method1, opts.dist1)
    opts = opts.replace(dist1=dist1)

    # Random seed (setting rngSeed): the forecast noise repeats from run to run.
    spatialWaveSeed("Forecast", fitSettings, verbose=verbose)

    outbreakx = opts.outbreakx if outbreakx_pass is None or np.size(outbreakx_pass) == 0 else outbreakx_pass
    outbreakx = int(np.asarray(outbreakx).ravel()[0])
    caddate1 = opts.caddate1 if caddate1_pass is None or caddate1_pass == "" else caddate1_pass

    cumulative1 = opts.cumulative1
    cadregion = opts.cadregion
    caddisease = opts.caddisease
    datatype = opts.datatype
    datevecfirst1 = opts.datevecfirst1
    datevecend1 = opts.datevecend1
    DT = opts.DT
    cadtemporal = cadtemporal_of(DT)
    npatches_fixed = opts.npatches_fixed
    onset_fixed = opts.onset_fixed
    method1 = opts.method1
    labels = criterion_labels(method1)
    smoothfactor1 = opts.smoothfactor1
    calibrationperiod1 = opts.calibrationperiod1
    flag1 = opts.flag1
    typedecline2 = [int(v) for v in opts.typedecline2]

    names = OutputNames(opts, outbreakx, caddate1, output_dir)
    cadfilename2 = names.cadfilename2

    finalRanking = read_completed_fit(names, opts, input_dir)
    topmodels1 = list(range(1, min(opts.topmodelsx, finalRanking.numModels) + 1))
    if npatches_fixed == 1:
        topmodels1 = [1]

    rows, cols = spatialWavePanelGrid(len(topmodels1))
    # Grid of the ensemble figure: one panel per ensemble, three per row.
    ensemblePanelGrid = [max(1, int(np.ceil((len(topmodels1) - 1) / 3))), 3]

    getperformance = int(fopts.getperformance)
    deletetempfiles = int(fopts.deletetempfiles)
    forecastingperiod = fopts.forecastingperiod if forecastingperiod_pass is None else forecastingperiod_pass
    forecastingperiod = int(forecastingperiod)
    weight_type1, _ = ensemble_weight_rule(fopts.weight_type1 if weight_type1_pass is None else weight_type1_pass)
    printscreen1 = bool(plot)

    archive = RunExport(output_dir, "forecast", finalRanking.fitRunId)
    issued = OutputNames(opts, outbreakx, caddate1, archive.folder)
    nTop = len(topmodels1)
    WISC_hash = np.full(max(topmodels1), np.nan)  # WISC of the calibration period, for weight codes 2 and 3

    # rows [model code, value] of the scores over the calibration and the forecast period
    MSECSS, MAECSS, PICSS, WISCSS = [], [], [], []
    MSEFSS, MAEFSS, PIFSS, WISFSS = [], [], [], []
    AICc_rank1 = []
    relativelik_rank1 = []

    if printscreen1:
        import matplotlib.pyplot as plt

        plt.close("all")
        fs = FONT_SIZE
        fig10 = plt.figure(10, figsize=(16, 9))
        fig11 = plt.figure(11, figsize=(16, 9))

    datalatest2 = None
    data1 = None
    for cc1, rankx in enumerate(topmodels1, start=1):

        S = _load_rank(names, rankx)
        assertSpatialWaveFitIdentity(S.raw, rankx, finalRanking)
        if method1 == 0 and dist1 == 2 and "dispersion" not in (S.get("bootstrapDiagnostics") or {}):
            spatialWaveWarning(
                "SpatialWave:LegacyDispersion",
                "Rank %d uses its saved legacy factor. Refit to use Pearson dispersion.", rankx,
            )
        data1 = S.data1
        Phatss = S.Phatss
        M = Phatss.shape[0]
        onset_thr = S.onset_thr
        typedecline1 = S.typedecline1
        timelags = S.timelags
        n_snapshot = snapshot_rows(datevecfirst1, DT, caddate1, timelags + len(data1))
        if getperformance and snapshot_rows(datevecfirst1, DT, datevecend1, publication=True) <= n_snapshot:
            getperformance = 0
        t_window = S.t_window
        outbreak1 = S.get("outbreak1", outbreakx)
        rank1 = S.get("rank1", rankx)
        factor1 = S.get("factor1")
        if factor1 is not None and not np.isfinite(factor1):
            factor1 = None
        distNoise = dist1

        # Day-of-week factors of the fit (None settings: a fit saved before they existed).
        weekday = spatialWaveWeekdayFactors(data1[:, 1], S.fitSettings)

        # Identifiability report of this ranked model, from the saved bootstrap
        # refits and search bounds, with the report settings in force now.
        piiOne = spatialWaveSavedIdentifiability(Phatss, S.P0, S.bootstrapDiagnostics, fitSettings, S.fitResult.patchCap, fitResult=S.fitResult)
        if piiOne is not None:
            piiRanked.append(piiOne)
            piiRanks.append(rankx)
            identifiabilityOut = np.vstack([identifiabilityOut, [rankx, piiOne.nFree, piiOne.nIdentified]])
            spatialWaveWritePII(issued.csv("identifiability"), piiRanked, piiRanks)
            if verbose:
                print("  " + structural_summary(piiOne.structural))
                notNames = [n for n, v in zip(piiOne.name, piiOne.verdict) if v == "not identified"]
                print(
                    "Identifiability of ranked model %d: %d of %d estimated parameter(s) identified; "
                    "not identified: %s; trade-offs: %s"
                    % (rankx, piiOne.nIdentified, piiOne.nFree, ", ".join(notNames) if notNames else "none",
                       ", ".join(piiOne.tradeoffs) if piiOne.tradeoffs else "none")
                )  # fmt: skip

        AICc_rank1.append([rank1, S.AICc_best])
        relativelik_rank1.append([rank1, S.relativelik_i[rankx - 1]])

        # The sub-epidemics the model was fitted with, and further ones only
        # after the calibration period.
        patchCap = S.fitResult.patchCap
        waveExtension = dict(extraPatches=spatialWaveForecastExtraPatches(), unlockTime=float(data1[-1, 0]))
        nSkippedRefits = 0
        firstSkipMessage = ""
        nImmediateAtUnlock = 0
        # Keep the original draw numbers even if a simulation is skipped.
        first_activations = np.full((M, 5), np.nan)
        first_activations[:, 0] = np.arange(1, M + 1)
        first_activations[:, 1] = 0

        timevect = data1[:, 0]
        timevect2 = np.arange(0, int(t_window[-1]) + forecastingperiod, dtype=float)
        weekdayCurve = spatialWaveWeekdayCurve(weekday, timevect2.size)
        I0forecast = data1[0, 1] if weekdayCurve is None else data1[0, 1] / weekdayCurve[0]

        curves1 = []
        curves2 = []
        components = []
        for realization in range(M):
            r_hat, p_hat, a_hat, K_hat, q_hat, alpha_hat, d_hat = (float(v) for v in Phatss[realization, :])
            if method1 in (3, 4, 5):
                distNoise = method1
                factor1 = alpha_hat  # VAR=mean+alpha*mean; VAR=mean+alpha*mean^2; VAR=mean+alpha*mean^d
            try:
                _, x, totinc, patchIncidence, activation = simulateSpatialWave(
                    timevect2, I0forecast, patchCap, onset_fixed, onset_thr, flag1, typedecline1, r_hat, p_hat,
                    a_hat, K_hat, q_hat, None, waveExtension,
                )  # fmt: skip
            except SpatialWaveError as simulationError:
                nSkippedRefits += 1
                if not firstSkipMessage:
                    firstSkipMessage = simulationError.message
                continue
            nImmediateAtUnlock += int(activation.immediateAtUnlock)
            first_activations[realization, 1] = 1
            first_activations[realization, 2:] = _first_activation(
                activation, patchCap, waveExtension["unlockTime"], timevect2[-1]
            )
            if weekdayCurve is not None:  # the curve on the scale of the data
                totinc = totinc * weekdayCurve
                patchIncidence = patchIncidence * weekdayCurve[:, None]
            components.append(patchIncidence)
            curves1.append(totinc)
            forecast_rng = _stage_rng(fitSettings.rngSeed, "forecast", rankx, realization)
            curves2.append(AddPoissonError(np.cumsum(totinc), 20, distNoise, factor1, d_hat, forecast_rng))

        spatialWaveSkippedRefits("Forecast", rankx, nSkippedRefits, M, firstSkipMessage)
        curvesforecasts1 = np.column_stack(curves1)
        curvesforecasts2 = np.hstack(curves2)
        nForecastCurves = curvesforecasts1.shape[1]
        if nImmediateAtUnlock > 0:
            spatialWaveWarning(
                "SpatialWave:PatchLimitBinding",
                "Ranked model %d: in %d of %d forecast curves a further sub-epidemic starts on the first "
                "forecast day, because the limit npatches_fixed = %d held it back during calibration. "
                "Consider fitting with a larger npatches_fixed.",
                rankx, nImmediateAtUnlock, nForecastCurves, npatches_fixed,
            )  # fmt: skip

        if printscreen1:
            ax = fig10.add_subplot(rows, cols, cc1)
            nShown = min(max(c.shape[1] for c in components), 35)
            for j in range(nShown):
                plot_curves(ax, timevect2, np.column_stack([c[:, j] for c in components if c.shape[1] > j]),
                            COMPONENT_COLORS[j % 7])  # fmt: skip
            plot_curves(ax, timevect2, curvesforecasts1, GRAY7)

        # <=============================================================================================>
        # <================================ Quantiles of the forecast =================================>
        # <=============================================================================================>
        quantilesc, quantilesf, _ = computeQuantiles(data1, curvesforecasts2, forecastingperiod)
        writetable(issued.csv("quantile-ranked(%s)" % num2str(rank1), forecastingperiod),
                   *_quantile_table(datevecfirst1, timelags, DT, quantilesc, quantilesf))  # fmt: skip
        writetable(issued.csv("firstActivation-ranked(%s)" % num2str(rank1), forecastingperiod),
                   first_activations, ACTIVATION_NAMES)

        # <=============================================================================================>
        # <================================== Doubling times ==========================================>
        # <=============================================================================================>
        seq_doublingtimes, param_doubling = _doubling_summary(curvesforecasts1, DT, nForecastCurves)
        writetable(issued.csv("doublingTimes-ranked(%s)" % num2str(rank1), forecastingperiod), seq_doublingtimes,
                   DOUBLING_NAMES)  # fmt: skip

        LB1 = _clip0(quantile(curvesforecasts2, 0.025, axis=1))
        UB1 = _clip0(quantile(curvesforecasts2, 0.975, axis=1))
        median1 = quantile(curvesforecasts2, 0.5, axis=1)
        model_median = np.median(curvesforecasts1, axis=1)
        point_forecast = _clip0(median1)
        predictive_mean = _predictive_mean(curvesforecasts2)

        if printscreen1:
            ax.set_title("%s Selected Refit" % num2ordinal(rank1), fontsize=fs, fontweight="bold")
            ax.plot(data1[:, 0], data1[:, 1], "ko", markerfacecolor="none", markeredgewidth=1.5)
            top = float(np.max(data1[:, 1])) * 2
            ax.plot([timevect[-1], timevect[-1]], [0, top], "k--", linewidth=2)
            ax.set_xlim(0, timevect2.size - 1)
            ax.set_ylim(0, top)
            ax.set_xlabel("Time", fontsize=fs)
            ax.set_ylabel("%s %s" % (caddisease, datatype), fontsize=fs)
            date_ticks(ax, datevecfirst1, timelags, DT, timevect2.size)
            ax.tick_params(axis="y", labelsize=fs - 3)

            ax11 = fig11.add_subplot(rows, cols, cc1)
            _interval_panel(ax11, timevect2, LB1, UB1, point_forecast, data1, timevect[-1], fs)
            ax11.set_xlabel("Time", fontsize=fs)
            ax11.set_ylabel("%s %s" % (caddisease, datatype), fontsize=fs)
            date_ticks(ax11, datevecfirst1, timelags, DT, timevect2.size)
            ax11.set_title("%s Selected Refit" % num2ordinal(rank1), fontsize=fs, fontweight="bold")

        # <=============================================================================================>
        # <============================ Forecast curves, for the ensembles ============================>
        # <=============================================================================================>
        save_mat(
            issued.forecast_mat(forecastingperiod, rankx),
            dict(
                curvesforecasts1=curvesforecasts1, curvesforecasts2=curvesforecasts2, datevecfirst1=datevecfirst1,
                datevecend1=datevecend1, timevect=timevect.reshape(-1, 1), timevect2=timevect2, timelags=timelags,
                cadtemporal=cadtemporal, data1=data1, fitRunId=S.fitRunId, fitResult=S.fitResult,
            ),
        )  # fmt: skip

        # <=============================================================================================>
        # <============================= Observations of the forecast period ==========================>
        # <=============================================================================================>
        datenum1 = getSpatialWaveVerificationDate(caddate1, DT)
        if getperformance and forecastingperiod > 0:
            data2 = getData(cumulative1, cadtemporal, caddisease, datatype, cadregion, DT, datevecfirst1,
                            datevecend1, datevec(datenum1), outbreak1, forecastingperiod, input_dir)  # fmt: skip
            timevectF = data1[-1, 0] + 1 + np.arange(forecastingperiod)
            if printscreen1:
                ax11.plot(timevectF, data2, "ro", markerfacecolor="none", markeredgewidth=1.5)
            observed = np.concatenate([data1[:, 1], data2])
        else:
            timevectF = np.zeros(0)
            data2 = np.zeros(0)
            observed = np.concatenate([data1[:, 1], np.full(forecastingperiod, np.nan)])
        writetable(issued.csv("ranked(%s)" % num2str(rank1), forecastingperiod),
                   *_forecast_table(datevecfirst1, timelags, DT, observed, median1, LB1, UB1, model_median, predictive_mean))  # fmt: skip

        datalatest2 = np.vstack([data1, np.column_stack([timevectF, data2])])

        if getperformance:
            (_, MSECS, MAECS, PICS, _, _, MSEFS, MAEFS, PIFS, _) = computeforecastperformance(
                data1, datalatest2, point_forecast, curvesforecasts2, forecastingperiod
            )
            WISC, WISFS, _, quantilesfModel = computeWIS(data1, datalatest2, curvesforecasts2, forecastingperiod)
            if forecastingperiod > 0:
                steps = np.arange(1, forecastingperiod + 1, dtype=float)
                forecastQuantilesOut = np.vstack([
                    forecastQuantilesOut,
                    np.column_stack([np.full(forecastingperiod, float(rankx)), steps,
                                     datalatest2[data1.shape[0] :, 1], quantilesfModel]),
                ])  # fmt: skip
                score_rows = slice(data1.shape[0], data1.shape[0] + forecastingperiod)
                scoresByHorizon.append(
                    np.column_stack([np.full(forecastingperiod, float(rankx)), MAEFS[:, 0], MAEFS[:, 1], MSEFS[:, 1],
                                     PIFS[:, 1], WISFS[:, 1],
                                     _scores_at_lead(quantilesf, datalatest2[score_rows, 1],
                                         point_forecast[score_rows])])
                )  # fmt: skip
                MSEFSS.append([rankx, MSEFS[-1, -1]])
                MAEFSS.append([rankx, MAEFS[-1, -1]])
                PIFSS.append([rankx, PIFS[-1, -1]])
                WISFSS.append([rankx, WISFS[-1, -1]])
            WISC_hash[rankx - 1] = WISC  # for weight codes 2 and 3
            MSECSS.append([rankx, MSECS])
            MAECSS.append([rankx, MAECS])
            PICSS.append([rankx, PICS])
            WISCSS.append([rankx, WISC])
        elif weight_type1 in (2, 3):
            WISC_hash[rankx - 1] = computeWIS(data1, data1, curvesforecasts2[:len(data1)], 0)[0]

        # <=============================================================================================>
        # <========================================= Ensembles ========================================>
        # <=============================================================================================>
        if rankx > 1:
            (_, MSECS, MAECS, PICS, _, WISC, _, MSEFS, MAEFS, PIFS, _, WISFS, forecast1, quantilesc,
             quantilesf, ensemble_point) = getensemblesubepidemics(
                cumulative1, cadfilename2, datevecfirst1, npatches_fixed, onset_fixed, typedecline2, smoothfactor1,
                outbreakx, cadregion, caddate1, caddisease, datatype, flag1, method1, dist1, calibrationperiod1,
                list(range(1, rankx + 1)), forecastingperiod, getperformance, weight_type1, WISC_hash, None,
                printscreen1, ensemblePanelGrid, input_dir=input_dir, output_dir=output_dir, return_point_median=True,
                forecast_dir=archive.folder, _validated_ranking=finalRanking,
            )  # fmt: skip
            if getperformance:
                MSECSS.append([100 + rankx, MSECS])
                MAECSS.append([100 + rankx, MAECS])
                PICSS.append([100 + rankx, PICS])
                WISCSS.append([100 + rankx, WISC])
            if getperformance and forecastingperiod > 0:
                MSEFSS.append([100 + rankx, MSEFS[-1, -1]])
                MAEFSS.append([100 + rankx, MAEFS[-1, -1]])
                PIFSS.append([100 + rankx, PIFS[-1, -1]])
                WISFSS.append([100 + rankx, WISFS[-1, -1]])
                if MAEFS.shape[0] == forecastingperiod:
                    score_rows = slice(data1.shape[0], data1.shape[0] + forecastingperiod)
                    scoresByHorizon.append(
                        np.column_stack([np.full(forecastingperiod, 100.0 + rankx), MAEFS[:, 0], MAEFS[:, 1],
                                         MSEFS[:, 1], PIFS[:, 1], WISFS[:, 1],
                                         _scores_at_lead(quantilesf, datalatest2[score_rows, 1], ensemble_point)])
                    )  # fmt: skip
                    if quantilesf.shape == (forecastingperiod, 23):
                        steps = np.arange(1, forecastingperiod + 1, dtype=float)
                        forecastQuantilesOut = np.vstack([
                            forecastQuantilesOut,
                            np.column_stack([np.full(forecastingperiod, 100.0 + rankx), steps,
                                             datalatest2[data1.shape[0] :, 1], quantilesf]),
                        ])  # fmt: skip

    if printscreen1:
        for fig in (fig10, fig11):
            fig.set_facecolor("white")
            fig.tight_layout()
        if plt.fignum_exists(500):
            plt.figure(500).tight_layout()

    if deletetempfiles:  # delete the Forecast..mat files after use
        for j in topmodels1:
            path = issued.forecast_mat(forecastingperiod, j)
            if os.path.isfile(path):
                os.remove(path)

    if getperformance and forecastingperiod > 0:
        MAEFSS = np.array(MAEFSS, dtype=float).reshape(-1, 2)
        MSEFSS = np.array(MSEFSS, dtype=float).reshape(-1, 2)
        PIFSS = np.array(PIFSS, dtype=float).reshape(-1, 2)
        WISFSS = np.array(WISFSS, dtype=float).reshape(-1, 2)
        AICc_rank1 = np.array(AICc_rank1, dtype=float).reshape(-1, 2)
        relativelik_rank1 = np.array(relativelik_rank1, dtype=float).reshape(-1, 2)
        index1 = np.flatnonzero(MAEFSS[:, 0] >= 100)
        index2 = np.flatnonzero(MAEFSS[:, 0] < 100)

        if printscreen1:
            _score_figure(400, MAEFSS[index2, 0],
                          [MAEFSS[index2, 1], MSEFSS[index2, 1], PIFSS[index2, 1], WISFSS[index2, 1]],
                          "Rank among selected refits")  # fmt: skip

        # <=============================================================================================>
        # <============ Save file with top-ranked models' performance metrics (forecasting) ============>
        # <=============================================================================================>
        performanceTop = np.column_stack([
            np.array(topmodels1, dtype=float), MAEFSS[index2, 1], MSEFSS[index2, 1], PIFSS[index2, 1],
            WISFSS[index2, 1], AICc_rank1[:, 1], relativelik_rank1[:, 1],
        ])  # fmt: skip
        writetable(issued.csv("performance-forecasting-topRanked", forecastingperiod), performanceTop,
                   ["i_th-ranked model", "MAE", "MSE", "Coverage 95%PI", "WIS", labels.score, labels.support])  # fmt: skip

        ensembleSizes = 1.0 + np.arange(1, index1.size + 1)
        if index1.size and printscreen1:
            _score_figure(401, ensembleSizes,
                          [MAEFSS[index1, 1], MSEFSS[index1, 1], PIFSS[index1, 1], WISFSS[index1, 1]],
                          "Ensemble(i) model")  # fmt: skip

        # <=============================================================================================>
        # <============= Save file with ensemble models' performance metrics (forecasting) =============>
        # <=============================================================================================>
        performanceEns = np.column_stack([
            ensembleSizes, MAEFSS[index1, 1], MSEFSS[index1, 1], PIFSS[index1, 1], WISFSS[index1, 1]
        ]).reshape(-1, 5)  # fmt: skip
        writetable(issued.csv("performance-forecasting-Ensemble", forecastingperiod, weight_type1), performanceEns,
                   ["Ensemble(i) model", "MAE", "MSE", "Coverage 95%PI", "WIS"])  # fmt: skip

        # <=============================================================================================>
        # <================= Flat baseline and the scores of every horizon ============================>
        # <=============================================================================================>
        # The baseline (the recent level, continued) is the reference a forecast has
        # to beat. Every score is given for each horizon h = 1, ..., forecastingperiod.
        baselineWindow = fitSettings.baselineWindow
        if baselineWindow is None:
            # daily data: one week, to average the weekly reporting cycle;
            # weekly or yearly data: the last observation
            baselineWindow = 7 if DT == 1 else 1
        baseline = spatialWaveBaselineForecast(data1[:, 1], forecastingperiod, baselineWindow)
        baselineCurves1 = np.concatenate([data1[:, 1], baseline.point]).reshape(-1, 1)
        baselineCurves2 = np.vstack([np.tile(data1[:, 1].reshape(-1, 1), (1, baseline.samples.shape[1])),
                                     baseline.samples])  # fmt: skip
        (_, _, _, _, _, _, MSEFS_base, MAEFS_base, PIFS_base, _) = computeforecastperformance(
            data1, datalatest2, baselineCurves1, baselineCurves2, forecastingperiod
        )
        steps = np.arange(1, forecastingperiod + 1, dtype=float)
        score_rows = slice(data1.shape[0], data1.shape[0] + forecastingperiod)
        if np.all(np.isfinite(baseline.samples)):
            _, WISFS_base, _, quantilesfBase = computeWIS(data1, datalatest2, baselineCurves2, forecastingperiod)
            forecastQuantilesOut = np.vstack([
                np.column_stack([np.zeros(forecastingperiod), steps, datalatest2[data1.shape[0] :, 1],
                                 quantilesfBase]),
                forecastQuantilesOut,
            ])  # fmt: skip
        else:
            # Too few past observations to give the baseline an interval at every horizon.
            WISFS_base = np.column_stack([steps, np.full(forecastingperiod, np.nan)])
            PIFS_base[:, 1] = np.nan
            quantilesfBase = np.full((forecastingperiod, 23), np.nan)
            spatialWaveWarning(
                "SpatialWave:BaselineWithoutInterval",
                "The calibration series is too short to give the flat baseline an interval at every horizon "
                "(%d observations, window %d, horizon %d). Its MAE and MSE are reported; its WIS and coverage are not.",
                data1.shape[0], baseline.window, forecastingperiod,
            )  # fmt: skip

        scoresByHorizon = np.vstack(
            [np.column_stack([np.zeros(forecastingperiod), MAEFS_base[:, 0], MAEFS_base[:, 1], MSEFS_base[:, 1],
                              PIFS_base[:, 1], WISFS_base[:, 1],
                              _scores_at_lead(quantilesfBase, datalatest2[score_rows, 1], baseline.point)])]
            + scoresByHorizon
        )  # fmt: skip
        scoresByHorizon = scoresByHorizon[np.lexsort((scoresByHorizon[:, 1], scoresByHorizon[:, 0])), :]
        wis_at_lead, abs_error, coverage = scoresByHorizon[:, 6:9].T
        scoresByHorizon = scoresByHorizon[:, :6]
        denominator = WISFS_base[scoresByHorizon[:, 1].astype(int) - 1, 1]
        relativeWIS = scoresByHorizon[:, 5] / np.where(denominator > 0, denominator, np.nan)
        scoresByHorizonOut = np.column_stack([scoresByHorizon, relativeWIS])
        writetable(
            issued.csv("performance-forecasting-byHorizon", forecastingperiod, weight_type1), np.column_stack([scoresByHorizonOut, np.full(len(scoresByHorizonOut), baseline.window), wis_at_lead, scoresByHorizon[:, 5],
                              abs_error, scoresByHorizon[:, 2], abs_error**2, scoresByHorizon[:, 3], coverage, scoresByHorizon[:, 4]]),
            ["model", "horizon", "MAE", "MSE", "Coverage 95%PI", "WIS", "WIS relative to baseline", "baseline_window", "WIS_at_lead", "WIS_through_lead",
                    "absolute_error_at_lead", "MAE_through_lead", "squared_error_at_lead", "MSE_through_lead", "coverage95_pct_at_lead", "coverage95_pct_through_lead"],
        )  # fmt: skip
        performanceBaseline = np.array([MAEFS_base[-1, 1], MSEFS_base[-1, 1], PIFS_base[-1, 1], WISFS_base[-1, 1]])

        if include_lead_scores:
            scoresByHorizonOut = np.column_stack([scoresByHorizonOut, wis_at_lead, coverage])

        if verbose:
            rowsEnd = scoresByHorizonOut[scoresByHorizon[:, 1] == forecastingperiod, :]
            print(
                "\nForecast scores over %d time unit(s). Baseline: flat at %.6g, the mean of the last %d observation(s)."
                % (forecastingperiod, baseline.level, baseline.window)
            )
            print("  %-14s %10s %10s %10s %14s" % ("model", "MAE", "coverage", "WIS", "WIS/baseline"))
            for row in rowsEnd:
                if row[0] == 0:
                    modelLabel = "baseline"
                elif row[0] > 100:
                    modelLabel = "Ensemble(%d)" % (row[0] - 100)
                else:
                    modelLabel = "ranked %d" % row[0]
                print("  %-14s %10.2f %10.1f %10.2f %14.2f" % (modelLabel, row[2], row[4], row[5], row[6]))
            print(
                "  (scores of every horizon from 1 to %d are in the file performance-forecasting-byHorizon-... in %s)"
                % (forecastingperiod, output_dir)
            )

    scored = bool(getperformance and forecastingperiod > 0)
    retire = [] if scored else [
        names.csv("performance-forecasting-topRanked", forecastingperiod),
        names.csv("performance-forecasting-Ensemble", forecastingperiod, weight_type1),
        names.csv("performance-forecasting-byHorizon", forecastingperiod, weight_type1),
    ]
    if deletetempfiles:
        retire.extend(names.forecast_mat(forecastingperiod, j) for j in topmodels1)
    archive.publish(area=outbreakx, origin=caddate1, horizon=forecastingperiod, scored=scored,
                    weight_type=weight_type1, ranks=topmodels1, verificationDate=datevecend1,
                    calibrationWIS="predictive", rngSeed=fitSettings.rngSeed,
                    forecastSettings=dict(fitSettings), retire=retire)
    if _archive_info is not None:
        _archive_info.update(fitRunId=archive.run_id, forecast=archive.folder.name)

    return (performanceTop, performanceEns, performanceBaseline, scoresByHorizonOut, identifiabilityOut,
            forecastQuantilesOut)  # fmt: skip


def _score_figure(number, x, columns, xlabel):
    """2-by-2 figure of MAE, MSE, coverage and WIS against the model."""
    import matplotlib.pyplot as plt

    fig = plt.figure(number, figsize=(10, 7.5))
    fig.clf()
    for k, (values, label) in enumerate(zip(columns, ["MAE", "MSE", "Coverage of the 95% PI", "WIS"])):
        ax = fig.add_subplot(2, 2, k + 1)
        ax.plot(x, values, "k-o", linewidth=2)
        ax.set_xlabel(xlabel, fontsize=13)
        ax.set_ylabel(label, fontsize=13)
        ax.tick_params(labelsize=11)
    fig.set_facecolor("white")
    fig.tight_layout()
