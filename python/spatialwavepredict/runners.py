"""The fit driver: ``Run_SW_subepidemicFramework``."""

from __future__ import annotations

import os
import shutil
import uuid

import numpy as np

from ._exports import archive_fit

from .aicc import criterion_labels, get_nparams, spatialWaveErrorStructure
from .errors import SpatialWaveError, spatialWaveWarning
from .figures import FONT_SIZE
from .fit_guard import calibration_fingerprint, check_bundle
from .fitting import fittingModifiedLogisticFunctionPatchABC, fittingModifiedLogisticFunctionPatchMultiple
from .io import snapshot_rows, OutputNames, save_mat, to_json
from .optionsets import options as default_options
from .optionsets import resolve_options
from .ranking import finalizeSpatialWaveFits, spatialWaveSameCurveModels
from .search import spatialWaveSearchSpace, unique_rows_stable
from .settings import (
    checkSpatialWaveSettings,
    resolve_fit_settings,
    spatialWaveFitRevision,
    spatialWaveSeed,
)
from .utils import Struct, cadtemporal_of, data_file_name, load_matrix, resolve_input_file


def Run_SW_subepidemicFramework(
    outbreakx_pass=None,
    caddate1_pass=None,
    options=None,
    fit_settings=None,
    input_dir="./input",
    output_dir="./output",
    plot=True,
    verbose=True,
):
    """Fit and rank spatial wave sub-epidemic models and bootstrap the top-ranked ones.

    Port of ``Run_SW_subepidemicFramework.m``.

    Parameters
    ----------
    outbreakx_pass : area (column of the data file, from 1) or a list of
        areas; None = ``options.outbreakx``
    caddate1_pass : date stamp of the data file, ``'mm-dd-yyyy'``; None =
        ``options.caddate1``
    options : an :class:`~spatialwavepredict.Options` object or a function
        returning one (default :func:`spatialwavepredict.options`, the
        quick start). MATLAB reads ``options.m``.
    fit_settings : fit settings: a dict of overrides, a function returning
        one, or the result of :func:`spatialWaveFitSettings`. MATLAB reads
        ``options_fit_settings_sw.m``.
    input_dir : folder of the data files (default ``./input``; the example
        datasets of the repository are found from any folder)
    output_dir : folder of the result files (default ``./output``; created)
    plot : draw the figures of the fit (figures 10, 99, 100)
    verbose : print the progress and the summaries

    For every area the function loads the series, keeps the last
    ``calibrationperiod1`` points, drops the leading zeros, searches the
    candidate models (:func:`fittingModifiedLogisticFunctionPatchABC`),
    scores and bootstraps the ``topmodelsx`` best ones
    (:func:`fittingModifiedLogisticFunctionPatchMultiple`) and ranks those
    among themselves by the AICc or penalized Pearson score of their accepted curves
    (:func:`finalizeSpatialWaveFits`).

    Files written to ``output_dir`` (names as in MATLAB):
    ``ABC-original-...mat`` (the search), ``FinalFit-original-...mat`` (the
    final ranking and completion record) and ``modifiedLogisticPatch-original-...-rank-<k>.mat``
    for each ranked model.

    Returns a list with one Struct per fitted area: ``outbreakx``,
    ``caddate1``, ``RMSES``, ``PS``, ``relativelik_i``, ``evidenceRatio``
    (of the final ranking), ``topmodelsx``, ``finalRanking``, ``search``,
    ``ranked`` (list of Structs with the outputs of the bootstrap, in
    search-selection order), ``files`` (working copies) and ``archiveDir``
    (the completed fit and its manifest).
    """
    opts = resolve_options(options, default_options)
    fitSettings = resolve_fit_settings(fit_settings)

    # <============================================================================>
    # <================================ Datasets properties =======================>
    # <============================================================================>
    outbreakx = opts.outbreakx if outbreakx_pass is None or np.size(outbreakx_pass) == 0 else outbreakx_pass
    caddate1 = opts.caddate1 if caddate1_pass is None or caddate1_pass == "" else caddate1_pass

    # Several areas: each area is fitted and saved as if the driver had been
    # called for that area alone.
    if np.size(outbreakx) > 1:
        results = []
        for area1 in np.asarray(outbreakx).ravel():
            results += Run_SW_subepidemicFramework(
                int(area1) if float(area1) == int(area1) else area1, caddate1, opts, fitSettings, input_dir,
                output_dir, plot, verbose,
            )  # fmt: skip
        return results
    if isinstance(outbreakx, (list, tuple, np.ndarray)) and np.size(outbreakx) == 1:
        outbreakx = np.asarray(outbreakx).ravel()[0]

    method1 = opts.method1
    npatches_fixed = opts.npatches_fixed
    onset_fixed = opts.onset_fixed
    smoothfactor1 = opts.smoothfactor1
    calibrationperiod1 = opts.calibrationperiod1

    # The error structure that goes with the estimation method, the same in
    # the fit and in the plotting and forecast functions, and a check of all
    # settings before anything is fitted.
    dist1 = spatialWaveErrorStructure(method1, opts.dist1)

    # The day-of-week adjustment is for daily data.
    if fitSettings.weekdayAdjustment and opts.DT != 1:
        raise SpatialWaveError(
            "SpatialWave:InvalidSettings",
            "weekdayAdjustment = true (options_fit_settings_sw.m) is for daily data; options.m has DT = %g."
            % opts.DT,
        )
    checkedSettings = opts.as_dict()
    checkedSettings["dist1"] = dist1
    checkedSettings["outbreakx"] = outbreakx
    checkSpatialWaveSettings(checkedSettings)
    opts = opts.replace(dist1=dist1)
    outbreakx = int(outbreakx)

    cadregion = opts.cadregion
    caddisease = opts.caddisease
    datatype = opts.datatype
    DT = opts.DT
    cumulative1 = opts.cumulative1
    cadtemporal = cadtemporal_of(DT)
    if DT == 365:
        snapshot_rows(opts.datevecfirst1, DT, caddate1)

    # Name of the file containing the time series data (rows=time, cols=regions)
    datafilename1 = data_file_name(cumulative1, cadtemporal, caddisease, datatype, cadregion, caddate1)

    numstartpoints = opts.numstartpoints
    topmodelsx = opts.topmodelsx
    M = opts.B  # number of bootstrap realizations to characterize parameter uncertainty

    # <==============================================================================>
    # <========================= Mathematical model =================================>
    # <==============================================================================>
    if npatches_fixed == 1:
        topmodelsx = 1
    flag1 = opts.flag1
    typedecline2 = [int(v) for v in opts.typedecline2]

    if verbose:
        print(
            "Settings: method1 = %d, dist1 = %d, flag1 = %d, npatches_fixed = %d, onset_fixed = %d, "
            "typedecline2 = %s, smoothfactor1 = %d, calibrationperiod1 = %d, %d start points, %d top models, B = %d."
            % (method1, dist1, flag1, npatches_fixed, onset_fixed, typedecline2, smoothfactor1, calibrationperiod1,
               numstartpoints, topmodelsx, M)
        )  # fmt: skip

# <==============================================================================>
    # <============ Load data and proceed to parameter estimation ===================>
    # <==============================================================================>
    names = OutputNames(opts, outbreakx, caddate1, output_dir)
    # FinalFit is the completion record. A skipped or interrupted refit must
    # never make an earlier publication look like the newly requested fit.
    try:
        os.unlink(names.finalfit_mat())
    except FileNotFoundError:
        pass
    data = load_matrix(resolve_input_file(datafilename1, input_dir))  # rows=time, cols=regions/areas
    if data.size == 0:
        raise SpatialWaveError("SpatialWave:EmptyData", "The dataset is empty")
    if outbreakx > data.shape[1]:
        raise SpatialWaveError(
            "SpatialWave:InvalidSettings",
            "outbreakx = %d, but the data file %s has %d column(s)." % (outbreakx, datafilename1, data.shape[1]),
        )

    snapshot_rows(opts.datevecfirst1, DT, caddate1, data.shape[0])
    os.makedirs(output_dir, exist_ok=True)
    results = []
    outbreak1 = outbreakx

    if plot:
        import matplotlib.pyplot as plt

        plt.close("all")

    # Random seed (setting rngSeed) and the settings of the fitting layer;
    # both are saved with the results of each ranked model.
    rngInfo = spatialWaveSeed("Fit of area %d" % outbreak1, fitSettings, verbose=verbose)
    fitRevision = spatialWaveFitRevision()
    # The number of top models asked for, before it is reduced to the number
    # of candidates; spatialWaveRollingForecast compares it.
    topmodelsRequested = topmodelsx

    datafilename2 = names.cadfilename2 + ".txt"

    # Take both the fingerprint and the fitted incidence from the same read.
    data1 = data[:, outbreak1 - 1].copy()
    fingerprint = calibration_fingerprint(names, opts, data1)
    if cumulative1:
        data1 = np.diff(data1, prepend=0.0)
    fitRunId = "tp" + uuid.uuid4().hex

    # <==================================================================================>
    # <============ select length of the calibration period =============================>
    # <==================================================================================>
    if calibrationperiod1 < data1.size:
        data1[: data1.size - calibrationperiod1] = 0

    # <=============================================================================================>
    # <========== remove early zeros until a non-zero data point is found in the time series =======>
    # <=============================================================================================>
    index1 = np.flatnonzero(data1 > 0)
    if index1.size == 0:
        raise SpatialWaveError(
            "SpatialWave:EmptySeries",
            "Area %d has no positive observation in the calibration period." % outbreak1,
        )
    data1 = data1[index1[0] :]
    timelags = int(index1[0])  # keeps track of the epidemic onset timing (nonzero case)

    # <=============================================================================================>
    # <================ If time series is too short, do not proceed further ========================>
    # <=============================================================================================>
    if data1.size < 8:
        # A requested window too short for even the single-component model
        # is a configuration error. An unexpectedly short series is skipped.
        lower, upper, _, _ = spatialWaveSearchSpace(data1, flag1, method1, fitSettings)
        k = get_nparams(method1, dist1, 1, flag1, 1, onset_fixed, upper > lower)
        if calibrationperiod1 - 1 <= k + 1:
            raise SpatialWaveError(
                "SpatialWave:TooManyParameters",
                "The calibration period must contain at least %d observations for this model." % (k + 3),
            )
        spatialWaveWarning(
            "SpatialWave:SeriesTooShort",
            "Area %d has %d data points after the calibration window and the leading zeros are removed; at "
            "least 8 are needed. The area was skipped: nothing was fitted or saved for it.",
            outbreak1, data1.size,
        )  # fmt: skip
        return results

    # <==============================================================================================>
    # <================ Adjusted incidence data for further analysis ================================>
    # <==============================================================================================>
    data1 = np.column_stack([np.arange(data1.size, dtype=float), data1])
    data = data1.copy()
    t_window = np.arange(1, data.shape[0] + 1)
    data1 = data[t_window - 1, :]

    # <=======================================================================================>
    # <===================== Derive the best fitting sub-epidemic models =====================>
    # <=======================================================================================>
    RMSESx, PS, npatches, onset_thr, typedecline1, _, search = fittingModifiedLogisticFunctionPatchABC(
        datafilename2, data1, DT, t_window, M, flag1, typedecline2, numstartpoints,
        method1=method1, dist1=dist1, npatches_fixed=npatches_fixed, onset_fixed=onset_fixed,
        smoothfactor1=smoothfactor1, calibrationperiod1=calibrationperiod1, fit_settings=fitSettings,
        output_dir=output_dir, plot=plot, verbose=verbose, fit_run_id=fitRunId, calibration_fingerprint=fingerprint,
    )  # fmt: skip

    # Deduplicate the search table once, with parameter/score alignment.
    RMSESx, searchUniqueIndex = unique_rows_stable(RMSESx)
    PS = PS[searchUniqueIndex, :]

    # Candidates the data cannot support (AICc = Inf) are never selected.
    supportedRows = np.isfinite(RMSESx[:, 3])
    RMSESx = RMSESx[supportedRows, :]
    PS = PS[supportedRows, :]

    topmodelsx = min(topmodelsx, RMSESx.shape[0])
    if topmodelsx < 1:
        raise SpatialWaveError("SpatialWave:NoSelectedFits", "No valid selected models are available.")

    AICmin = float(np.min(RMSESx[:, 3]))
    relativelik_i = np.exp((AICmin - RMSESx[:, 3]) / 2)

    # Stage in search-selection order. Final rank names are assigned only
    # after ALL selected accepted curves have their own recomputed AICc. No
    # additional model optimization or bootstrap pass is introduced.
    stageDir = os.path.join(output_dir, "tp" + uuid.uuid4().hex)
    os.makedirs(stageDir)
    stagedFiles = []
    finalFiles = []
    ranked = []
    fitSettingsSaved = dict(fitSettings)
    try:
        for rank1 in range(1, topmodelsx + 1):
            (Phatss, npatches, onset_thr, typedecline1, curves, bestfit, data1b, P0, AICc_best, RelLik_best,
             factor1_rank, d, fitResult, bootstrapDiagnostics) = fittingModifiedLogisticFunctionPatchMultiple(
                RMSESx, relativelik_i, PS, data1, DT, t_window, M, flag1, numstartpoints, rank1,
                method1=method1, dist1=dist1, npatches_fixed=npatches_fixed, onset_fixed=onset_fixed,
                smoothfactor1=smoothfactor1, fit_settings=fitSettings, plot=plot, verbose=verbose,
            )  # fmt: skip

            cadfilename1 = names.ranked_mat(rank1)
            finalFiles.append(cadfilename1)
            stageFile = os.path.join(stageDir, "selected-%d.mat" % rank1)
            stagedFiles.append(stageFile)
            save_mat(
                stageFile,
                dict(
                    Phatss=Phatss, npatches=npatches, onset_thr=onset_thr, typedecline1=typedecline1, curves=curves,
                    bestfit=bestfit.reshape(-1, 1), data1=data1b, data=data, P0=P0, AICc_best=AICc_best,
                    RelLik_best=RelLik_best, factor1=factor1_rank, d=d, fitResult=fitResult,
                    bootstrapDiagnostics=bootstrapDiagnostics, RMSESx=RMSESx, PS=PS,
                    relativelik_i=relativelik_i.reshape(-1, 1), AICmin=AICmin, t_window=t_window,
                    timelags=timelags, rank1=rank1, flag1=flag1, method1=method1, dist1=dist1,
                    npatches_fixed=npatches_fixed, onset_fixed=onset_fixed, smoothfactor1=smoothfactor1,
                    calibrationperiod1=calibrationperiod1, typedecline2=typedecline2, M=M,
                    numstartpoints=numstartpoints, topmodelsx=topmodelsx, topmodelsRequested=topmodelsRequested,
                    outbreak1=outbreak1, outbreakx=outbreak1, caddate1=caddate1, cadregion=cadregion,
                    caddisease=caddisease, datatype=datatype, DT=DT, cadtemporal=cadtemporal,
                    cumulative1=cumulative1, datevecfirst1=opts.datevecfirst1, datevecend1=opts.datevecend1,
                    datafilename1=datafilename1, datafilename2=datafilename2, fitSettings=fitSettingsSaved,
                    fitSettingsJSON=to_json(fitSettingsSaved), fitRevision=fitRevision,
                    calibrationFingerprint=fingerprint,
                    rngInfo=dict(seed=rngInfo.seed), madeBy="SpatialWavePredict Python port",
                ),
            )  # fmt: skip
            ranked.append(
                Struct(
                    searchRank=rank1, Phatss=Phatss, npatches=npatches, onset_thr=onset_thr,
                    typedecline1=typedecline1, curves=curves, bestfit=bestfit, data1=data1b, P0=P0,
                    AICc_best=AICc_best, factor1=factor1_rank, d=d, fitResult=fitResult,
                    bootstrapDiagnostics=bootstrapDiagnostics,
                )  # fmt: skip
            )
            if verbose:
                print("selected-model-%d-complete!" % rank1)

        finalRanking = finalizeSpatialWaveFits(
            stagedFiles, finalFiles, names.finalfit_mat(), fit_run_id=fitRunId,
            validate=lambda ranking: check_bundle(ranking, names, opts, fitSettings, input_dir),
        )
    finally:
        shutil.rmtree(stageDir, ignore_errors=True)

    try:
        archive = archive_fit(names, finalRanking, opts, fitSettingsSaved, datafilename1, fingerprint)
    except Exception:
        # A failed archive cannot authorize a later rolling cache hit.
        os.unlink(names.finalfit_mat())
        raise

    # Report (do not remove) ranked models with the same curve over the
    # calibration period, including matched decline laws.
    sameCurvePairs = spatialWaveSameCurveModels(finalRanking.fits)
    if sameCurvePairs.shape[0] > 0:
        spatialWaveWarning(
            "SpatialWave:SameCurveModels",
            "Ranked models %s have the same fitted curve over the calibration period. Unreached thresholds "
            "or equivalent decline laws can give the same curve but different forecasts. "
            "Check the structural diagnostics before interpreting the ranking.",
            ", ".join("%d and %d" % (a, b) for a, b in sameCurvePairs),
        )
    if verbose:
        print(
            "Final ranks cover %d selected/refitted models. The complete search-stage ranking remains in the ABC file."
            % finalRanking.numModels
        )

    RMSESfinal = finalRanking.RMSES
    PSfinal = finalRanking.PS
    relativelik_final = finalRanking.relativelik_i
    evidenceRatio = finalRanking.evidenceRatio
    labels = criterion_labels(method1)

    # Display FINAL scores and likelihoods, not stale search-stage values.
    if plot:  # plot relative likelihoods of the models
        fig = plt.figure(99, figsize=(15, 4.5))
        fig.clf()
        ranks = np.arange(1, topmodelsx + 1)
        for k, (values, label) in enumerate(
            ((RMSESfinal[:topmodelsx, 3], labels.score_title), (relativelik_final[:topmodelsx], labels.support_title),
             (evidenceRatio[:topmodelsx], labels.ratio_title))
        ):  # fmt: skip
            ax = fig.add_subplot(1, 3, k + 1)
            ax.plot(ranks, values, "ko-", linewidth=2)
            ax.set_xlabel("Rank among selected refits", fontsize=FONT_SIZE)
            ax.set_ylabel(label, fontsize=FONT_SIZE)
            ax.tick_params(labelsize=FONT_SIZE)
        fig.set_facecolor("white")
        fig.tight_layout()

    results.append(
        Struct(
            outbreakx=outbreak1, caddate1=caddate1, RMSES=RMSESfinal, PS=PSfinal, relativelik_i=relativelik_final,
            ranking_criterion=labels.score, ranking_score=RMSESfinal[:, 3],
            evidenceRatio=evidenceRatio, topmodelsx=topmodelsx, timelags=timelags, data1=data1,
            finalRanking=finalRanking, sameCurvePairs=sameCurvePairs, search=search, searchRMSES=RMSESx,
            searchPS=PS, ranked=ranked, files=[search.file, names.finalfit_mat()] + finalFiles, rngInfo=rngInfo,
            fitSettings=fitSettings, fitRevision=fitRevision, archiveDir=archive,
        )  # fmt: skip
    )
    return results
