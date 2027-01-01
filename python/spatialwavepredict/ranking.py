"""The final ranking of the selected, refitted models and the files that hold it.

Ports of ``finalizeSpatialWaveFits.m``, ``loadSpatialWaveFinalRanking.m``,
``assertSpatialWaveFitIdentity.m`` and ``spatialWaveSameCurveModels.m``.

The search (``ABC-original-...mat``) ranks every candidate. The models
selected from it are scored again on their accepted curves and ranked among
themselves; that final ranking is published as ``FinalFit-original-...mat``
together with one file per final rank
(``modifiedLogisticPatch-original-...-rank-<k>.mat``). All of them carry the
same ``fitRunId``, so a plot or a forecast can refuse files that belong to
different fit runs.
"""

from __future__ import annotations

import math
import os
import uuid

import numpy as np

from .aicc import criterion_labels
from .errors import SpatialWaveError
from .io import from_json, load_mat, save_mat
from .utils import Struct

_RANKING_SCOPE = "selected-refitted-models"


def _num(v):
    """The single number held by a value read from a MAT file (NaN when empty)."""
    a = np.asarray(v, dtype=float).ravel()
    return float(a[0]) if a.size else math.nan


def _vec(v):
    return np.asarray(v, dtype=float).ravel()


def _text(v):
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)) and len(v) == 1 and isinstance(v[0], str):
        return v[0]
    if isinstance(v, np.ndarray) and v.size == 0:
        return ""
    return str(v)


def normalize_fit(f):
    """An accepted-fit record (:func:`makeSpatialWaveAcceptedFit`) with plain
    Python types, whether it was just made or read back from a MAT file."""
    f = Struct(f)
    for name in ("parameters", "initialParameters", "modelSpec", "target", "bestfit", "scoringCurve"):
        if name in f:
            f[name] = _vec(f[name])
    n = f["target"].size if "target" in f else None
    if "data" in f:
        f["data"] = np.asarray(f["data"], dtype=float).reshape(-1, 2)
    if "componentCurves" in f:
        c = np.asarray(f["componentCurves"], dtype=float)
        if c.ndim != 2:
            c = c.reshape(-1, 1)
        if n is not None and c.shape[0] != n and c.shape[1] == n:
            c = c.T
        f["componentCurves"] = c
    for name in ("patchCap", "method", "distribution", "growthModel", "onsetFixed", "numObservations",
                 "numParameters", "schemaVersion", "searchRank", "optimizerExitflag"):  # fmt: skip
        if name in f:
            v = _num(f[name])
            f[name] = int(v) if math.isfinite(v) and v == int(v) else v
    for name in ("objectiveValue", "optimizerObjectiveValue", "AICc", "AICcFitTerm", "AICcPenaltyTerm",
                 "searchAICc", "searchRelativeLikelihood", "relativeLikelihood"):  # fmt: skip
        if name in f:
            f[name] = _num(f[name])
    if "patchDiagnostic" in f:
        diagnostic = Struct(f.patchDiagnostic)
        for name in ("nextOnset", "delay"):
            diagnostic[name] = _num(diagnostic[name])
        for name in ("applicable", "capBinding"):
            value = _num(diagnostic[name])
            diagnostic[name] = bool(value) if math.isfinite(value) else value
        for name in ("status", "message"):
            diagnostic[name] = _text(diagnostic[name])
        f.patchDiagnostic = diagnostic
    if "rank" in f:
        v = _num(f["rank"])
        f["rank"] = int(v) if math.isfinite(v) else v
    return f


def _isequaln(a, b):
    try:
        aa = np.asarray(a, dtype=float).ravel()
        bb = np.asarray(b, dtype=float).ravel()
    except (TypeError, ValueError):
        return a == b
    return aa.size == bb.size and bool(np.all((aa == bb) | (np.isnan(aa) & np.isnan(bb))))


def _writeMatAtomically(filename, s):
    """Write to a temporary file in the same folder, then move it into place."""
    folder = os.path.dirname(filename) or os.getcwd()
    tmp = os.path.join(folder, "tp%s.mat" % uuid.uuid4().hex)
    try:
        save_mat(tmp, s)
        try:
            os.replace(tmp, filename)
        except OSError as problem:
            raise SpatialWaveError("SpatialWave:FinalFitSaveFailed", str(problem)) from None
    finally:
        if os.path.isfile(tmp):
            os.remove(tmp)


def finalizeSpatialWaveFits(stagedFiles, finalFiles, rankingFile, *, fit_run_id=None, validate=None):
    """Rerank complete fits and publish matched rank files.

    Port of ``finalizeSpatialWaveFits.m``. ``stagedFiles`` are the MAT files
    of the selected models, saved in search-selection order (each holds its
    accepted-fit record ``fitResult`` and ``DT``). ``finalFiles`` are the
    output names for final ranks 1..N. No refit is performed: the selected
    models are ranked by the AICc of their accepted curves (ties: fewer
    active sub-epidemics, then selection order), and the bootstrap draws move
    with their own accepted model. The ranking file (manifest) is published
    LAST; readers reject files with mixed run identifiers. The production
    driver supplies the screen's run identifier and a callback to validate
    all files before committing the ranking as a completion record.

    Returns the final ranking, a Struct: ``schemaVersion`` (2), ``fitRunId``,
    ``rankingScope``, ``RMSES`` (``[active sub-epidemics, C_thr, decline
    family, AICc]`` of the accepted fits, best first), ``PS``,
    ``relativelik_i``, ``evidenceRatio``, ``fits`` (list of accepted-fit
    records), ``sourceSelectionOrder`` (ONE-BASED), ``numModels``, ``DT``.
    """
    stagedFiles = list(stagedFiles)
    finalFiles = list(finalFiles)
    N = len(stagedFiles)
    if N < 1 or len(finalFiles) != N:
        raise SpatialWaveError(
            "SpatialWave:InvalidFinalFitFiles", "Expected equally sized, nonempty staging and destination lists."
        )
    fits = []
    rows = np.zeros((N, 4))
    DT = None
    for j in range(N):
        s = load_mat(stagedFiles[j])
        if "fitResult" not in s:
            raise SpatialWaveError("SpatialWave:MissingAcceptedFit", "A staged file lacks its accepted-fit record.")
        dt = _num(s["DT"]) if "DT" in s and np.size(s["DT"]) == 1 else math.nan
        if not (math.isfinite(dt) and dt > 0):
            raise SpatialWaveError("SpatialWave:MissingFitTimeStep", "A staged file lacks a valid DT.")
        if j == 0:
            DT = dt
        elif DT != dt:
            raise SpatialWaveError("SpatialWave:IncomparableFinalFits", "Selected fits must have the same DT.")
        f = normalize_fit(s["fitResult"])
        fits.append(f)
        if not math.isfinite(f.AICc) or f.modelSpec.size != 3:
            raise SpatialWaveError(
                "SpatialWave:InvalidAcceptedAICc", "All selected accepted fits must have finite real scores."
            )
        if j > 0:
            first = fits[0]
            if (
                not _isequaln(f.data, first.data)
                or not _isequaln(f.target, first.target)
                or [f.method, f.distribution, f.growthModel, f.onsetFixed]
                != [first.method, first.distribution, first.growthModel, first.onsetFixed]
            ):
                raise SpatialWaveError(
                    "SpatialWave:IncomparableFinalFits",
                    "Final rankings require identical calibration data, targets and scoring conventions.",
                )
        # Do not deduplicate the FINAL rows: identical scores are not evidence
        # that two parameter vectors, trajectories or bootstrap samples coincide.
        rows[j, :] = np.concatenate([f.modelSpec, [f.AICc]])

    # Preserve selection order as an explicit last tie breaker.
    order = np.lexsort((np.arange(N), rows[:, 0], rows[:, 3]))
    RMSES = rows[order, :]
    fits = [fits[k] for k in order]
    PS = np.zeros((N, 7))
    relativelik_i = np.exp(-0.5 * (RMSES[:, 3] - np.min(RMSES[:, 3])))
    evidenceRatio = 1.0 / relativelik_i
    fitRunId = fit_run_id or "tp" + uuid.uuid4().hex

    for k in range(N):
        fits[k].rank = k + 1
        fits[k].relativeLikelihood = float(relativelik_i[k])
        PS[k, :] = fits[k].parameters

    finalRanking = Struct(
        ranking_criterion=criterion_labels(fits[0].method).score, ranking_score=RMSES[:, 3],
        schemaVersion=2, fitRunId=fitRunId, rankingScope=_RANKING_SCOPE, RMSES=RMSES, PS=PS,
        relativelik_i=relativelik_i, evidenceRatio=evidenceRatio, fits=fits, sourceSelectionOrder=order + 1,
        numModels=N, DT=DT,
    )  # fmt: skip

    for k in range(N):
        rank1 = k + 1
        s = load_mat(stagedFiles[order[k]])
        f = fits[k]
        # Retain the search-stage ranking/parameters separately for provenance.
        s.RMSES_search = s.get("RMSESx")
        s.PS_search = s.get("PS")
        s.searchRank = f.searchRank
        s.searchAICc = f.searchAICc
        s.P0_search = f.initialParameters
        s.RMSESx = RMSES
        s.RMSES = RMSES
        s.PS = PS
        s.relativelik_i = relativelik_i.reshape(-1, 1)
        s.evidenceRatio = evidenceRatio.reshape(-1, 1)
        s.P0 = f.parameters
        s.P = f.parameters
        s.Ptrue = f.parameters
        s.bestfit = f.bestfit.reshape(-1, 1)
        s.data1 = f.data
        s.AICc_best = f.AICc
        s.RelLik_best = f.relativeLikelihood
        s.fval = f.objectiveValue
        s.numparams = f.numParameters
        s.ydata = f.target.reshape(-1, 1)
        s.yfit = f.scoringCurve.reshape(-1, 1)
        if "AICmin" in s:
            s.AICmin_search = s.AICmin
        s.AICmin = float(RMSES[0, 3])
        s.npatches = int(f.modelSpec[0])
        s.onset_thr = float(f.modelSpec[1])
        s.patchCap = f.patchCap
        s.typedecline1 = int(f.modelSpec[2])
        s.d = float(f.parameters[-1])
        s.rank1 = rank1
        s.topmodelsx = N
        s.fitResult = f
        s.fitRunId = fitRunId
        s.rankingScope = finalRanking.rankingScope
        s.cadfilename1 = str(finalFiles[k])
        # Staging paths are implementation details, not reproducible run inputs.
        for name in ("stageDir", "stageFile", "stagedFiles", "finalFiles", "finalRanking"):
            s.pop(name, None)
        _writeMatAtomically(finalFiles[k], s)

    if fit_run_id:
        finalRanking.fitRevision = s.fitRevision
        finalRanking.calibrationFingerprint = s.calibrationFingerprint
    if validate is not None:
        validate(finalRanking)
    _writeMatAtomically(rankingFile, finalRanking)
    return finalRanking


def loadSpatialWaveFinalRanking(searchFilename):
    """Read the accepted-fit ranking, never the scores of the search.

    Port of ``loadSpatialWaveFinalRanking.m``. ``searchFilename`` is the name
    of the search file (``.../ABC-original-...mat``); the ranking is read
    from the ``FinalFit-original-...mat`` file next to it, which the fit
    driver publishes.

    Returns a Struct: ``schemaVersion``, ``fitRunId``, ``rankingScope``,
    ``RMSES``, ``PS``, ``relativelik_i``, ``evidenceRatio``, ``fits`` (list
    of accepted-fit records), ``sourceSelectionOrder``, ``numModels``, ``DT``.
    """
    folder, base = os.path.split(str(searchFilename))
    name, ext = os.path.splitext(base)
    if not name.startswith("ABC-original-"):
        raise SpatialWaveError("SpatialWave:InvalidRankingFilename", "Expected an ABC-original-...mat filename.")
    filename = os.path.join(folder, "FinalFit-" + name[4:] + ext)
    if not os.path.isfile(filename):
        raise SpatialWaveError(
            "SpatialWave:FinalFitResultsRequired",
            "No accepted-fit ranking exists for these settings. Rerun Run_SW_subepidemicFramework, then "
            "regenerate plots and forecasts. Legacy search AICc will not be substituted.",
        )
    raw = load_mat(filename)
    if "schemaVersion" in raw and np.size(raw["schemaVersion"]) == 1 and _num(raw["schemaVersion"]) == 1:
        raise SpatialWaveError(
            "SpatialWave:FinalFitResultsRequired",
            "These fits were made before revision SW-1, with the earlier simulator. "
            "Rerun Run_SW_subepidemicFramework, then regenerate plots and forecasts.",
        )
    required = ("schemaVersion", "fitRunId", "rankingScope", "RMSES", "PS", "relativelik_i", "fits", "numModels", "DT")
    ok = all(name in raw for name in required)
    ranking = Struct()
    if ok:
        try:
            ranking.schemaVersion = int(_num(raw["schemaVersion"]))
            ranking.fitRunId = _text(raw["fitRunId"])
            ranking.rankingScope = _text(raw["rankingScope"])
            ranking.fitRevision = _text(raw.get("fitRevision", ""))
            ranking.calibrationFingerprint = raw.get("calibrationFingerprint")
            ranking.RMSES = np.asarray(raw["RMSES"], dtype=float).reshape(-1, 4)
            ranking.PS = np.asarray(raw["PS"], dtype=float).reshape(-1, 7)
            ranking.relativelik_i = _vec(raw["relativelik_i"])
            ranking.evidenceRatio = _vec(raw["evidenceRatio"]) if "evidenceRatio" in raw else 1.0 / ranking.relativelik_i
            fits = raw["fits"]
            if isinstance(fits, dict):
                fits = [fits]
            ranking.fits = [normalize_fit(f) for f in fits]
            ranking.sourceSelectionOrder = (
                _vec(raw["sourceSelectionOrder"]).astype(int) if "sourceSelectionOrder" in raw else None
            )
            ranking.numModels = int(_num(raw["numModels"]))
            ranking.DT = _num(raw["DT"])
            ok = (
                ranking.schemaVersion == 2
                and ranking.rankingScope == _RANKING_SCOPE
                and ranking.numModels == ranking.RMSES.shape[0]
                and ranking.numModels == len(ranking.fits)
                and ranking.PS.shape[0] == ranking.numModels
                and ranking.relativelik_i.size == ranking.numModels
                and bool(np.all(np.isfinite(ranking.RMSES[:, 3])))
            )
        except (TypeError, ValueError, KeyError, AttributeError):
            ok = False
    if not ok:
        raise SpatialWaveError(
            "SpatialWave:InvalidFinalFitRanking", "Invalid or incomplete accepted-fit manifest."
        )
    ranking.file = filename
    ranking.ranking_criterion = criterion_labels(ranking.fits[0].method).score
    ranking.ranking_score = ranking.RMSES[:, 3].copy()
    return ranking


def assertSpatialWaveFitIdentity(s, rank1, ranking):
    """Reject old or mixed model and forecast rank files.

    Port of ``assertSpatialWaveFitIdentity.m``. ``s`` is the content of a
    rank file (or any dict with ``fitRunId`` and ``fitResult``); it must
    carry the run identifier of ``ranking`` and the accepted fit of final
    rank ``rank1`` (ONE-BASED), or ``SpatialWave:StaleFinalFitResults`` is
    raised.
    """
    if not (isinstance(s, dict) and "fitRunId" in s and "fitResult" in s) or _text(s["fitRunId"]) != ranking["fitRunId"]:
        raise SpatialWaveError(
            "SpatialWave:StaleFinalFitResults",
            "This model/forecast file is legacy or belongs to a different fit run. "
            "Rerun fitting and regenerate all dependent forecasts before ensembling.",
        )
    ok = isinstance(rank1, (int, float, np.integer, np.floating)) and not isinstance(rank1, bool)
    if not (ok and rank1 >= 1 and rank1 <= ranking["numModels"] and rank1 == int(rank1)):
        raise SpatialWaveError(
            "SpatialWave:InvalidModelSelection", "Requested rank is outside the accepted-fit ranking."
        )
    f = s["fitResult"]
    reference = ranking["fits"][int(rank1) - 1]
    for key in ("rank", "parameters", "modelSpec", "patchCap", "AICc", "objectiveValue", "bestfit", "target", "data"):
        if key not in f or not _isequaln(f[key], reference[key]):
            raise SpatialWaveError(
                "SpatialWave:StaleFinalFitResults",
                "The saved model/forecast does not match accepted final rank %d (%s)." % (rank1, key),
            )


def spatialWaveSameCurveModels(fits, tolerance=None):
    """Ranked models with the same curve over the calibration period.

    Port of ``spatialWaveSameCurveModels.m``. ``fits`` is the list of
    accepted fits of a final ranking. Returns one row ``[i, j]`` (ONE-BASED,
    ``i < j``) for every two ranked models whose fitted curves agree to
    within ``tolerance`` (default 1e-6) of the largest fitted value.

    A wave candidate whose first sub-epidemic has not reached the onset
    threshold by the end of the calibration period has ONE active
    sub-epidemic. Its curve, likelihood and AICc do not depend on the
    threshold or on the decline rate q, so the same fit appears once for
    every threshold that was not reached. Such models differ only in the
    forecast. The fit driver reports them; it does not remove them.
    """
    if tolerance is None or np.size(tolerance) == 0:
        tolerance = 1e-6
    pairs = []
    n = len(fits)
    for i in range(n - 1):
        a = _vec(fits[i]["bestfit"])
        for j in range(i + 1, n):
            b = _vec(fits[j]["bestfit"])
            if a.size == b.size and np.max(np.abs(a - b)) <= tolerance * max(1.0, float(np.max(np.abs(a)))):
                pairs.append([i + 1, j + 1])
    return np.array(pairs, dtype=int).reshape(-1, 2)


# <============================================================================>
# <============================ Reading a rank file ===========================>
# <============================================================================>


def saved_fit_settings(raw):
    """The fit settings saved with a ranked model (None for a file without them).

    The Python port saves them twice: as a struct that MATLAB can read
    (``fitSettings``) and as text that restores them exactly
    (``fitSettingsJSON``).
    """
    if "fitSettingsJSON" in raw and isinstance(raw["fitSettingsJSON"], str) and raw["fitSettingsJSON"]:
        try:
            return from_json(raw["fitSettingsJSON"])
        except ValueError:
            pass
    settings = raw.get("fitSettings")
    return settings if isinstance(settings, dict) else None


def load_rank_file(path):
    """Read the file of a ranked model (``modifiedLogisticPatch-original-...-rank-<k>.mat``).

    Returns a Struct with the variables the plot, forecast and Rt functions
    use, as plain Python types: ``Phatss`` (M-by-7), ``curves``, ``data1``,
    ``P0``, ``bestfit``, ``AICc_best``, ``relativelik_i``, ``npatches``,
    ``onset_thr``, ``typedecline1``, ``patchCap``, ``flag1``, ``onset_fixed``,
    ``t_window``, ``timelags``, ``outbreak1``, ``rank1``, ``DT``, ``M``,
    ``numstartpoints``, ``topmodelsx``, ``topmodelsRequested``,
    ``fitRunId``, ``fitResult``, ``fitRevision``, ``fitSettings``,
    ``bootstrapDiagnostics``, and ``raw`` (everything, as read).
    """
    raw = load_mat(path)
    S = Struct(raw=raw, file=path)
    if "Phatss" in raw:
        S.Phatss = np.asarray(raw["Phatss"], dtype=float).reshape(-1, 7)
    if "data1" in raw:
        S.data1 = np.asarray(raw["data1"], dtype=float).reshape(-1, 2)
    if "curves" in raw:
        curves = np.asarray(raw["curves"], dtype=float)
        if curves.ndim != 2:
            curves = curves.reshape(-1, 1)
        S.curves = curves
    for name in ("P0", "bestfit", "relativelik_i", "t_window", "datevecfirst1", "datevecend1"):
        if name in raw:
            S[name] = _vec(raw[name])
    for name in ("AICc_best", "onset_thr", "DT", "factor1", "d"):
        if name in raw:
            S[name] = _num(raw[name])
    for name in ("npatches", "typedecline1", "patchCap", "flag1", "onset_fixed", "timelags", "outbreak1", "rank1",
                 "M", "numstartpoints", "topmodelsx", "topmodelsRequested", "method1", "dist1"):  # fmt: skip
        if name in raw and np.size(raw[name]) == 1:
            v = _num(raw[name])
            S[name] = int(v) if math.isfinite(v) and v == int(v) else v
    for name in ("fitRunId", "fitRevision", "cadtemporal"):
        if name in raw:
            S[name] = _text(raw[name])
    if "fitResult" in raw and isinstance(raw["fitResult"], dict):
        S.fitResult = normalize_fit(raw["fitResult"])
    S.fitSettings = saved_fit_settings(raw)
    diagnostics = raw.get("bootstrapDiagnostics")
    if isinstance(diagnostics, dict):
        diagnostics = Struct(diagnostics)
        for name in ("searchLB", "searchUB"):
            if name in diagnostics:
                diagnostics[name] = _vec(diagnostics[name])
        S.bootstrapDiagnostics = diagnostics
    else:
        S.bootstrapDiagnostics = None
    return S
