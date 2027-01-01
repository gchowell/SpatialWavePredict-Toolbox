"""A saved fit is complete only when the screen, every rank and
the last-published FinalFit record agree on the fit and its calibration data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .errors import SpatialWaveError
from .io import OutputNames, load_mat, scalar, snapshot_rows
from .optionsets import Options
from .ranking import assertSpatialWaveFitIdentity, load_rank_file, loadSpatialWaveFinalRanking
from .search import unique_rows_stable
from .settings import _same as _settings_equal
from .settings import spatialWaveFitRevision, spatialWaveFitSignature
from .utils import Struct, data_file_name, find_input_file, load_matrix


def calibration_fingerprint(names, opts, counts):
    """Store the exact input rows, including the total before a differenced window."""
    start = max(0, len(counts) - int(opts.calibrationperiod1) - int(opts.cumulative1))
    return Struct(tag=names.cadfilename2, area=names.outbreakx, firstDate=opts.datevecfirst1,
                  DT=opts.DT, cumulative=bool(opts.cumulative1), nRows=len(counts),
                  counts=np.array(counts[start:], dtype=float, copy=True).reshape(-1, 1))


def _require(ok, reason):
    if not ok:
        raise SpatialWaveError("SpatialWave:IncompleteFit", reason + ". Rerun Run_SW_subepidemicFramework.")


def _same(a, b):
    return np.array_equal(np.ravel(a), np.ravel(b))


def _check_calibration(saved, current):
    _require(isinstance(saved, dict) and all(key in saved and _same(saved[key], value)
                                            for key, value in current.items()),
             "The calibration data or origin changed")


def read_completed_fit(names, opts, input_dir):
    """Check every committed rank before exporting even a one-rank report.

    Report settings may change. If the dated input is present, the original
    counts must agree. A self-contained archive may omit the origin file.
    """
    try:
        ranking = loadSpatialWaveFinalRanking(names.abc_mat())
        check_bundle(ranking, names, opts, None, input_dir)
        return ranking
    except Exception as exc:
        if isinstance(exc, SpatialWaveError) and exc.identifier in (
                "SpatialWave:FinalFitResultsRequired", "SpatialWave:IncompleteFit"):
            raise
        raise SpatialWaveError("SpatialWave:IncompleteFit",
                               "Cannot use this saved fit. Rerun Run_SW_subepidemicFramework. %s" % exc) from exc


def check_profile(path, data, method, input_dir):
    """Validate a driver-produced profile CSV against its adjacent completed fit."""
    path = Path(path)
    suffix = "-refinementProfile.csv"
    if not (path.name.startswith("ABC-original-") and path.name.endswith(suffix)):
        return
    stem = path.name[4:-len(suffix)]
    screen = path.with_name("ABC-" + stem + ".mat")
    marker = path.with_name("FinalFit-" + stem + ".mat")
    if not screen.is_file() and not marker.is_file():
        return  # standalone CSV
    try:
        saved = load_mat(screen)
        run_id = saved.get("fitRunId", "")
        if (not np.size(run_id) or str(run_id) == "") and not marker.is_file():
            return  # the low-level threshold search has no driver run
        # Recover the requested area and input filename from the first rank.
        # The normal reader then checks these against every member.
        first = load_rank_file(path.with_name("modifiedLogisticPatch-" + stem + "-rank-1.mat"))
        raw = first.raw
        opts = Options(
            datevecfirst1=first.datevecfirst1, DT=first.DT, cumulative1=int(scalar(raw.cumulative1)),
            cadregion=raw.cadregion, datatype=raw.datatype, caddisease=raw.caddisease,
            calibrationperiod1=int(scalar(raw.calibrationperiod1)), smoothfactor1=scalar(raw.smoothfactor1),
            flag1=first.flag1, method1=first.method1, dist1=first.dist1, onset_fixed=first.onset_fixed,
            npatches_fixed=int(scalar(raw.npatches_fixed)), typedecline2=np.ravel(raw.typedecline2),
        )
        names = OutputNames(opts, first.outbreak1, raw.caddate1, path.parent)
        _require(Path(names.abc_mat()) == screen, "Profile filename disagrees with the saved fit")
        record = read_completed_fit(names, opts, input_dir)
        expected = saved.refinementProfile
        _require(record.fitRunId == saved.fitRunId and (method == 2) == (first.method1 == 2)
                 and data.shape == expected.shape
                 and np.allclose(data, expected, rtol=1e-13, atol=0, equal_nan=True),
                 "Threshold profile disagrees with its ABC file")
    except SpatialWaveError:
        raise
    except Exception as exc:
        raise SpatialWaveError("SpatialWave:IncompleteFit", "Cannot verify the saved threshold profile.") from exc


def _check_screen(ranking, names, opts, input_dir, require_input):
    """Check the dated calibration snapshot, never the later verification file."""
    _require(ranking.get("fitRunId") and ranking.get("fitRevision") == spatialWaveFitRevision()
             and isinstance(ranking.get("calibrationFingerprint"), dict),
             "Missing or obsolete fit completion record")
    fingerprint = ranking.calibrationFingerprint
    snapshot_rows(opts.datevecfirst1, opts.DT, names.caddate1, fingerprint.nRows)
    filename = data_file_name(opts.cumulative1, names.cadtemporal, opts.caddisease,
                              opts.datatype, opts.cadregion, names.caddate1)
    path = find_input_file(filename, input_dir)
    if path is not None:
        column = load_matrix(path)[:, names.outbreakx - 1]
        _check_calibration(fingerprint, calibration_fingerprint(names, opts, column))
    else:
        # A standalone report can be issued from an archived fit without
        # the input file. A rolling origin must always have a snapshot.
        _require(not require_input, "The calibration snapshot is missing")
        _require(fingerprint.tag == names.cadfilename2 and _same(fingerprint.area, names.outbreakx)
                 and _same(fingerprint.firstDate, opts.datevecfirst1)
                 and _same(fingerprint.cumulative, opts.cumulative1) and _same(fingerprint.DT, opts.DT),
                 "Saved fit belongs to a different origin")

    try:
        screen = load_mat(names.abc_mat())
    except Exception as exc:
        raise SpatialWaveError("SpatialWave:IncompleteFit", "Missing or unreadable ABC screen. Refit.") from exc
    _require(screen.get("fitRunId") == ranking.fitRunId and screen.get("fitRevision") == ranking.fitRevision,
             "ABC and FinalFit belong to different runs")
    _check_calibration(screen.get("calibrationFingerprint"), fingerprint)
    # Check the actual differenced and trimmed series as well as its raw inputs.
    y = np.ravel(fingerprint.counts)
    if opts.cumulative1:
        y = np.diff(y, prepend=0.0)
    y = y[-int(opts.calibrationperiod1):]
    positive = np.flatnonzero(y > 0)
    _require(positive.size > 0, "No usable calibration observations")
    y = y[positive[0]:]
    expected = np.column_stack([np.arange(len(y)), y])
    _require(np.array_equal(screen.data1, expected) and _same(screen.typedecline2, opts.typedecline2)
             and screen.RMSES.shape[1] == 4 and screen.PS.shape == (len(screen.RMSES), 7),
             "ABC calibration, decline families or ranking changed")
    return screen


def check_bundle(ranking, names, opts, fit_settings, input_dir):
    """Validate the on-disk files before committing a run or reusing it."""
    # Reports and forecasts pass None. Validate all stored files against each
    # other, while allowing callers to change the forecast or report settings.
    screen = _check_screen(ranking, names, opts, input_dir, require_input=fit_settings is not None)
    requested = 1 if opts.npatches_fixed == 1 else opts.topmodelsx
    if fit_settings is not None:
        _require(_same(screen.M, opts.B) and _same(screen.numstartpoints, opts.numstartpoints),
                 "Screen settings changed")
    # Use the same stable deduplication and finite-score filter as the driver.
    rows, index = unique_rows_stable(screen.RMSES)
    supported = np.isfinite(rows[:, 3])
    rows, params = rows[supported], screen.PS[index[supported], :]
    _require(0 < ranking.numModels <= len(rows) and ranking.DT == opts.DT,
             "Unexpected model count or time step")
    expected_support = np.exp(-.5 * (ranking.RMSES[:, 3] - np.min(ranking.RMSES[:, 3])))
    _require(np.allclose(ranking.relativelik_i, expected_support, atol=1e-12, rtol=0),
             "Invalid final relative support")
    _require(_same(np.sort(ranking.sourceSelectionOrder), np.arange(1, ranking.numModels + 1)),
             "Invalid search selection order")
    for rank, accepted in enumerate(ranking.fits, 1):
        saved = load_rank_file(names.ranked_mat(rank))
        assertSpatialWaveFitIdentity(saved.raw, rank, ranking)
        _check_calibration(saved.raw.get("calibrationFingerprint"), ranking.calibrationFingerprint)
        if fit_settings is not None:
            same, differences = spatialWaveFitSignature(saved, fit_settings)
            _require(same, ", ".join(differences))
            _require(saved.topmodelsRequested == requested, "Requested model count changed")
        _require(saved.rank1 == rank and saved.outbreak1 == names.outbreakx and saved.DT == opts.DT
                 and saved.topmodelsx == ranking.numModels == min(len(rows), saved.topmodelsRequested)
                 and _same(saved.numstartpoints, screen.numstartpoints) and _same(saved.M, screen.M)
                 and saved.fitRevision == ranking.fitRevision
                 and _settings_equal(saved.raw.fitSettings, screen.fitSettings),
                 "Rank %d has incompatible settings" % rank)
        _require(np.array_equal(saved.data1, screen.data1) and np.array_equal(accepted.data, screen.data1)
                 and saved.Phatss.shape == (saved.M, 7) and np.isfinite(saved.Phatss).all()
                 and saved.curves.shape == (len(saved.data1), saved.M) and np.isfinite(saved.curves).all(),
                 "Rank %d has incomplete data or bootstrap draws" % rank)
        j = int(ranking.sourceSelectionOrder[rank - 1]) - 1
        _require(accepted.searchRank == j + 1 and accepted.searchAICc == rows[j, 3]
                 and _same(accepted.initialParameters, params[j])
                 and np.array_equal(saved.raw.RMSES_search, rows) and np.array_equal(saved.raw.PS_search, params),
                 "Rank %d disagrees with the ABC screen" % rank)
        _require(_same(np.r_[accepted.modelSpec, accepted.AICc], ranking.RMSES[rank - 1])
                 and _same(accepted.parameters, ranking.PS[rank - 1])
                 and _same(saved.P0, accepted.parameters) and _same(saved.bestfit, accepted.bestfit)
                 and saved.patchCap == accepted.patchCap
                 and _same([saved.npatches, saved.onset_thr, saved.typedecline1, saved.AICc_best], ranking.RMSES[rank - 1])
                 and np.array_equal(saved.raw.RMSES, ranking.RMSES)
                 and np.array_equal(saved.raw.RMSESx, ranking.RMSES) and np.array_equal(saved.raw.PS, ranking.PS)
                 and _same(saved.relativelik_i, ranking.relativelik_i),
                 "Rank %d disagrees with FinalFit" % rank)
