"""Optional refinement of local minima in the original spatial-wave grid.

The original trials define immutable brackets for each configured cap and
decline family. A successful trial can have fewer active components than
the cap. Only strict improvements replace a parent in the ranked arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .aicc import criterion_labels, getAICc, spatialWaveAICcAdjustment
from .errors import SpatialWaveError
from .patch_diagnostic import spatialWavePatchDiagnostic
from .search import unique_rows_stable
from .threshold_plot import write_threshold_sensitivity
from .utils import Struct


def profile_columns(method1=0, width=0):
    return ("patchCap", "declineFamily", "parentThreshold", "round", "onset_thr",
            criterion_labels(method1).score, "lastOnset", "success", "nActive", "selected",
            "secondOnset", "capBinding", "nextOnset", "delay", "q", "exitflag", "nContributing",
            "activeChanged") + tuple(f"activationTime{i+1}" for i in range(width))


def summary_columns(method1=0):
    score = criterion_labels(method1).score
    return ("patchCap", "declineFamily", "parentThreshold", "threshold",
            "coarse_" + score if method1 == 2 else "coarseAICc", score, "rounds", "stopCode",
            "nActive", "capBinding")


@dataclass
class _Point:
    threshold: float
    params: np.ndarray | None = None
    score: float = math.nan
    n_active: float = math.nan
    second: float = math.nan
    last: float = math.nan
    binding: float = math.nan
    next_onset: float = math.nan
    delay: float = math.nan
    status: str = "off"
    exitflag: float = math.nan

    contributing: float = math.nan
    times: tuple = ()

    def describe(self, info, ctx, settings):
        self.contributing = info.nContributing
        self.times = tuple(np.ravel(info.activationTime))
        self.n_active = int(info.nActive)
        self.exitflag = info.exitflag
        if self.n_active > 1:
            self.second = info.activationTime[1]
            self.last = info.activationTime[self.n_active-1]
        if settings.checkPatchLimit:
            diag = spatialWavePatchDiagnostic(ctx.timevect, ctx.I0, ctx.npatches, ctx.onset_fixed,
                                               self.threshold, ctx.flag1, ctx.typedecline1,
                                               self.params, ctx.odeOptions)
            self.status, self.binding = diag.status, diag.capBinding
            self.next_onset, self.delay = diag.nextOnset, diag.delay
        return self


def _minima(scores, limit):
    """In threshold order take the left edge of a tied minimum, then rank by score."""
    padded = np.r_[np.inf, scores, np.inf]
    ix = np.flatnonzero(np.isfinite(scores) & (scores < padded[:-2]) & (scores <= padded[2:]))
    return ix[np.argsort(scores[ix], kind="stable")[:limit]]


def _midpoint(lo, hi, cutoff):
    mid = lo + (hi-lo)/2
    if mid <= cutoff:  # thresholds already met by every seed are equivalent to zero
        mid = cutoff + (hi-cutoff)/2
    return mid if lo < mid < hi and mid > cutoff else None


def _refine_bracket(left, center, right, ctx, settings, evaluate):
    parent = center
    cutoff = min(ctx.I0, 1.)
    key = [ctx.npatches, ctx.typedecline1, parent.threshold]
    width = ctx.get("profileWidth", ctx.npatches)

    def record(point, step):
        ok = math.isfinite(point.score)
        return key + [step, point.threshold, point.score, point.last, float(ok), point.n_active,
                      0., point.second, point.binding, point.next_onset, point.delay,
                      point.params[4] if ok else math.nan, point.exitflag, point.contributing,
                      float(point.n_active != parent.n_active) if ok else math.nan,
                      *point.times] + [math.nan]*(width-len(point.times))

    trace = [record(center, 0)]
    selected = 0
    stop = 2
    for step in range(1, settings.refineMaxRounds+1):
        pending = [_midpoint(left.threshold, center.threshold, cutoff),
                   _midpoint(center.threshold, right.threshold, cutoff)]
        if all(value is None for value in pending):
            stop = 3
            break
        warm = [point.params for point in (center, left, right) if point.params is not None]
        best, probes = center, []
        for value in pending:
            if value is None:
                continue
            trial = evaluate(value, warm)
            trace.append(record(trial, step))
            probes.append(trial)
            if trial.score < best.score:
                best, selected = trial, len(trace)-1

        # A change in active count changes which event is the last one.
        # Missing onsets and failed cap checks cannot establish convergence.
        stable = center.score-best.score <= settings.refineAICcTol and all(
            math.isfinite(p.score) and p.n_active == center.n_active
            and abs(p.last-center.last) <= settings.refineOnsetTol
            and p.status != "failed" and p.status == center.status
            and (p.status == "off" or p.binding == center.binding)
            for p in probes
        )
        ordered = sorted([left, center, right] + probes, key=lambda point: point.threshold)
        j = next(i for i, p in enumerate(ordered) if p is best)
        left, center, right = ordered[j-1:j+2]
        if stable:
            stop = 1
            break

    trace[selected][9] = 1.
    summary = key + [center.threshold, parent.score, center.score, trace[-1][3], stop,
                     center.n_active, center.binding]
    return center, trace, summary


def refine_screen(ranks, params, diagnostics, infos, context, settings, solver):
    """Update unsorted ranking rows and parameter rows in place. Keep all coarse diagnostics."""
    method = context.method1
    width = int(np.max(diagnostics[:, 0])) if settings.adaptiveThreshold and not context.onset_fixed else 0
    if width < 2:
        width = 0
    columns = profile_columns(method, width)
    summary_names = summary_columns(method)
    order = np.lexsort((ranks[:, 0], ranks[:, 3]))
    result = Struct(coarseRMSES=ranks[order], coarsePS=params[order],
                    refinementProfileColumns=columns, refinementSummaryColumns=summary_names,
                    refinementProfile=np.empty((0, len(columns))), refinementSummary=np.empty((0, len(summary_names))))
    if not settings.adaptiveThreshold or context.onset_fixed or not np.any(diagnostics[:, 0] > 1):
        return result

    accepted = diagnostics[:, 3] == 1
    if (not np.array_equal(diagnostics[accepted, 1:3], ranks[:, 1:3])
            or len(params) != len(ranks) or len(infos) != len(diagnostics)):
        raise SpatialWaveError("SpatialWave:RefinementOrder", "The grid results must be in original search order.")
    owner = np.full(len(diagnostics), -1, dtype=int)
    owner[accepted] = np.arange(len(ranks))
    ctx, cfg = context.copy(), settings.copy()
    ctx.profileWidth = width
    cfg.fitMaxAttempts = 1
    local_rng = np.random.default_rng(0)  # isolate the caller's bootstrap stream
    trace, summary = [], []

    def evaluate(value, warm):
        ctx.onset_thr = value
        starts, _ = unique_rows_stable(np.vstack(warm + [ctx.z0]))
        p, obj, info = solver(ctx, ctx.z0, ctx.LB, ctx.UB, ctx.isLog, starts, 0, cfg, local_rng)
        if info.success:
            adj = spatialWaveAICcAdjustment(method, ctx.ydata, ctx.firstFitted, p[5], p[6], conditionNB=True)[0]
            score = getAICc(method, ctx.dist1, info.nActive, ctx.flag1, 1, obj, ctx.ydata.size,
                            ctx.onset_fixed, adj, ctx.UB > ctx.LB)[0]
            if math.isfinite(score):
                return _Point(value, p, score).describe(info, ctx, cfg)
        return _Point(value, exitflag=info.exitflag)

    groups = np.unique(diagnostics[diagnostics[:, 0] > 1][:, [0, 2]], axis=0)
    for cap, family in groups:
        ctx.npatches, ctx.typedecline1 = int(cap), int(family)
        indices = np.flatnonzero((diagnostics[:, 0] == cap) & (diagnostics[:, 2] == family))
        indices = indices[np.argsort(diagnostics[indices, 1], kind="stable")]
        # Freeze all neighbor vectors before any replacement in this group.
        grid = []
        for i in indices:
            row = owner[i]
            point = _Point(diagnostics[i, 1])
            if row >= 0:
                point.params = params[row].copy()
                point.score = ranks[row, 3]
            grid.append(point)
        scores = np.array([p.score if math.isfinite(p.score) else np.inf for p in grid])
        for j in _minima(scores, cfg.refineMaxMinima):
            parent = grid[j].describe(infos[indices[j]], ctx, cfg)
            left = grid[j-1] if j else _Point(0.)
            right = grid[j+1] if j+1 < len(grid) else _Point(max(parent.threshold, ctx.upper))
            best, rows, record = _refine_bracket(left, parent, right, ctx, cfg, evaluate)
            trace.extend(rows)
            summary.append(record)
            if best.score < parent.score:
                row = owner[indices[j]]
                ranks[row] = [best.n_active, best.threshold, family, best.score]
                params[row] = best.params

    result.refinementProfile = np.asarray(trace, dtype=float).reshape(-1, len(columns))
    result.refinementSummary = np.asarray(summary, dtype=float).reshape(-1, len(summary_names))
    return result


def write_refinement(search, settings):
    """Replace only the sidecars belonging to this ABC file, including on a grid-only rerun."""
    stem = str(Path(search.file).with_suffix(""))
    for key in ("refinementProfile", "refinementSummary"):
        path = Path(stem + "-" + key + ".csv")
        path.unlink(missing_ok=True)
        if len(search[key]):
            np.savetxt(path, search[key], delimiter=",", header=",".join(search[key+"Columns"]),
                       fmt="%.17g", comments="")
    search.sensitivityFile = write_threshold_sensitivity(
        stem, search.refinementProfile, settings.plotThresholdSensitivity, search.method1)
