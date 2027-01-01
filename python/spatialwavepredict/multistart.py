"""SW-22. Re-search selected spatial waves, then check the refined winner."""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from .aicc import getAICc, spatialWaveAICcAdjustment
from .errors import SpatialWaveError, spatialWaveWarning
from .identifiability import spatialWaveStructuralDiagnostics
from .likelihood import spatialWaveObjective
from .refinement import _minima, _Point, refine_screen
from .search import spatialWaveStartPoints, spatialWaveUnitMap
from .utils import Struct

MULTISTART_COLUMNS = (
    "stage", "patchCap", "declineFamily", "threshold", "scoreBefore", "scoreAfter",
    "lastOnsetBefore", "lastOnsetAfter", "activeBefore", "activeAfter",
    "contributingBefore", "contributingAfter", "capBindingBefore", "capBindingAfter",
    "valid", "improved", "stable",
)


def _targets(diagnostics, ranks, regular_grid, method):
    """Indices into accepted rows in search order. Failed fits break neighborhoods."""
    accepted = diagnostics[:, 3] == 1
    scores = np.full(len(diagnostics), np.inf)
    scores[accepted] = ranks[:, 3]
    t = diagnostics[:, 1]
    selected = (t == 0) | ~np.isin(t, regular_grid)
    if method != 2:  # the penalized Pearson statistic has no AICc interpretation
        selected |= scores <= np.min(scores) + 6
    for cap, family in np.unique(diagnostics[:, [0, 2]], axis=0):
        group = np.flatnonzero((diagnostics[:, 0] == cap) & (diagnostics[:, 2] == family))
        group = group[np.argsort(t[group], kind="stable")]
        positive = group[accepted[group] & (t[group] > 0)]
        if positive.size:
            selected[positive[0]] = True
        selected[group[_minima(scores[group], len(group))]] = True
    return np.flatnonzero(selected[accepted])


def _stable(parent, trial, dt):
    # No change in the number of components, in their contribution status,
    # or in whether the calibration cap prevented another activation.
    return (math.isfinite(trial.score) and abs(trial.score-parent.score) <= 0.1
            and trial.n_active == parent.n_active and trial.contributing == parent.contributing
            and abs(trial.last-parent.last) <= 0.5*dt
            and trial.status == parent.status and trial.status != "failed"
            and (trial.status == "off" or trial.binding == parent.binding))


def _describe(ctx, p, score, info, cfg):
    point = _Point(ctx.onset_thr, p, score).describe(info, ctx, cfg)
    # A single active component has an observed first onset, even when
    # refinement (which requires a second component) has no last-onset field.
    point.last = float(point.times[point.n_active-1])
    return point


def _repeat(stage, row, cap, space, context, ranks, params, cfg, solver, rng):
    n, threshold, family, before = ranks[row]
    ctx = context.copy()
    ctx.npatches, ctx.onset_thr, ctx.typedecline1 = int(cap), float(threshold), int(family)
    lb, ub, is_log, z0 = space
    # Reconstruct the actual incumbent. The refinement pass can have changed
    # both its parameters and its threshold since the original grid.
    _, original = spatialWaveObjective(params[row], ctx)
    if not original.success or original.nActive != n:
        raise SpatialWaveError("SpatialWave:MultiStartParentMismatch",
                               "Cannot reproduce the parent activation count at threshold %g." % threshold)
    info = Struct(nActive=original.nActive, activationTime=original.activation.time, exitflag=1,
                  nContributing=spatialWaveStructuralDiagnostics(original).nContributing)
    parent = _describe(ctx, params[row], before, info, cfg)
    mapping = spatialWaveUnitMap("make", dict(z0=z0, LB=lb, UB=ub, isLog=is_log))
    starts = spatialWaveStartPoints(mapping, cfg.enhancedStarts, 0, z0, rng)
    p, obj, new_info = solver(ctx, z0, lb, ub, is_log, starts, cfg.enhancedStarts, cfg, rng)
    trial = _Point(threshold)
    if (new_info.success and np.isfinite(obj) and np.all(np.isfinite(p))
            and 1 <= new_info.nActive <= cap):
        adj = spatialWaveAICcAdjustment(ctx.method1, ctx.ydata, ctx.firstFitted,
                                       p[5], p[6], conditionNB=True)[0]
        score = getAICc(ctx.method1, ctx.dist1, new_info.nActive, ctx.flag1, 1, obj,
                        ctx.ydata.size, ctx.onset_fixed, adj, ub > lb)[0]
        if math.isfinite(score):
            trial = _describe(ctx, p, score, new_info, cfg)
    valid = math.isfinite(trial.score) and math.isfinite(trial.last)
    improved = valid and trial.score < before
    if improved:
        ranks[row] = [trial.n_active, threshold, family, trial.score]
        params[row] = p
    stable = math.nan
    if stage == 2:
        stable = valid and _stable(parent, trial, np.median(np.diff(ctx.timevect)))
        if not stable:
            spatialWaveWarning(
                "SpatialWave:UnstableOptimization",
                "Independent search disagreed for cap %d, family %d, threshold %g "
                "(scores %g vs %g, active %d vs %g, last onset %g vs %g). "
                "Kept the best valid fit. Check multiStartDiagnostics before interpreting the wave.",
                cap, family, threshold, before, trial.score, n, trial.n_active, parent.last, trial.last,
            )
    return [stage, cap, family, threshold, before, trial.score, parent.last, trial.last,
            n, trial.n_active, parent.contributing, trial.contributing, parent.binding, trial.binding,
            valid, improved, stable], new_info if improved else None


def adaptive_search(ranks, params, diagnostics, infos, context, settings, solver, rng, spaces, regular_grid):
    """Keep all coarse evidence intact. The working rows stay paired until the final sort."""
    accepted = np.flatnonzero(diagnostics[:, 3] == 1)
    if not np.array_equal(diagnostics[accepted, 1:3], ranks[:, 1:3]):
        raise SpatialWaveError("SpatialWave:RefinementOrder", "Expected the original candidate order.")
    order = np.lexsort((ranks[:, 0], ranks[:, 3]))
    original_ranks, original_params = ranks[order], params[order]
    working_infos, trace = list(infos), []
    if settings.adaptiveMultiStart:
        cfg = settings.copy()
        cfg.fitMaxAttempts = 1
        # Derive independent streams without advancing either the caller's
        # generator or any stream used by bootstrap and forecast draws.
        entropy = deepcopy(rng).integers(0, 2**32, size=4, dtype=np.uint32)
        grid_seed, verification_seed = np.random.SeedSequence(entropy).spawn(2)
        targets = _targets(diagnostics, ranks, regular_grid, context.method1)
        for row, seed in zip(targets, grid_seed.spawn(len(targets))):
            i = accepted[row]
            cap = int(diagnostics[i, 0])
            record, replacement = _repeat(1, row, cap, spaces[cap], context, ranks, params,
                                          cfg, solver, np.random.default_rng(seed))
            trace.append(record)
            if replacement is not None:
                working_infos[i] = replacement
    result = refine_screen(ranks, params, diagnostics, working_infos, context, settings, solver)
    result.coarseRMSES, result.coarsePS = original_ranks, original_params
    if settings.adaptiveMultiStart:
        winner = np.lexsort((ranks[:, 0], ranks[:, 3]))[0]
        cap = int(diagnostics[accepted[winner], 0])
        record, _ = _repeat(2, winner, cap, spaces[cap], context, ranks, params,
                            cfg, solver, np.random.default_rng(verification_seed))
        trace.append(record)
    result.multiStartDiagnosticsColumns = MULTISTART_COLUMNS
    result.multiStartDiagnostics = np.asarray(trace, dtype=float).reshape(-1, len(MULTISTART_COLUMNS))
    return result
