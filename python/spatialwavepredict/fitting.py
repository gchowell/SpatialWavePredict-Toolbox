"""Fitting layer: the multi-start fit of one candidate, the search over the
candidate models (number of sub-epidemics, onset threshold, decline family),
the accepted fit and the bootstrap.

Ports of ``fitSpatialWaveModel.m`` (with ``runSpatialWaveMultiStart.m``),
``fittingModifiedLogisticFunctionPatchABC.m``,
``fittingModifiedLogisticFunctionPatchMultiple.m``,
``makeSpatialWaveAcceptedFit.m`` and ``spatialWaveBootstrapRefits.m``.

The optimizer
-------------
MATLAB runs ``fmincon`` (algorithm ``sqp``) from every start point of a
``MultiStart``. The port runs SciPy's SLSQP, also a sequential quadratic
programming method, in the same coordinates (free parameters mapped to
[0, 1]; r, K and alpha on a log scale), on the same objective (log-likelihood
units divided by the number of observations), with the same finite-difference
step (1e-6) and function tolerance (1e-10), and from start points drawn the
same way. The two optimizers are different programs: they agree on a
well-determined minimum, and can end in different local minima of a
multimodal surface, as two MATLAB runs with different seeds do.
"""

from __future__ import annotations

import math
import os

import numpy as np
from scipy.optimize import Bounds, minimize
from scipy.special import gammaln

from .aicc import criterion_labels, get_nparams, getAICc, spatialWaveAICcAdjustment
from .errors import SpatialWaveError, spatialWaveWarning
from .identifiability import spatialWaveIdentifiability, spatialWavePrintPII, spatialWaveStructuralDiagnostics
from .likelihood import getSpatialWaveObjective, spatialWaveObjective
from .model import simulateSpatialWave, spatialWaveOdeOptions, spatialWavePatchCap
from .noise import AddPoissonError, _bootstrap_dispersion
from .parameters import _NEUTRAL, parameter_mask
from .patch_diagnostic import spatialWavePatchDiagnostic
from .search import (
    _map_toU,
    _map_toZ,
    spatialWaveSearchSpace,
    spatialWaveStartPoints,
    spatialWaveThresholdGrid,
    spatialWaveUnitMap,
    unique_rows_stable,
)
from .settings import resolve_fit_settings, spatialWaveFitSeries, spatialWaveFitRevision
from .utils import Struct, _stage_rng, get_rng, mat2str, movmean, num2str
from .refinement import write_refinement
from .multistart import adaptive_search
from .weekday import spatialWaveWeekdayCurve, spatialWaveWeekdayFactors

_REALMIN = np.finfo(float).tiny
_PENALTY = 1e100  # objective of an invalid parameter vector, log-likelihood units

# fmincon option names accepted in settings.optimOptions.
_DEFAULT_OPTIM = {
    "Algorithm": "sqp",
    "StepTolerance": 1e-10,
    "FunctionTolerance": 1e-10,
    "OptimalityTolerance": 1e-8,
    "FiniteDifferenceType": "forward",
    "FiniteDifferenceStepSize": 1e-6,
    "MaxFunctionEvaluations": 20000,
    "MaxIterations": 20000,
}

_CONTEXT_FIELDS = ("timevect", "ydata", "I0", "npatches", "onset_fixed", "onset_thr", "flag1", "typedecline1", "method1",
                   "odeOptions")  # fmt: skip


# <============================================================================>
# <============================ Scaled objective ==============================>
# <============================================================================>


class _Objective:
    """The objective the optimizer sees, as a picklable callable.

    ``natural(u)`` is the objective in log-likelihood units at the point ``u``
    of the unit box (1e100 for an invalid parameter vector); calling the
    object returns it divided by the number of observations.
    """

    def __init__(self, context, map_, nObs, dataConstant):
        self.context = context
        self.map = map_
        self.nObs = nObs
        self.dataConstant = dataConstant

    def natural(self, u):
        v, detail = spatialWaveObjective(_map_toZ(u, self.map), self.context)
        if not detail.success:
            return _PENALTY
        method1 = self.context["method1"]
        if method1 == 0:
            value = 0.5 * self.nObs * math.log(max(v, _REALMIN))
        elif method1 == 6:
            value = self.nObs * math.log(max(v, _REALMIN))
        else:
            value = v + self.dataConstant
        if not math.isfinite(value):
            return _PENALTY
        return value

    def __call__(self, u):
        return self.natural(u) / self.nObs


class _EvaluationLimit(Exception):
    pass


def _local_solve(fs, u0, nFree, optim, penalty):
    """One bounded local minimization in the unit box (stand-in for ``fmincon``/sqp).

    Returns ``(u, f, exitflag)`` with MATLAB-like exit flags: 1 converged,
    0 ran out of iterations or evaluations, -2 no usable point. ``penalty`` is
    the value ``fs`` returns for an invalid parameter vector.

    The gradient is taken by finite differences with the step of fmincon. A
    difference is not taken across the edge of the valid region: when the
    forward point is invalid the backward point is used.

    SLSQP is run in rounds, each from the end point of the previous one, until
    the objective no longer decreases. SLSQP can stop early on a badly scaled
    stretch of the surface; the rounds are what the step-size test of fmincon
    achieves.
    """
    h = float(optim["FiniteDifferenceStepSize"])
    central = str(optim.get("FiniteDifferenceType", "forward")).lower() == "central"
    maxfev = int(optim["MaxFunctionEvaluations"])
    state = {"n": 0, "best_f": math.inf, "best_u": None, "base_u": None, "base_f": None}
    scale = [1.0]

    def F(u):
        if state["n"] >= maxfev:
            raise _EvaluationLimit()
        state["n"] += 1
        v = fs(u)
        if v < state["best_f"]:
            state["best_f"] = v
            state["best_u"] = np.array(u, dtype=float, copy=True)
        return v

    def base(u):
        if state["base_u"] is None or not np.array_equal(u, state["base_u"]):
            state["base_f"] = F(u)
            state["base_u"] = np.array(u, dtype=float, copy=True)
        return state["base_f"]

    def gradient(u):
        f0 = base(u)
        g = np.zeros(nFree)
        for j in range(nFree):
            canF = u[j] + h <= 1.0
            canB = u[j] - h >= 0.0
            fp = fm = None
            if canF:
                up = u.copy()
                up[j] += h
                fp = F(up)
                if fp >= penalty:
                    fp = None
            if canB and (fp is None or central):
                um = u.copy()
                um[j] -= h
                fm = F(um)
                if fm >= penalty:
                    fm = None
            if f0 >= penalty:
                continue
            if fp is not None and fm is not None:
                g[j] = (fp - fm) / (2 * h)
            elif fp is not None:
                g[j] = (fp - f0) / h
            elif fm is not None:
                g[j] = (f0 - fm) / h
        return g

    def fun(u):
        return base(np.asarray(u, dtype=float)) / scale[0]

    def jac(u):
        return gradient(np.asarray(u, dtype=float)) / scale[0]

    bounds = Bounds(np.zeros(nFree), np.ones(nFree), keep_feasible=True)
    max_rounds = 5
    iters_left = int(optim["MaxIterations"])
    options = {"ftol": float(optim["FunctionTolerance"]), "disp": False}

    u = np.minimum(np.maximum(np.asarray(u0, dtype=float).ravel(), 0.0), 1.0)
    exitflag = -2
    try:
        f_prev = base(u)
        if f_prev >= penalty:
            # An invalid start point. Look at its neighbours (the points a
            # finite-difference gradient visits): continue from the best valid
            # one, or report the flat penalty plateau as fmincon does, as a
            # converged run whose value is the penalty.
            gradient(u)
            if state["best_f"] < penalty:
                u = state["best_u"].copy()
                f_prev = base(u)
            else:
                return u, float(f_prev), 1
        for _ in range(max_rounds):
            if iters_left <= 0:
                break
            scale[0] = max(1.0, abs(f_prev))
            options["maxiter"] = int(min(iters_left, 200))
            res = minimize(fun, u, jac=jac, method="SLSQP", bounds=bounds, options=options)
            iters_left -= int(getattr(res, "nit", 0))
            if state["best_u"] is None:
                break
            u_new = state["best_u"].copy()  # best point visited in this run so far
            f_new = float(state["best_f"])
            if res.status == 9:
                exitflag = 0  # iteration limit
            elif res.success or res.status == 8:
                # status 8 ('positive directional derivative for linesearch') is how
                # SLSQP reports that no further descent is possible at the precision
                # of the finite-difference gradient.
                exitflag = 1
            else:
                exitflag = -2
            improved = f_prev - f_new > 1e-9 * max(1.0, abs(f_new))
            if f_new <= f_prev:
                u = u_new
                f_prev = f_new
            if exitflag < 0 or not improved:
                if exitflag == 0 and not improved:
                    exitflag = 1  # stalled at the precision of the objective
                break
    except _EvaluationLimit:
        exitflag = 0

    if state["best_u"] is None or not math.isfinite(state["best_f"]):
        return u, math.inf, -2
    return np.minimum(np.maximum(state["best_u"], 0.0), 1.0), float(state["best_f"]), exitflag


def _solve_task(task):
    fs, u0, nFree, optim, penalty = task
    try:
        return _local_solve(fs, u0, nFree, optim, penalty)
    except Exception:  # a failure inside the local solver: this start gives no solution
        return None


# ---- process pool for settings.useParallel -----------------------------------

_POOL = None


def _get_pool():
    """The process pool of the toolbox, started on first use (like ``parpool``)."""
    global _POOL
    if _POOL is None:
        import atexit
        from concurrent.futures import ProcessPoolExecutor

        _POOL = ProcessPoolExecutor()
        atexit.register(shutdown_pool)
    return _POOL


def shutdown_pool():
    """Stop the process pool started by ``useParallel = True`` (it is also stopped at exit)."""
    global _POOL
    if _POOL is not None:
        try:
            _POOL.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        _POOL = None


def _multistart(fs, U0, nFree, optim, penalty, pool=None):
    """Run the local solver from every start point (stand-in for ``MultiStart``).

    Returns ``(x, fval, exitflag, minima)``. ``minima`` holds the DISTINCT
    local minima of the runs with a positive exit flag, best first, as the
    solutions output of MultiStart does (two runs are one minimum when their
    objective values agree within 1e-6 relative and their points within 1e-6).
    The overall exit flag follows MultiStart: 1 all runs converged, 2 some
    did, 0 none converged but a run stopped at its iteration limit, -8 no
    solution.
    """
    tasks = [(fs, U0[k], nFree, optim, penalty) for k in range(U0.shape[0])]
    if pool is not None and len(tasks) > 1:
        results = list(pool.map(_solve_task, tasks))
    else:
        results = [_solve_task(task) for task in tasks]
    runs = [Struct(X=r[0], Fval=r[1], Exitflag=r[2]) for r in results if r is not None]

    if not runs:
        return None, math.inf, -10, []

    converged = sorted((r for r in runs if r.Exitflag > 0), key=lambda r: r.Fval)
    minima = []
    for r in converged:
        for q in minima:
            if abs(q.Fval - r.Fval) <= 1e-6 * max(1.0, abs(q.Fval)) and np.linalg.norm(q.X - r.X) <= 1e-6 * max(
                1.0, np.linalg.norm(q.X)
            ):
                break
        else:
            minima.append(r)

    if converged:
        best = converged[0]
        flag = 1 if len(converged) == len(runs) else 2
        return best.X, best.Fval, flag, minima

    stalled = [r for r in runs if r.Exitflag == 0]
    if stalled:
        best = min(stalled, key=lambda r: r.Fval)
        return best.X, best.Fval, 0, minima

    return None, math.inf, -8, minima


def _localGradient(natU, uP, h):
    """Projected central-difference gradient in unit coordinates, log-likelihood units.

    One-sided at a bound. Components that push into an active bound are set
    to zero. Returns ``(g, gInf)``.
    """
    n = np.size(uP)
    g = np.full(n, np.nan)
    gInf = math.nan
    try:
        uP = np.asarray(uP, dtype=float).ravel()
        g = np.zeros(n)
        fP = None
        for j in range(n):
            e = np.zeros(n)
            e[j] = h
            if uP[j] + h <= 1 and uP[j] - h >= 0:
                g[j] = (natU(uP + e) - natU(uP - e)) / (2 * h)
            else:
                if fP is None:
                    fP = natU(uP)
                if uP[j] + h <= 1:
                    g[j] = (natU(uP + e) - fP) / h
                else:
                    g[j] = (fP - natU(uP - e)) / h
        g[(uP <= 1e-8) & (g > 0)] = 0  # at the lower bound, descent would leave the box
        g[(uP >= 1 - 1e-8) & (g < 0)] = 0  # at the upper bound, likewise
        gInf = float(np.max(np.abs(g))) if n else 0.0
    except Exception:
        pass  # diagnostics only
    return g, gInf


def runSpatialWaveMultiStart(fs, U0, nFree, optim, penalty, pool=None):
    """Run the multi-start for one candidate of the search.

    The counterpart of ``runSpatialWaveMultiStart.m``, which is
    ``run(ms, problem, startPoints)`` of the Global Optimization Toolbox and
    nothing else: here it runs the local solver of the port from every row of
    ``U0`` (unit coordinates). It exists as a separate function so that a
    test can replace the optimizer.
    """
    return _multistart(fs, U0, nFree, optim, penalty, pool)


# <============================================================================>
# <============================ fitSpatialWaveModel ===========================>
# <============================================================================>


def fitSpatialWaveModel(context, z0, LB, UB, isLog, starts=None, numstartpoints=0, settings=None, rng=None):
    """Multi-start fit of one candidate in a scaled search space.

    Port of ``fitSpatialWaveModel.m``.

    Parameters
    ----------
    context : dict / Struct
        Fit context of :func:`spatialWaveObjective`: ``timevect``, ``ydata``,
        ``I0``, ``npatches``, ``onset_fixed``, ``onset_thr``, ``flag1``,
        ``typedecline1``, ``method1``, ``odeOptions``; optionally
        ``weekdayFactor``.
    z0, LB, UB : seed and bounds, layout ``[r, p, a, K, q, alpha, d]``
        (:func:`spatialWaveSearchSpace`). A parameter with ``LB == UB`` is
        fixed at that value.
    isLog : same length; coordinates searched on a log scale
    starts : None or a matrix of start points, one per row in original units,
        used for the FIRST multi-start pass. With None the function draws
        ``numstartpoints`` Latin-hypercube points, jittered copies of ``z0``
        and ``z0`` itself.
    numstartpoints : Latin-hypercube points per generated start set
    settings : :func:`spatialWaveFitSettings` (optional)
    rng : random stream for generated start points (default: toolbox stream)

    Returns
    -------
    ``(P, fval, fitInfo)``
        ``P`` the fitted vector in original units (NaN when the fit failed);
        ``fval`` the objective at ``P`` in the legacy units (SSE, negative
        log-likelihood without its data constant, or SAD), the number
        :func:`getAICc` expects (``inf`` when the fit failed); ``fitInfo``
        diagnostics. ``fitInfo.success`` must be checked.

    What the optimizer sees: only the free parameters, each mapped to [0, 1];
    the objective in log-likelihood units divided by the number of
    observations (least squares ``(n/2) log(SSE)``, absolute deviations
    ``n log(SAD)``, count likelihoods the legacy objective plus
    ``sum(gammaln(floor(y)+1))``). An invalid parameter vector gets a penalty
    of 1e100; every local minimum is evaluated again in original units and
    must be valid before it is accepted.

    Diagnostics in ``fitInfo``: ``success``, ``message``, ``exitflag``,
    ``attempts``, ``nActive`` (sub-epidemics active by the end of the
    calibration grid at ``P``), ``startAgreement`` (fraction of converged
    local minima within ``settings.agreementTol`` of the best one),
    ``nLocalRuns``, ``nConvergedRuns``, ``gradient`` and ``gradientInfNorm``
    (projected central-difference gradient at ``P``, log-likelihood units per
    unit coordinate), ``polish`` (Struct; the Nelder-Mead polish runs only
    when ``gradientInfNorm`` exceeds ``settings.polishGradientTol``),
    ``atLowerBound``, ``atUpperBound`` (ZERO-BASED indices into ``P``),
    ``fallback`` (when ``success`` is False: the best valid point any local
    run ended at, or None), ``freeIndex`` (zero-based), ``nFree``, ``isLog``,
    ``optimizerOptions``, ``useParallel``, ``objectiveUnits``.
    """
    settings = resolve_fit_settings(settings)
    rng = get_rng(rng)
    numstartpoints = 0 if numstartpoints is None else numstartpoints
    if not (np.ndim(numstartpoints) == 0 and math.isfinite(numstartpoints) and numstartpoints >= 0
            and numstartpoints == int(numstartpoints)):  # fmt: skip
        raise SpatialWaveError(
            "SpatialWave:InvalidStartCount", "numstartpoints must be a nonnegative integer."
        )
    numstartpoints = int(numstartpoints)
    for name in _CONTEXT_FIELDS:
        if name not in context:
            raise SpatialWaveError("SpatialWave:FitContext", "The fit context has no field '%s'." % name)
    if context["method1"] not in (0, 1, 2, 3, 4, 5, 6):
        raise SpatialWaveError("SpatialWave:InvalidMethod", "method1 must be an integer from 0 to 6.")
    nz = 7  # [r p a K q alpha d]
    if any(np.size(v) != nz for v in (z0, LB, UB, isLog)):
        raise SpatialWaveError(
            "SpatialWave:ParameterDimensionMismatch",
            "Seed, bounds and scale flags must all have %d entries: [r p a K q alpha d]." % nz,
        )
    # Direct calls (including bootstrap refits) may supply their own box.
    used = parameter_mask(context["flag1"], context["method1"], context["npatches"])
    LB, UB, z0 = (np.where(used, np.ravel(v), _NEUTRAL) for v in (LB, UB, z0))
    map_ = spatialWaveUnitMap("make", dict(z0=z0, LB=LB, UB=UB, isLog=isLog))
    z0 = map_.z0
    nFree = map_.nFree
    ydata = np.asarray(context["ydata"], dtype=float).ravel()
    nObs = ydata.size
    if nObs < 2 or np.any(~np.isfinite(ydata)):
        raise SpatialWaveError(
            "SpatialWave:InvalidData", "The fitted series must hold at least two finite real values."
        )

    # Objective in log-likelihood units. The data constant restores the term the
    # count objectives drop, so their value is a full negative log-likelihood.
    if context["method1"] in (3, 4, 5):
        ydata = ydata[1:]
        nObs = ydata.size
    dataConstant = 0.0
    if context["method1"] in (1, 3, 4, 5):
        dataConstant = float(np.sum(gammaln(np.floor(ydata) + 1)))
    fs = _Objective(context, map_, nObs, dataConstant)  # what the optimizer minimizes
    natU = fs.natural
    penalty = 0.5 * _PENALTY / nObs

    P = np.full(nz, np.nan)
    fval = math.inf
    fitInfo = Struct(
        success=False, message="", exitflag=math.nan, attempts=0, attemptExitflags=[], nActive=0, nContributing=math.nan,
        activationTime=np.empty(0),
        freeIndex=map_.free, nFree=nFree, isLog=map_.isLog,
        objectiveUnits="log-likelihood units; the optimizer minimizes them divided by the number of observations",
        useParallel=False, nLocalRuns=0, nConvergedRuns=0, startAgreement=math.nan,
        gradient=np.zeros(0), gradientInfNorm=math.nan,
        atLowerBound=np.zeros(0, dtype=int), atUpperBound=np.zeros(0, dtype=int), fallback=None,
    )  # fmt: skip
    fitInfo.attemptMessages = []
    fitInfo.optimizerOptions = Struct()
    fitInfo.polish = Struct(
        enabled=settings.polish, run=False, improved=False, exitflag=math.nan, confirmExitflag=math.nan,
        objectiveBefore=math.nan, objectiveAfter=math.nan, gradientBefore=math.nan,
        gradientTol=settings.polishGradientTol, budget=settings.polishBudget,
    )  # fmt: skip

    accepted = False
    chosenDetail = None
    fallback = None

    if nFree == 0:
        # nothing to estimate: evaluate the fixed vector
        value, detail = spatialWaveObjective(z0, context)
        if detail.success:
            P = z0.copy()
            fval = value
            chosenDetail = detail
            accepted = True
            fitInfo.exitflag = 1
        else:
            fitInfo.message = detail.message
    else:
        # ---- optimizer settings (defaults, then the user's overrides) --------
        optim = dict(_DEFAULT_OPTIM)
        for key, value in settings.optimOptions.items():
            if key not in optim and key not in ("Display",):
                raise SpatialWaveError(
                    "SpatialWave:FitSettings",
                    "optimOptions has the unknown optimizer option '%s'. The options are %s."
                    % (key, ", ".join(sorted(_DEFAULT_OPTIM))),
                )
            optim[key] = value
        fdStep = float(np.ravel(optim["FiniteDifferenceStepSize"])[0])
        optim["FiniteDifferenceStepSize"] = fdStep
        fitInfo.optimizerOptions = Struct({k: optim[k] for k in _DEFAULT_OPTIM})

        # ---- multi-start, serial or parallel ---------------------------------
        pool = None
        if settings.useParallel:
            try:
                pool = _get_pool()
                fitInfo.useParallel = True
            except Exception as ME:
                spatialWaveWarning(
                    "SpatialWave:ParallelUnavailable",
                    "Parallel pool unavailable (%s); running the multi-start serially.", ME,
                )  # fmt: skip
                pool = None

        nJitter = min(3, max(1, numstartpoints))
        for attempt in range(1, int(settings.fitMaxAttempts) + 1):
            if attempt == 1 and starts is not None and np.size(starts) > 0:
                startSet = np.asarray(starts, dtype=float)
                if startSet.ndim == 1:
                    startSet = startSet.reshape(1, -1)
                if startSet.shape[1] != nz or np.any(~np.isfinite(startSet)):
                    raise SpatialWaveError(
                        "SpatialWave:ParameterDimensionMismatch",
                        "Start points must be finite, one per row, with %d columns." % nz,
                    )
            else:
                startSet = spatialWaveStartPoints(map_, numstartpoints, nJitter, z0, rng)
            U0, _ = unique_rows_stable(_map_toU(startSet, map_))
            fitInfo.attempts = attempt
            try:
                candidate, value, flag, minima = runSpatialWaveMultiStart(fs, U0, nFree, optim, penalty, pool)
                message = ""
            except Exception as ME:
                if pool is not None:
                    # a broken pool: run this pass, and the rest of the fit, serially
                    spatialWaveWarning(
                        "SpatialWave:ParallelUnavailable",
                        "Parallel pool unavailable (%s); running the multi-start serially.", ME,
                    )  # fmt: skip
                    shutdown_pool()
                    pool = None
                    fitInfo.useParallel = False
                    candidate, value, flag, minima = runSpatialWaveMultiStart(fs, U0, nFree, optim, penalty, None)
                    message = ""
                else:
                    flag, candidate, value, minima = -10, None, math.inf, []
                    message = "%s: %s" % (type(ME).__name__, ME)
            fitInfo.attemptExitflags.append(flag)
            fitInfo.attemptMessages.append(message)
            fitInfo.exitflag = flag
            fitInfo.nLocalRuns = U0.shape[0]
            fitInfo.nConvergedRuns = 0

            # Start agreement: how many converged local minima reproduce the best one.
            if minima:
                fvs = np.array([m.Fval for m in minima]) * nObs  # log-likelihood units
                okRun = np.isfinite(fvs)
                fitInfo.nConvergedRuns = int(np.sum(okRun))
                if np.any(okRun):
                    bestOK = float(np.min(fvs[okRun]))
                    fitInfo.startAgreement = float(
                        np.sum(okRun & (fvs <= bestOK + settings.agreementTol)) / np.sum(okRun)
                    )

            # A penalty plateau can appear to converge. Evaluate each local minimum
            # again in original units and accept the best one that is valid.
            candidates, values, flags = [], [], []
            if flag > 0 and candidate is not None and math.isfinite(value):
                candidates.append(_map_toZ(candidate, map_))
                values.append(value)
                flags.append(flag)
            for m in minima:
                if m.Exitflag > 0 and math.isfinite(m.Fval):
                    candidates.append(_map_toZ(m.X, map_))
                    values.append(m.Fval)
                    flags.append(m.Exitflag)
            for j in np.argsort(values, kind="stable"):
                trial = candidates[j]
                value, detail = spatialWaveObjective(trial, context)
                if detail.success:
                    P = trial.copy()
                    fval = value
                    chosenDetail = detail
                    fitInfo.exitflag = flags[j]
                    accepted = True
                    break
                fitInfo.message = detail.message
            if accepted:
                break

            # Not accepted: remember the best valid end point for the fallback record.
            if candidate is not None and np.size(candidate) == nFree and np.all(np.isfinite(candidate)):
                trial = _map_toZ(candidate, map_)
                value, detail = spatialWaveObjective(trial, context)
                if detail.success and (fallback is None or value < fallback.fval):
                    fallback = Struct(P=trial, fval=value, nActive=detail.nActive)
            # An unsuccessful pass is retried with fresh start points.

        # ---- stationarity check, then (only if needed) the polish ------------
        if accepted:
            g, gInf = _localGradient(natU, _map_toU(P, map_)[0], fdStep)
            fitInfo.gradient = g
            fitInfo.gradientInfNorm = gInf
            fitInfo.polish.gradientBefore = gInf
        if accepted and settings.polish and not (
            math.isfinite(fitInfo.gradientInfNorm) and fitInfo.gradientInfNorm <= settings.polishGradientTol
        ):
            fitInfo.polish.run = True
            fitInfo.polish.objectiveBefore = fval
            uP = _map_toU(P, map_)[0]
            budget = int(math.ceil(settings.polishBudget * nFree))

            def boxPenalty(u):
                # Nelder-Mead objective: the scaled objective inside the unit box, a penalty outside.
                u = np.asarray(u, dtype=float).ravel()
                if np.any(u < 0) or np.any(u > 1):
                    return _PENALTY
                return fs(u)

            try:
                res = minimize(
                    boxPenalty, uP, method="Nelder-Mead",
                    options={"xatol": 1e-6, "fatol": 1e-6, "maxfev": budget, "maxiter": budget, "disp": False},
                )  # fmt: skip
                uRaw = np.asarray(res.x, dtype=float).ravel()
                polishFlag = 1 if res.success else 0
                fitInfo.polish.exitflag = polishFlag
                uTry = np.minimum(np.maximum(uRaw, 0.0), 1.0)
                zTry = _map_toZ(uTry, map_)
                vTry, dTry = spatialWaveObjective(zTry, context)  # validity check in original units
                if dTry.success and vTry < fval:
                    P = zTry
                    fval = vTry
                    chosenDetail = dTry
                    fitInfo.polish.improved = True
                    # A polish that improved but did not converge (budget used up, or
                    # an optimum on a bound) is handed to a bounded sqp run from the
                    # polished point; its exit flag describes the returned vector.
                    if polishFlag != 1 or np.any(uRaw < 0) or np.any(uRaw > 1):
                        try:
                            uC, _, flagC = _local_solve(fs, uTry, nFree, optim, penalty)
                            fitInfo.polish.confirmExitflag = flagC
                            zC = _map_toZ(uC, map_)
                            vC2, dC = spatialWaveObjective(zC, context)
                            if flagC > 0 and dC.success and vC2 <= fval:
                                P = zC
                                fval = vC2
                                chosenDetail = dC
                                fitInfo.exitflag = flagC
                        except Exception:
                            pass  # keep the polished point
            except Exception:
                pass  # keep the sqp point if the polish fails for any reason
            fitInfo.polish.objectiveAfter = fval
            if fitInfo.polish.improved:  # check stationarity again at the returned point
                g, gInf = _localGradient(natU, _map_toU(P, map_)[0], fdStep)
                fitInfo.gradient = g
                fitInfo.gradientInfNorm = gInf

    if accepted:
        fitInfo.success = True
        fitInfo.nActive = chosenDetail.nActive
        fitInfo.activationTime = chosenDetail.activation.time.copy()
        if settings.adaptiveThreshold or settings.adaptiveMultiStart:
            fitInfo.nContributing = spatialWaveStructuralDiagnostics(chosenDetail).nContributing
        fitInfo.message = "Accepted a converged local minimum with a valid trajectory."
        if nFree > 0:
            uP = _map_toU(P, map_)[0]
            fitInfo.atLowerBound = map_.free[uP <= 1e-6]
            fitInfo.atUpperBound = map_.free[uP >= 1 - 1e-6]
    else:
        # The seed is the last resort of the fallback record, never an accepted fit.
        value, detail = spatialWaveObjective(z0, context)
        if detail.success and (fallback is None or value < fallback.fval):
            fallback = Struct(P=z0.copy(), fval=value, nActive=detail.nActive)
        fitInfo.fallback = fallback
        if not fitInfo.message:
            fitInfo.message = "No converged, valid local minimum. Seed diagnostic: " + detail.message
        P = np.full(nz, np.nan)
        fval = math.inf
    return P, fval, fitInfo


# <============================================================================>
# <===================== Search over the candidate models =====================>
# <============================================================================>

FIT_DIAGNOSTICS_COLUMNS = ["configured", "onset_thr", "typedecline", "success", "exitflag", "nActive",
                           "startAgreement", "gradientInfNorm", "polishRun", "polishImproved", "nLocalRuns",
                           "nConvergedRuns", "nAtBound", "fval"]  # fmt: skip


def _prepare_window(data1, epidemic_period):
    """Rows ``epidemic_period`` (one-based) of ``data1``; a leading zero is dropped."""
    data1 = np.asarray(data1, dtype=float)
    rows = np.asarray(epidemic_period, dtype=int).ravel() - 1
    data1 = data1[rows, :]
    if data1[0, 1] == 0:
        data1 = data1[1:, :]
    return data1


def _fit_file_stem(npatches_fixed, onset_fixed, typedecline2, smoothfactor1, datafilename, flag1, method1, dist1,
                   calibrationperiod1):  # fmt: skip
    """``npatchesfixed-..-onsetfixed-..-typedecline-..-smoothing-..-<data>-flag1-..-method-..-dist-..-calibrationperiod-..``"""
    return "npatchesfixed-%s-onsetfixed-%s-typedecline-%s-smoothing-%s-%s-flag1-%s-method-%s-dist-%s-calibrationperiod-%s" % (
        num2str(npatches_fixed), num2str(onset_fixed), num2str(float(np.sum(typedecline2))), num2str(smoothfactor1),
        datafilename, num2str(flag1), num2str(method1), num2str(dist1), num2str(calibrationperiod1),
    )  # fmt: skip


def fittingModifiedLogisticFunctionPatchABC(
    datafilename1, data1, DT, epidemic_period, M, flagX, typedecline2, numstartpoints, *,
    method1, dist1, npatches_fixed, onset_fixed, smoothfactor1, calibrationperiod1,
    fit_settings=None, output_dir="./output", save=True, plot=True, verbose=True, rng=None,
    fit_run_id=None, calibration_fingerprint=None,
):  # fmt: skip
    """Search over the candidate spatial wave models.

    Port of ``fittingModifiedLogisticFunctionPatchABC.m``. Fits every
    candidate (number of sub-epidemics, onset threshold, decline family) with
    :func:`fitSpatialWaveModel` and ranks the fits by AICc.

    The candidates: the single sub-epidemic model (fitted once: the decline
    family has no effect on one sub-epidemic), and, for each decline family
    of ``typedecline2``, the wave of ``npatches_fixed`` sub-epidemics at every
    onset threshold of the grid (:func:`spatialWaveThresholdGrid`). With
    ``onset_fixed = 1`` the candidates are the models of 1 to
    ``npatches_fixed`` sub-epidemics that start together. The fit of each
    threshold also starts from the solution of the previous threshold. A
    candidate without a converged, valid fit is left out and reported.
    With adaptiveMultiStart enabled, use fresh starts at selected candidates
    and independently verify the winner after threshold refinement.
    With adaptiveThreshold enabled, refine eligible local minima by cap
    and decline family. The original rankings and paired parameter rows are
    preserved under search.coarseRMSES and search.coarsePS. Both the summary
    and trial profile have associated column names on the search object.

    Parameters
    ----------
    datafilename1 : name of the adjusted data file of the area (used in the
        name of the saved file)
    data1 : n-by-2 array, time index and incidence
    DT : time step (not used by the fit; kept as in MATLAB)
    epidemic_period : ONE-BASED rows of ``data1`` to use
    M : number of bootstrap realizations (not used here; kept as in MATLAB)
    flagX : growth model, 0 to 5
    typedecline2 : decline families to try: ``[1]``, ``[2]`` or ``[1, 2]``
    numstartpoints : Latin-hypercube start points per fit
    method1, dist1, npatches_fixed, onset_fixed, smoothfactor1, calibrationperiod1 :
        the settings MATLAB reads from global variables
    fit_settings : fit settings (see :func:`spatialWaveFitSettings`)
    output_dir, save : folder of the saved ``ABC-original-...mat`` file
    plot : draw figure 100 (best fit of the search)
    rng : random stream of the start points

    Returns
    -------
    ``(RMSES, PS, npatches, onset_thr, typedecline1, P, search)``
        ``RMSES``: one row per fitted candidate, best first: ``[active
        sub-epidemics, C_thr, decline family, AICc]``. ``PS``: the fitted
        parameters of each row, ``[r, p, a, K, q, alpha, d]``. ``npatches``,
        ``onset_thr``, ``typedecline1``, ``P``: the best candidate.
        ``search`` (not an output of the MATLAB function, which saves its
        workspace instead): a Struct with ``fitDiagnostics`` (one row per
        fitted candidate in search order, rejected ones included; columns in
        ``fitDiagnosticsColumns``), ``candidateFitInfo``, ``relativelik_i``,
        ``timevect``, ``I0``, ``data``, ``ydata``, ``bestfit``, ``factor1``,
        ``dist1``, ``patchCap``, ``weekday``, ``file`` ...
    """
    fitSettings = resolve_fit_settings(fit_settings)
    rng = _stage_rng(fitSettings.rngSeed, "search") if rng is None else get_rng(rng)
    flag1 = flagX
    npatches_fixed = int(npatches_fixed)
    factor1 = None
    odeOptions = spatialWaveOdeOptions()
    typedecline2 = [int(v) for v in np.asarray(typedecline2).ravel()]

    # <==============================================================================>
    # <============ Load data and proceed to parameter estimation ===================>
    # <==============================================================================>
    data1 = _prepare_window(data1, epidemic_period)
    data = data1[:, 1].copy()

    # <==============================================================================>
    # <============ Set time vector (timevect) and initial condition (I0) ===========>
    # <==============================================================================>
    timevect = data1[:, 0].copy()
    I0 = float(data[0])  # initial condition

    # <==============================================================================>
    # <============ Series the objective is fitted to ===============================>
    # <==============================================================================>
    # Least squares and absolute deviations: the moving average of span
    # smoothfactor1. Count likelihoods (methods 1, 3, 4, 5): the raw counts;
    # smoothfactor1 then only shapes the grid of onset thresholds.
    ydata, fitSeriesInfo = spatialWaveFitSeries(data, smoothfactor1, method1, fitSettings)

    # Day-of-week factors (spatialWaveWeekdayFactors). weekdayCurve is None
    # when no adjustment applies. With the adjustment the model describes the
    # series without the weekly cycle, so its initial condition is the first
    # observation divided by its factor.
    weekday = spatialWaveWeekdayFactors(data, fitSettings, fitSeriesInfo)
    weekdayCurve = spatialWaveWeekdayCurve(weekday, data.size)
    if weekdayCurve is not None:
        I0 = I0 / weekdayCurve[0]
        if verbose:
            print(
                "Day-of-week factors, from the day of the first observation: %s" % mat2str(weekday.byPosition, 3)
            )
    # Revision SW-12. First value of every fitted curve, on the scale of ydata:
    # the model starts at I0 whatever the parameters are. The AICc leaves that
    # point out (getAICc, spatialWaveAICcAdjustment).
    firstFitted = I0 if weekdayCurve is None else I0 * weekdayCurve[0]

    if fitSeriesInfo.smoothedCountLikelihood:
        spatialWaveWarning(
            "SpatialWave:SmoothedCountLikelihood",
            "method1 = %d fits a count likelihood to a %g-point moving average. The fitted dispersion "
            "will be too small and prediction intervals too narrow for the raw counts.",
            method1, smoothfactor1,
        )  # fmt: skip
    elif method1 in (1, 3, 4, 5) and smoothfactor1 > 1 and verbose:
        print(
            "method1 = %d is fitted to the raw counts. smoothfactor1 = %g is used only for the grid of "
            "onset thresholds." % (method1, smoothfactor1)
        )

    # <==============================================================================>
    # <============ Search space, seed and start points =============================>
    # <==============================================================================>
    # A one-patch candidate has no decline, even in a larger search.
    # All multi-patch candidates continue to share a single search box.
    nStarts = max(0, int(math.floor(numstartpoints)))

    # <==============================================================================>
    # <================= Onset thresholds and numbers of sub-epidemics ==============>
    # <==============================================================================>
    onset_thrs2 = spatialWaveThresholdGrid(data, smoothfactor1, I0, fitSettings.thresholdLowPoints)

    if onset_fixed == 1:
        npatchess = list(range(1, npatches_fixed + 1))
    else:
        npatchess = sorted(set([1, npatches_fixed]))

    rankRows = []  # [active sub-epidemics, onset_thr, decline family, AICc]
    paramRows = []

    # One row per fitted candidate, in search order, rejected ones included.
    fitDiagnostics = []
    candidateFitInfo = []
    rejectedCandidates = 0
    candidatesTooLarge = []  # [configured sub-epidemics, parameters, data points]

    # <================================================================================================>
    # <==== Evaluate AICc across models with different number of subepidemics and C_thr values ========>
    # <================================================================================================>
    spaces = {}
    for candidate_index, configuredNpatches in enumerate(npatchess):
        # The first configuration has one patch. Initialize a second map
        # once at the first multi-patch candidate, then reuse it.
        if candidate_index < 2:
            initialSeed = I0 / npatches_fixed if onset_fixed == 1 and configuredNpatches > 1 else I0
            try:
                LB, UB, isLog, z0 = spatialWaveSearchSpace(
                    data, flag1, method1, fitSettings, initialSeed, npatches=configuredNpatches
                )
            except SpatialWaveError as exc:
                if not (exc.identifier == "SpatialWave:KBounds" and configuredNpatches == 1
                        and onset_fixed == 1 and npatches_fixed > 1):
                    raise
                # A capacity below I0 can still fit I0/n. Check the joint
                # bounds before skipping only the infeasible single model.
                spatialWaveSearchSpace(data, flag1, method1, fitSettings,
                                       I0 / npatches_fixed, npatches=npatches_fixed)
                spatialWaveWarning(
                    "SpatialWave:SingleCapacity",
                    "KUB cannot accommodate the full initial count. Skipping the one-patch "
                    "candidate and continuing with synchronous candidates that split the count.",
                )
                continue
            unitMap = spatialWaveUnitMap("make", dict(z0=z0, LB=LB, UB=UB, isLog=isLog))
            starts_base = spatialWaveStartPoints(unitMap, nStarts, 0, z0, rng)
            if configuredNpatches == 1:
                single_space = LB, UB, isLog, z0, starts_base
        spaces[configuredNpatches] = (LB, UB, isLog, z0)
        # AICc needs more informative data points than parameters plus one
        # (getAICc). A candidate that is too large for this series is not
        # fitted. Revision SW-12: the first point is fixed at the first
        # observation and does not count.
        kCandidate = get_nparams(method1, dist1, configuredNpatches, flag1, 1, onset_fixed, UB > LB)
        if ydata.size - 1 <= kCandidate + 1:
            candidatesTooLarge.append([configuredNpatches, kCandidate, ydata.size])
            spatialWaveWarning(
                "SpatialWave:CandidateTooLarge",
                "Models with %d sub-epidemic(s) have %d parameters, too many for the %d data points "
                "(The ranking penalty needs more than %d: the first point is fixed and does not count). "
                "They are left out of the search.",
                configuredNpatches, kCandidate, ydata.size, kCandidate + 2,
            )  # fmt: skip
            continue

        if onset_fixed == 1 or configuredNpatches == 1:
            onset_thrs = np.array([0.0])
        else:
            onset_thrs = onset_thrs2

        # One sub-epidemic has one size: the decline family has no effect on it.
        families = typedecline2[:1] if configuredNpatches == 1 or flag1 == 0 else typedecline2

        for typedecline1 in families:
            # Accepted solution of the previous threshold of this family
            # (continuation start); None until one fit has been accepted.
            previousP = None

            for onset_thr in onset_thrs:
                onset_thr = float(onset_thr)
                # Explicit fit context: every candidate is fitted with its own
                # configured number of sub-epidemics, whatever number became
                # active in the candidates before it.
                context = Struct(
                    timevect=timevect, ydata=ydata, I0=I0, npatches=configuredNpatches, onset_fixed=onset_fixed,
                    onset_thr=onset_thr, flag1=flag1, typedecline1=typedecline1, method1=method1,
                    odeOptions=odeOptions, weekdayFactor=weekdayCurve,
                )  # fmt: skip

                # The solution of the previous threshold is an excellent start
                # for this one. It is one more start point, never a replacement.
                # A fit without one gets firstThresholdStartFactor times the
                # start points.
                starts = starts_base
                nStartsThisFit = nStarts
                if fitSettings.continuationStart and previousP is not None:
                    starts = np.vstack([starts_base, np.asarray(previousP, dtype=float).reshape(1, -1)])
                elif previousP is None and fitSettings.firstThresholdStartFactor > 1 and nStarts > 0:
                    nExtra = int(math.ceil((fitSettings.firstThresholdStartFactor - 1) * nStarts))
                    extraStarts = spatialWaveStartPoints(unitMap, nExtra, 0, z0, rng)
                    starts = np.vstack([extraStarts[:-1, :], starts_base])  # the seed is already the last row of starts_base
                    nStartsThisFit = nStarts + nExtra

                P, fval, fitInfo = fitSpatialWaveModel(
                    context, z0, LB, UB, isLog, starts, nStartsThisFit, fitSettings, rng
                )

                candidateFitInfo.append(fitInfo)
                fitDiagnostics.append(
                    [configuredNpatches, onset_thr, typedecline1, float(fitInfo.success), fitInfo.exitflag,
                     fitInfo.nActive, fitInfo.startAgreement, fitInfo.gradientInfNorm, float(fitInfo.polish.run),
                     float(fitInfo.polish.improved), fitInfo.nLocalRuns, fitInfo.nConvergedRuns,
                     np.size(fitInfo.atLowerBound) + np.size(fitInfo.atUpperBound), fval]
                )  # fmt: skip

                # A candidate with no converged, valid local minimum is recorded
                # and left out. It is never replaced by its seed.
                if not fitInfo.success:
                    rejectedCandidates += 1
                    continue
                previousP = P

                # The ranking and the AICc hold the number of sub-epidemics that
                # became active; the configured number stays in the context of
                # the later fits.
                activatedNpatches = min(configuredNpatches, fitInfo.nActive)
                # Revision SW-12: complete likelihood of the points after the first.
                fvalAdjust = spatialWaveAICcAdjustment(method1, ydata, firstFitted, float(P[-2]), float(P[-1]), conditionNB=True)[0]
                AICc = getAICc(
                    method1, dist1, activatedNpatches, flag1, 1, fval, ydata.size, onset_fixed, fvalAdjust, UB > LB
                )[0]

                # An exact Gaussian or Laplace fit can have a zero residual
                # scale and a score of -Inf. Verify only rankable candidates,
                # using the same finite-score rule as the fit driver.
                if not math.isfinite(AICc):
                    fitDiagnostics[-1][3] = 0.
                    rejectedCandidates += 1
                    continue
                rankRows.append([activatedNpatches, onset_thr, typedecline1, AICc])
                paramRows.append(np.asarray(P, dtype=float).ravel())

                if verbose:
                    print(
                        "  %d sub-epidemic(s) (%d active), decline family %d, C_thr = %-12s %s = %.4f"
                        % (configuredNpatches, activatedNpatches, typedecline1, num2str(onset_thr), criterion_labels(method1).score_title, AICc)
                    )

    fitDiagnostics = np.array(fitDiagnostics, dtype=float).reshape(-1, len(FIT_DIAGNOSTICS_COLUMNS))
    candidatesTooLarge = np.array(candidatesTooLarge, dtype=float).reshape(-1, 3)

    if rejectedCandidates > 0:
        spatialWaveWarning(
            "SpatialWave:CandidatesRejected",
            "%d of %d candidate model(s) had no valid fit with a finite score and were left out. "
            "fitDiagnostics in the ABC file lists them.",
            rejectedCandidates, fitDiagnostics.shape[0],
        )  # fmt: skip
    if not rankRows and candidatesTooLarge.shape[0] > 0 and fitDiagnostics.shape[0] == 0:
        raise SpatialWaveError(
            "SpatialWave:TooFewDataPoints",
            "No model can be ranked: the series has %d data points and the smallest model has %d parameters. "
            "The ranking penalty needs more data points than parameters plus one."
            % (ydata.size, int(np.min(candidatesTooLarge[:, 1]))),
        )
    if not rankRows:
        raise SpatialWaveError("SpatialWave:NoValidCandidates", "No candidate model has a converged, valid fit with a finite score.")

    # <=============================================================================================>
    # <======================== Sort the results by AICc (lowest to highest) =======================>
    # <=============================================================================================>
    RMSES = np.array(rankRows, dtype=float)
    PS = np.array(paramRows, dtype=float).reshape(-1, 7)
    refine_context = context.copy()
    grid_data = movmean(data, smoothfactor1) if smoothfactor1 > 1 else data
    refine_context.update(dist1=dist1, firstFitted=firstFitted, upper=float(np.cumsum(grid_data)[-1]),
                          z0=z0, LB=LB, UB=UB, isLog=isLog)
    regular_grid = spatialWaveThresholdGrid(data, smoothfactor1, I0, 0)
    refined = adaptive_search(RMSES, PS, fitDiagnostics, candidateFitInfo, refine_context,
                              fitSettings, fitSpatialWaveModel, rng, spaces, regular_grid)
    if verbose and len(refined.multiStartDiagnostics):
        trace = refined.multiStartDiagnostics
        print("Adaptive multistart: %d candidates, %d improvements, independent check %s."
              % (len(trace)-1, np.count_nonzero(trace[:, 15]), "stable" if trace[-1, 16] else "unstable"))
    if verbose and len(refined.refinementSummary):
        summary = refined.refinementSummary
        print("Adaptive threshold search: %d minima, %d probes, %d replacements."
              % (len(summary), len(refined.refinementProfile)-len(summary),
                 np.count_nonzero(summary[:, 5] < summary[:, 4])))
    index1 = np.lexsort((RMSES[:, 0], RMSES[:, 3]))  # sortrows(RMSES,[4 1])
    RMSES = RMSES[index1, :]
    PS = PS[index1, :]

    index1 = int(np.argmin(RMSES[:, 3]))
    npatches = int(RMSES[index1, 0])
    onset_thr = float(RMSES[index1, 1])
    typedecline1 = int(RMSES[index1, 2])
    AICmin = float(RMSES[index1, 3])

    relativelik_i = np.exp((AICmin - RMSES[:, 3]) / 2)

    # <=============================================================================================>
    # <============================ Get the best fit results =======================================>
    # <=============================================================================================>
    P = PS[index1, :].copy()
    r_hat, p_hat, a_hat, K_hat, q_hat = (float(v) for v in P[:5])
    alpha_hat = float(P[-2])

    if method1 in (3, 4, 5):
        dist1 = method1
        factor1 = alpha_hat  # VAR=mean+alpha*mean; VAR=mean+alpha*mean^2; VAR=mean+alpha*mean^d

    # The search fitted this row with its configured number of sub-epidemics;
    # RMSES holds the number that became active (see spatialWavePatchCap).
    patchCap = spatialWavePatchCap(npatches, onset_thr, onset_fixed, npatches_fixed)
    if patchCap == 1:
        LB, UB, isLog, z0, starts_base = single_space
    P0 = z0
    _, x, totinc, patchIncidence, _ = simulateSpatialWave(
        timevect, I0, patchCap, onset_fixed, onset_thr, flag1, typedecline1, r_hat, p_hat, a_hat, K_hat, q_hat
    )
    if weekdayCurve is not None:  # the curve on the scale of the data
        totinc = totinc * weekdayCurve
        patchIncidence = patchIncidence * weekdayCurve[:, None]
    bestfit = totinc

    # <=============================================================================================>
    # <================================= Plot best model fit =======================================>
    # <=============================================================================================>
    if plot:
        import matplotlib.pyplot as plt

        fig = plt.figure(100)
        fig.clf()
        ax = fig.add_subplot(1, 1, 1)
        for j in range(min(npatches, patchIncidence.shape[1])):
            ax.plot(timevect, patchIncidence[:, j])
        ax.plot(timevect, totinc, "r")
        ax.plot(timevect, data, "bo", markerfacecolor="none")
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Incidence")
        ax.set_title("best fit")

    # For least squares with dist1=2 the factor is specific to each
    # accepted rank. Leave it unset until the bootstrap stage.

    if verbose:
        print(
            "Best model of the search: %d active sub-epidemic(s), C_thr = %s, decline family %d."
            % (npatches, num2str(onset_thr), typedecline1)
        )

    search = Struct(
        fitDiagnostics=fitDiagnostics, fitDiagnosticsColumns=FIT_DIAGNOSTICS_COLUMNS,
        candidateFitInfo=candidateFitInfo, rejectedCandidates=rejectedCandidates,
        candidatesTooLarge=candidatesTooLarge, relativelik_i=relativelik_i, AICmin=AICmin, timevect=timevect,
        I0=I0, data=data, ydata=ydata, data1=data1, onset_thrs2=onset_thrs2, bestfit=bestfit, factor1=factor1,
        dist1=dist1, method1=method1, flag1=flag1, npatches_fixed=npatches_fixed, onset_fixed=onset_fixed,
        smoothfactor1=smoothfactor1, calibrationperiod1=calibrationperiod1, typedecline2=typedecline2,
        fitSeriesInfo=fitSeriesInfo, weekday=weekday, LB=LB, UB=UB, isLog=isLog, P0=P0, patchCap=patchCap,
        starts_base=starts_base, file=None, sensitivityFile=None, fitSettings=fitSettings,
        fitRunId=fit_run_id or "", fitRevision=spatialWaveFitRevision(),
        calibrationFingerprint=calibration_fingerprint if calibration_fingerprint is not None else "", **refined,
    )  # fmt: skip

    # <=============================================================================================>
    # <===================================  Save the results  ======================================>
    # <=============================================================================================>
    if save:
        from .io import save_mat

        os.makedirs(output_dir, exist_ok=True)
        name = "ABC-original-%s.mat" % _fit_file_stem(
            npatches_fixed, onset_fixed, typedecline2, smoothfactor1, str(datafilename1)[:-4], flag1, method1, dist1,
            calibrationperiod1,
        )  # fmt: skip
        search.file = os.path.join(output_dir, name)
        save_mat(
            search.file,
            dict(
                RMSES=RMSES, PS=PS, npatches=npatches, onset_thr=onset_thr, typedecline1=typedecline1, P=P,
                AICmin=AICmin, relativelik_i=relativelik_i.reshape(-1, 1), timevect=timevect.reshape(-1, 1), I0=I0,
                data=data.reshape(-1, 1), ydata=ydata.reshape(-1, 1), data1=data1, bestfit=bestfit.reshape(-1, 1),
                fitDiagnostics=fitDiagnostics, fitDiagnosticsColumns=FIT_DIAGNOSTICS_COLUMNS,
                rejectedCandidates=rejectedCandidates, candidatesTooLarge=candidatesTooLarge,
                onset_thrs2=onset_thrs2, factor1=factor1, dist1=dist1, method1=method1, flag1=flag1,
                npatches_fixed=npatches_fixed, onset_fixed=onset_fixed, smoothfactor1=smoothfactor1,
                calibrationperiod1=calibrationperiod1, typedecline2=typedecline2, numstartpoints=numstartpoints,
                M=M, DT=DT, LB=LB, UB=UB, isLog=isLog, P0=P0, z0=z0, patchCap=patchCap,
                datafilename1=str(datafilename1), weekday=weekday, fitSettings=fitSettings,
                fitRunId=search.fitRunId, fitRevision=search.fitRevision,
                calibrationFingerprint=search.calibrationFingerprint, **refined,
            ),
        )  # fmt: skip

        write_refinement(search, fitSettings)

    return RMSES, PS, npatches, onset_thr, typedecline1, P, search


# <============================================================================>
# <================================ Accepted fit ==============================>
# <============================================================================>


def makeSpatialWaveAcceptedFit(
    P, Pstart, bestfit, components, data1, target, method1, dist1, npatches, flag1, onset_thr, typedecline1,
    onset_fixed, optimizerObjective, exitflag, output, searchRank, searchAICc, searchRelativeLikelihood, patchCap=None, freeMask=None,
):  # fmt: skip
    """Freeze and score the accepted (pre-bootstrap) fit.

    Port of ``makeSpatialWaveAcceptedFit.m``. No integration or optimization
    is performed here. The scored curve is the actual final curve.

    ``npatches`` is the number of sub-epidemics ACTIVE in the accepted curve
    (it enters the AICc, as in the search) and ``components`` holds their
    cumulative trajectories. ``patchCap`` is the number the model was fitted
    with (:func:`spatialWavePatchCap`); the bootstrap, the plots and the
    forecast simulate with it.

    Returns a Struct (schema 2): ``schemaVersion``, ``parameters``,
    ``initialParameters``, ``modelSpec`` (``[npatches, onset_thr,
    typedecline1]``), ``patchCap``, ``method``, ``distribution``,
    ``growthModel``, ``onsetFixed``, ``data``, ``target``, ``bestfit``,
    ``componentCurves``, ``scoringCurve``, ``objectiveValue``,
    ``optimizerObjectiveValue``, ``optimizerExitflag``, ``optimizerOutput``,
    ``numObservations``, ``numParameters``, ``AICc``, ``AICcFitTerm``,
    ``AICcPenaltyTerm``, ``searchRank``, ``searchAICc``,
    ``searchRelativeLikelihood``, ``rank`` and ``relativeLikelihood`` (both
    NaN until the selected fits are ranked by :func:`finalizeSpatialWaveFits`).
    """
    npatches = int(npatches)
    if patchCap is None or np.size(patchCap) == 0:
        patchCap = npatches
    ok = isinstance(patchCap, (int, float, np.integer, np.floating)) and not isinstance(patchCap, bool)
    if not (ok and math.isfinite(patchCap) and patchCap == int(patchCap) and patchCap >= npatches):
        raise SpatialWaveError(
            "SpatialWave:InvalidPatchCount",
            "patchCap must be an integer no smaller than the number of active sub-epidemics.",
        )
    try:
        P = np.asarray(P, dtype=float).ravel()
        Pstart = np.asarray(Pstart, dtype=float).ravel()
        ok = P.size == 7 and Pstart.size == 7 and bool(np.all(np.isfinite(P)) and np.all(np.isfinite(Pstart)))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError(
            "SpatialWave:InvalidAcceptedParameters",
            "Accepted and initial parameter vectors must have seven finite real values.",
        )
    try:
        bestfit = np.asarray(bestfit, dtype=float).ravel()
        target = np.asarray(target, dtype=float).ravel()
        data1 = np.asarray(data1, dtype=float)
        components = np.asarray(components, dtype=float)
        if components.ndim == 1:
            components = components.reshape(-1, 1)
        ok = (
            bestfit.size > 0 and bool(np.all(np.isfinite(bestfit))) and bool(np.all(np.isfinite(target)))
            and bestfit.size == target.size and data1.ndim == 2 and data1.shape == (target.size, 2)
            and components.shape == (target.size, npatches) and bool(np.all(np.isfinite(components)))
        )  # fmt: skip
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError(
            "SpatialWave:InvalidAcceptedCurve",
            "Accepted curve, component trajectories and calibration target must agree in length and be finite and real.",
        )
    n = target.size
    k = get_nparams(method1, dist1, npatches, flag1, 1, onset_fixed, freeMask)
    # Revision SW-12: the first point is fixed at the first observation and does
    # not count, so n - 1 points carry information (getAICc).
    if n - 1 <= k + 1:
        raise SpatialWaveError(
            "SpatialWave:UnsupportedFinalFitAICc",
            "Cannot report the final ranking score with n=%d and k=%d; n must exceed k+2 (the first point does not count)."
            % (n, k),
        )
    if target[0] > 0 and np.all(bestfit == 0):
        raise SpatialWaveError(
            "SpatialWave:InvalidAcceptedCurve", "The all-zero-curve optimization penalty is not a final-fit likelihood."
        )
    fval, scoringCurve = getSpatialWaveObjective(target, bestfit, method1, float(P[-2]), float(P[-1]), conditionNB=True)
    if not (np.ndim(fval) == 0 and math.isfinite(fval)):
        raise SpatialWaveError(
            "SpatialWave:InvalidAcceptedObjective",
            "The objective evaluated on the accepted curve must be finite and real.",
        )
    # Revision SW-12: complete likelihood of the points after the first. The
    # first fitted value is read from the curve that was scored.
    fvalAdjust = spatialWaveAICcAdjustment(method1, target, float(scoringCurve[0]), float(P[-2]), float(P[-1]), conditionNB=True)[0]
    AICc, part1, part2, kAICc, _ = getAICc(method1, dist1, npatches, flag1, 1, fval, n, onset_fixed, fvalAdjust, freeMask)
    if k != kAICc or not math.isfinite(AICc):
        raise SpatialWaveError(
            "SpatialWave:InvalidAcceptedAICc",
            "The accepted curve must produce a finite real ranking score with a consistent parameter count.",
        )
    labels = criterion_labels(method1)
    return Struct(
        ranking_criterion=labels.score, ranking_score=float(AICc), complexity_penalty=float(part2),
        **{labels.fit_term: float(part1)},
        schemaVersion=2, parameters=P, initialParameters=Pstart,
        modelSpec=np.array([npatches, float(onset_thr), float(typedecline1)], dtype=float), patchCap=int(patchCap),
        method=method1, distribution=dist1, growthModel=flag1, onsetFixed=onset_fixed, data=data1, target=target,
        bestfit=bestfit, componentCurves=components, scoringCurve=scoringCurve, objectiveValue=float(fval),
        optimizerObjectiveValue=optimizerObjective, optimizerExitflag=exitflag, optimizerOutput=output,
        numObservations=n, numParameters=k, AICc=float(AICc), AICcFitTerm=float(part1),
        AICcPenaltyTerm=float(part2), searchRank=searchRank, searchAICc=searchAICc,
        searchRelativeLikelihood=searchRelativeLikelihood, rank=math.nan, relativeLikelihood=math.nan,
    )  # fmt: skip


# <============================================================================>
# <=============================== Bootstrap ==================================>
# <============================================================================>


def _refit_task(task):
    """One bootstrap refit (runs on a worker of the pool when useParallel is on)."""
    context, ydata, P, LB, UB, isLog, starts, refitSettings = task
    refitContext = Struct(context)
    refitContext.ydata = spatialWaveFitSeries(
        ydata, context.get("smoothingSpan", 1), context.method1, refitSettings
    )[0]
    Pb, fb, info = fitSpatialWaveModel(refitContext, P, LB, UB, isLog, starts, 0, refitSettings)
    nActiveB = info.nActive
    fallbackB = False
    failedB = False
    messageB = ""
    if not info.success:
        if info.fallback is not None:
            # unresolved refit: keep its best valid end point
            Pb = info.fallback.P
            fb = info.fallback.fval
            nActiveB = info.fallback.nActive
            fallbackB = True
        else:
            failedB = True
            messageB = info.message
            Pb = np.full(7, np.nan)
    return (
        np.asarray(Pb, dtype=float), bool(info.success), fallbackB, info.exitflag, nActiveB, info.startAgreement,
        info.gradientInfNorm, bool(info.polish.run), bool(info.polish.improved),
        np.size(info.atLowerBound) + np.size(info.atUpperBound), fb, failedB, messageB,
    )  # fmt: skip


def spatialWaveBootstrapRefits(context, curves, P, LB, UB, isLog, startSets, settings=None, useParallel=False):
    """Refit every bootstrap dataset of one ranked model.

    Port of ``spatialWaveBootstrapRefits.m``.

    ``context``    fit context of the ranked model (:func:`spatialWaveObjective`)
    ``curves``     the synthetic datasets, one per column
    ``P``          the ranked fit, ``[r, p, a, K, q, alpha, d]``
    ``LB``, ``UB``, ``isLog``  search space (:func:`spatialWaveSearchSpace`)
    ``startSets``  list with one matrix of start points per dataset (rows in
                   original units), drawn beforehand so that the result does
                   not depend on how the work is shared out
    ``settings``   fit settings; each refit makes one multi-start pass from
                   its own start points, serially
    ``useParallel``  True: the datasets are refitted on the process pool

    Returns ``(Phatss, diagnostics)``: one refit per row, and a Struct of
    vectors with one entry per dataset: ``success``, ``usedFallback``,
    ``exitflag``, ``nActive``, ``startAgreement``, ``gradientInfNorm``,
    ``polishRun``, ``polishImproved``, ``nAtBound``, ``fval``.

    A refit with no converged local minimum is counted as unresolved and its
    best valid end point is kept. A dataset with no valid parameter vector at
    all stops the run (``SpatialWave:BootstrapFitFailed``).
    """
    settings = resolve_fit_settings(settings)
    curves = np.asarray(curves, dtype=float)
    if curves.ndim == 1:
        curves = curves.reshape(-1, 1)
    M = curves.shape[1]
    refitSettings = Struct(settings)
    refitSettings.useParallel = False  # no pool inside a pool
    refitSettings.fitMaxAttempts = 1  # start points are given; none are drawn on a worker
    context = Struct(context)
    tasks = [(context, curves[:, b].copy(), P, LB, UB, isLog, startSets[b], refitSettings) for b in range(M)]

    results = None
    if useParallel and M > 1:
        try:
            pool = _get_pool()
            workers = getattr(pool, "_max_workers", None) or os.cpu_count() or 1
            results = list(pool.map(_refit_task, tasks, chunksize=max(1, M // (4 * workers))))
        except SpatialWaveError:
            raise
        except Exception as poolError:
            spatialWaveWarning(
                "SpatialWave:ParallelUnavailable",
                "Parallel pool unavailable (%s); the bootstrap refits run serially.", poolError,
            )  # fmt: skip
            shutdown_pool()
            results = None
    if results is None:
        results = [_refit_task(task) for task in tasks]

    Phatss = np.zeros((M, 7))
    diagnostics = Struct(
        success=np.zeros(M, dtype=bool), usedFallback=np.zeros(M, dtype=bool), exitflag=np.full(M, np.nan),
        nActive=np.full(M, np.nan), startAgreement=np.full(M, np.nan), gradientInfNorm=np.full(M, np.nan),
        polishRun=np.zeros(M, dtype=bool), polishImproved=np.zeros(M, dtype=bool), nAtBound=np.full(M, np.nan),
        fval=np.full(M, np.nan),
    )  # fmt: skip
    for b, result in enumerate(results):
        (Pb, success, usedFallback, exitflag, nActive, startAgreement, gradientInfNorm, polishRun, polishImproved,
         nAtBound, fb, failed, message) = result  # fmt: skip
        if failed:
            raise SpatialWaveError(
                "SpatialWave:BootstrapFitFailed",
                "Bootstrap dataset %d has no valid parameter vector: %s" % (b + 1, message),
            )
        Phatss[b, :] = Pb
        diagnostics.success[b] = success
        diagnostics.usedFallback[b] = usedFallback
        diagnostics.exitflag[b] = exitflag
        diagnostics.nActive[b] = nActive
        diagnostics.startAgreement[b] = startAgreement
        diagnostics.gradientInfNorm[b] = gradientInfNorm
        diagnostics.polishRun[b] = polishRun
        diagnostics.polishImproved[b] = polishImproved
        diagnostics.nAtBound[b] = nAtBound
        diagnostics.fval[b] = fb
    return Phatss, diagnostics


_PARAMETER_NAMES = ["r", "p", "a", "K", "q", "alpha", "d"]


def fittingModifiedLogisticFunctionPatchMultiple(
    RMSES, relativelik_i, PS, data1, DT, epidemic_period, M, flagX, numstartpoints, rank1, *,
    method1, dist1, npatches_fixed, onset_fixed, smoothfactor1, factor1=None,
    fit_settings=None, plot=True, verbose=True, rng=None,
):  # fmt: skip
    """Accepted fit and bootstrap of one ranked model.

    Port of ``fittingModifiedLogisticFunctionPatchMultiple.m``. Takes row
    ``rank1`` of the search ranking (``RMSES``, ``PS``), scores its curve, and
    derives parameter uncertainty by parametric bootstrap: ``M`` synthetic
    datasets are drawn around the fitted curve with the error structure
    ``dist1`` (:func:`AddPoissonError`) and each is refitted
    (:func:`spatialWaveBootstrapRefits`) from the ranked vector, one jittered
    copy of it and ``bootstrapStarts`` Latin-hypercube points. The ranked fit
    is bootstrapped as it stands.

    Parameters
    ----------
    RMSES, relativelik_i, PS : ranking, relative likelihoods and parameter
        vectors of the search
    data1 : n-by-2 array, time index and incidence
    DT, numstartpoints : kept as in MATLAB (not used)
    epidemic_period : ONE-BASED rows of ``data1`` to use
    M : number of bootstrap realizations
    flagX : growth model
    rank1 : row of the ranking to bootstrap (ONE-BASED: 1 is the best model)
    method1, dist1, npatches_fixed, onset_fixed, smoothfactor1 : the settings
        MATLAB reads from global variables
    factor1 : retained for compatibility. Least squares with ``dist1=2``
        computes its own factor for this rank using ``dispersionMethod``.

    Returns
    -------
    ``(Phatss, npatches, onset_thr, typedecline1, curves, bestfit, data1, P0, AICc_best, RelLik_best, factor1, d, fitResult, bootstrapDiagnostics)``
        ``Phatss``: M-by-7 refitted vectors. ``npatches``: sub-epidemics
        active in the accepted fit (``fitResult.patchCap`` holds the number
        the model was fitted with). ``curves``: the synthetic datasets
        (columns). ``bestfit``: the curve of the ranked fit. ``P0``: the
        ranked vector. ``AICc_best``: the AICc of the accepted curve.
        ``RelLik_best``: NaN (set when the selected fits are ranked).
        ``factor1``: the noise scale used. ``d``: the power d of the ranked
        fit. ``fitResult``: :func:`makeSpatialWaveAcceptedFit`.
        ``bootstrapDiagnostics``: the Struct of
        :func:`spatialWaveBootstrapRefits` plus ``searchLB``, ``searchUB``,
        ``searchIsLog``, ``refitsAtLowerBound``, ``refitsAtUpperBound``,
        ``parameterNames``, ``identifiability`` and ``notIdentified``.
    """
    fitSettings = resolve_fit_settings(fit_settings)
    # Standalone callers may explicitly supply their own stream. In that
    # case draw all datasets before generating any optimizer starts.
    master = fitSettings.rngSeed if rng is None else None
    rng = get_rng(rng)
    flag1 = flagX
    M = int(M)
    rank1 = int(rank1)
    odeOptions = spatialWaveOdeOptions()

    # <=============================================================================================>
    # <========== Load previously inferred models according to AICc (best to worst fits) ===========>
    # <=============================================================================================>
    # remove repeated rows
    RMSES = np.asarray(RMSES, dtype=float)
    PS = np.asarray(PS, dtype=float)
    relativelik_i = np.asarray(relativelik_i, dtype=float).ravel()
    RMSES, index1 = unique_rows_stable(RMSES)
    PS = PS[index1, :]
    relativelik_i = relativelik_i[index1]

    row = rank1 - 1
    npatches = int(RMSES[row, 0])
    onset_thr = float(RMSES[row, 1])
    typedecline1 = RMSES[row, 2]
    if not (math.isfinite(typedecline1) and typedecline1 in (1, 2)):
        raise SpatialWaveError(
            "SpatialWave:InvalidDeclineFamily",
            "The selected decline family must be 1 (exponential) or 2 (power-law). Received %g." % typedecline1,
        )
    typedecline1 = int(typedecline1)

    # Number of sub-epidemics the search fitted this candidate with. Column 1
    # of RMSES is the number that became ACTIVE, which can be smaller. The
    # bootstrap and the forecast use the fitted number, so a bootstrap dataset
    # or a forecast can start a sub-epidemic that the fitted threshold allows.
    nActiveSearch = npatches
    patchCap = spatialWavePatchCap(nActiveSearch, onset_thr, onset_fixed, npatches_fixed)
    searchAICc = float(RMSES[row, 3])
    searchRelativeLikelihood = float(relativelik_i[row])
    # A single fit has no valid final relative likelihood until all selected
    # accepted fits have been rescored. The runner fills this after reranking.
    RelLik_best = math.nan
    P0 = PS[row, :].astype(float).copy()
    P0_search = P0.copy()

    # <=============================================================================================>
    # <================================ Data and fit context ======================================>
    # <=============================================================================================>
    data1 = _prepare_window(data1, epidemic_period)
    data = data1[:, 1].copy()
    timevect = data1[:, 0].copy()
    I0 = float(data[0])  # initial condition

    # Same bounds, coordinate scales and fitted series as the search.
    ydata, fitSeriesInfo = spatialWaveFitSeries(data, smoothfactor1, method1, fitSettings)

    # Day-of-week factors, as in the search.
    weekday = spatialWaveWeekdayFactors(data, fitSettings, fitSeriesInfo)
    weekdayCurve = spatialWaveWeekdayCurve(weekday, data.size)
    if weekdayCurve is not None:
        I0 = I0 / weekdayCurve[0]

    initialSeed = I0 / npatches_fixed if onset_fixed == 1 and patchCap > 1 else I0
    LB, UB, isLog, _ = spatialWaveSearchSpace(data, flag1, method1, fitSettings, initialSeed, npatches=patchCap)
    used = parameter_mask(flag1, method1, patchCap)
    P0[~used] = _NEUTRAL[~used]

    # Explicit fit context: the objective reads nothing from globals. The
    # decline family of the selected model is part of it.
    context = Struct(
        timevect=timevect, ydata=ydata, I0=I0, npatches=patchCap, onset_fixed=onset_fixed, onset_thr=onset_thr,
        flag1=flag1, typedecline1=typedecline1, method1=method1, odeOptions=odeOptions, weekdayFactor=weekdayCurve,
    )  # fmt: skip

    # <=============================================================================================>
    # <===== The ranked fit, as it stands =========================================================>
    # <=============================================================================================>
    context.smoothingSpan = fitSeriesInfo.smoothingSpan
    P = P0
    fval, rankedDetail = spatialWaveObjective(P, context)
    if not rankedDetail.success:
        raise SpatialWaveError(
            "SpatialWave:RankedFitInvalid", "The ranked fit %d cannot be scored: %s" % (rank1, rankedDetail.message)
        )
    r_hat, p_hat, a_hat, K_hat, q_hat = (float(v) for v in P[:5])
    alpha_hat = float(P[-2])
    d_hat = float(P[-1])

    # The accepted curve comes from the simulator the objective used, with the
    # same number of sub-epidemics, so it is the curve that was optimized.
    _, x, totinc, patchIncidence, activation = simulateSpatialWave(
        timevect, I0, patchCap, onset_fixed, onset_thr, flag1, typedecline1, r_hat, p_hat, a_hat, K_hat, q_hat,
        odeOptions,
    )  # fmt: skip
    if weekdayCurve is not None:  # the curve on the scale of the data
        totinc = totinc * weekdayCurve
        patchIncidence = patchIncidence * weekdayCurve[:, None]
    nActiveFit = activation.nActive  # sub-epidemics active by the end of the calibration period

    bestfit = totinc

    # Freeze a matched accepted result BEFORE the bootstrap. The AICc counts
    # the sub-epidemics that are active in the accepted curve (the policy of
    # the search); patchCap is stored beside it.
    rankedOutput = Struct(message="Ranked fit of the search, used unchanged (revision SW-2).")
    fitResult = makeSpatialWaveAcceptedFit(
        P, P0_search, bestfit, x[:, :nActiveFit], data1, ydata, method1, dist1, nActiveFit, flag1, onset_thr,
        typedecline1, onset_fixed, fval, 1, rankedOutput, rank1, searchAICc, searchRelativeLikelihood, patchCap, UB > LB,
    )  # fmt: skip
    AICc_best = fitResult.AICc
    numparams = fitResult.numParameters
    if fitSettings.checkPatchLimit:
        diagnostic = spatialWavePatchDiagnostic(
            timevect, I0, patchCap, onset_fixed, onset_thr, flag1, typedecline1, P, odeOptions
        )
        fitResult.patchDiagnostic = diagnostic
        if diagnostic.status == "failed":
            spatialWaveWarning("SpatialWave:PatchDiagnosticFailed",
                               "Could not check the component limit for search rank %d. %s", rank1, diagnostic.message)
        elif diagnostic.capBinding:
            spatialWaveWarning(
                "SpatialWave:PatchLimitBinding",
                "Search rank %d reached its limit of %d components. At the fitted parameters, component %d "
                "would start at t=%.8g, %.6g time units before the calibration cutoff (t=%.8g). "
                "Check sensitivity to a larger component limit.",
                rank1, patchCap, patchCap + 1, diagnostic.nextOnset, diagnostic.delay, timevect[-1],
            )

    dispersion = None
    if method1 == 0 and dist1 == 2:
        dispersion = _bootstrap_dispersion(data, bestfit, numparams - 1, fitSettings.dispersionMethod)
        factor1 = dispersion.factor1
        fitResult.dispersion = dispersion
        if not math.isfinite(dispersion.phi):
            spatialWaveWarning(
                "SpatialWave:Dispersion",
                "Rank %d has no finite %s dispersion estimate. Using Poisson noise for this rank.",
                rank1, dispersion.method,
            )
    elif method1 == 0 and dist1 == 0:  # normal distribution of the error structure
        var1 = np.sum((bestfit - data) ** 2) / (bestfit.size - numparams)
        factor1 = float(np.sqrt(var1))
    elif method1 == 6 and dist1 == 6:
        var1 = np.sum((bestfit - data) ** 2) / (bestfit.size - numparams)
        factor1 = float(np.sqrt(var1) / np.sqrt(2))  # scale parameter: b = sigma/sqrt(2)
    elif method1 in (3, 4, 5):
        # The synthetic datasets of this ranked model are drawn with ITS OWN
        # fitted dispersion.
        factor1 = alpha_hat

    if plot:
        import matplotlib.pyplot as plt

        fig = plt.figure(10)
        fig.clf()
        ax = fig.add_subplot(1, 1, 1)
        for j in range(nActiveFit):
            ax.plot(timevect, patchIncidence[:, j])
        ax.plot(timevect, totinc, "r")
        ax.plot(timevect, data, "bo", markerfacecolor="none")
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Incidence")

    # <=============================================================================================>
    # <======================== Vector with parameter estimates ====================================>
    # <=============================================================================================>
    if verbose:
        display = np.array(fitResult.parameters, dtype=float, copy=True)
        display[~used] = np.nan
        if spatialWaveStructuralDiagnostics(fitResult, LB, UB).qStatus != "conditional":
            display[4] = np.nan
        print("\nRanked model %d, estimates [r p a K q alpha d]: %s" % (rank1, mat2str(display, 5)))
        print("Bootstrap: %d refits of ranked model %d ..." % (M, rank1))

    # <=============================================================================================>
    # <========== Generate parameter uncertainty via parametric bootstrapping ======================>
    # <=============================================================================================>
    yi = np.cumsum(totinc)

    # Synthetic datasets and the start points of their refits, all drawn here
    # first: the ranked vector, one jittered copy of it and
    # fitSettings.bootstrapStarts Latin-hypercube points, in the scaled search
    # space. The refits can then run on a process pool and give the same
    # numbers as serially.
    curves = np.zeros((yi.size, M))
    startSets = []
    unitMap = spatialWaveUnitMap("make", dict(z0=P, LB=LB, UB=UB, isLog=isLog))
    for real in range(M):
        data_rng = _stage_rng(master, "data", rank1, real) if master is not None else rng
        curves[:, real] = AddPoissonError(yi, 1, dist1, factor1, d_hat, data_rng)[:, 0]
    for real in range(M):
        refit_rng = _stage_rng(master, "refit", rank1, real) if master is not None else rng
        startSets.append(spatialWaveStartPoints(unitMap, fitSettings.bootstrapStarts, 1, P, refit_rng))

    if method1 in (3, 4, 5):
        curves[0, :] = data[0]

    Phatss, bootstrapDiagnostics = spatialWaveBootstrapRefits(
        context, curves, P, LB, UB, isLog, startSets, fitSettings, fitSettings.useParallel
    )

    # <=============================================================================================>
    # <================================ Bootstrap summary =========================================>
    # <=============================================================================================>
    acceptedBootstrap = int(np.sum(bootstrapDiagnostics.success))
    free = UB > LB
    atLower = np.sum((np.abs(Phatss - LB) <= 1e-6 * np.maximum(1, np.abs(LB))) & free, axis=0)
    atUpper = np.sum((np.abs(Phatss - UB) <= 1e-6 * np.maximum(1, np.abs(UB))) & free, axis=0)
    if dispersion is not None:
        bootstrapDiagnostics.dispersion = dispersion
    bootstrapDiagnostics.patchCap = patchCap
    bootstrapDiagnostics.growthModel = flag1
    bootstrapDiagnostics.searchLB = LB
    bootstrapDiagnostics.searchUB = UB
    bootstrapDiagnostics.searchIsLog = isLog
    bootstrapDiagnostics.refitsAtLowerBound = atLower
    bootstrapDiagnostics.refitsAtUpperBound = atUpper
    bootstrapDiagnostics.parameterNames = list(_PARAMETER_NAMES)

    # <=========================== Parameter identifiability (PII) ====================================>
    # The identifiability report of this ranked model, from the refits just
    # made: PII, share of the search range, share of refits at each bound,
    # Monte Carlo error, verdict per parameter and the pairs that trade off.
    bootstrapDiagnostics.identifiability = spatialWaveIdentifiability(
        Phatss, LB, UB, P, fitSettings, patchCap=patchCap, flag1=flag1, fitResult=fitResult
    )
    if verbose:
        spatialWavePrintPII(
            bootstrapDiagnostics.identifiability, "Parameter identifiability (PII) of ranked model %d" % rank1
        )
    piiReport = bootstrapDiagnostics.identifiability
    notIdentified = [name for name, verdict in zip(piiReport.name, piiReport.verdict) if verdict == "not identified"]
    bootstrapDiagnostics.notIdentified = notIdentified
    if notIdentified:
        spatialWaveWarning(
            "SpatialWave:NotIdentified",
            "Ranked model %d: %s not identified by these data. The 95%% interval covers %.0f%% or more of what the "
            "search bounds allow, so it reflects the bounds, not the data; do not interpret the estimate. "
            "See the table printed above.",
            rank1, ", ".join(notIdentified), 100 * piiReport.notIdentifiedRatio,
        )  # fmt: skip

    if verbose:
        print("\nBootstrap summary for ranked model %d:" % rank1)
        print("Requested bootstrap datasets: %d" % M)
        print("Accepted bootstrap datasets: %d" % acceptedBootstrap)
        print("Unresolved bootstrap datasets: %d" % (M - acceptedBootstrap))
        print(
            "Refits with fewer than %d active sub-epidemics: %d"
            % (nActiveFit, int(np.sum(bootstrapDiagnostics.nActive < nActiveFit)))
        )
        print(
            "Refits with more than %d active sub-epidemics: %d"
            % (nActiveFit, int(np.sum(bootstrapDiagnostics.nActive > nActiveFit)))
        )
        for k in range(7):
            if k == 4 and np.isnan(display[4]):
                continue
            if atLower[k] > 0:
                print("   %s at its lower bound (%g) in %d of %d refits" % (_PARAMETER_NAMES[k], LB[k], atLower[k], M))
            if atUpper[k] > 0:
                print("   %s at its upper bound (%g) in %d of %d refits" % (_PARAMETER_NAMES[k], UB[k], atUpper[k], M))
        print("Refits in which the polish ran: %d\n" % int(np.sum(bootstrapDiagnostics.polishRun)))

    # More than 2.5% of the refits at a bound: the 95% percentile interval of
    # that parameter ends at the bound, not where the data put it.
    for k, (lowerName, upperName) in ((0, ("rLB", "rUB")), (3, ("KLB", "KUB"))):
        if atLower[k] > 0.025 * M:
            spatialWaveWarning(
                "SpatialWave:BootstrapAtBound",
                "Ranked model %d: %d of %d bootstrap refits have %s at its lower limit (%g), so its 95%% interval "
                "ends at the limit. Set %s in options_fit_settings_sw.m to move it.",
                rank1, atLower[k], M, _PARAMETER_NAMES[k], LB[k], lowerName,
            )  # fmt: skip
        if atUpper[k] > 0.025 * M:
            spatialWaveWarning(
                "SpatialWave:BootstrapAtBound",
                "Ranked model %d: %d of %d bootstrap refits have %s at its upper limit (%g), so its 95%% interval "
                "ends at the limit. Set %s in options_fit_settings_sw.m to move it.",
                rank1, atUpper[k], M, _PARAMETER_NAMES[k], UB[k], upperName,
            )  # fmt: skip

    # Public point estimates correspond to bestfit and AICc_best.
    P0 = fitResult.parameters
    d = float(P0[-1])
    # Output: the number of ACTIVE sub-epidemics of the accepted fit, as in the
    # ranking. fitResult.patchCap holds the number the model was fitted with.
    npatches = int(fitResult.modelSpec[0])
    return (Phatss, npatches, onset_thr, typedecline1, curves, bestfit, data1, P0, AICc_best, RelLik_best, factor1, d,
            fitResult, bootstrapDiagnostics)  # fmt: skip
