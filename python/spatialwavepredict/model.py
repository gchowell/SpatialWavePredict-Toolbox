"""The spatial wave sub-epidemic model: growth kernels, sizes, event-driven simulation.

Ports of ``modifiedLogisticGrowthPatch.m``, ``spatialWaveInitialState.m``,
``spatialWaveIncidence.m``, ``spatialWaveSizes.m``,
``getsubepidemicsizesFinite.m``, ``spatialWavePatchCap.m``,
``spatialWaveActivationEvent.m``, ``spatialWaveForecastExtraPatches.m``,
``spatialWaveOdeOptions.m`` and ``simulateSpatialWave.m``.

The model
---------
An epidemic wave is a sequence of sub-epidemics that share the growth
parameters ``r``, ``p`` and ``a``. The size of sub-epidemic ``j`` declines
along the wave: ``K_j = K0*exp(-q*(j-1))`` (decline family 1) or
``K_j = K0*j**(-q)`` (family 2). Sub-epidemic ``j+1`` starts, from a seed of
one case, when the cumulative curve of sub-epidemic ``j`` reaches the onset
threshold ``C_thr``.

How the simulation is computed here
-----------------------------------
MATLAB computes the next crossing from the growth law, integrates the
active sub-epidemics together with ``ode15s`` up to that time, switches
the next one on and restarts. The equations of the
sub-epidemics are not coupled: sub-epidemic ``j+1`` only needs to know WHEN
sub-epidemic ``j`` reached the threshold. The port therefore integrates one
sub-epidemic at a time with LSODA (``scipy.integrate.odeint``), finds the
crossing time of the threshold to the solver tolerance, and starts the next
sub-epidemic from its seed at that time. The trajectory is the same function
of time as in MATLAB; the two solvers agree to their tolerances (RelTol 1e-8,
AbsTol 1e-10).

The generalized Richards kernel (flag1 = 2) is ``r C^p (1 - (C/K)^a)`` since
revision SW-13, as in GrowthPredict: with ``p = 1`` it is the Richards model
(flag1 = 4) and with ``a = 1`` the generalized logistic model (flag1 = 1).
Until then it was ``r C^p (1 - C/K)^a``, which is complex for ``C > K`` with a
fractional ``a`` and needed a guard here; the present expression needs none.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.integrate import odeint
from scipy.optimize import brentq

from .errors import SpatialWaveError
from .utils import Struct

_ODE_OK = "Integration successful."


# <============================================================================>
# <============================== Small validators ============================>
# <============================================================================>


def _is_real_number(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _is_scalar_number(v):
    """A real number, also when it arrives as a NumPy array with one element."""
    if _is_real_number(v):
        return True
    return isinstance(v, np.ndarray) and v.size == 1 and v.dtype.kind in "iuf"


def _check_patch_count(npatches, message="npatches must be a positive integer."):
    if not (_is_scalar_number(npatches) and math.isfinite(npatches) and npatches >= 1 and npatches == int(npatches)):
        raise SpatialWaveError("SpatialWave:InvalidPatchCount", message)
    return int(npatches)


def _check_onset_mode(onset_fixed):
    ok = isinstance(onset_fixed, (bool, np.bool_)) or _is_scalar_number(onset_fixed)
    if not (ok and (onset_fixed == 0 or onset_fixed == 1)):
        raise SpatialWaveError("SpatialWave:InvalidOnsetMode", "onset_fixed must be 0 or 1.")
    return int(onset_fixed)


def _check_flag(flag1):
    if not (_is_scalar_number(flag1) and flag1 in (0, 1, 2, 3, 4, 5)):
        raise SpatialWaveError("SpatialWave:InvalidModelFlag", "flag1 must be an integer from 0 to 5.")
    return int(flag1)


# <============================================================================>
# <=============================== Growth kernels =============================>
# <============================================================================>


def _rhs(flag1, r, p, a, K):
    """Right-hand side ``rhs(y, t)`` of ONE sub-epidemic for ``odeint`` (y has one entry).

    The six expressions of ``modifiedLogisticGrowthPatch.m``. A value that
    MATLAB would return as NaN or complex (negative base with a fractional
    exponent, log of a negative number, division by zero) is returned as NaN,
    and an overflow as Inf; both make the simulation fail, as in MATLAB.
    """
    pow_ = math.pow
    log = math.log
    nan = math.nan
    inf = math.inf

    if flag1 == 0:  # GGM

        def rhs(y, t):
            try:
                return (r * pow_(y[0], p),)
            except OverflowError:
                return (inf,)
            except (ValueError, ZeroDivisionError):
                return (nan,)

    elif flag1 == 1:  # GLM

        def rhs(y, t):
            c = y[0]
            try:
                return ((r * pow_(c, p)) * (1 - c / K),)
            except OverflowError:
                return (inf,)
            except (ValueError, ZeroDivisionError):
                return (nan,)

    elif flag1 == 2:  # Generalized Richards: the exponent a is on C/K

        def rhs(y, t):
            c = y[0]
            try:
                return ((r * pow_(c, p)) * (1 - pow_(c / K, a)),)
            except OverflowError:
                return (inf,)
            except (ValueError, ZeroDivisionError):
                return (nan,)

    elif flag1 == 3:  # Logistic

        def rhs(y, t):
            c = y[0]
            try:
                return ((r * c) * (1 - c / K),)
            except OverflowError:
                return (inf,)
            except (ValueError, ZeroDivisionError):
                return (nan,)

    elif flag1 == 4:  # Richards

        def rhs(y, t):
            c = y[0]
            try:
                return ((r * c) * (1 - pow_(c / K, a)),)
            except OverflowError:
                return (inf,)
            except (ValueError, ZeroDivisionError):
                return (nan,)

    elif flag1 == 5:  # Gompertz

        def rhs(y, t):
            c = y[0]
            try:
                return (r * c * log(K / c),)
            except OverflowError:
                return (inf,)
            except (ValueError, ZeroDivisionError):
                return (nan,)

    else:
        raise SpatialWaveError("SpatialWave:InvalidModelFlag", "flag1 must be an integer from 0 to 5.")

    return rhs


def _kernel(flag1, r, p, a, K):
    """Growth rate dC/dt = f(C) of ONE sub-epidemic as a function of a float."""
    rhs = _rhs(flag1, r, p, a, K)
    return lambda c: rhs((c,), 0.0)[0]



def modifiedLogisticGrowthPatch(*args):
    """Derivative of every sub-epidemic for one fixed activation mask.

    ``dx = modifiedLogisticGrowthPatch(t, x, r, p, a, Ks, flag1, activeMask)``

    Port of ``modifiedLogisticGrowthPatch.m``. ``r``, ``p`` and ``a`` are
    shared by all sub-epidemics; ``Ks`` holds one size per sub-epidemic
    (:func:`spatialWaveSizes`). ``activeMask`` holds one zero or one per
    sub-epidemic; a dormant sub-epidemic has derivative 0 and its growth
    expression is not evaluated. Threshold decisions belong to
    :func:`simulateSpatialWave`. Returns an array with one entry per state.

    Growth expressions (flag1): 0 ``r C^p``; 1 ``r C^p (1 - C/K)``;
    2 ``r C^p (1 - (C/K)^a)``; 3 ``r C (1 - C/K)``; 4 ``r C (1 - (C/K)^a)``;
    5 ``r C log(K/C)``.
    """
    if len(args) != 8:
        raise SpatialWaveError(
            "SpatialWave:KernelInterface",
            "modifiedLogisticGrowthPatch now takes (t,x,r,p,a,Ks,flag1,activeMask). "
            "Call simulateSpatialWave for a complete trajectory.",
        )
    _t, x, r, p, a, Ks, flag1, activeMask = args
    x = np.asarray(x, dtype=float).ravel()
    dx = np.zeros(x.size)
    mask = np.asarray(activeMask).ravel().astype(bool)
    active = np.flatnonzero(mask)
    if active.size == 0:
        return dx
    if flag1 not in (0, 1, 2, 3, 4, 5):
        raise SpatialWaveError("SpatialWave:InvalidModelFlag", "flag1 must be an integer from 0 to 5.")
    Ks = np.asarray(Ks, dtype=float).ravel()
    for j in active:
        dx[j] = _kernel(int(flag1), float(r), float(p), float(a), float(Ks[j]))(float(x[j]))
    return dx


# <============================================================================>
# <======================== Initial state, sizes, incidence ===================>
# <============================================================================>


def spatialWaveInitialState(I0, npatches, onset_fixed):
    """Initial state and activation mask of the wave.

    Port of ``spatialWaveInitialState.m``. ``onset_fixed``, not the threshold
    value, defines the initialization:

    0  ``IC = [I0, 1, ..., 1]``, initially only the first sub-epidemic is
       active (the one-case seeds of the later ones are numerical initial
       states, not cases of the first observation);
    1  ``IC = I0/npatches`` for all, all active.

    Returns ``(IC, active0)``.
    """
    if not (_is_scalar_number(I0) and math.isfinite(I0) and I0 >= 0):
        raise SpatialWaveError("SpatialWave:InvalidI0", "I0 must be a finite, real, nonnegative scalar.")
    npatches = _check_patch_count(npatches)
    onset_fixed = _check_onset_mode(onset_fixed)
    IC = np.ones(npatches)
    active0 = np.zeros(npatches, dtype=bool)
    if onset_fixed == 0:
        IC[0] = float(I0)
        active0[0] = True
    else:
        IC[:] = float(I0) / npatches
        active0[:] = True
    return IC, active0


def spatialWaveIncidence(x, onset_fixed):
    """Convert a full cumulative trajectory to incidence per time interval.

    Port of ``spatialWaveIncidence.m``. ``x`` has one row per observation
    time and one column per sub-epidemic and must begin at the initial time
    of the calibration series. Later rows are interval increments. Only the
    first row is corrected for the one-case seeds of the sub-epidemics 2..n
    (``onset_fixed = 0``).

    Returns ``(totinc, patchIncidence)``. Each patch must be nondecreasing
    to the default solver tolerance.
    """
    total, patch, _ = _checked_incidence(x, onset_fixed)
    return total, patch


def _checked_incidence(x, onset_fixed):
    """Return the corresponding cumulative state as well as both incidences."""
    if np.iscomplexobj(x):
        raise SpatialWaveError("SpatialWave:InvalidTrajectory", "Cumulative states must be real.")
    try:
        x = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise SpatialWaveError("SpatialWave:InvalidTrajectory", "x must be a nonempty numeric matrix.") from None
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2 or x.size == 0:
        raise SpatialWaveError("SpatialWave:InvalidTrajectory", "x must be a nonempty numeric matrix.")
    onset_fixed = _check_onset_mode(onset_fixed)
    if not np.all(np.isfinite(x)) or np.any(x < 0):
        raise SpatialWaveError("SpatialWave:InvalidTrajectory", "Cumulative states must be finite and nonnegative.")
    # Test each patch against its own peak. A rebound from a tiny numerical
    # dip must not create extra cases, nor can another patch hide a decline.
    peak = np.maximum.accumulate(x, axis=0)
    if np.any(peak - x > 1e-10 + 1e-8 * peak):
        raise SpatialWaveError(
            "SpatialWave:InvalidTrajectory", "A cumulative patch trajectory decreases beyond solver tolerance."
        )
    x = peak
    patchIncidence = np.vstack([x[0:1, :], np.diff(x, axis=0)])
    if onset_fixed == 0:
        patchIncidence[0, 1:] = patchIncidence[0, 1:] - 1
    totinc = patchIncidence.sum(axis=1)
    if np.any(patchIncidence[0] < 0) or not np.all(np.isfinite(totinc)):
        raise SpatialWaveError(
            "SpatialWave:InvalidTrajectory", "Seed-corrected incidence must be finite and nonnegative."
        )
    return totinc, patchIncidence, x


def spatialWaveSizes(K0, q, npatches, typedecline1):
    """Sizes of the sub-epidemics of a wave (``spatialWaveSizes.m``).

    ``K_j = K0*exp(-q*(j-1))`` for ``typedecline1 = 1`` (exponential decline)
    and ``K_j = K0*j**(-q)`` for ``typedecline1 = 2`` (power law),
    ``j = 1..npatches``.
    """
    npatches = _check_patch_count(npatches)
    if not (_is_scalar_number(K0) and math.isfinite(K0) and _is_scalar_number(q) and math.isfinite(q)):
        raise SpatialWaveError("SpatialWave:InvalidGrowthParameters", "K0 and q must be finite real scalars.")
    j = np.arange(1, npatches + 1, dtype=float)
    with np.errstate(over="ignore"):
        if typedecline1 == 1:
            return float(K0) * np.exp(-float(q) * (j - 1))
        if typedecline1 == 2:
            return float(K0) * j ** (-float(q))
    raise SpatialWaveError(
        "SpatialWave:InvalidDeclineFamily", "The decline family must be 1 (exponential) or 2 (power law)."
    )


def getsubepidemicsizesFinite(K0, C_thr, q, typedecline1, maxPatches=None):
    """Sizes of the sub-epidemics a wave can have, and their total.

    Port of ``getsubepidemicsizesFinite.m``. Sub-epidemic ``j+1`` can start
    only if sub-epidemic ``j`` can reach the threshold, that is if
    ``K_j > C_thr``. ``maxPatches`` (default: no limit) caps the count.

    Returns ``(Ks, Ktot, n)``: the sizes (empty when there are infinitely
    many, or more than a million), their sum (``inf`` for an endless wave)
    and the number of sub-epidemics (``inf`` for an endless wave).
    """
    if maxPatches is None:
        maxPatches = math.inf
    if not (_is_scalar_number(maxPatches) and maxPatches >= 1 and (math.isinf(maxPatches) or maxPatches == int(maxPatches))):
        raise SpatialWaveError("SpatialWave:InvalidPatchCount", "maxPatches must be a positive integer or Inf.")
    ok = (
        _is_scalar_number(K0) and math.isfinite(K0) and K0 > 0
        and _is_scalar_number(q) and math.isfinite(q) and q >= 0
        and _is_scalar_number(C_thr) and not math.isnan(C_thr) and C_thr >= 0
    )
    if not ok:
        raise SpatialWaveError(
            "SpatialWave:InvalidGrowthParameters", "K0 must be positive, q nonnegative and C_thr nonnegative."
        )
    if typedecline1 not in (1, 2):
        raise SpatialWaveError(
            "SpatialWave:InvalidDeclineFamily", "The decline family must be 1 (exponential) or 2 (power law)."
        )
    K0, q, C_thr = float(K0), float(q), float(C_thr)
    if C_thr > K0:
        n = 1
    elif C_thr <= 1 or q == 0:
        if C_thr == K0 and C_thr > 1:
            n = 1  # q = 0 and K_j = C_thr: the threshold is approached, never reached
        else:
            n = maxPatches
    else:
        # m = number of j >= 1 with K_j > C_thr
        try:
            if typedecline1 == 1:  # K0*exp(-q*(j-1)) > C_thr  <=>  j < 1 + log(K0/C_thr)/q
                m = math.ceil(math.log(K0 / C_thr) / q)
            else:  # K0*j^(-q) > C_thr  <=>  j < (K0/C_thr)^(1/q)
                m = math.ceil((K0 / C_thr) ** (1 / q)) - 1
        except OverflowError:
            m = math.inf
        m = max(m, 0)
        n = min(m + 1, maxPatches)
    if math.isinf(n):
        return np.empty(0), math.inf, math.inf
    n = int(n)
    if n > 1e6:
        # A slow power-law decline can give an astronomically long wave. The
        # sizes are not listed then; their sum is computed without them.
        if typedecline1 == 1:  # geometric series
            Ktot = K0 * (-math.expm1(-q * n)) / (-math.expm1(-q))
        else:  # first 1e6 terms, then the Euler-Maclaurin tail
            N0 = 1e6
            head = float(np.sum(np.arange(1.0, N0 + 1) ** (-q)))
            if q == 1:
                integral1 = math.log(n / N0)
            else:
                integral1 = (n ** (1 - q) - N0 ** (1 - q)) / (1 - q)
            Ktot = K0 * (head + integral1 + (n ** (-q) - N0 ** (-q)) / 2)
        return np.empty(0), Ktot, n
    Ks = spatialWaveSizes(K0, q, n, typedecline1)
    return Ks, float(np.sum(Ks)), n


def spatialWavePatchCap(nActive, onset_thr, onset_fixed, npatches_fixed):
    """Number of sub-epidemics a ranked model was fitted with (``spatialWavePatchCap.m``).

    The ranking holds the number of sub-epidemics that became ACTIVE in the
    calibration period. The search fitted the model with the configured
    number ``npatches_fixed`` (or with one sub-epidemic, for the single
    sub-epidemic candidate, whose threshold is 0). The bootstrap, the plots
    and the forecast simulate with that fitted number.
    """
    _check_patch_count(nActive, "The active count must be a positive integer.")
    _check_patch_count(npatches_fixed, "npatches_fixed must be a positive integer.")
    if onset_fixed == 1 or (nActive == 1 and onset_thr == 0):
        return int(nActive)
    return int(max(npatches_fixed, nActive))


def spatialWaveActivationEvent(t, x, onset_thr, lastActive):
    """Upward threshold-crossing event function (``spatialWaveActivationEvent.m``).

    ``lastActive`` is the number (from 1) of the last active sub-epidemic.
    Returns ``(value, isterminal, direction)``. The simulation of the port
    does not call it (see the module notes); it is kept so that the
    definition of an activation is in one place.
    """
    x = np.asarray(x, dtype=float).ravel()
    return float(x[int(lastActive) - 1] - onset_thr), 1, 1  # upward crossings only


def spatialWaveForecastExtraPatches():
    """Further sub-epidemics a forecast may start beyond the fitted ones: 10."""
    return 10


def spatialWaveOdeOptions():
    """One place for the ODE solver settings of the toolbox.

    Port of ``spatialWaveOdeOptions.m``: ``RelTol = 1e-8``, ``AbsTol = 1e-10``
    for every fit, bootstrap refit, forecast and plot. Incidence is the
    difference of two cumulative values that are much larger, so the solver
    defaults (1e-3, 1e-6) give AICc values that are off by as much as the gaps
    between the top-ranked models, and noisy finite-difference gradients.
    """
    return Struct(RelTol=1e-8, AbsTol=1e-10)

# <============================================================================>
# <================================ Simulation ================================>
# <============================================================================>


def _integrate(rhs, c0, tgrid, rtol, atol):
    """Integrate dC/dt = rhs from ``tgrid[0]`` and return C at ``tgrid`` (array)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            y, info = odeint(rhs, (c0,), tgrid, rtol=rtol, atol=atol, mxstep=5000, full_output=True)
    if info["message"] != _ODE_OK:
        raise SpatialWaveError(
            "SpatialWave:IncompleteIntegration",
            "The ODE solver stopped before the requested endpoint without an activation event.",
        )
    return y[:, 0]


def _crossing_time(rhs, tA, cA, tB, thr, rtol, atol):
    """Time in (tA, tB] at which the solution through (tA, cA) reaches ``thr``.

    The solution of an autonomous scalar equation is monotone, so time is a
    function of the state there: dt/dC = 1/f(C), integrated from cA to thr.
    If that fails, the time is found by bisection on the forward solution.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with np.errstate(all="ignore"):
                y, info = odeint(
                    lambda t, c: (1.0 / rhs((c,), 0.0)[0],),
                    (tA,),
                    (cA, thr),
                    rtol=min(rtol, 1e-10),
                    atol=1e-12,
                    mxstep=5000,
                    full_output=True,
                )
        tau = float(y[1, 0])
        slack = 1e-9 * max(1.0, abs(tB))
        if info["message"] == _ODE_OK and math.isfinite(tau) and tA - slack <= tau <= tB + slack:
            return min(max(tau, tA), tB)
    except (ZeroDivisionError, FloatingPointError, ValueError):
        pass

    def g(t):
        if t <= tA:
            return cA - thr
        return _integrate(rhs, cA, (tA, t), rtol, atol)[1] - thr

    if g(tB) < 0:
        return tB
    return float(brentq(g, tA, tB, xtol=1e-12 * max(1.0, abs(tB)), rtol=8.9e-16, maxiter=200))



def _state_at(rhs, tau, c0, time, rtol, atol):
    """State at ``time`` of a sub-epidemic that started from ``c0`` at ``tau``."""
    if time <= tau:
        return c0
    return float(_integrate(rhs, c0, (tau, time), rtol, atol)[1])


def _simulate_core(t, I0, capFit, extraPatches, unlockTime, onset_fixed, onset_thr, flag1, r, p, a, Ks, wavePossible, rtol, atol):
    """Simulation without input checks.

    Returns ``(x, active, actTime, actCount, immediateAtUnlock, nSegments)``.
    """
    nt = t.size
    t0 = t[0]
    tEnd = t[-1]
    capTotal = capFit + extraPatches
    x = np.ones((nt, capTotal))
    active = np.zeros(capTotal, dtype=bool)
    actTime = np.full(capTotal, np.nan)
    actCount = np.full(capTotal, np.nan)
    immediateAtUnlock = False
    breaks = set()  # interior times at which MATLAB restarts the integration

    if onset_fixed == 1:
        c0 = I0 / capFit
        if flag1 != 0 and any(not math.isfinite(k) or k <= c0 for k in Ks[:capFit]):
            raise SpatialWaveError("SpatialWave:InvalidTrajectory", "Each active capacity must exceed its initial state.")
        for j in range(capFit):
            f = _rhs(flag1, r, p, a, Ks[j])
            x[:, j] = _integrate(f, c0, t, rtol, atol) if nt > 1 else c0
        active[:] = True
        actTime[:] = t0
        nSegments = 1 if nt > 1 else 0
    else:
        # The extension is locked until unlockTime: only the fitted
        # sub-epidemics can start before it.
        lockedAtStart = extraPatches > 0 and t0 < unlockTime
        if lockedAtStart and unlockTime < tEnd:
            breaks.add(unlockTime)
        fPrev = None
        tauPrev = None
        c0Prev = None
        for j in range(capTotal):
            f = _rhs(flag1, r, p, a, Ks[j])
            if j == 0:
                tau = t0
                c0 = I0
            else:
                c0 = 1.0
                tau = None
                count = math.nan
                if wavePossible and tauPrev is not None:
                    prev = x[:, j - 1]
                    # Time at which the predecessor reaches the threshold.
                    if c0Prev >= onset_thr:
                        cross = tauPrev  # already met when the predecessor started
                        count = c0Prev
                        atEvent = False
                    elif flag1 != 0 and onset_thr >= Ks[j - 1]:
                        # From below, a bounded curve approaches its capacity
                        # only asymptotically. Ignore numerical overshoot.
                        cross = None
                    else:
                        hit = np.flatnonzero(prev >= onset_thr)
                        if hit.size == 0:
                            cross = None
                        else:
                            k = int(hit[0])
                            tA = t[k - 1]
                            cA = prev[k - 1]
                            if tauPrev > tA:  # the predecessor itself started inside this interval
                                tA = tauPrev
                                cA = c0Prev
                            cross = _crossing_time(fPrev, tA, cA, t[k], onset_thr, rtol, atol)
                            # A grid-aligned event can round down by a few ULPs.
                            # Starting LSODA again on that tiny first interval can
                            # fail. Snap only to the current observation boundary.
                            if 0 < t[k] - cross <= 16 * math.ulp(float(t[k])):
                                cross = float(t[k])
                            count = onset_thr
                        atEvent = True
                    if cross is not None:
                        if j >= capFit and lockedAtStart:
                            # A further sub-epidemic of the forecast: not before unlockTime.
                            if unlockTime <= tEnd:
                                if cross <= unlockTime:
                                    tau = unlockTime
                                    count = _state_at(fPrev, tauPrev, c0Prev, unlockTime, rtol, atol)
                                    if j == capFit:
                                        immediateAtUnlock = True
                                else:
                                    tau = cross
                        else:
                            tau = cross
                        if tau is not None and atEvent and tau == cross and t0 < tau < tEnd:
                            breaks.add(tau)
            if tau is not None:
                # A dormant slot has no effect until its threshold is crossed.
                if flag1 != 0 and (not math.isfinite(Ks[j]) or Ks[j] <= c0):
                    raise SpatialWaveError("SpatialWave:InvalidTrajectory", "Each active capacity must exceed its initial state.")
                active[j] = True
                actTime[j] = tau
                if j > 0:
                    actCount[j] = count
                later = t > tau
                x[~later, j] = c0
                if np.any(later):
                    grid = np.concatenate(([tau], t[later]))
                    x[later, j] = _integrate(f, c0, grid, rtol, atol)[1:]
            fPrev = f
            tauPrev = tau
            c0Prev = c0
        nSegments = (1 + len(breaks)) if nt > 1 else 0

    if not np.all(np.isfinite(x)):
        raise SpatialWaveError(
            "SpatialWave:InvalidTrajectory",
            "The simulation must return a finite, real state at every requested time.",
        )
    return x, active, actTime, actCount, immediateAtUnlock, nSegments


def simulateSpatialWave(
    timevect, I0, npatches, onset_fixed, onset_thr, flag1, typedecline1, r, p, a, K, q, odeOptions=None, extension=None
):
    """Event-driven simulation of the spatial wave model.

    Port of ``simulateSpatialWave.m``, the one simulator of the toolbox: the
    objective, the search, the accepted fit, the bootstrap, the plots and the
    forecast all call it.

    Parameters
    ----------
    timevect : observation times, strictly increasing, starting at the
        initial time of the calibration series
    I0 : first observation
    npatches : largest number of sub-epidemics the wave may have here
    onset_fixed : 0: sub-epidemic j+1 starts when sub-epidemic j reaches
        ``onset_thr`` cumulative cases; 1: all start at ``timevect[0]``
    onset_thr : the threshold C_thr (not used when ``onset_fixed = 1``)
    flag1 : growth model, 0 to 5 (:func:`modifiedLogisticGrowthPatch`)
    typedecline1 : 1 exponential, 2 power-law decline of the sizes
    r, p, a : growth parameters, shared by all sub-epidemics
    K, q : size of the first sub-epidemic and decline rate (:func:`spatialWaveSizes`)
    odeOptions : :func:`spatialWaveOdeOptions` when omitted; only ``RelTol``
        and ``AbsTol`` are used, ``Events`` is refused, as in MATLAB
    extension : None, or a dict that lets the wave continue beyond the fitted
        sub-epidemics in a forecast: ``extraPatches`` (further sub-epidemics
        allowed) and ``unlockTime`` (they can start from this time on). Until
        ``unlockTime`` the model is exactly the fitted one, so a forecast
        curve equals the fitted curve over the calibration period. The
        extension is not applied when it has no meaning: ``onset_fixed = 1``,
        ``npatches = 1``, or ``onset_thr <= 1``.

    Returns
    -------
    ``(t, x, totinc, patchIncidence, activation)``
        ``t`` the grid; ``x`` the cumulative state, one column per
        sub-epidemic (``npatches`` plus the applied extra ones); ``totinc``
        the incidence per time interval; ``patchIncidence`` the same for each
        sub-epidemic; ``activation`` a Struct with ``active`` (final mask),
        ``nActive``, ``nActiveAt`` (active count at every row of ``t``),
        ``time`` (activation time of each sub-epidemic, NaN: never),
        ``predecessorCount`` (cumulative count of the predecessor at
        activation), ``extraPatches``, ``immediateAtUnlock`` (a sub-epidemic
        started at ``unlockTime`` because the fitted limit had held it back)
        and ``nSegments``.

    Sub-epidemics are activated in order; a sub-epidemic is activated only
    after its predecessor. For capacity-limited kernels, when ``onset_thr > K`` no second sub-epidemic
    starts: the first one cannot reach the threshold. With ``onset_thr <= 1``
    every sub-epidemic starts at once, because a seed of one case already
    meets the threshold.
    """
    if odeOptions is None or (isinstance(odeOptions, dict) and len(odeOptions) == 0):
        odeOptions = spatialWaveOdeOptions()

    # ---- checks
    try:
        t = np.asarray(timevect, dtype=float)
    except (TypeError, ValueError):
        t = np.empty(0)
    if t.ndim == 2 and 1 in t.shape:
        t = t.ravel()
    if t.ndim == 0:
        t = t.reshape(1)
    if not (t.ndim == 1 and t.size > 0 and np.all(np.isfinite(t)) and np.all(np.diff(t) > 0)):
        raise SpatialWaveError(
            "SpatialWave:InvalidTimeGrid", "timevect must be a finite, real, strictly increasing time vector."
        )
    if not (_is_scalar_number(onset_thr) and math.isfinite(onset_thr) and onset_thr >= 0):
        raise SpatialWaveError("SpatialWave:InvalidThreshold", "onset_thr must be finite and nonnegative.")
    flag1 = _check_flag(flag1)
    for v in (r, p, a, K, q):
        if not (_is_scalar_number(v) and math.isfinite(v)):
            raise SpatialWaveError(
                "SpatialWave:InvalidGrowthParameters", "r, p, a, K and q must be finite real scalars."
            )
    if not isinstance(odeOptions, dict):
        raise SpatialWaveError("SpatialWave:InvalidOdeOptions", "odeOptions must be an odeset structure.")
    if odeOptions.get("Events") is not None:
        raise SpatialWaveError(
            "SpatialWave:ReservedEventsOption", "The simulator sets Events itself for the activation of sub-epidemics."
        )

    # ---- extension of the wave beyond the fitted sub-epidemics
    spatialWaveInitialState(I0, npatches, onset_fixed)  # validates I0, npatches, onset_fixed
    capFit = int(npatches)
    onset_fixed = int(onset_fixed)
    extraPatches = 0
    unlockTime = -math.inf
    if extension is not None and not (isinstance(extension, (list, tuple, np.ndarray)) and len(extension) == 0):
        if not (isinstance(extension, dict) and "extraPatches" in extension):
            raise SpatialWaveError(
                "SpatialWave:InvalidExtension", "extension must be a struct with the field extraPatches."
            )
        extraPatches = extension["extraPatches"]
        if not (_is_scalar_number(extraPatches) and math.isfinite(extraPatches) and extraPatches >= 0 and extraPatches == int(extraPatches)):
            raise SpatialWaveError(
                "SpatialWave:InvalidExtension", "extension.extraPatches must be a nonnegative integer."
            )
        extraPatches = int(extraPatches)
        unlock = extension.get("unlockTime")
        if unlock is not None and not (isinstance(unlock, (list, tuple, np.ndarray)) and np.size(unlock) == 0):
            if not (_is_scalar_number(unlock) and not math.isnan(unlock)):
                raise SpatialWaveError("SpatialWave:InvalidExtension", "extension.unlockTime must be a real scalar.")
            unlockTime = float(unlock)
        if onset_fixed == 1 or capFit == 1 or onset_thr <= 1:
            extraPatches = 0  # no meaning for these models (see the help text)

    # A threshold above the size of the first (largest) sub-epidemic can
    # never start a second one.
    wavePossible = onset_fixed == 0 and (flag1 == 0 or onset_thr <= K)
    if not wavePossible:
        extraPatches = 0
    Ks = spatialWaveSizes(K, q, capFit + extraPatches, typedecline1)
    rtol = float(odeOptions.get("RelTol", 1e-8))
    atol = float(odeOptions.get("AbsTol", 1e-10))

    x, active, actTime, actCount, immediateAtUnlock, nSegments = _simulate_core(
        t, float(I0), capFit, extraPatches, unlockTime, onset_fixed, float(onset_thr), flag1,
        float(r), float(p), float(a), [float(v) for v in Ks], wavePossible, rtol, atol,
    )
    totinc, patchIncidence, x = _checked_incidence(x, onset_fixed)
    with np.errstate(invalid="ignore"):
        nActiveAt = np.sum(actTime[None, :] <= t[:, None], axis=1).astype(float)
    activation = Struct(
        active=active,
        nActive=int(np.sum(active)),
        nActiveAt=nActiveAt,
        time=actTime,
        predecessorCount=actCount,
        extraPatches=extraPatches,
        immediateAtUnlock=bool(immediateAtUnlock),
        nSegments=nSegments,
    )
    return t, x, totinc, patchIncidence, activation
