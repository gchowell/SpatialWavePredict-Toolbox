"""Search space of the fit: bounds, coordinate scales, start points, onset thresholds.

Ports of ``getSpatialWaveBounds.m``, ``spatialWaveSearchSpace.m``,
``spatialWaveUnitMap.m``, ``spatialWaveStartPoints.m`` and
``spatialWaveThresholdGrid.m``.

Layout of every parameter vector: ``[r, p, a, K, q, alpha, d]``, 7 entries.
The growth parameters are shared by all sub-epidemics of a wave.
"""

from __future__ import annotations

import math

import numpy as np

from .errors import SpatialWaveError
from .model import _check_patch_count
from .settings import resolve_fit_settings
from .utils import Struct, get_rng, movmean

_REALMIN = np.finfo(float).tiny


def getSpatialWaveBounds(flag1, data, LBe, UBe):
    """The earlier bounds of the seven parameters ``[r, p, a, K, q, alpha, d]``.

    Port of ``getSpatialWaveBounds.m``. r: from ``mean(|first two
    observations|)/200`` to ``5*max(|first two observations|)`` (Gompertz:
    1e-4 to 1e3). p: 0 to 1 for GGM, GLM and GRM, fixed at 1 otherwise.
    a: 0 to 10 for GRM and Richards, fixed at 1 otherwise. K: 20 to 1e8
    (fixed at 1 for the GGM, which has no K). q: 0 to 5 (fixed at 0 for the
    GGM). ``LBe``, ``UBe``: the bounds of alpha and d. A lower bound above
    its upper bound is swapped with it.

    Returns ``(LB, UB)``.
    """
    data = np.asarray(data, dtype=float).ravel()
    first = data[: min(2, data.size)]
    rlb = float(np.mean(np.abs(first))) / 200
    rub = float(np.max(np.abs(first))) * 5
    LBe = [float(v) for v in np.asarray(LBe, dtype=float).ravel()]
    UBe = [float(v) for v in np.asarray(UBe, dtype=float).ravel()]
    if flag1 == 0:  # GGM
        LB, UB = [rlb, 0, 1, 1, 0], [rub, 1, 1, 1, 0]  # r p a K q
    elif flag1 == 1:  # GLM
        LB, UB = [rlb, 0, 1, 20, 0], [rub, 1, 1, 1e8, 5]
    elif flag1 == 2:  # GRM
        LB, UB = [rlb, 0, 0, 20, 0], [rub, 1, 10, 1e8, 5]
    elif flag1 == 3:  # Logistic
        LB, UB = [rlb, 1, 1, 20, 0], [rub, 1, 1, 1e8, 5]
    elif flag1 == 4:  # Richards
        LB, UB = [rlb, 1, 0, 20, 0], [rub, 1, 10, 1e8, 5]
    elif flag1 == 5:  # Gompertz
        LB, UB = [1e-4, 1, 1, 20, 0], [1e3, 1, 1, 1e8, 5]
    else:
        raise SpatialWaveError("SpatialWave:InvalidModelFlag", "flag1 must be an integer from 0 to 5.")
    LB = np.array(LB + LBe, dtype=float)
    UB = np.array(UB + UBe, dtype=float)
    flipMask = LB > UB
    if np.any(flipMask):
        LB[flipMask], UB[flipMask] = UB[flipMask], LB[flipMask]
    return LB, UB


def spatialWaveSearchSpace(data, flag1, method1, settings=None, initialSeed=None, npatches=None):
    """Bounds, coordinate scales and seed of the fit.

    Port of ``spatialWaveSearchSpace.m``. Pass ``npatches=1`` for a
    configured single component. This fixes the unused decline parameter
    at zero and uses the same initial guesses as SubEpiPredict. Omitting
    the argument retains the general multi-component search space.

    Returns ``(LB, UB, isLog, z0)``, each with 7 entries
    ``[r, p, a, K, q, alpha, d]``.

    ``LB``, ``UB``  SW-18 uses the growth bounds of SubEpiPredict m8.
        ``initialSeed`` defaults to the first count. For a joint search,
        supply the smallest initial first-patch state across candidates.
        Every activated patch must also satisfy its own capacity constraint.
        ``legacyBounds=True`` restores SW-17 limits subject to feasibility.
        Explicit bounds take precedence subject to the same constraint.
    ``isLog``  True for the coordinates searched on a log scale: r, K and
        alpha, when the setting is on, the lower bound is positive and the
        parameter is free.
    ``z0``  the multi-component seed is ``[0.2, 0.9, 1, sum(data), 0.3, 1, 1]``.
        With one component, q is zero and r starts at 0.1 except for
        Gompertz, where r starts at 1 - data[0]/sum(data). Each seed is
        projected into its search bounds.

    ``data`` is the calibration incidence (the unsmoothed series).
    """
    settings = resolve_fit_settings(settings)
    if npatches is not None:
        npatches = _check_patch_count(npatches)
    try:
        data = np.asarray(data, dtype=float)
        ok = data.size >= 1 and (data.ndim <= 1 or (data.ndim == 2 and 1 in data.shape))
        ok = ok and bool(np.all(np.isfinite(data)))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError("SpatialWave:InvalidData", "data must be a nonempty finite real vector.")
    if not (np.ndim(method1) == 0 and method1 in (0, 1, 2, 3, 4, 5, 6)):
        raise SpatialWaveError("SpatialWave:InvalidMethod", "method1 must be an integer from 0 to 6.")
    data = data.ravel()

    if method1 in (0, 1, 2, 6):
        LBe, UBe = [0, 0], [0, 0]
    elif method1 in (3, 4):
        LBe, UBe = [1e-8, 0], [1e5, 0]
    else:
        LBe, UBe = [1e-8, 0.2], [1e5, 1e2]

    LB, UB = getSpatialWaveBounds(flag1, data, LBe, UBe)
    # SW-18. A large first count must still allow slow growth near p=1.
    legacy = settings.legacyBounds
    peak = float(np.max(np.abs(data)))
    if legacy:
        if flag1 != 5:
            UB[0] = max(UB[0], settings.rUpperBoundFactor * peak)
    else:
        LB[0] = 1e-4 if flag1 <= 2 else float(np.mean(np.abs(data[:2]))) / 200
        UB[0] = max(50 * float(np.max(np.abs(data[:2]))), settings.rUpperBoundFactor * max(1., peak))
    if settings.rBoundsByKernel and (flag1 in (3, 4) or (flag1 == 5 and not legacy)):
        LB[0] = float(settings.rRateBounds[0])
        if flag1 != 4:  # Richards r can grow as a approaches zero.
            UB[0] = float(settings.rRateBounds[1])
    if flag1 != 0:
        seed = data[0] if initialSeed is None else initialSeed
        if not (isinstance(seed, (float, int, np.floating, np.integer)) and not isinstance(seed, bool)
                and np.isfinite(seed) and seed >= 0):
            raise SpatialWaveError("SpatialWave:InvalidI0", "Initial state must be finite and nonnegative.")
        feasible_K = seed + 1e-6 * max(1., seed)
        if not legacy:
            LB[3] = feasible_K
            UB[3] = min(1e9, 1e3 * max(1., float(np.sum(np.abs(data)))))
    names = ("r", "p") if flag1 == 0 else ("r", "p", "a", "K", "q")
    for k, name in enumerate(names):
        lower = settings.get(name + "LB")
        upper = settings.get(name + "UB")
        if lower is not None and np.size(lower) > 0:
            LB[k] = float(np.asarray(lower, dtype=float).ravel()[0])
        if upper is not None and np.size(upper) > 0:
            UB[k] = float(np.asarray(upper, dtype=float).ravel()[0])
    if flag1 != 0:
        LB[3] = max(LB[3], feasible_K)
        if UB[3] < feasible_K:
            raise SpatialWaveError("SpatialWave:KBounds", "KUB must be at least %.16g (initial state plus gap)." % feasible_K)
    if np.any(~np.isfinite(LB)) or np.any(~np.isfinite(UB)) or np.any(LB > UB):
        raise SpatialWaveError(
            "SpatialWave:ReversedBounds",
            "Bounds must be finite with lower <= upper. Check rLB ... qUB in options_fit_settings_sw.m.",
        )

    # This is the configured cap. A multi-patch model with only one
    # activation in the training window can still activate more later.
    if npatches == 1:
        LB[4] = UB[4] = 0.0

    isLog = np.zeros(7, dtype=bool)
    isLog[0] = settings.logScaleR
    isLog[3] = settings.logScaleK
    isLog[5] = settings.logScaleAlpha
    isLog = isLog & (LB > 0) & (UB > LB)

    total = float(np.sum(data))
    z0 = np.array([0.2, 0.9, 1, total, 0.3, 1, 1])
    if npatches == 1:
        z0[0] = 0.1
        if flag1 in (3, 4, 5):
            z0[1] = 1.0
        if flag1 == 5:
            with np.errstate(divide="ignore", invalid="ignore"):
                z0[0] = 1 - np.divide(data[0], total)
                z0[2] = np.divide(z0[0], np.log(np.divide(total, data[0])))
    z0 = np.minimum(np.maximum(z0, LB), UB)
    bad = ~np.isfinite(z0)
    z0[bad] = LB[bad]
    return LB, UB, isLog, z0


# <============================================================================>
# <================================= Unit map =================================>
# <============================================================================>


def _map_toZ(u, m):
    """One point in unit coordinates -> the full vector in original units."""
    u = np.minimum(np.maximum(np.asarray(u, dtype=float).ravel(), 0.0), 1.0)
    g = m.gLB[m.free] + u * m.span[m.free]
    lg = m.isLog[m.free]
    if np.any(lg):
        g[lg] = np.exp(g[lg])
    out = m.z0.copy()
    out[m.free] = np.minimum(np.maximum(g, m.LB[m.free]), m.UB[m.free])
    return out


def _map_toU(Z, m):
    """Parameter vectors (rows) -> unit coordinates of the free entries (rows)."""
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z.reshape(1, -1)
    if Z.shape[1] != m.nz:
        raise SpatialWaveError(
            "SpatialWave:ParameterDimensionMismatch",
            "Each row must hold %d parameters; received %d columns." % (m.nz, Z.shape[1]),
        )
    G = Z.copy()
    if np.any(m.isLog):
        G[:, m.isLog] = np.log(np.maximum(Z[:, m.isLog], _REALMIN))
    out = (G[:, m.free] - m.gLB[m.free]) / m.span[m.free]
    return np.minimum(np.maximum(out, 0.0), 1.0)


def spatialWaveUnitMap(action, arg, map=None):
    """Map between parameter vectors and unit coordinates.

    Port of ``spatialWaveUnitMap.m``. The optimizer sees only the FREE entries
    (``UB > LB``) of ``z = [r, p, a, K, q, alpha, d]``, each mapped to [0, 1]:
    ``u = (z - LB)/(UB - LB)`` for a linear coordinate and
    ``u = (log z - log LB)/(log UB - log LB)`` for a log coordinate.

    ``spatialWaveUnitMap('make', dict(z0=z0, LB=LB, UB=UB, isLog=isLog))``
        builds the map (a Struct). ``z0`` is projected into the bounds; its
        fixed entries are the values every mapped vector keeps. ``map.free``
        holds the ZERO-BASED indices of the free entries.
    ``spatialWaveUnitMap('toU', Z, map)``
        ``Z`` holds one parameter vector per row; the result holds the unit
        coordinates of the free entries, one point per row, clipped to [0, 1].
    ``spatialWaveUnitMap('toZ', u, map)``
        ``u`` is ONE point in unit coordinates; the result is the full vector
        in original units, inside the bounds.
    """
    if action == "make":
        z0 = np.asarray(arg["z0"], dtype=float).ravel().copy()
        LB = np.asarray(arg["LB"], dtype=float).ravel().copy()
        UB = np.asarray(arg["UB"], dtype=float).ravel().copy()
        isLog = np.asarray(arg["isLog"]).astype(bool).ravel().copy()
        nz = LB.size
        if any(v.size != nz for v in (z0, UB, isLog)):
            raise SpatialWaveError(
                "SpatialWave:ParameterDimensionMismatch", "Seed, bounds and scale flags must have the same length."
            )
        if np.any(~np.isfinite(LB)) or np.any(~np.isfinite(UB)) or np.any(LB > UB):
            raise SpatialWaveError(
                "SpatialWave:ReversedBounds",
                "Bounds must be finite with LB <= UB. Reversed bounds are not swapped.",
            )
        z0 = np.minimum(np.maximum(z0, LB), UB)
        if np.any(~np.isfinite(z0)):
            raise SpatialWaveError("SpatialWave:InvalidSeed", "The seed is not a finite real vector.")
        isLog = isLog & (LB > 0) & (UB > LB)
        gLB = LB.copy()
        gUB = UB.copy()
        gLB[isLog] = np.log(LB[isLog])
        gUB[isLog] = np.log(UB[isLog])
        free = np.flatnonzero(UB > LB)
        return Struct(z0=z0, LB=LB, UB=UB, isLog=isLog, free=free, gLB=gLB, span=gUB - gLB, nz=nz, nFree=free.size)

    if action == "toU":
        return _map_toU(arg, map)

    if action == "toZ":
        u = np.asarray(arg, dtype=float).ravel()
        if u.size != map.nFree:
            raise SpatialWaveError(
                "SpatialWave:ParameterDimensionMismatch",
                "Expected %d unit coordinates; received %d." % (map.nFree, u.size),
            )
        return _map_toZ(u, map)

    raise SpatialWaveError("SpatialWave:UnitMapAction", "Action must be 'make', 'toU' or 'toZ'.")


# <============================================================================>
# <================================ Start points ==============================>
# <============================================================================>


def lhsdesign(n, p, rng=None, iterations=50):
    """Latin hypercube sample, best of ``iterations`` by the maximin criterion.

    Stands in for ``lhsdesign(n,p,'criterion','maximin','iterations',50)``:
    each column is a random permutation of the n strata with a uniform draw
    inside each stratum; among the candidate designs the one with the largest
    minimum distance between points is kept.
    """
    rng = get_rng(rng)
    best = None
    best_score = -math.inf
    for _ in range(max(1, int(iterations))):
        X = np.empty((n, p))
        for j in range(p):
            X[:, j] = (rng.permutation(n) + rng.random(n)) / n
        if n < 2:
            return X
        diff = X[:, None, :] - X[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        score = d2[np.triu_indices(n, 1)].min()
        if score > best_score:
            best_score = score
            best = X
    return best


def unique_rows_stable(A):
    """``unique(A, 'rows', 'stable')``: distinct rows in order of first appearance.

    Returns ``(rows, index)``.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    keep = []
    seen = set()
    for i in range(A.shape[0]):
        key = (A[i] + 0.0).tobytes()  # + 0.0 turns -0.0 into 0.0
        if key not in seen:
            seen.add(key)
            keep.append(i)
    keep = np.array(keep, dtype=int)
    return A[keep].reshape(-1, A.shape[1]), keep


def spatialWaveStartPoints(map, nLHS, nJitter, seed=None, rng=None):
    """Start points for the multi-start search, one per row, original units.

    Port of ``spatialWaveStartPoints.m``.

    ``map``      from ``spatialWaveUnitMap('make', ...)``
    ``nLHS``     Latin-hypercube points over the whole box, drawn in UNIT
                 coordinates, so a log-scale parameter is sampled log-uniformly
    ``nJitter``  copies of ``seed`` with every free parameter multiplied by
                 ``10**N(0, 0.1)``; a free parameter that is zero gets an
                 additive perturbation of 1% of its range instead
    ``seed``     a parameter vector (default ``map.z0``); it is always the
                 last row. Fixed parameters keep the value in ``map.z0``.
    ``rng``      random stream (default: the toolbox stream)

    Duplicate rows are removed.
    """
    rng = get_rng(rng)
    nLHS = int(nLHS)
    nJitter = int(nJitter)
    if seed is None or np.size(seed) == 0:
        seed = map.z0
    try:
        seed = np.asarray(seed, dtype=float).ravel().copy()
        ok = seed.size == map.nz and bool(np.all(np.isfinite(seed)))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError(
            "SpatialWave:InvalidSeed", "The seed must be a finite real vector with %d entries." % map.nz
        )
    seed = np.minimum(np.maximum(seed, map.LB), map.UB)
    fixed = map.UB <= map.LB
    seed[fixed] = map.z0[fixed]

    # Latin hypercube over the unit box of the free coordinates
    S1 = np.zeros((nLHS, map.nz))
    if nLHS > 0 and map.nFree > 0:
        X = lhsdesign(nLHS, map.nFree, rng)
        for i in range(nLHS):
            S1[i, :] = _map_toZ(X[i, :], map)
    elif nLHS > 0:
        S1 = np.tile(map.z0, (nLHS, 1))

    # Draw once per free coordinate. A zero seed needs additive noise.
    # Fixed slots consume no variates, even if their value is zero.
    S2 = np.tile(seed, (nJitter, 1))
    if nJitter > 0 and map.nFree > 0:
        free = ~fixed
        noise = rng.standard_normal((nJitter, map.nFree))
        values = seed[free]
        jittered = values * 10.0 ** (0.1 * noise)
        zero = values == 0
        if np.any(zero):
            span = (map.UB - map.LB)[free]
            jittered[:, zero] = 0.01 * noise[:, zero] * span[zero]
        S2[:, free] = np.clip(jittered, map.LB[free], map.UB[free])

    starts = np.vstack([S1, S2, seed.reshape(1, -1)])
    starts, _ = unique_rows_stable(starts)
    keep = np.all(np.isfinite(starts), axis=1)
    starts = starts[keep, :]
    if starts.shape[0] == 0:
        starts = seed.reshape(1, -1)
    return starts


# <============================================================================>
# <============================== Onset thresholds ============================>
# <============================================================================>


def spatialWaveThresholdGrid(data, smoothfactor1, I0, nLow=None):
    """Onset thresholds C_thr the search tries.

    Port of ``spatialWaveThresholdGrid.m``.

    The regular grid is evenly spaced in cumulative cases: with ``n``
    observations and ``C`` the cumulative curve of the (smoothed) series, it
    is 0 followed by the first ``n - 1`` points of ``linspace(C[0], C[-1], n)``.
    Its first step can be thousands of cases wide, so waves whose
    sub-epidemics start early were not among the candidates. ``nLow``
    thresholds are therefore added, evenly on a log scale, between the first
    point of the grid (at least 1) and the second, when that gap is wider
    than a factor of 2.

    Positive thresholds at or below ``min(I0, 1)`` are removed: they are met
    at the start by every sub-epidemic and give the same model as threshold 0.

    Returns the distinct thresholds in increasing order.
    """
    if nLow is None or np.size(nLow) == 0:
        nLow = 0
    nLow = int(nLow)
    data = np.asarray(data, dtype=float).ravel()
    n = data.size
    smoothed = movmean(data, smoothfactor1) if smoothfactor1 > 1 else data
    C = np.cumsum(smoothed)
    grid = np.linspace(C[0], C[-1], n)
    grid = np.concatenate(([0.0], grid[:-1]))
    if nLow > 0 and grid.size >= 3:
        lower = max(grid[1], 1.0)
        upper = grid[2]
        if upper > 2 * lower:
            extra = np.exp(np.linspace(math.log(lower), math.log(upper), nLow + 2))
            grid = np.concatenate((grid, extra[1:-1]))
    grid = grid[~((grid > 0) & (grid <= min(I0, 1)))]
    return np.unique(grid[np.isfinite(grid) & (grid >= 0)])
