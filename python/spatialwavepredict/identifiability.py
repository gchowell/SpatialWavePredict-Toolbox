"""Parameter identifiability: PII, bound hits, Monte Carlo error, trade-offs, reports.

Ports of ``spatialWaveIdentifiability.m``, ``spatialWavePII.m``,
``spatialWaveBoundHitFractions.m``, ``spatialWaveQuantileMCSE.m``,
``spatialWaveSavedIdentifiability.m``, ``spatialWavePrintPII.m`` and
``spatialWaveWritePII.m``.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from .errors import SpatialWaveError
from .settings import resolve_fit_settings
from .utils import Struct, quantile


def spatialWavePII(lo, hi, LBbox, UBbox, scaleUser=None):
    """Parameter identifiability index (PII) and its companions.

    Port of ``spatialWavePII.m``. ``lo``, ``hi`` are the 2.5% and 97.5%
    bootstrap quantiles; ``LBbox``, ``UBbox`` the search bounds.

    Returns ``(PII, rangeFrac, scale, PIIbox, ratio)``:

    ``PII``        ``log10(hi/lo)``, the width of the 95% interval in decades;
                   NaN unless ``lo > 0``
    ``rangeFrac``  ``(hi - lo)/(UBbox - LBbox)``, in [0, 1]; NaN for a fixed
                   parameter
    ``scale``      headline measure: 1 log scale (lower bound positive), 0
                   range fraction; ``scaleUser`` overrides it per parameter
                   (1, 0, or NaN for automatic)
    ``PIIbox``     ``log10(UBbox/LBbox)``, the largest PII the bounds allow
    ``ratio``      ``PII/PIIbox`` on the log scale, ``rangeFrac`` otherwise;
                   near 1 = the interval is the search range
    """
    lo = np.asarray(lo, dtype=float).ravel()
    hi = np.asarray(hi, dtype=float).ravel()
    LBbox = np.asarray(LBbox, dtype=float).ravel()
    UBbox = np.asarray(UBbox, dtype=float).ravel()
    n = lo.size
    if hi.size != n or LBbox.size != n or UBbox.size != n:
        raise SpatialWaveError(
            "SpatialWave:PIISize", "lo, hi, LBbox and UBbox must have the same number of elements."
        )

    with np.errstate(all="ignore"):
        # Log-scale index: only where both quantiles are positive.
        PII = np.full(n, np.nan)
        ok = (lo > 0) & (hi > 0)
        PII[ok] = np.log10(hi[ok]) - np.log10(lo[ok])

        # Share of the search range covered by the interval.
        width = UBbox - LBbox
        rangeFrac = np.full(n, np.nan)
        free = (width > 0) & np.isfinite(width) & np.isfinite(lo) & np.isfinite(hi)
        rangeFrac[free] = np.minimum(np.maximum((hi[free] - lo[free]) / width[free], 0), 1)

        # Headline scale: automatic rule, then the user's override where given.
        scale = (LBbox > 0).astype(float)
        if scaleUser is not None and np.size(scaleUser) > 0:
            scaleUser = np.asarray(scaleUser, dtype=float).ravel()
            m = min(scaleUser.size, n)
            padded = np.full(n, np.nan)
            padded[:m] = scaleUser[:m]
            given = np.isfinite(padded)
            if np.any((padded[given] != 0) & (padded[given] != 1)):
                raise SpatialWaveError(
                    "SpatialWave:PIIScale",
                    "PIIscale entries must be 1 (log scale), 0 (range fraction) or NaN (automatic).",
                )
            scale[given] = padded[given]

        # Largest PII the bounds allow; undefined for a nonpositive lower bound.
        PIIbox = np.full(n, np.nan)
        pos = (LBbox > 0) & (UBbox > 0)
        PIIbox[pos] = np.log10(UBbox[pos]) - np.log10(LBbox[pos])

        # Bound-censoring diagnostic on the headline scale of each parameter.
        ratio = np.full(n, np.nan)
        isLog = scale == 1
        ratio[isLog] = PII[isLog] / PIIbox[isLog]
        ratio[~isLog] = rangeFrac[~isLog]
        ratio[isLog & (PIIbox == 0)] = np.nan  # fixed parameter: 0/0, made explicit
    return PII, rangeFrac, scale, PIIbox, ratio


def spatialWaveBoundHitFractions(Phatss, LB, UB, relTol=None):
    """Share of bootstrap refits sitting on the search bounds.

    Port of ``spatialWaveBoundHitFractions.m``. A refit counts as hitting the
    lower bound when ``P <= LB + relTol*|LB|`` and the upper bound when
    ``P >= UB - relTol*|UB|`` (``relTol`` default 1e-3; for a bound that is
    exactly 0 the hit must be exact).

    Returns ``(fracLB, fracUB, hitLB, hitUB)``: the fractions per column (NaN
    for fixed columns and for columns whose refits are all NaN) and the
    M-by-d masks of the individual hits.
    """
    if relTol is None:
        relTol = 1e-3
    Phatss = np.asarray(Phatss, dtype=float)
    if Phatss.ndim == 1:
        Phatss = Phatss.reshape(1, -1)
    M, d = Phatss.shape
    LB = np.asarray(LB, dtype=float)
    UB = np.asarray(UB, dtype=float)

    def broadcast(B):
        if B.ndim <= 1 or 1 in B.shape:
            if not (d == 1 and B.ndim == 2 and B.shape[0] == M and M > 1):
                B = np.tile(B.ravel(), (M, 1))
        return B

    LB = broadcast(LB)
    UB = broadcast(UB)
    if LB.shape[0] != M or UB.shape[0] != M or LB.shape[1] < d or UB.shape[1] < d:
        raise SpatialWaveError(
            "SpatialWave:BoundHitSizeMismatch",
            "LB/UB must be 1-by-d (or longer) or M-by-d (or wider) to match Phatss (%d-by-%d)." % (M, d),
        )
    LB = LB[:, :d].copy()
    UB = UB[:, :d].copy()
    # Guard against flipped boxes.
    flip = LB > UB
    if np.any(flip):
        LB[flip], UB[flip] = UB[flip], LB[flip]

    tolLB = relTol * np.abs(LB)
    tolUB = relTol * np.abs(UB)
    valid = ~np.isnan(Phatss)
    with np.errstate(invalid="ignore"):
        hitLB = (Phatss <= LB + tolLB) & valid
        hitUB = (Phatss >= UB - tolUB) & valid
    nValid = valid.sum(axis=0)
    fracLB = hitLB.sum(axis=0) / np.maximum(nValid, 1)
    fracUB = hitUB.sum(axis=0) / np.maximum(nValid, 1)
    # Fixed columns (LB==UB in every refit) and all-NaN columns carry no information.
    pinned = np.all(LB == UB, axis=0)
    fracLB[pinned | (nValid == 0)] = np.nan
    fracUB[pinned | (nValid == 0)] = np.nan
    return fracLB, fracUB, hitLB, hitUB


@functools.lru_cache(maxsize=8)
def _localIndices(M, B2):
    """Resample indices (zero-based), M-by-B2, from the generator of the MATLAB file.

    A Lehmer generator with a fixed seed: ``s = mod(16807*s, 2^31 - 1)``,
    starting from 20261030. The indices fill the matrix column by column, as
    in MATLAB, so the Monte Carlo errors are the same numbers in both ports.
    """
    modulus = 2147483647
    s = 20261030
    flat = np.empty(M * B2, dtype=np.int64)
    for k in range(M * B2):
        s = (16807 * s) % modulus
        flat[k] = min(int(math.floor((s - 1) / (modulus - 1) * M)) + 1, M) - 1
    return flat.reshape((M, B2), order="F")


def spatialWaveQuantileMCSE(Phatss, B2=None):
    """Monte Carlo standard error of the bootstrap interval and PII.

    Port of ``spatialWaveQuantileMCSE.m``. The rows of ``Phatss`` are
    resampled with replacement ``B2`` times (default 500); the 2.5% and 97.5%
    quantiles and ``PII = log10(q97.5/q2.5)`` of every column are recomputed
    and the SD across resamples is returned. The resampling uses its own
    generator with a fixed seed (the one of the MATLAB file), so the result
    is repeatable, equal to MATLAB's for the same refits, and the toolbox
    stream is not advanced.

    Returns ``(mcseLB, mcseUB, mcsePII)``. Columns with zero spread and
    all-NaN columns give NaN.
    """
    if B2 is None or np.size(B2) == 0:
        B2 = 500
    B2 = int(B2)
    Phatss = np.asarray(Phatss, dtype=float)
    if Phatss.ndim == 1:
        Phatss = Phatss.reshape(1, -1)
    M, d = Phatss.shape
    mcseLB = np.full(d, np.nan)
    mcseUB = np.full(d, np.nan)
    mcsePII = np.full(d, np.nan)
    if M < 2 or B2 < 2:
        return mcseLB, mcseUB, mcsePII
    idx = _localIndices(M, B2)  # one resample per column
    for k in range(d):
        x = Phatss[:, k]
        if np.all(np.isnan(x)) or np.max(x) - np.min(x) == 0:
            continue  # fixed / degenerate
        xr = x[idx]  # M-by-B2 resampled estimates
        q = quantile(xr, [0.025, 0.975], axis=0)  # 2-by-B2
        mcseLB[k] = np.std(q[0, :], ddof=1)
        mcseUB[k] = np.std(q[1, :], ddof=1)
        ok = (q[0, :] > 0) & (q[1, :] > 0)
        if np.count_nonzero(ok) >= 2:
            mcsePII[k] = np.std(np.log10(q[1, ok]) - np.log10(q[0, ok]), ddof=1)
    return mcseLB, mcseUB, mcsePII


def _localRanks(x):
    """Ranks 1..M with ties given their average rank."""
    x = np.asarray(x, dtype=float).ravel()
    order = np.argsort(x, kind="stable")
    sortedx = x[order]
    M = sortedx.size
    r = np.zeros(M)
    first = 0
    while first < M:
        last = first
        while last < M - 1 and sortedx[last + 1] == sortedx[first]:
            last += 1
        r[order[first : last + 1]] = (first + last) / 2 + 1
        first = last + 1
    return r


_NAMES = ["r", "p", "a", "K", "q", "alpha", "d"]


def spatialWaveIdentifiability(Phatss, LB, UB, P0=None, settings=None, B2=None, boundHitTol=None, patchCap=None, flag1=None):
    """Identifiability report of one ranked model.

    Port of ``spatialWaveIdentifiability.m``.

    ``Phatss``       M-by-7 bootstrap refits, columns ``[r, p, a, K, q, alpha, d]``
    ``LB``, ``UB``   search bounds in the same layout
    ``P0``           the ranked fit to the observed data, 7 entries (None = NaN)
    ``settings``     fit settings (None: the settings in force). Used:
                     ``PIIscale``, ``notIdentifiedRatio``,
                     ``weaklyIdentifiedPII``, ``tradeoffCorrelation``.
    ``B2``           resamples of the Monte Carlo error (default 500)
    ``boundHitTol``  relative tolerance of "at a bound" (default 1e-3)

    Returns a Struct. One entry per reported parameter (r, p, a, K and q are
    always listed, alpha and d only when the estimation method estimates
    them): ``name``, ``column`` (ZERO-BASED column of Phatss), ``estimate``,
    ``median``, ``CI_LB``, ``CI_UB``, ``PII`` (log10(CI_UB/CI_LB); NaN when
    CI_LB <= 0), ``PII_rangeFrac``, ``PII_scale`` (1 log, 0 range),
    ``PII_box``, ``PII_ratio`` (~1: the interval is the search range),
    ``fracLB``, ``fracUB``, ``MCSE_CI_LB``, ``MCSE_CI_UB``, ``MCSE_PII``,
    ``bound_LB``, ``bound_UB``, ``fixed``, ``verdict``. Scalars and tables:
    ``M``, ``B2``, ``boundHitTol``, ``notIdentifiedRatio``,
    ``weaklyIdentifiedPII``, ``tradeoffCorrelation``, ``nFree``,
    ``nIdentified``, ``correlation`` (rank correlations between the listed
    parameters over the refits; all NaN with fewer than 10 refits),
    ``tradeoffPairs`` (rows ``[i, j, rho]``, ONE-BASED positions in the list,
    with ``|rho| >= tradeoffCorrelation``) and ``tradeoffs`` (the same as
    text, e.g. ``'K-q (-0.97)'``).

    THE VERDICT of an estimated parameter, in this order:

    ``'not identified'``  ``PII_ratio >= notIdentifiedRatio`` (default 0.5):
        the 95% interval covers at least that share of what the search bounds
        allow, so it reflects the bounds, not the data.
    ``'at a bound'``  otherwise, more than 5% of the refits at one bound.
    ``'weakly identified'``  otherwise, on the log scale a PII of
        ``weaklyIdentifiedPII`` or more (default 1: a factor of 10), or on
        either scale a ratio of at least half of ``notIdentifiedRatio``.
    ``'identified'``  otherwise. A fixed parameter gets ``'fixed'``.
    """
    nz = 7
    Phatss = np.asarray(Phatss, dtype=float)
    if Phatss.ndim == 1:
        Phatss = Phatss.reshape(1, -1)
    LB = np.asarray(LB, dtype=float).ravel()
    UB = np.asarray(UB, dtype=float).ravel()
    if Phatss.shape[1] != nz or LB.size != nz or UB.size != nz:
        raise SpatialWaveError(
            "SpatialWave:ParameterDimensionMismatch",
            "Phatss, LB and UB must have 7 columns: [r p a K q alpha d].",
        )
    if P0 is None or np.size(P0) == 0:
        P0 = np.full(nz, np.nan)
    P0 = np.asarray(P0, dtype=float).ravel()
    if P0.size != nz:
        raise SpatialWaveError("SpatialWave:ParameterDimensionMismatch", "P0 must have 7 entries.")
    if settings is None or (isinstance(settings, dict) and len(settings) == 0 and not isinstance(settings, Struct)):
        settings = resolve_fit_settings(None)

    def field(name, default):
        if isinstance(settings, dict) and name in settings:
            return settings[name]
        return default

    scaleUser = field("PIIscale", None)
    if scaleUser is None or np.size(scaleUser) == 0:
        scaleUser = np.full(nz, np.nan)
    scaleUser = np.asarray(scaleUser, dtype=float).ravel()
    if scaleUser.size != nz:
        raise SpatialWaveError(
            "SpatialWave:PIIScale", "PIIscale must have 7 entries, one per parameter: [r p a K q alpha d]."
        )
    notIdentifiedRatio = float(np.ravel(field("notIdentifiedRatio", 0.5))[0])
    tradeoffCorrelation = float(np.ravel(field("tradeoffCorrelation", 0.9))[0])
    weaklyIdentifiedPII = float(np.ravel(field("weaklyIdentifiedPII", 1))[0])
    if B2 is None or np.size(B2) == 0:
        B2 = 500
    if boundHitTol is None or np.size(boundHitTol) == 0:
        boundHitTol = 1e-3

    lo = np.asarray(quantile(Phatss, 0.025, axis=0), dtype=float).ravel()
    hi = np.asarray(quantile(Phatss, 0.975, axis=0), dtype=float).ravel()
    med = np.median(Phatss, axis=0)
    PII, rangeFrac, scale, PIIbox, ratio = spatialWavePII(lo, hi, LB, UB, scaleUser)
    fracLB, fracUB, _, _ = spatialWaveBoundHitFractions(Phatss, LB, UB, boundHitTol)
    mcseLB, mcseUB, mcsePII = spatialWaveQuantileMCSE(Phatss, B2)

    # Parameters reported: r, p, a, K, q; alpha and d when estimated.
    keep = np.array([0, 1, 2, 3, 4] + [5 + i for i in range(2) if UB[5 + i] > LB[5 + i]], dtype=int)
    pii = Struct()
    pii.name = [_NAMES[k] for k in keep]
    pii.column = keep
    pii.estimate = P0[keep]
    pii.median = med[keep]
    pii.CI_LB = lo[keep]
    pii.CI_UB = hi[keep]
    pii.PII = PII[keep]
    pii.PII_rangeFrac = rangeFrac[keep]
    pii.PII_scale = scale[keep]
    pii.PII_box = PIIbox[keep]
    pii.PII_ratio = ratio[keep]
    pii.fracLB = fracLB[keep]
    pii.fracUB = fracUB[keep]
    pii.MCSE_CI_LB = mcseLB[keep]
    pii.MCSE_CI_UB = mcseUB[keep]
    pii.MCSE_PII = mcsePII[keep]
    pii.bound_LB = LB[keep]
    pii.bound_UB = UB[keep]
    pii.fixed = LB[keep] == UB[keep]
    pii.M = Phatss.shape[0]
    pii.B2 = B2
    pii.boundHitTol = boundHitTol
    pii.notIdentifiedRatio = notIdentifiedRatio
    pii.tradeoffCorrelation = tradeoffCorrelation
    pii.weaklyIdentifiedPII = weaklyIdentifiedPII

    # ---- verdict
    nk = keep.size
    pii.verdict = []
    for k in range(nk):
        measure = pii.PII_ratio[k]
        if math.isnan(measure):
            measure = pii.PII_rangeFrac[k]  # log scale asked for, CI_LB <= 0
        if pii.fixed[k]:
            verdict = "fixed"
        elif measure >= notIdentifiedRatio:
            verdict = "not identified"
        elif pii.fracLB[k] > 0.05 or pii.fracUB[k] > 0.05:
            verdict = "at a bound"
        elif (pii.PII_scale[k] == 1 and pii.PII[k] >= weaklyIdentifiedPII) or measure >= notIdentifiedRatio / 2:
            verdict = "weakly identified"
        else:
            verdict = "identified"
        pii.verdict.append(verdict)
    inapplicable = ("q",) if patchCap == 1 else ()
    if flag1 == 0:
        inapplicable = ("K", "q")
    for name in inapplicable:
        k = pii.name.index(name)
        pii.verdict[k] = "not applicable"
        for field in _PII_COLUMNS:
            pii[field][k] = np.nan
    pii.nFree = sum(not fixed and verdict != "not applicable" for fixed, verdict in zip(pii.fixed, pii.verdict))
    pii.nIdentified = sum(v == "identified" for v in pii.verdict)

    # ---- rank correlations between the parameters over the refits
    ranks = np.full((Phatss.shape[0], nk), np.nan)
    for k in range(nk):
        x = Phatss[:, keep[k]]
        if pii.verdict[k] != "not applicable" and (not pii.fixed[k]) and np.all(np.isfinite(x)) and np.max(x) > np.min(x):
            ranks[:, k] = _localRanks(x)
    pii.correlation = np.full((nk, nk), np.nan)
    pairs = []
    pii.tradeoffs = []
    for i in range(nk):
        for j in range(i, nk):
            if np.all(np.isfinite(ranks[:, i])) and np.all(np.isfinite(ranks[:, j])) and ranks.shape[0] >= 10:
                a = ranks[:, i] - np.mean(ranks[:, i])
                b = ranks[:, j] - np.mean(ranks[:, j])
                rho = float(np.sum(a * b) / math.sqrt(np.sum(a**2) * np.sum(b**2)))
                pii.correlation[i, j] = rho
                pii.correlation[j, i] = rho
                if j > i and abs(rho) >= tradeoffCorrelation:
                    pairs.append([i + 1, j + 1, rho])
                    pii.tradeoffs.append("%s-%s (%+.2f)" % (pii.name[i], pii.name[j], rho))
    pii.tradeoffPairs = np.array(pairs, dtype=float).reshape(-1, 3)
    return pii


def spatialWaveSavedIdentifiability(Phatss, P0, bootstrapDiagnostics, settings=None, patchCap=None):
    """Identifiability report of a saved fit.

    Port of ``spatialWaveSavedIdentifiability.m``: the report of
    :func:`spatialWaveIdentifiability` from what the file of a ranked model
    holds (the bootstrap refits, the ranked fit and the search bounds in
    ``bootstrapDiagnostics.searchLB/searchUB``), with the report settings in
    force now, so no fit has to be repeated to change them.

    Returns None for a fit that does not hold its search bounds or whose
    arrays do not have 7 columns.
    """
    if not (isinstance(bootstrapDiagnostics, dict) and "searchLB" in bootstrapDiagnostics and "searchUB" in bootstrapDiagnostics):
        return None
    try:
        Phatss = np.asarray(Phatss, dtype=float)
    except (TypeError, ValueError):
        return None
    if Phatss.ndim != 2 or Phatss.shape[1] != 7 or Phatss.shape[0] < 1 or np.size(P0) != 7:
        return None
    if np.size(bootstrapDiagnostics["searchLB"]) != 7 or np.size(bootstrapDiagnostics["searchUB"]) != 7:
        return None
    return spatialWaveIdentifiability(
        Phatss, bootstrapDiagnostics["searchLB"], bootstrapDiagnostics["searchUB"], P0, resolve_fit_settings(settings),
        patchCap=bootstrapDiagnostics.get("patchCap") if patchCap is None else patchCap,
        flag1=bootstrapDiagnostics.get("growthModel"),
    )


def spatialWavePrintPII(pii, heading=None, file=None):
    """Print the identifiability report of one ranked model (``spatialWavePrintPII.m``).

    Columns: estimate and 95% interval; PII; range = share of the search
    range the interval covers; scale = headline measure; box = largest PII
    the bounds allow; ratio; atLB/atUB = share of refits at a bound; MCSE of
    the PII; the verdict. Below the table: the pairs of parameters that trade
    off against each other.
    """
    if not heading:
        heading = "Parameter identifiability (PII)"
    print("\n%s (%d bootstrap refits):" % (heading, pii.M), file=file)
    print(
        "  %-7s %10s %10s %10s %7s %7s %6s %7s %7s %6s %6s %7s  %s"
        % ("param", "estimate", "CI LB", "CI UB", "PII", "range", "scale", "box", "ratio", "atLB", "atUB", "MCSE",
           "verdict"),
        file=file,
    )  # fmt: skip
    for k in range(len(pii.name)):
        if pii.verdict[k] == "not applicable":
            print("  %-7s  not applicable" % pii.name[k], file=file)
            continue
        if pii.fixed[k]:
            print("  %-7s %10.4g %s" % (pii.name[k], pii.estimate[k], "  fixed"), file=file)
            continue
        scaleName = "log" if pii.PII_scale[k] == 1 else "range"
        numbers = (
            "  %-7s %10.4g %10.4g %10.4g %7.3f %7.3f %6s %7.3f %7.3f %6.3f %6.3f %7.3f"
            % (pii.name[k], pii.estimate[k], pii.CI_LB[k], pii.CI_UB[k], pii.PII[k], pii.PII_rangeFrac[k], scaleName,
               pii.PII_box[k], pii.PII_ratio[k], pii.fracLB[k], pii.fracUB[k], pii.MCSE_PII[k])
        )  # fmt: skip
        numbers = numbers[:9] + numbers[9:].replace("nan", "NaN").replace("inf", "Inf")  # as MATLAB prints them
        print("%s  %s" % (numbers, pii.verdict[k]), file=file)
    print(
        "  PII = log10(CI UB/CI LB); NaN when CI LB <= 0 (read the range fraction). "
        "ratio near 1 or atLB/atUB above 0.05: the bounds set the interval.",
        file=file,
    )
    print(
        "  Identified: %d of %d estimated parameter(s). Not identified: ratio of %.2g or more. "
        "Weakly: PII of %.2g or more, or ratio of %.2g or more."
        % (pii.nIdentified, pii.nFree, pii.notIdentifiedRatio, pii.weaklyIdentifiedPII, pii.notIdentifiedRatio / 2),
        file=file,
    )
    if pii.M < 50:
        print(
            "  Only %d refits: the interval limits are rough (see MCSE); B of 100 or more is advisable for this report."
            % pii.M,
            file=file,
        )
    if pii.M < 10:
        print("  Rank correlations between the parameters need at least 10 refits.\n", file=file)
    elif len(pii.tradeoffs) == 0:
        print(
            "  No pair of parameters with a rank correlation of %.2g or more (in size) over the refits.\n"
            % pii.tradeoffCorrelation,
            file=file,
        )
    else:
        print(
            "  Parameters that trade off against each other (rank correlation over the refits): %s\n"
            % ", ".join(pii.tradeoffs),
            file=file,
        )


def _number(x):
    """Full precision; NaN and Inf as MATLAB reads them back."""
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return "%.10g" % x


_PII_COLUMNS = ["estimate", "median", "CI_LB", "CI_UB", "PII", "PII_rangeFrac", "PII_scale", "PII_box", "PII_ratio",
                "fracLB", "fracUB", "MCSE_CI_LB", "MCSE_CI_UB", "MCSE_PII", "bound_LB", "bound_UB"]  # fmt: skip


def spatialWaveWritePII(filename, pii, ranks=None):
    """Write identifiability reports to a CSV file (``spatialWaveWritePII.m``).

    ``spatialWaveWritePII(filename, pii)`` writes one report; with a list of
    reports and ``ranks``, one block per ranked model with its rank in the
    first column (``ranked_model``).

    One row per parameter: the columns of the printed table at full
    precision, the search bounds, whether the parameter is fixed, the
    verdict, and the parameter it is most strongly correlated with over the
    refits (``most_correlated_with``, ``rank_correlation``).
    """
    if isinstance(pii, dict):
        pii = [pii]
    withRank = ranks is not None and np.size(ranks) > 0
    if withRank:
        ranks = [int(r) for r in np.asarray(ranks).ravel()]
        if len(ranks) != len(pii):
            raise SpatialWaveError("SpatialWave:PIIRanks", "ranks must have one entry per report.")
    try:
        fid = open(filename, "w", newline="")
    except OSError:
        raise SpatialWaveError(
            "SpatialWave:PIIFile", "The file %s could not be opened for writing." % filename
        ) from None
    with fid:
        if withRank:
            fid.write("ranked_model,")
        fid.write("parameter")
        for c in _PII_COLUMNS:
            fid.write(",%s" % c)
        fid.write(",fixed,verdict,most_correlated_with,rank_correlation\n")
        for m, S in enumerate(pii):
            correlation = np.asarray(S["correlation"], dtype=float)
            for k in range(len(S["name"])):
                if withRank:
                    fid.write("%d," % ranks[m])
                fid.write("%s" % S["name"][k])
                for c in _PII_COLUMNS:
                    fid.write(",%s" % _number(np.asarray(S[c], dtype=float).ravel()[k]))
                other = np.abs(correlation[k, :]).copy()
                other[k] = np.nan
                if np.all(np.isnan(other)):
                    partner, rho = "", math.nan
                else:
                    j = int(np.nanargmax(other))
                    partner, rho = S["name"][j], correlation[k, j]
                fid.write(
                    ",%d,%s,%s,%s\n" % (int(bool(np.ravel(S["fixed"])[k])), S["verdict"][k], partner, _number(rho))
                )
