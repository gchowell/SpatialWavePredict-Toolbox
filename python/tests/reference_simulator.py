"""A literal, line-by-line port of ``simulateSpatialWave.m`` used only by the tests.

It integrates all sub-epidemics together and restarts at threshold-crossing
events, exactly as the MATLAB loop does (``scipy.integrate.solve_ivp`` with a
terminal event in place of ``ode15s``). The package computes the same
trajectory one sub-epidemic at a time; the tests compare the two.
"""

import math

import numpy as np
from scipy.integrate import solve_ivp


def _sizes(K, q, n, typedecline1):
    j = np.arange(1, n + 1, dtype=float)
    return K * np.exp(-q * (j - 1)) if typedecline1 == 1 else K * j ** (-q)


def _rhs(x, r, p, a, Ks, flag1, mask):
    dx = np.zeros(x.size)
    j = np.flatnonzero(mask)
    xj = x[j]
    Kj = Ks[j]
    with np.errstate(all="ignore"):
        if flag1 == 0:
            dx[j] = r * xj**p
        elif flag1 == 1:
            dx[j] = r * xj**p * (1 - xj / Kj)
        elif flag1 == 2:
            dx[j] = r * xj**p * (1 - (xj / Kj) ** a)
        elif flag1 == 3:
            dx[j] = r * xj * (1 - xj / Kj)
        elif flag1 == 4:
            dx[j] = r * xj * (1 - (xj / Kj) ** a)
        else:
            dx[j] = r * xj * np.log(Kj / xj)
    return dx


def reference_simulation(timevect, I0, npatches, onset_fixed, onset_thr, flag1, typedecline1, r, p, a, K, q, extension=None):
    """Returns ``(x, activation)`` with the fields of the MATLAB activation struct."""
    extraPatches = 0
    unlockTime = -math.inf
    if extension is not None:
        extraPatches = int(extension["extraPatches"])
        if extension.get("unlockTime") is not None:
            unlockTime = float(extension["unlockTime"])
        if onset_fixed == 1 or npatches == 1 or onset_thr <= 1:
            extraPatches = 0
    wavePossible = onset_fixed == 0 and (flag1 == 0 or onset_thr <= K)
    if not wavePossible:
        extraPatches = 0
    capFit = npatches
    capTotal = npatches + extraPatches
    if onset_fixed == 0:
        IC = np.ones(capFit)
        IC[0] = I0
        active = np.zeros(capFit, dtype=bool)
        active[0] = True
    else:
        IC = np.full(capFit, I0 / capFit)
        active = np.ones(capFit, dtype=bool)
    IC = np.concatenate([IC, np.ones(extraPatches)])
    active = np.concatenate([active, np.zeros(extraPatches, dtype=bool)])
    Ks = _sizes(K, q, capTotal, typedecline1)
    t = np.asarray(timevect, dtype=float).ravel()
    tEnd = t[-1]
    x = np.full((t.size, capTotal), np.nan)
    x[0, :] = IC
    nActiveAt = np.full(t.size, np.nan)
    activationTimes = np.full(capTotal, np.nan)
    activationTimes[active] = t[0]
    activationCounts = np.full(capTotal, np.nan)
    immediateAtUnlock = False
    currentTime = t[0]
    currentState = IC.astype(float).copy()
    nSegments = 0

    def activatePatch(index):  # zero-based index of the patch to switch on
        active[index] = True
        activationTimes[index] = currentTime
        activationCounts[index] = currentState[index - 1]

    def activateAtBoundary(capNow):
        if not wavePossible:
            return
        while True:
            last = int(np.flatnonzero(active)[-1]) + 1  # one-based
            if last >= capNow or currentState[last - 1] < onset_thr:
                break
            activatePatch(last)

    wasLocked = extraPatches > 0 and currentTime < unlockTime
    while True:
        locked = extraPatches > 0 and currentTime < unlockTime
        cap = capFit if locked else capTotal
        justUnlocked = wasLocked and not locked
        wasLocked = locked
        nBefore = int(active.sum())
        activateAtBoundary(cap)
        if justUnlocked and active.sum() > nBefore:
            immediateAtUnlock = True
        nActiveAt[t == currentTime] = active.sum()
        if currentTime >= tEnd:
            break
        nSegments += 1
        assert nSegments <= capTotal + 2
        segmentEnd = tEnd
        if locked and unlockTime < tEnd:
            segmentEnd = unlockTime
        inner = t[(t > currentTime) & (t < segmentEnd)]
        segmentActive = active.copy()
        lastActive = int(np.flatnonzero(segmentActive)[-1]) + 1
        watching = wavePossible and lastActive < cap
        events = None
        if watching:

            def event(tt, xx, k=lastActive - 1):
                return xx[k] - onset_thr

            event.terminal = True
            event.direction = 1
            events = event
        sol = solve_ivp(
            lambda tt, xx: _rhs(xx, r, p, a, Ks, flag1, segmentActive),
            (currentTime, segmentEnd),
            currentState,
            method="LSODA",
            t_eval=np.concatenate([inner, [segmentEnd]]),
            events=events,
            rtol=1e-10,
            atol=1e-12,
            dense_output=False,
        )
        hasEvent = watching and sol.t_events[0].size > 0
        if hasEvent:
            stopTime = float(sol.t_events[0][0])
            stopState = sol.y_events[0][0].copy()
        else:
            assert sol.status == 0
            stopTime = segmentEnd
            stopState = sol.y[:, -1].copy()
        rows = np.flatnonzero((t > currentTime) & (t < stopTime))
        if rows.size:
            x[rows, :] = sol.y[:, : rows.size].T
            nActiveAt[rows] = segmentActive.sum()
        x[t == stopTime, :] = stopState
        currentTime = stopTime
        currentState = stopState
        if hasEvent:
            activatePatch(lastActive)
    activation = dict(
        active=active,
        nActive=int(active.sum()),
        nActiveAt=nActiveAt,
        time=activationTimes,
        predecessorCount=activationCounts,
        extraPatches=extraPatches,
        immediateAtUnlock=immediateAtUnlock,
        nSegments=nSegments,
    )
    return x, activation
