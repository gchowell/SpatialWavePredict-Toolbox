"""Check whether the fitted component limit delayed an activation."""

from __future__ import annotations

import math

import numpy as np

from .model import simulateSpatialWave, spatialWaveOdeOptions
from .utils import Struct


def spatialWavePatchDiagnostic(timevect, I0, patchCap, onset_fixed, onset_thr, flag1, typedecline1, P, odeOptions=None):
    """Replay an accepted model with one extra component available from the start.

    Supply the fitted limit, the latent initial condition (after any weekday
    adjustment) and the original calibration times. The next onset and its
    delay are in those time units. A crossing at the cutoff has zero delay.
    A missing crossing has NaN onset and zero delay. If the forecast cannot
    extend this model, delay is NaN. A failed replay has NaN capBinding and
    status 'failed'. This diagnostic does not refit or rescore the model.
    """
    result = Struct(applicable=True, capBinding=math.nan, nextOnset=math.nan, delay=math.nan,
                    status="failed", message="")
    try:
        # Mirror the forecast extension rules. K is unused by generalized growth.
        params = np.asarray(P, dtype=float).ravel()
        if patchCap == 1 or onset_fixed == 1 or onset_thr <= 1 or (flag1 != 0 and onset_thr > params[3]):
            result.update(applicable=False, capBinding=False, status="not_applicable")
            return result
        if not odeOptions:
            odeOptions = spatialWaveOdeOptions()
        t, _, _, _, activation = simulateSpatialWave(
            timevect, I0, patchCap, onset_fixed, onset_thr, flag1, typedecline1,
            *params[:5], odeOptions, extension={"extraPatches": 1},
        )
        onset = float(activation.time[int(patchCap)])
        # Scale time tolerance by elapsed time, including roundoff at large absolute dates.
        tol = max(16 * math.ulp(float(t[-1])), float(odeOptions.get("RelTol", 1e-8)) * max(1., t[-1] - t[0]))
        delay = float(t[-1] - onset) if math.isfinite(onset) and t[-1] - onset > tol else 0.
        result.update(capBinding=delay > 0, nextOnset=onset, delay=delay, status="ok")
    except Exception as exc:
        # The accepted fit is still usable if the additional simulation fails.
        result.message = str(exc)
    return result
