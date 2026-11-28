"""Day-of-week factors of a daily series.

Ports of ``spatialWaveWeekdayFactors.m`` and ``spatialWaveWeekdayCurve.m``
(revision SW-5 of the MATLAB toolbox).
"""

from __future__ import annotations

import numpy as np

from .errors import SpatialWaveError, spatialWaveWarning
from .utils import Struct


def spatialWaveWeekdayFactors(y=None, settings=None, seriesInfo=None):
    """Day-of-week factors of a daily series.

    Port of ``spatialWaveWeekdayFactors.m``.

    ``y``           the calibration series (daily incidence)
    ``settings``    the fit settings. The factors are estimated only when
                    ``settings['weekdayAdjustment']`` is True; a dict without
                    that key (a fit saved before revision SW-5) and None
                    count as False.
    ``seriesInfo``  optional second output of :func:`spatialWaveFitSeries`.
                    The adjustment needs the model to be fitted to the series
                    as reported; with a moving average (``smoothfactor1``
                    above 1) the function stops.

    Returns a Struct:

    ``applied``     True when factors were estimated
    ``byPosition``  7 factors with mean 1. Factor k (from 0) belongs to the
                    observations k, 7+k, 14+k, ... of ``y``: position 0 is the
                    day of the week of the first observation. All 1 when not
                    applied.
    ``nRatios``     number of days each factor rests on
    ``reason``      why the factors were not estimated ('' when applied)

    HOW. Each observation is divided by the mean of the 7 days centred on it
    (the first and last 3 days have no such mean). The factor of a day of the
    week is the MEDIAN of its ratios, so a single holiday does not move it.
    A factor below 0.05 is set to 0.05; the 7 factors are then divided by
    their mean.

    The factors are fixed numbers taken from the data before the fit. They
    are not counted as parameters in the AICc, so the AICc of a fit with the
    adjustment must not be compared with that of a fit without it.

    Needs at least 21 observations and 2 ratios for every day of the week;
    otherwise no adjustment is made and a warning says so.
    """
    weekday = Struct(applied=False, byPosition=np.ones(7), nRatios=np.zeros(7), reason="")
    switched = False
    if isinstance(settings, dict) and "weekdayAdjustment" in settings:
        value = settings["weekdayAdjustment"]
        try:
            switched = np.size(value) == 1 and bool(np.asarray(value).ravel()[0])
        except (TypeError, ValueError):
            switched = False
    if not switched:
        weekday.reason = "weekdayAdjustment is not switched on"
        return weekday
    try:
        y = np.asarray(y, dtype=float)
        ok = y.size > 0 and (y.ndim <= 1 or (y.ndim == 2 and 1 in y.shape)) and bool(np.all(np.isfinite(y)))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError("SpatialWave:Weekday", "The series must be a finite real vector.")
    if isinstance(seriesInfo, dict) and "usedRawData" in seriesInfo and not seriesInfo["usedRawData"]:
        raise SpatialWaveError(
            "SpatialWave:WeekdayWithSmoothing",
            "weekdayAdjustment = true cannot be combined with a moving average of the calibration data "
            "(smoothfactor1 above 1): the moving average has already removed the weekly cycle. "
            "Set smoothfactor1 = 1 in options.m or weekdayAdjustment = false in options_fit_settings_sw.m.",
        )
    y = y.ravel()
    n = y.size
    if n < 21:
        weekday.reason = "the series has %d observations; 21 are needed" % n
        spatialWaveWarning("SpatialWave:WeekdayNotEstimated", "No day-of-week adjustment: %s.", weekday.reason)
        return weekday
    ratio = np.full(n, np.nan)
    for t in range(3, n - 3):
        centre = float(np.mean(y[t - 3 : t + 4]))
        if centre > 0:
            ratio[t] = y[t] / centre
    position = np.arange(n) % 7
    factors = np.ones(7)
    for k in range(7):
        mine = ratio[(position == k) & np.isfinite(ratio)]
        weekday.nRatios[k] = mine.size
        if mine.size >= 2:
            factors[k] = float(np.median(mine))
    if np.any(weekday.nRatios < 2):
        weekday.reason = "fewer than 2 usable weeks for a day of the week (too many zero counts)"
        spatialWaveWarning("SpatialWave:WeekdayNotEstimated", "No day-of-week adjustment: %s.", weekday.reason)
        return weekday
    factors = np.maximum(factors, 0.05)
    weekday.byPosition = factors / np.mean(factors)
    weekday.applied = True
    return weekday


def spatialWaveWeekdayCurve(weekday, n):
    """Day-of-week factor of each of the first ``n`` time points.

    Port of ``spatialWaveWeekdayCurve.m``. Element t of the result is the
    factor of the day of the week of time point t, with time point 0 the
    first observation of the calibration series the factors were estimated
    from. The 7 factors repeat, so ``n`` may reach beyond the calibration
    period (forecasts).

    Returns None when no adjustment applies; callers leave the model curve as
    it is in that case.
    """
    if not (isinstance(weekday, dict) and "applied" in weekday and weekday["applied"]):
        return None
    ok = isinstance(n, (int, float, np.integer, np.floating)) and not isinstance(n, bool) and n >= 0 and n == int(n)
    if not ok:
        raise SpatialWaveError("SpatialWave:Weekday", "n must be a whole number, 0 or more.")
    return np.asarray(weekday["byPosition"], dtype=float).ravel()[np.arange(int(n)) % 7]
