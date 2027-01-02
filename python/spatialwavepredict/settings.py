"""Settings of the fitting layer and the checks made before a fit.

Ports of ``spatialWaveFitSettings.m`` (with ``options_fit_settings_sw.m`` and
``options_fit_settings_sw_example.m``), ``spatialWaveFitRevision.m``,
``checkSpatialWaveSettings.m``, ``spatialWaveFitSeries.m``,
``spatialWaveFitSignature.m``, ``spatialWaveSeed.m``,
``spatialWaveOutputTag.m`` and ``getSpatialWaveVerificationDate.m``.

MATLAB finds ``options_fit_settings_sw.m`` on the path. In Python the
overrides are passed explicitly: every driver has a ``fit_settings`` argument
that takes a dict of overrides, a function that returns one, or the result of
:func:`spatialWaveFitSettings`. When nothing is passed, the settings of
:func:`options_fit_settings_sw` apply, as the shipped MATLAB file does.
"""

from __future__ import annotations

import math
import re

import numpy as np

from .errors import SpatialWaveError, spatialWaveWarning
from .utils import Struct, datenum, get_rng, mat2str, movmean, num2str
from .utils import rng as _seed_rng

_DEFAULTS = dict(
    logScaleR=True, logScaleK=True, logScaleAlpha=True,
    rLB=None, rUB=None, pLB=None, pUB=None, aLB=None, aUB=None, KLB=None, KUB=None, qLB=None, qUB=None,
    rUpperBoundFactor=10,
    rBoundsByKernel=True, rRateBounds=(1e-3, 10), legacyBounds=False,
    countLikelihoodOnRawData=True,
    dispersionMethod="pearson",
    optimOptions=None,
    fitMaxAttempts=3,
    useParallel=False,
    polish=True, polishGradientTol=10, polishBudget=100,
    agreementTol=1e-2,
    continuationStart=True,
    firstThresholdStartFactor=3,
    thresholdLowPoints=6,
    adaptiveMultiStart=True, enhancedStarts=60, adaptiveThreshold=True, refineMaxMinima=3, refineMaxRounds=10,
    refineAICcTol=0.01, refineOnsetTol=0.1, plotThresholdSensitivity=False,
    checkPatchLimit=True,
    bootstrapStarts=1,
    rngSeed=1,
    baselineWindow=None,
    weekdayAdjustment=False,
    PIIscale=None,
    notIdentifiedRatio=0.5,
    weaklyIdentifiedPII=1,
    modelErrorIntervals=False,
    modelErrorWindow=3,
    modelErrorMinErrors=10,
    modelErrorMaxScale=20,
    tradeoffCorrelation=0.9,
)  # fmt: skip


def spatialWaveFitRevision():
    """Name of the revision of the fitting layer: ``'SW-23'``.

    Port of ``spatialWaveFitRevision.m``. It is saved with every fit
    (variable ``fitRevision``) and changes only when a revision changes what
    a fit computes. ``'SW-12'`` (December 2026): the AICc is the complete
    likelihood of the points after the first one and least squares counts its
    variance for every ``dist1``. The fitted parameters of a candidate do not
    change; its AICc does, and with it close rankings and ensemble weights. A
    fit saved with ``'SW-2'`` holds the earlier AICc and is fitted again by
    the rolling forecast. ``'SW-13'`` (December 2026): the generalized Richards
    model (flag1 = 2) is ``r C^p (1 - (C/K)^a)``; fits with another flag1 do
    not change. SW-17 updates threshold crossing times in the MATLAB and
    Octave simulator. SW-18 aligns the growth bounds and preserves zero
    incidence. SW-19 separates random streams and matches single-component
    initialization to SubEpiPredict m10. SW-20 estimates empirical dispersion
    from each ranked fit. SW-21 checks the calibration data and all saved ranks.
    SW-22 adds fresh starts and winner verification.
    SW-23 excludes unused parameters before custom bounds and checks annual origins.
    Refit older saved models.
    """
    return "SW-23"


def options_fit_settings_sw():
    """The fit settings in force when none are passed: the counterpart of ``options_fit_settings_sw.m``.

    Returns a dict; each key replaces the default of the same name in
    :func:`spatialWaveFitSettings`. As in the MATLAB file that ships with the
    toolbox, ``weekdayAdjustment`` is off and ``modelErrorIntervals`` is on.
    The examples export the threshold profile when available. MATLAB uses
    parallelism when licensed. Here it is off, because
    a Python process pool needs the calling script to be importable (see the
    README). Pass ``fit_settings=dict(useParallel=True)`` to switch it on.
    """
    U = Struct()
    U.useParallel = False
    U.weekdayAdjustment = False
    U.modelErrorIntervals = True
    U.plotThresholdSensitivity = True
    return U


def options_fit_settings_sw_example():
    """Template for optional fit settings (``options_fit_settings_sw_example.m``).

    Copy this function, uncomment what you need and pass it (or the dict it
    returns) as ``fit_settings=`` to the drivers. Return only the settings you
    want to change; every other setting keeps its default::

        # ---- speed
        U['useParallel'] = True         # local solves and bootstrap refits on a process pool
        U['optimOptions'] = {'StepTolerance': 1e-8, 'FunctionTolerance': 1e-8}
        U['fitMaxAttempts'] = 1; U['polish'] = False
        # ---- bounds (None or absent = the default bound, see spatialWaveSearchSpace)
        U['KUB'] = 5e6                  # size of the first sub-epidemic at most 5 million
        U['pLB'] = 1; U['pUB'] = 1      # fix p at 1
        U['legacyBounds'] = True        # SW-17 limits subject to capacity feasibility
        U['rUpperBoundFactor'] = 0      # disable the peak-based part of the r bound
        U['rRateBounds'] = (1e-4, 20)   # rate bounds for logistic, Gompertz and Richards
        U['rBoundsByKernel'] = False    # disable the rate interval for fixed p
        # ---- search
        U['thresholdLowPoints'] = 0     # the regular grid of onset thresholds alone
        U['continuationStart'] = False
        U['adaptiveMultiStart'] = True
        U['enhancedStarts'] = 60
        U['adaptiveThreshold'] = True
        U['refineMaxMinima'] = 3
        U['refineMaxRounds'] = 10
        U['refineAICcTol'] = 0.01
        U['refineOnsetTol'] = 0.1
        U['plotThresholdSensitivity'] = True
        U['checkPatchLimit'] = True
        # ---- behaviour
        U['countLikelihoodOnRawData'] = False
        U['bootstrapStarts'] = 3
        # ---- daily data with a weekly reporting cycle (needs DT = 1 and smoothfactor1 = 1)
        U['weekdayAdjustment'] = True
        # ---- forecast scores
        U['baselineWindow'] = 14
        # ---- identifiability report
        U['notIdentifiedRatio'] = 0.5
        U['weaklyIdentifiedPII'] = 1
        U['tradeoffCorrelation'] = 0.9
        U['PIIscale'] = [nan, nan, nan, nan, nan, nan, nan]
        # ---- forecast intervals that allow for model error
        U['modelErrorIntervals'] = True
        U['modelErrorMinErrors'] = 10
        # ---- repeatable runs
        U['rngSeed'] = None             # new random numbers in every run
    """
    U = Struct()
    return U


def _is_number(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _is_flag(v):
    return (isinstance(v, (bool, np.bool_)) or _is_number(v)) and (v == 0 or v == 1)


def _empty(v):
    return v is None or (np.ndim(v) > 0 and np.size(v) == 0)


def spatialWaveFitSettings(overrides=None):
    """Optimizer and search-space settings of the fitting layer.

    Port of ``spatialWaveFitSettings.m``. ``overrides`` is a dict, a function
    returning a dict, or a settings Struct returned earlier by this function;
    each of its keys replaces the default of the same name. Unknown names are
    an error, so a misspelled setting cannot be ignored silently. With
    ``overrides=None`` the settings of :func:`options_fit_settings_sw` apply
    (as MATLAB applies ``options_fit_settings_sw.m`` from the path); pass
    ``{}`` for the built-in defaults below.

    SEARCH SPACE (:func:`spatialWaveSearchSpace`)
      ``logScaleR``, ``logScaleK``, ``logScaleAlpha``  True: r, K and the
          negative-binomial alpha are searched on a log scale.
      ``rLB``, ``rUB``, ``pLB``, ``pUB``, ``aLB``, ``aUB``, ``KLB``, ``KUB``,
      ``qLB``, ``qUB``  None = the default bound; a number replaces it. A
          lower bound equal to its upper bound fixes the parameter.
      ``legacyBounds``  True restores SW-17 bounds subject to K feasibility.
      ``rUpperBoundFactor``  10: scale the upper limit by the peak count in
          addition to the first two counts. Zero disables the peak term.
      ``rBoundsByKernel``  True applies the rate interval to logistic and
          Gompertz and its lower endpoint to Richards. Under legacy bounds
          Gompertz retains its SW-17 interval.
      ``rRateBounds``  (1e-3, 10): [lower, upper] rate per time step,
          0 < lower <= upper. ``rLB`` and ``rUB`` still take precedence.

    FITTED SERIES (:func:`spatialWaveFitSeries`)
      ``countLikelihoodOnRawData``  True: Poisson and negative-binomial fits
          use the raw counts whatever ``smoothfactor1`` is.
      ``dispersionMethod``  For least squares with ``dist1=2``, "pearson"
          estimates dispersion from raw residuals for each ranked fit.
          "legacy" uses the historical seven-observation moving ratios.

    OPTIMIZER (:func:`fitSpatialWaveModel`)
      ``optimOptions``  dict of overrides with the fmincon names
          ``FunctionTolerance``, ``FiniteDifferenceStepSize``,
          ``FiniteDifferenceType``, ``MaxIterations``,
          ``MaxFunctionEvaluations`` (``StepTolerance`` and
          ``OptimalityTolerance`` are accepted and recorded).
      ``fitMaxAttempts``  3 multi-start passes before a candidate fails.
      ``useParallel``  False. True: the local solves of the search and the
          bootstrap refits run on a process pool.
      ``polish``, ``polishGradientTol`` (10), ``polishBudget`` (100)
          Nelder-Mead pass, run only when the stationarity check fails.
      ``agreementTol``  0.01 log-likelihood units.

    SEARCH (:func:`fittingModifiedLogisticFunctionPatchABC`)
      ``continuationStart``  True: the fit of each onset threshold also
          starts from the accepted solution of the previous threshold.
      ``firstThresholdStartFactor``  3: a fit with no previous solution gets
          this many times ``numstartpoints`` start points.
      ``thresholdLowPoints``  6 onset thresholds added at the low end of the
          grid (:func:`spatialWaveThresholdGrid`). 0: the regular grid alone.

    ONSET THRESHOLDS
      ``adaptiveMultiStart`` True: re-search promising and low-threshold candidates,
      then independently verify the winner with ``enhancedStarts`` (60) new points
      and the standard initial guess.
      ``adaptiveThreshold`` True: refine up to
      ``refineMaxMinima`` (3) local minima per configured cap and family, with
      at most ``refineMaxRounds`` (10) rounds of midpoint probes. Tolerances
      ``refineAICcTol`` (0.01) and ``refineOnsetTol`` (0.1) apply to the
      ranking score and last activation time, respectively.
      ``plotThresholdSensitivity`` False in the core, True in shipped examples: save the best local profile.
      ``checkPatchLimit`` True: replay selected fits and profile trials with
      one extra component to detect an onset delayed by the calibration cap.

    BOOTSTRAP
      ``bootstrapStarts``  1 Latin-hypercube start point of each refit,
          besides the ranked fit and one jittered copy of it.

    REPEATABLE RUNS
      ``rngSeed``  1; None leaves the generator alone.

    FORECAST SCORES
      ``baselineWindow``  None: the flat baseline repeats the mean of the
          last 7 observations of daily data and the last observation of
          weekly or yearly data. Not a fit setting.

    IDENTIFIABILITY REPORT (report only; saved fits stay valid)
      ``PIIscale`` None, ``notIdentifiedRatio`` 0.5, ``weaklyIdentifiedPII`` 1,
      ``tradeoffCorrelation`` 0.9.

    INTERVALS THAT ALLOW FOR MODEL ERROR (scores only)
      ``modelErrorIntervals`` False, ``modelErrorWindow`` 3,
      ``modelErrorMinErrors`` 10, ``modelErrorMaxScale`` 20.

    DAY OF THE WEEK (daily data only)
      ``weekdayAdjustment``  False. True: day-of-week factors are estimated
          from the calibration data and the model curve is multiplied by them
          in the fit, the bootstrap and the forecast. A fit setting; needs
          ``smoothfactor1 = 1``.
    """
    S = Struct(_DEFAULTS)
    S.optimOptions = Struct()

    U = overrides
    if U is None:
        U = options_fit_settings_sw
    if callable(U):
        U = U()
    if not isinstance(U, dict):
        raise SpatialWaveError(
            "SpatialWave:FitSettings", "options_fit_settings_sw must return one struct of settings."
        )
    for name, value in U.items():
        if name not in S:
            raise SpatialWaveError(
                "SpatialWave:FitSettings",
                "Unknown fit setting '%s'. See spatialWaveFitSettings.m for the list." % name,
            )
        S[name] = value
    if S.optimOptions is None:
        S.optimOptions = Struct()

    # ---- validation -------------------------------------------------------------
    if not isinstance(S.dispersionMethod, str) or S.dispersionMethod not in ("pearson", "legacy"):
        raise SpatialWaveError("SpatialWave:FitSettings", "Setting dispersionMethod must be 'pearson' or 'legacy'.")
    for name in ("logScaleR", "logScaleK", "logScaleAlpha", "countLikelihoodOnRawData", "useParallel", "polish",
                 "continuationStart", "adaptiveMultiStart", "adaptiveThreshold", "plotThresholdSensitivity", "checkPatchLimit"):  # fmt: skip
        if not _is_flag(S[name]):
            raise SpatialWaveError("SpatialWave:FitSettings", "Setting %s must be true or false." % name)
        S[name] = bool(S[name])
    for name in ("polishGradientTol", "polishBudget", "agreementTol"):
        v = S[name]
        if not (_is_number(v) and math.isfinite(v) and v > 0):
            raise SpatialWaveError("SpatialWave:FitSettings", "Setting %s must be a positive number." % name)
    v = S.rUpperBoundFactor
    if not (_is_number(v) and math.isfinite(v) and v >= 0):
        raise SpatialWaveError(
            "SpatialWave:FitSettings", "Setting rUpperBoundFactor must be a number of at least 0."
        )
    for name in ("rBoundsByKernel", "legacyBounds"):
        v = S[name]
        if not ((isinstance(v, (bool, np.bool_)) or _is_number(v)) and (v == 0 or v == 1)):
            raise SpatialWaveError("SpatialWave:FitSettings", "Setting %s must be true or false." % name)
        S[name] = bool(v)
    try:
        rb = np.asarray(S.rRateBounds, dtype=float).ravel()
        ok = rb.size == 2 and bool(np.all(np.isfinite(rb))) and 0 < rb[0] <= rb[1]
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError(
            "SpatialWave:FitSettings", "Setting rRateBounds must be [lower upper] with 0 < lower <= upper."
        )
    S.rRateBounds = (float(rb[0]), float(rb[1]))
    for name in ("refineAICcTol", "refineOnsetTol"):
        v = S[name]
        if not (_is_number(v) and math.isfinite(v) and v >= 0):
            raise SpatialWaveError("SpatialWave:FitSettings", "Setting %s must be finite and nonnegative." % name)
        S[name] = float(v)
    for name, minimum in (("fitMaxAttempts", 1), ("bootstrapStarts", 0), ("thresholdLowPoints", 0),
                          ("enhancedStarts", 1), ("refineMaxMinima", 1), ("refineMaxRounds", 1)):
        v = S[name]
        if not (_is_number(v) and math.isfinite(v) and v == int(v) and v >= minimum):
            raise SpatialWaveError(
                "SpatialWave:FitSettings", "Setting %s must be an integer of at least %d." % (name, minimum)
            )
        S[name] = int(v)
    for name in ("rLB", "rUB", "pLB", "pUB", "aLB", "aUB", "KLB", "KUB", "qLB", "qUB"):
        v = S[name]
        if _empty(v):
            S[name] = None
            continue
        if isinstance(v, np.ndarray) and v.size == 1 and v.dtype.kind in "iuf":
            v = float(v.ravel()[0])
        if not (_is_number(v) and math.isfinite(v)):
            raise SpatialWaveError(
                "SpatialWave:FitSettings",
                "Setting %s must be empty or one finite number (the parameters are shared by all sub-epidemics)."
                % name,
            )
        S[name] = v
    v = S.rngSeed
    if _empty(v):
        S.rngSeed = None
    elif not (_is_number(v) and math.isfinite(v) and v >= 0 and v == int(v) and v < 2**32):
        raise SpatialWaveError(
            "SpatialWave:FitSettings", "Setting rngSeed must be empty or a nonnegative integer below 2^32."
        )
    else:
        S.rngSeed = int(v)
    v = S.notIdentifiedRatio
    if not (_is_number(v) and not math.isnan(v) and v > 0):
        raise SpatialWaveError(
            "SpatialWave:FitSettings",
            "Setting notIdentifiedRatio must be a positive number (Inf: no parameter is reported as not identified).",
        )
    if not _is_flag(S.modelErrorIntervals):
        raise SpatialWaveError("SpatialWave:FitSettings", "Setting modelErrorIntervals must be true or false.")
    S.modelErrorIntervals = bool(S.modelErrorIntervals)
    v = S.modelErrorWindow
    if not (_is_number(v) and math.isfinite(v) and v >= 0 and v == int(v)):
        raise SpatialWaveError(
            "SpatialWave:FitSettings", "Setting modelErrorWindow must be a whole number, 0 or more."
        )
    v = S.modelErrorMinErrors
    if not (_is_number(v) and math.isfinite(v) and v >= 1 and v == int(v)):
        raise SpatialWaveError(
            "SpatialWave:FitSettings", "Setting modelErrorMinErrors must be a positive whole number."
        )
    v = S.modelErrorMaxScale
    if not (_is_number(v) and not math.isnan(v) and v >= 1):
        raise SpatialWaveError("SpatialWave:FitSettings", "Setting modelErrorMaxScale must be 1 or more.")
    v = S.weaklyIdentifiedPII
    if not (_is_number(v) and not math.isnan(v) and v > 0):
        raise SpatialWaveError(
            "SpatialWave:FitSettings", "Setting weaklyIdentifiedPII must be a positive number (Inf: not used)."
        )
    v = S.tradeoffCorrelation
    if not (_is_number(v) and v > 0 and v <= 1):
        raise SpatialWaveError(
            "SpatialWave:FitSettings", "Setting tradeoffCorrelation must be above 0 and at most 1."
        )
    v = S.PIIscale
    if _empty(v):
        S.PIIscale = None
    else:
        try:
            a = np.asarray(v, dtype=float).ravel()
            ok = a.size == 7 and bool(np.all(np.isnan(a) | (a == 0) | (a == 1)))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise SpatialWaveError(
                "SpatialWave:FitSettings",
                "Setting PIIscale must be empty or 7 entries [r p a K q alpha d], each 1 (log scale), 0 (range) "
                "or NaN (automatic).",
            )
    if not _is_flag(S.weekdayAdjustment):
        raise SpatialWaveError("SpatialWave:FitSettings", "Setting weekdayAdjustment must be true or false.")
    S.weekdayAdjustment = bool(S.weekdayAdjustment)
    v = S.baselineWindow
    if _empty(v):
        S.baselineWindow = None
    elif not (_is_number(v) and math.isfinite(v) and v >= 1 and v == int(v)):
        raise SpatialWaveError(
            "SpatialWave:FitSettings", "Setting baselineWindow must be empty or a positive integer."
        )
    v = S.firstThresholdStartFactor
    if not (_is_number(v) and math.isfinite(v) and v >= 1):
        raise SpatialWaveError(
            "SpatialWave:FitSettings",
            "Setting firstThresholdStartFactor must be a number of at least 1 (1: no extra start points).",
        )
    if not isinstance(S.optimOptions, dict):
        raise SpatialWaveError(
            "SpatialWave:FitSettings", "Setting optimOptions must be a struct of fmincon options."
        )
    return S


def resolve_fit_settings(fit_settings=None):
    """The settings Struct for a ``fit_settings`` argument (None, dict, function or Struct)."""
    # A settings Struct is mutable, even after a successful validation.
    return spatialWaveFitSettings(fit_settings)


# <============================================================================>
# <============================ Check of the options ==========================>
# <============================================================================>


def _show(v):
    if isinstance(v, str):
        return "'" + v + "'"
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return "a " + type(v).__name__
    if a.size == 0:
        return "[]"
    if a.size <= 6:
        return mat2str(a, 6)
    return "[%d values]" % a.size



def checkSpatialWaveSettings(S):
    """Check the settings of a fit before any fitting starts.

    Port of ``checkSpatialWaveSettings.m``. Returns silently when the settings
    can run and otherwise raises ``SpatialWave:InvalidSettings`` with a
    message that lists EVERY problem found, each with the name of the
    setting.

    ``S`` is a dict (or an :class:`~spatialwavepredict.Options`) with the
    fields ``method1``, ``dist1``, ``flag1``, ``typedecline2``,
    ``npatches_fixed``, ``onset_fixed``, ``smoothfactor1``,
    ``calibrationperiod1``, ``numstartpoints``, ``topmodelsx``, ``B``,
    ``DT``, ``cumulative1`` and ``outbreakx``.

    Call :func:`spatialWaveErrorStructure` first: it sets ``dist1`` for the
    methods that leave no choice and reports a method/distribution pair that
    cannot run.
    """
    if hasattr(S, "as_dict"):
        S = S.as_dict()
    problems = []

    def scalar_of(v):
        if isinstance(v, np.ndarray) and v.size == 1 and v.ndim <= 2:
            return v.ravel()[0].item()
        return v

    def isInt(v):
        v = scalar_of(v)
        return (_is_number(v) or isinstance(v, (bool, np.bool_))) and math.isfinite(v) and v == int(v)

    def isFlag(v):
        v = scalar_of(v)
        return (_is_number(v) or isinstance(v, (bool, np.bool_))) and (v == 0 or v == 1)

    if not (isInt(S["method1"]) and scalar_of(S["method1"]) in (0, 1, 2, 3, 4, 5, 6)):
        problems.append("method1 must be 0, 1, 2, 3, 4, 5 or 6.")
    if not (isInt(S["dist1"]) and scalar_of(S["dist1"]) in (0, 1, 2, 3, 4, 5, 6)):
        problems.append("dist1 must be an integer from 0 to 6.")
    if not (isInt(S["flag1"]) and scalar_of(S["flag1"]) in (0, 1, 2, 3, 4, 5)):
        problems.append(
            "flag1 must be ONE integer from 0 to 5 (0 GGM, 1 generalized logistic, "
            "2 generalized Richards, 3 logistic, 4 Richards, 5 Gompertz); a vector is not supported."
        )
    try:
        families = np.asarray(S["typedecline2"], dtype=float)
        ok = families.size > 0 and families.ndim <= 1 or (families.ndim == 2 and 1 in families.shape)
        families = families.ravel()
        ok = ok and bool(np.all(np.isin(families, (1, 2)))) and np.unique(families).size == families.size
        ok = ok and not isinstance(S["typedecline2"], str)
    except (TypeError, ValueError):
        ok = False
    if not ok:
        problems.append("typedecline2 must be 1 (exponential), 2 (power law) or [1 2].")
    if not (isInt(S["npatches_fixed"]) and scalar_of(S["npatches_fixed"]) >= 1):
        problems.append("npatches_fixed must be a positive integer.")
    if not isFlag(S["onset_fixed"]):
        problems.append("onset_fixed must be 0 or 1.")
    if not (isInt(S["smoothfactor1"]) and scalar_of(S["smoothfactor1"]) >= 1):
        problems.append("smoothfactor1 must be a positive integer (1 = no smoothing).")
    if not (isInt(S["calibrationperiod1"]) and scalar_of(S["calibrationperiod1"]) >= 1):
        problems.append("calibrationperiod1 must be a positive integer.")
    if not (isInt(S["numstartpoints"]) and scalar_of(S["numstartpoints"]) >= 0):
        problems.append("numstartpoints must be a nonnegative integer.")
    if not (isInt(S["topmodelsx"]) and scalar_of(S["topmodelsx"]) >= 1):
        problems.append("topmodelsx must be a positive integer.")
    if not (isInt(S["B"]) and scalar_of(S["B"]) >= 1):
        problems.append("B (bootstrap realizations) must be a positive integer.")
    DT = scalar_of(S["DT"])
    if not (_is_number(DT) and DT in (1, 7, 365)):
        problems.append("DT must be 1 (daily), 7 (weekly) or 365 (yearly).")
    if not isFlag(S["cumulative1"]):
        problems.append("cumulative1 must be 0 or 1.")
    v = S["outbreakx"]
    try:
        a = np.asarray(v, dtype=float)
        ok = a.size > 0 and (a.ndim <= 1 or (a.ndim == 2 and 1 in a.shape))
        ok = ok and bool(np.all(np.isfinite(a)) and np.all(a >= 1) and np.all(a == np.trunc(a)))
        ok = ok and not isinstance(v, str)
    except (TypeError, ValueError):
        ok = False
    if not ok:
        problems.append("outbreakx must hold positive integers (columns of the data file).")
    if isInt(S["flag1"]) and scalar_of(S["flag1"]) == 0 and isInt(S["npatches_fixed"]) and scalar_of(S["npatches_fixed"]) > 1:
        # not an error: the fit runs, but the user should know what it means
        spatialWaveWarning(
            "SpatialWave:GGMWave",
            "flag1 = 0 (GGM) has no sub-epidemic size, so sizes cannot decline along a wave: "
            "successive components activate when the preceding trajectory reaches the threshold.",
        )
    if problems:
        raise SpatialWaveError(
            "SpatialWave:InvalidSettings", "The settings cannot run:\n  - %s" % "\n  - ".join(problems)
        )


# <============================================================================>
# <================================ Fitted series =============================>
# <============================================================================>


def spatialWaveFitSeries(data, smoothfactor1, method1, settings=None):
    """The series the objective is fitted to.

    Port of ``spatialWaveFitSeries.m``. The search and the bootstrap both call
    this function, so they cannot disagree about what was fitted.

    Least squares (method 0) and absolute deviations (method 6): the moving
    average of ``data`` with span ``smoothfactor1``. Count likelihoods
    (methods 1, 3, 4, 5): the raw counts, whatever ``smoothfactor1`` is,
    unless ``settings.countLikelihoodOnRawData`` is False.

    Count likelihoods need nonnegative data: a negative value is an error.
    Non-integer raw values are accepted with a warning.

    Returns ``(ydata, info)``; ``info`` has ``usedRawData``,
    ``smoothingSpan``, ``smoothedCountLikelihood`` and ``nNonInteger``.
    """
    settings = resolve_fit_settings(settings)
    try:
        data = np.asarray(data, dtype=float)
        ok = data.size > 0 and (data.ndim <= 1 or (data.ndim == 2 and 1 in data.shape))
        ok = ok and bool(np.all(np.isfinite(data)))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError("SpatialWave:InvalidData", "data must be a nonempty finite real vector.")
    if not (_is_number(method1) and method1 in (0, 1, 2, 3, 4, 5, 6)):
        raise SpatialWaveError("SpatialWave:InvalidMethod", "method1 must be an integer from 0 to 6.")
    if _empty(smoothfactor1):
        smoothfactor1 = 1
    if not (_is_number(smoothfactor1) and math.isfinite(smoothfactor1) and smoothfactor1 >= 1):
        raise SpatialWaveError("SpatialWave:InvalidSmoothing", "smoothfactor1 must be a number of at least 1.")
    data = data.ravel().copy()
    isCount = method1 in (1, 3, 4, 5)
    useRaw = isCount and settings.countLikelihoodOnRawData
    info = Struct(usedRawData=False, smoothingSpan=1, smoothedCountLikelihood=False, nNonInteger=0)
    if useRaw or smoothfactor1 <= 1:
        ydata = data
        info.usedRawData = True
    else:
        ydata = movmean(data, smoothfactor1)
        info.smoothingSpan = smoothfactor1
        info.smoothedCountLikelihood = isCount
    if isCount and info.usedRawData:
        nNegative = int(np.sum(data < 0))
        if nNegative > 0:
            raise SpatialWaveError(
                "SpatialWave:NegativeCounts",
                "The calibration series has %d negative value(s), and method1 = %d fits a count likelihood "
                "to the raw series. Correct the data, or use least squares (method1 = 0), or set "
                "countLikelihoodOnRawData = false in options_fit_settings_sw.m to fit the moving average as before."
                % (nNegative, method1),
            )
        info.nNonInteger = int(np.sum(data != np.round(data)))
        if info.nNonInteger > 0:
            spatialWaveWarning(
                "SpatialWave:NonIntegerCounts",
                "The calibration series has %d non-integer value(s) and method1 = %d fits a count likelihood. "
                "The likelihood keeps its convention for fractional data; integer counts are what it describes.",
                info.nNonInteger, method1,
            )  # fmt: skip
    return ydata, info


# <============================================================================>
# <============================== Fit signature ===============================>
# <============================================================================>

# Settings that do not change what a fit computes are not compared.
_NOT_COMPARED = ("plotThresholdSensitivity", "useParallel", "baselineWindow", "PIIscale", "notIdentifiedRatio", "weaklyIdentifiedPII",
                 "tradeoffCorrelation", "modelErrorIntervals", "modelErrorWindow", "modelErrorMinErrors",
                 "modelErrorMaxScale")  # fmt: skip
# Settings added after revision SW-2 that change the fit, with the value that
# reproduces a fit made before they existed.
_ADDED_LATER = {"weekdayAdjustment": False, "rBoundsByKernel": False, "adaptiveThreshold": False, "adaptiveMultiStart": False,
                "checkPatchLimit": False, "legacyBounds": True, "dispersionMethod": "legacy"}


def _same(a, b):
    """isequaln for the values a setting can hold."""
    if a is None or b is None:
        return _empty(a) and _empty(b)
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)) or set(a) != set(b):
            return False
        return all(_same(a[k], b[k]) for k in a)
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    try:
        aa = np.asarray(a, dtype=float).ravel()
        bb = np.asarray(b, dtype=float).ravel()
    except (TypeError, ValueError):
        return a == b
    return aa.size == bb.size and bool(np.all((aa == bb) | (np.isnan(aa) & np.isnan(bb))))



def _localText(v):
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if v is None:
        return "zeros(0,0)"
    if isinstance(v, dict):
        return "a struct with %d field(s)" % len(v)
    try:
        return mat2str(np.asarray(v, dtype=float), 15)
    except (TypeError, ValueError):
        return type(v).__name__


def _plain(v):
    """A setting as read back from a MAT file -> the Python value it was."""
    if isinstance(v, np.ndarray):
        if v.size == 0:
            return None
        if v.size == 1:
            x = v.ravel()[0]
            if isinstance(x, str):
                return str(x)
            if v.dtype == bool or v.dtype == np.uint8:
                return bool(x)
            return float(x)
    return v


def spatialWaveFitSignature(saved=None, settings=None):
    """Was a saved fit made the way a fit would be made now?

    Port of ``spatialWaveFitSignature.m``.

    ``saved``  dict with the fields ``fitRevision`` and ``fitSettings`` read
        from the file of a ranked model (None or missing fields: a fit made
        before these were saved).
    ``settings``  the fit settings in force now (``fit_settings`` argument of
        the drivers; None: :func:`options_fit_settings_sw`).

    Returns ``(same, differences)``: ``same`` is True when the saved fit was
    made by the current revision of the fitting layer with the fit settings
    in force now; ``differences`` is a list of short texts, one per
    difference.

    Settings that do not change what a fit computes are not compared:
    ``useParallel``, ``baselineWindow``, the settings of the identifiability
    report and of the intervals for model error. A setting added after
    revision SW-2 (``weekdayAdjustment``, ``rBoundsByKernel``) is taken as
    switched off in a fit saved before it existed, so a fit saved with the
    count-scaled bounds of r is not reused while ``rBoundsByKernel`` is on.
    """
    differences = []
    if not (isinstance(saved, dict) and "fitRevision" in saved and isinstance(saved.get("fitSettings"), dict)):
        return False, [
            "the saved fit does not record its revision and fit settings (it was made before revision SW-2)"
        ]
    if str(saved["fitRevision"]) != spatialWaveFitRevision():
        differences.append("fit revision %s, now %s" % (_localText(saved["fitRevision"]), spatialWaveFitRevision()))
    current = resolve_fit_settings(settings)
    for name in current:
        if (name in _NOT_COMPARED or (not current.adaptiveThreshold and name.startswith("refine"))
                or (name == "enhancedStarts" and not current.adaptiveMultiStart)):
            continue
        if name in saved["fitSettings"]:
            savedValue = _plain(saved["fitSettings"][name])
        elif name in _ADDED_LATER:
            savedValue = _ADDED_LATER[name]
        else:
            if name.startswith("refine") or name == "enhancedStarts":
                differences.append("the saved fit is missing setting %s" % name)
            continue
        currentValue = current[name]
        if isinstance(currentValue, (bool, np.bool_)) and _is_number(savedValue):
            savedValue = bool(savedValue)
        if isinstance(currentValue, dict) and savedValue is None:
            savedValue = {}
        if not _same(savedValue, currentValue):
            differences.append(
                "setting %s was %s, now %s" % (name, _localText(savedValue), _localText(currentValue))
            )
    return len(differences) == 0, differences


# <============================================================================>
# <================================ Random seed ===============================>
# <============================================================================>


def spatialWaveSeed(label=None, settings=None, verbose=True):
    """Apply the random seed setting and record it.

    Port of ``spatialWaveSeed.m``. Called at the start of the fit (once per
    area) and of the forecast. With ``settings.rngSeed`` an integer, the
    toolbox stream is reset with that seed, so the same call on the same
    files gives the same numbers again; with None the stream is left as it is.

    Returns a Struct with ``seed`` (None when no seed was set) and ``state``
    (the state of the generator at this point, as returned by
    ``Generator.bit_generator.state``).
    """
    if not label:
        label = "Spatial wave"
    settings = resolve_fit_settings(settings)
    info = Struct(seed=settings.rngSeed, state=None)
    if info.seed is not None:
        _seed_rng(info.seed)
        if verbose:
            print("%s: random seed %d (setting rngSeed)." % (label, info.seed))
    info.state = get_rng().bit_generator.state
    return info


# <============================================================================>
# <============================ Names and dates ===============================>
# <============================================================================>


def spatialWaveOutputTag(nSubepidemics, smoothing=None, calibrationLength=None):
    """The part of an output file name that identifies the fit.

    Port of ``spatialWaveOutputTag.m``:
    ``'npatchesfixed-<n>-smoothing-<s>-calibrationperiod-<c>-'``.

    ``spatialWaveOutputTag(nSubepidemics, smoothing, calibrationLength)``
    builds it from the three values; ``spatialWaveOutputTag(opts)`` from an
    :class:`~spatialwavepredict.Options` object (MATLAB reads the global
    variables that ``options.m`` sets).

    With this tag in every name, two runs that differ only in the calibration
    window, the smoothing or the number of sub-epidemics do not write the
    same file names.
    """
    if smoothing is None and calibrationLength is None and hasattr(nSubepidemics, "npatches_fixed"):
        opts = nSubepidemics
        nSubepidemics, smoothing, calibrationLength = opts.npatches_fixed, opts.smoothfactor1, opts.calibrationperiod1
    values = (nSubepidemics, smoothing, calibrationLength)
    names = ("npatches_fixed", "smoothfactor1", "calibrationperiod1")
    for value, name in zip(values, names):
        if not (_is_number(value) and math.isfinite(value)):
            raise SpatialWaveError(
                "SpatialWave:OutputTag",
                "%s is not set. Call options.m (or a toolbox entry point) before writing output files." % name,
            )
    return "npatchesfixed-%s-smoothing-%s-calibrationperiod-%s-" % (
        num2str(nSubepidemics), num2str(smoothing), num2str(calibrationLength),
    )  # fmt: skip


def getSpatialWaveVerificationDate(caddate1, DT):
    """Date argument used to load verification data.

    Port of ``getSpatialWaveVerificationDate.m``. ``caddate1``
    (``'mm-dd-yyyy'``) is the date of the final observation used for
    calibration. For daily and weekly series the result is the serial date
    number of the next observation (``caddate1`` plus ``DT`` days); for
    yearly series it is that of ``caddate1`` itself, because
    :func:`getData` selects the year after its date argument.
    """
    if not (isinstance(caddate1, str) and re.match(r"^\d{2}-\d{2}-\d{4}$", caddate1)):
        raise SpatialWaveError(
            "SpatialWave:InvalidCalibrationDate", "caddate1 must be a scalar date in mm-dd-yyyy format."
        )
    if not (_is_number(DT) and math.isfinite(DT) and DT > 0):
        raise SpatialWaveError("SpatialWave:InvalidCalibrationDate", "DT must be a positive finite number.")
    try:
        datenum1 = datenum(caddate1)
    except ValueError:
        raise SpatialWaveError(
            "SpatialWave:InvalidCalibrationDate", "caddate1 must be a valid date in mm-dd-yyyy format."
        ) from None
    if DT != 365:
        datenum1 = datenum1 + int(DT)
    return datenum1
