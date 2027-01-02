"""Options of a run: data set, estimation method, growth model, forecast, Rt.

MATLAB keeps these in ``options.m`` (14 outputs and six global variables),
``options_forecast.m`` and ``options_Rt_sw.m``; an earlier configuration is
used by copying a file of ``option_presets/`` over ``options.m``. In Python
each of them is a function that returns an object, and the object is passed
to the drivers::

    import spatialwavepredict as sw
    sw.Run_SW_subepidemicFramework(52, '05-11-2020')                    # quick start: sw.options
    sw.Run_SW_subepidemicFramework(options=sw.options_SARS)             # a preset
    sw.Run_SW_subepidemicFramework(options=sw.options().replace(B=100)) # a changed copy

The rules of ``options.m`` are applied whenever an object is made or changed:
``dist1`` follows ``method1`` for the methods that leave no choice (1, 3, 4,
and 5). Method 6 defaults to Laplace draws and accepts Poisson draws.
``topmodelsx`` is 1 when ``npatches_fixed`` is 1.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

GGM = 0  # Generalized Growth Model
GLM = 1  # Generalized Logistic Model
GRM = 2  # Generalized Richards Model
LM = 3  # Logistic Model
RICH = 4  # Richards Model
GOM = 5  # Gompertz Model


@dataclass
class Options:
    """The settings of ``options.m``.

    Data
      ``cumulative1``  1 if the input file stores cumulative counts, 0 if incidence
      ``outbreakx``    column of the area or group in the input file (from 1);
                       a list fits several areas in turn
      ``caddate1``     date stamp of the data file, ``'mm-dd-yyyy'``
      ``cadregion``, ``caddisease``, ``datatype``  tags of the file name
      ``DT``           time step: 1 daily, 7 weekly, 365 yearly
      ``datevecfirst1``  date of the first data point ``[yyyy, mm, dd]``
      ``datevecend1``    date of the most recent data file ``[yyyy, mm, dd]``
                         (the file the forecasts are scored against)
    Adjustments
      ``smoothfactor1``       span of the moving average (1 = no smoothing)
      ``calibrationperiod1``  number of most recent points used for calibration
    Estimation
      ``method1``  0 least squares, 1 Poisson likelihood, 2 Pearson
                   chi-squared, 3/4/5 negative binomial likelihoods (variance
                   mean+alpha*mean, mean+alpha*mean^2, mean+alpha*mean^d),
                   6 least absolute deviations
      ``dist1``    error structure of the bootstrap data and the forecast
                   noise: 0 normal, 1 Poisson, 2 negative binomial with
                   VAR = factor*mean, 3/4/5 as the methods, 6 Laplace. Set
                   automatically for methods 1, 3, 4 and 5. Method 6 uses
                   Laplace draws unless dist1=1 requests Poisson.
      ``numstartpoints``  start points of the multi-start search
      ``B``               bootstrap realizations
    Model
      ``npatches_fixed``  number of sub-epidemics of the wave candidates
      ``topmodelsx``      number of top-ranked models kept
      ``flag1``           growth model of every sub-epidemic: 0 GGM, 1 GLM,
                          2 GRM, 3 logistic, 4 Richards, 5 Gompertz
      ``onset_fixed``     1 = all sub-epidemics start together, 0 = each starts
                          when the one before reaches the threshold C_thr
      ``typedecline2``    decline of the sub-epidemic sizes along the wave:
                          ``[1]`` exponential, ``[2]`` power law, ``[1, 2]`` both
    """

    cumulative1: int = 1
    outbreakx: object = 52
    caddate1: str = "05-11-2020"
    cadregion: str = "USA"
    caddisease: str = "coronavirus"
    datatype: str = "cases"
    DT: int = 1
    datevecfirst1: list = field(default_factory=lambda: [2020, 2, 27])
    datevecend1: list = field(default_factory=lambda: [2021, 5, 31])
    smoothfactor1: int = 7
    calibrationperiod1: int = 90
    method1: int = 0
    dist1: int = 2
    numstartpoints: int = 20
    B: int = 300
    npatches_fixed: int = 12
    topmodelsx: int = 4
    flag1: int = GLM
    onset_fixed: int = 0
    typedecline2: list = field(default_factory=lambda: [1, 2])

    def __post_init__(self):
        self._apply_rules()

    def _apply_rules(self):
        # Methods 0 and 2 retain the requested distribution for validation
        # by the driver. Resolve all other choices with the same rule it uses.
        if self.method1 in (1, 3, 4, 5, 6) and not isinstance(self.method1, bool):
            from .aicc import spatialWaveErrorStructure

            self.dist1 = spatialWaveErrorStructure(self.method1, self.dist1)
        # Adjust number of top models if a single subepidemic is used
        if self.npatches_fixed == 1:
            self.topmodelsx = 1
        self.datevecfirst1 = list(self.datevecfirst1)
        self.datevecend1 = list(self.datevecend1)
        if isinstance(self.typedecline2, (int, float)) and not isinstance(self.typedecline2, bool):
            self.typedecline2 = [self.typedecline2]
        elif not isinstance(self.typedecline2, str):
            try:
                self.typedecline2 = list(self.typedecline2)
            except TypeError:
                pass  # reported by checkSpatialWaveSettings
        for name in ("caddate1", "cadregion", "caddisease", "datatype"):
            value = getattr(self, name)
            if isinstance(value, str):
                setattr(self, name, value.strip())  # strcat drops trailing blanks

    def replace(self, **changes):
        """A copy with some settings changed; the rules of ``options.m`` are applied again."""
        return dataclasses.replace(self, **changes)

    def as_dict(self):
        return dataclasses.asdict(self)

    @property
    def cadtemporal(self):
        return {1: "daily", 7: "weekly", 365: "yearly"}.get(self.DT)


@dataclass
class ForecastOptions:
    """The settings of ``options_forecast.m``.

    ``getperformance``     1 = score the forecast against later data, 0 = skip
    ``deletetempfiles``    1 = delete the temporary ``Forecast-*.mat`` files
    ``forecastingperiod``  forecast horizon (time units ahead)
    ``weight_type1``       ensemble weights: -1 equal, 1 exponential score weights (Akaike for likelihood fits)
                           (0 is the same, with a warning), 2 inverse WIS of
                           the calibration period, 3 softmax calibration WIS
    """

    getperformance: int = 1
    deletetempfiles: int = 0
    forecastingperiod: int = 30
    weight_type1: int | str = 1

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)

    def as_dict(self):
        return dataclasses.asdict(self)


@dataclass
class RtOptions:
    """The settings of ``options_Rt_sw.m``.

    ``type_GId1``      generation-interval distribution: 1 gamma, 2 exponential, 3 delta
    ``mean_GI1``       mean of the generation interval, in the time unit of
                       the data (days for daily data, WEEKS for weekly data)
    ``var_GI1``        its variance, in that unit squared (gamma only)
    ``minGIcoverage``  Rt is blank (NaN) until the curve covers this share of
                       the generation-interval distribution (0 = no blanking)

    SET THESE FOR YOUR PATHOGEN: Rt depends directly on them.
    """

    type_GId1: int = 1
    mean_GI1: float = 11.7
    var_GI1: float = 3.7
    minGIcoverage: float = 0.99

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)

    def as_dict(self):
        return dataclasses.asdict(self)


def resolve_options(options_=None, default=None):
    """The options object for an ``options`` argument: None (the default
    function), a function returning an object, or the object itself."""
    if options_ is None:
        options_ = default
    if callable(options_):
        options_ = options_()
    return options_


# <============================================================================>
# <============================= options.m (quick start) ======================>
# <============================================================================>


def options():
    """``options.m``: U.S. daily COVID-19 cases to 05-11-2020 (column 52).

    Least squares with Pearson-scaled count draws (method1 = 0, dist1 = 2), generalized
    logistic sub-epidemics, waves of up to 12 sub-epidemics with exponential and
    power-law decline of their sizes, 7-day moving average, calibration
    period 90, 20 start points, 4 top models, B = 300. The settings of the
    README figures.
    """
    return Options()


def options_forecast():
    """``options_forecast.m``: horizon 30, scored, exponential ranking-score weights."""
    return ForecastOptions()


def options_Rt_sw():
    """``options_Rt_sw.m``: gamma generation interval, mean 11.7, variance 3.7, coverage 0.99."""
    return RtOptions()


# <============================================================================>
# <============================== option_presets/ =============================>
# <============================================================================>
# Bundled examples. example_options pairs each with its forecast horizon.


def options_covid19():
    """``option_presets/options_covid19.m``: the quick-start data with 3 sub-epidemics, power-law decline, 10 start points."""
    return Options(numstartpoints=10, npatches_fixed=3, typedecline2=[2])


def options_sw():
    """``option_presets/options_sw.m``: the same settings as :func:`options_covid19`."""
    return options_covid19()


def options_tutorial():
    """``option_presets/options_tutorial.m``: the same settings as :func:`options_covid19`."""
    return options_covid19()


def options_SARS():
    """``option_presets/options_SARS.m``: SARS cases, Singapore 2003 (daily incidence)."""
    return Options(
        cumulative1=0, outbreakx=1, caddate1="04-21-2003", cadregion="Singapore", caddisease="SARS",
        datatype="cases", DT=1, datevecfirst1=[2003, 2, 25], datevecend1=[2003, 5, 5], smoothfactor1=1,
        calibrationperiod1=56, method1=1, dist1=1, numstartpoints=20, B=300, npatches_fixed=2, topmodelsx=2,
        flag1=GLM, onset_fixed=0, typedecline2=[2],
    )  # fmt: skip


def options_SARS2003Singapore():
    """Alias for the dated Singapore SARS example."""
    return options_SARS()



def options_fmd():
    """``option_presets/options_fmd.m``: foot-and-mouth disease, England 2001 (daily, cumulative file)."""
    return Options(
        cumulative1=1, outbreakx=1, caddate1="04-18-2001", cadregion="England", caddisease="FMD", datatype="cases",
        DT=1, datevecfirst1=[2001, 2, 20], datevecend1=[2001, 6, 20], smoothfactor1=1, calibrationperiod1=58,
        method1=4, dist1=4, numstartpoints=10, B=300, npatches_fixed=4, topmodelsx=4, flag1=GLM, onset_fixed=0,
        typedecline2=[2],
    )  # fmt: skip


def options_mpx():
    """``option_presets/options_mpx.m``: mpox cases, USA 2022 (weekly, column 7)."""
    return Options(
        cumulative1=1, outbreakx=7, caddate1="11-10-2022", cadregion="USA", caddisease="monkeypox",
        datatype="cases", DT=7, datevecfirst1=[2022, 4, 28], datevecend1=[2023, 1, 26], smoothfactor1=1,
        calibrationperiod1=29, method1=0, dist1=2, numstartpoints=10, B=300, npatches_fixed=3, topmodelsx=2,
        flag1=GLM, onset_fixed=0, typedecline2=[1, 2],
    )  # fmt: skip


def options_mpox():
    """Weekly U.S. mpox counts, column 1, on the grid beginning May 10, 2022."""
    return Options(
        cumulative1=1, outbreakx=1, caddate1="11-15-2022", cadregion="USA", caddisease="monkeypox",
        datatype="cases", DT=7, datevecfirst1=[2022, 5, 10], datevecend1=[2023, 6, 13], smoothfactor1=1,
        calibrationperiod1=28, method1=0, dist1=2, numstartpoints=10, B=300, npatches_fixed=4, topmodelsx=2,
        flag1=GLM, onset_fixed=0, typedecline2=[1, 2],
    )  # fmt: skip


def options_mpx2():
    """``option_presets/options_mpx2.m``: the same settings as :func:`options_mpox`."""
    return options_mpox()


def options_yearly():
    """``option_presets/options_yearly.m``: the mpox series relabeled as yearly (placeholder dates)."""
    return Options(
        cumulative1=1, outbreakx=1, caddate1="07-20-2049", cadregion="USA", caddisease="monkeypox",
        datatype="cases", DT=365, datevecfirst1=[2022, 7, 20], datevecend1=[2079, 7, 20], smoothfactor1=1,
        calibrationperiod1=28, method1=0, dist1=2, numstartpoints=10, B=300, npatches_fixed=3, topmodelsx=4,
        flag1=GLM, onset_fixed=0, typedecline2=[2],
    )  # fmt: skip


def options_forecast_sw():
    """``option_presets/options_forecast_sw.m``: horizon 30, scored, equal weights."""
    return ForecastOptions(getperformance=1, deletetempfiles=0, forecastingperiod=30, weight_type1=-1)


def example_options(name="usa"):
    """Return matched fit, forecast and advanced settings for a bundled example.

    Use the same settings in the fit and every report. Forecast horizons count
    observations, including for the weekly and synthetic annual examples.
    """
    from .settings import options_fit_settings_sw

    presets = {
        "usa": (options, 30), "usa6": (lambda: options().replace(npatches_fixed=6), 30),
        "tutorial": (options_tutorial, 30),
        "sars": (options_SARS, 14), "fmd": (options_fmd, 14),
        "mpox": (options_mpox, 4), "mpx": (options_mpx, 4), "yearly": (options_yearly, 4),
    }
    if name not in presets:
        raise ValueError("Expected one of " + ", ".join(presets))
    preset, horizon = presets[name]
    return preset(), options_forecast().replace(forecastingperiod=horizon), options_fit_settings_sw()
