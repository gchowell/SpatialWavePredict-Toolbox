"""SpatialWavePredict: spatial wave sub-epidemic modeling and forecasting.

Python port of the MATLAB toolbox by Gerardo Chowell
(https://github.com/gchowell/SpatialWavePredict-Toolbox). The functions keep
their MATLAB names and argument order::

    import spatialwavepredict as sw

    sw.Run_SW_subepidemicFramework(52, '05-11-2020')
    sw.plotRankings_SW_subepidemicFramework(52, '05-11-2020')
    sw.plotFit_SW_subepidemicFramework(52, '05-11-2020')
    scores = sw.plotForecast_SW_subepidemicFramework(52, '05-11-2020', 30, 1)[3]

See the README of the ``python`` folder for the differences from MATLAB.
"""

from __future__ import annotations

from .benchmark import benchmark_point_scores
from .aicc import get_nparams, getAICc, spatialWaveAICcAdjustment, spatialWaveErrorStructure
from .doubling import getDoublingTimeCurve
from .errors import SpatialWaveError, SpatialWaveWarning, lastwarn, spatialWaveWarning
from .figures import spatialWavePanelGrid
from .fitting import (
    fitSpatialWaveModel,
    fittingModifiedLogisticFunctionPatchABC,
    fittingModifiedLogisticFunctionPatchMultiple,
    makeSpatialWaveAcceptedFit,
    runSpatialWaveMultiStart,
    shutdown_pool,
    spatialWaveBootstrapRefits,
)
from .forecast import (
    getensemblesubepidemics,
    plotForecast_SW_subepidemicFramework,
    spatialWaveSkippedRefits,
)
from .identifiability import (
    spatialWaveBoundHitFractions,
    spatialWaveIdentifiability,
    spatialWavePII,
    spatialWavePrintPII,
    spatialWaveQuantileMCSE,
    spatialWaveSavedIdentifiability,
    spatialWaveStructuralDiagnostics,
    spatialWaveWritePII,
)
from .io import OutputNames, getData, load_mat, readtable, save_mat, writetable
from .likelihood import getSpatialWaveObjective, spatialWaveNegativeBinomialNLL, spatialWaveObjective
from .make_readme_figures import make_readme_figures
from .model import (
    getsubepidemicsizesFinite,
    modifiedLogisticGrowthPatch,
    simulateSpatialWave,
    spatialWaveActivationEvent,
    spatialWaveForecastExtraPatches,
    spatialWaveIncidence,
    spatialWaveInitialState,
    spatialWaveOdeOptions,
    spatialWavePatchCap,
    spatialWaveSizes,
)
from .noise import AddPoissonError, getMeanVarianceRatio
from .optionsets import (
    GGM,
    GLM,
    GOM,
    GRM,
    LM,
    RICH,
    ForecastOptions,
    example_options,
    Options,
    RtOptions,
    options,
    options_covid19,
    options_fmd,
    options_forecast,
    options_forecast_sw,
    options_mpox,
    options_mpx2,
    options_mpx,
    options_Rt_sw,
    options_SARS,
    options_SARS2003Singapore,
    options_sw,
    options_tutorial,
    options_yearly,
)
from .plotting import (
    plot_SW_illustrate_profiles,
    plot_SW_subepidemic,
    plotFit_SW_subepidemicFramework,
    plotModifiedLogisticGrowthPatchMethods1,
    plotRankings_SW_subepidemicFramework,
    plotReproductionNumber_SW,
    spatialWaveReproductionNumber,
)
from .ranking import (
    assertSpatialWaveFitIdentity,
    finalizeSpatialWaveFits,
    load_rank_file,
    loadSpatialWaveFinalRanking,
    spatialWaveSameCurveModels,
)
from .rolling import spatialWaveRollingForecast, spatialWaveRollingSummary
from .rt import spatialWaveRt
from .runners import Run_SW_subepidemicFramework
from .scores import (
    computeforecastperformance,
    computeQuantiles,
    computeWIS,
    getSpatialWaveAICcWeights,
    spatialWaveBaselineForecast,
    spatialWaveEnsembleWeights,
    spatialWaveForecastScores,
    spatialWaveModelErrorIntervals,
    spatialWaveQuantileScores,
    spatialWaveWeightedQuantile,
)
from .search import (
    getSpatialWaveBounds,
    lhsdesign,
    spatialWaveSearchSpace,
    spatialWaveStartPoints,
    spatialWaveThresholdGrid,
    spatialWaveUnitMap,
)
from .selfcheck import spatialWaveEnsembleCheck, spatialWaveFitDiagnostic, spatialWaveSelfCheck
from .settings import (
    checkSpatialWaveSettings,
    getSpatialWaveVerificationDate,
    options_fit_settings_sw,
    options_fit_settings_sw_example,
    spatialWaveFitRevision,
    spatialWaveFitSeries,
    spatialWaveFitSettings,
    spatialWaveFitSignature,
    spatialWaveOutputTag,
    spatialWaveSeed,
)
from .utils import (
    Struct,
    datenum,
    datestr,
    datevec,
    example_input_dir,
    get_rng,
    movmean,
    num2ordinal,
    quantile,
    rng,
)
from .weekday import spatialWaveWeekdayCurve, spatialWaveWeekdayFactors

from .patch_diagnostic import spatialWavePatchDiagnostic
from .threshold_plot import plotSpatialWaveThresholdSensitivity

__version__ = "2.3.1+sw23"

import types as _types

__all__ = [
    _name
    for _name, _value in list(globals().items())
    if not _name.startswith("_") and not isinstance(_value, _types.ModuleType) and _name != "annotations"
]
