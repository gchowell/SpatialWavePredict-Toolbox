"""Fit settings, options, the checks made before a fit, the fitted series and day-of-week factors."""

import os

import numpy as np
import pytest
from conftest import identifier_of

import spatialwavepredict as sw
from spatialwavepredict import SpatialWaveError, SpatialWaveWarning
from spatialwavepredict.io import from_json, load_mat, save_mat, to_json
from spatialwavepredict.utils import data_file_name, load_matrix

# ---- fit settings -------------------------------------------------------------


def test_built_in_defaults_and_shipped_settings():
    S = sw.spatialWaveFitSettings({})  # the defaults of spatialWaveFitSettings.m
    assert S.logScaleR and S.logScaleK and S.logScaleAlpha and S.countLikelihoodOnRawData
    assert all(S[name] is None for name in ("rLB", "rUB", "pLB", "pUB", "aLB", "aUB", "KLB", "KUB", "qLB", "qUB"))
    assert (S.rUpperBoundFactor, S.fitMaxAttempts, S.polishGradientTol, S.polishBudget, S.agreementTol) == (10, 3, 10, 100, 1e-2)
    assert S.polish and S.continuationStart and not S.useParallel and S.optimOptions == {}
    assert (S.firstThresholdStartFactor, S.thresholdLowPoints, S.bootstrapStarts, S.rngSeed) == (3, 6, 1, 1)
    assert S.baselineWindow is None and S.PIIscale is None and not S.weekdayAdjustment
    assert (S.notIdentifiedRatio, S.weaklyIdentifiedPII, S.tradeoffCorrelation) == (0.5, 1, 0.9)
    assert (S.modelErrorIntervals, S.modelErrorWindow, S.modelErrorMinErrors, S.modelErrorMaxScale) == (False, 3, 10, 20)
    assert S.rBoundsByKernel is True and S.rRateBounds == (1e-3, 10)
    assert S.legacyBounds is False and len(S) == 50
    assert S.adaptiveMultiStart and S.enhancedStarts == 60
    assert S.adaptiveThreshold and not S.plotThresholdSensitivity and S.checkPatchLimit
    assert (S.refineMaxMinima, S.refineMaxRounds, S.refineAICcTol, S.refineOnsetTol) == (3, 10, .01, .1)
    # with nothing passed, the settings of options_fit_settings_sw apply, as the shipped MATLAB file does
    shipped = sw.spatialWaveFitSettings()
    assert shipped.modelErrorIntervals and not shipped.weekdayAdjustment and not shipped.useParallel
    assert sw.options_fit_settings_sw() == dict(useParallel=False, weekdayAdjustment=False, modelErrorIntervals=True,
                                                plotThresholdSensitivity=True)
    assert sw.options_fit_settings_sw_example() == {}
    assert sw.spatialWaveFitRevision() == "SW-23"


def test_overrides_from_a_dict_or_a_function():
    S = sw.spatialWaveFitSettings(dict(KUB=5e6, useParallel=1, rngSeed=None, optimOptions=dict(FunctionTolerance=1e-8)))
    assert S.KUB == 5e6 and S.useParallel is True and S.rngSeed is None and S.optimOptions["FunctionTolerance"] == 1e-8
    assert not S.modelErrorIntervals  # a dict replaces the shipped settings

    def mine():
        return dict(bootstrapStarts=3, PIIscale=[1, 0, np.nan, 1, 0, np.nan, np.nan])

    assert sw.spatialWaveFitSettings(mine).bootstrapStarts == 3
    again = sw.spatialWaveFitSettings(S)  # a settings Struct is accepted as it is
    assert again == S


@pytest.mark.parametrize(
    "override",
    [dict(nosuchsetting=1), dict(logScaleR=2), dict(polishBudget=0), dict(rUpperBoundFactor=-1), dict(fitMaxAttempts=0),
     dict(bootstrapStarts=1.5), dict(thresholdLowPoints=-1), dict(KUB=[2e6, 5e6]), dict(rLB=np.inf), dict(rngSeed=-3),
     dict(rngSeed=2**32), dict(notIdentifiedRatio=0), dict(modelErrorIntervals=3), dict(modelErrorWindow=-1),
     dict(modelErrorMinErrors=0), dict(modelErrorMaxScale=0.5), dict(weaklyIdentifiedPII=0), dict(tradeoffCorrelation=1.5),
     dict(PIIscale=[1, 0, 1]), dict(PIIscale=[1, 0, 2, 0, 0, 0, 0]), dict(weekdayAdjustment="yes"), dict(baselineWindow=0),
     dict(firstThresholdStartFactor=0.5), dict(optimOptions=5)],
)  # fmt: skip
def test_invalid_fit_settings_are_refused(override):
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveFitSettings(override)
    assert identifier_of(e) == "SpatialWave:FitSettings"
    with pytest.raises(SpatialWaveError):
        sw.spatialWaveFitSettings(lambda: 5)


def test_fit_signature_compares_only_what_shapes_a_fit():
    saved = dict(fitRevision="SW-23", fitSettings=dict(sw.spatialWaveFitSettings()))
    assert sw.spatialWaveFitSignature(saved) == (True, [])
    assert not sw.spatialWaveFitSignature(dict(saved, fitRevision="SW-18"))[0]
    assert not sw.spatialWaveFitSignature(saved, dict(legacyBounds=True))[0]
    old = dict(saved["fitSettings"])
    del old["legacyBounds"]
    assert not sw.spatialWaveFitSignature(dict(saved, fitSettings=old))[0]
    # settings of reports, scores and the pool do not make a fit out of date
    for change in (dict(useParallel=True), dict(baselineWindow=14), dict(notIdentifiedRatio=0.8),
                   dict(modelErrorIntervals=False), dict(PIIscale=[1, 1, 1, 1, 1, 1, 1]), dict(tradeoffCorrelation=0.5)):  # fmt: skip
        assert sw.spatialWaveFitSignature(saved, dict(sw.options_fit_settings_sw(), **change))[0]
    same, why = sw.spatialWaveFitSignature(saved, dict(thresholdLowPoints=0, KUB=5e6))
    assert not same and why == ["setting KUB was zeros(0,0), now 5000000", "setting thresholdLowPoints was 6, now 0"]
    # a fit of an earlier fit revision holds the earlier AICc and is out of date
    same, why = sw.spatialWaveFitSignature(dict(saved, fitRevision="SW-2"))
    assert not same and why == ["fit revision SW-2, now SW-23"]
    same, why = sw.spatialWaveFitSignature(dict(M=300))
    assert not same and "does not record its revision" in why[0]
    assert not sw.spatialWaveFitSignature(None)[0]
    # a fit saved before the day-of-week setting existed counts as made without it
    older = dict(saved["fitSettings"])
    del older["weekdayAdjustment"]
    assert sw.spatialWaveFitSignature(dict(fitRevision="SW-23", fitSettings=older))[0]
    same, why = sw.spatialWaveFitSignature(dict(fitRevision="SW-23", fitSettings=older), dict(weekdayAdjustment=True))
    assert not same and why == ["setting weekdayAdjustment was false, now true"]


def test_fit_settings_survive_storage_in_a_mat_file(tmp_path):
    settings = sw.spatialWaveFitSettings(dict(KUB=5e6, rngSeed=None, optimOptions=dict(FunctionTolerance=1e-8),
                                              PIIscale=[1, 0, np.nan, 1, 0, np.nan, np.nan]))  # fmt: skip
    path = str(tmp_path / "s.mat")
    save_mat(path, dict(fitSettings=dict(settings), fitSettingsJSON=to_json(dict(settings)), fitRevision="SW-23"))
    raw = load_mat(path)
    exact = from_json(raw.fitSettingsJSON)
    assert sw.spatialWaveFitSignature(dict(fitRevision=raw.fitRevision, fitSettings=exact), settings) == (True, [])
    # the struct MATLAB reads holds the same settings
    assert sw.spatialWaveFitSignature(dict(fitRevision=raw.fitRevision, fitSettings=raw.fitSettings), settings)[0]
    assert not sw.spatialWaveFitSignature(dict(fitRevision=raw.fitRevision, fitSettings=raw.fitSettings), {})[0]


def test_seed_makes_the_stream_repeat(capsys):
    info = sw.spatialWaveSeed("Fit of area 3")
    assert "Fit of area 3: random seed 1 (setting rngSeed)." in capsys.readouterr().out
    a = sw.get_rng().random(3)
    assert info.seed == 1 and info.state is not None
    sw.spatialWaveSeed(verbose=False)
    assert np.array_equal(sw.get_rng().random(3), a)
    info = sw.spatialWaveSeed(None, dict(rngSeed=None), verbose=True)  # the stream is left alone
    assert info.seed is None and not np.array_equal(sw.get_rng().random(3), a) and capsys.readouterr().out == ""


# ---- options ------------------------------------------------------------------


def test_quick_start_options():
    o = sw.options()
    assert (o.cumulative1, o.outbreakx, o.caddate1, o.cadregion, o.caddisease, o.datatype) == (
        1, 52, "05-11-2020", "USA", "coronavirus", "cases")  # fmt: skip
    assert (o.DT, o.datevecfirst1, o.datevecend1) == (1, [2020, 2, 27], [2021, 5, 31])
    assert (o.smoothfactor1, o.calibrationperiod1, o.method1, o.dist1) == (7, 90, 0, 2)
    assert (o.numstartpoints, o.B, o.npatches_fixed, o.topmodelsx, o.flag1, o.onset_fixed) == (20, 300, 12, 4, 1, 0)
    assert o.typedecline2 == [1, 2] and o.cadtemporal == "daily"
    f = sw.options_forecast()
    assert (f.getperformance, f.deletetempfiles, f.forecastingperiod, f.weight_type1) == (1, 0, 30, 1)
    r = sw.options_Rt_sw()
    assert (r.type_GId1, r.mean_GI1, r.var_GI1, r.minGIcoverage) == (1, 11.7, 3.7, 0.99)


def test_rules_of_options_m():
    o = sw.options()
    assert [o.replace(method1=m).dist1 for m in (1, 3, 4, 5, 6)] == [1, 3, 4, 5, 6]
    assert o.replace(method1=6, dist1=1).dist1 == 1
    assert o.replace(method1=6, dist1=6).dist1 == 6
    assert o.replace(method1=0, dist1=2).dist1 == 2 and o.replace(method1=2, dist1=1).dist1 == 1  # as given
    assert o.replace(npatches_fixed=1).topmodelsx == 1
    assert o.replace(typedecline2=2).typedecline2 == [2] and o.replace(typedecline2=(1, 2)).typedecline2 == [1, 2]
    assert o.replace(B=10).B == 10 and o.B == 300  # a changed copy
    assert sw.options_forecast().replace(forecastingperiod=7).forecastingperiod == 7
    assert sw.options_Rt_sw().replace(mean_GI1=5).mean_GI1 == 5
    assert (sw.GGM, sw.GLM, sw.GRM, sw.LM, sw.RICH, sw.GOM) == (0, 1, 2, 3, 4, 5)


PRESETS = ["options", "options_covid19", "options_sw", "options_tutorial", "options_SARS", "options_fmd", "options_mpx",
           "options_mpox", "options_mpx2", "options_yearly"]  # fmt: skip


@pytest.mark.parametrize("name", PRESETS)
def test_every_preset_passes_the_checks_and_finds_its_data(name, input_dir):
    o = getattr(sw, name)()
    sw.checkSpatialWaveSettings(o)
    for datestring in (o.caddate1, sw.datestr(sw.datenum(o.datevecend1))):
        filename = data_file_name(o.cumulative1, o.cadtemporal, o.caddisease, o.datatype, o.cadregion, datestring)
        data = load_matrix(os.path.join(input_dir, filename))
        assert data.shape[1] >= o.outbreakx and data.shape[0] >= 8


def test_presets_as_in_the_matlab_files(input_dir):
    assert sw.options_covid19() == sw.options_sw() == sw.options_tutorial()
    c = sw.options_covid19()
    assert (c.numstartpoints, c.npatches_fixed, c.typedecline2) == (10, 3, [2])
    assert sw.options_fmd().cadregion == "England" and sw.options_mpx().DT == 7 and sw.options_yearly().DT == 365
    assert sw.options_forecast_sw().weight_type1 == -1
    assert sw.options_mpx2() == sw.options_mpox()
    # Both names select the dated Singapore SARS snapshot.
    o = sw.options_SARS2003Singapore()
    name = data_file_name(o.cumulative1, o.cadtemporal, o.caddisease, o.datatype, o.cadregion, o.caddate1)
    assert name == "daily-SARS-cases-Singapore-04-21-2003.txt" and os.path.isfile(os.path.join(input_dir, name))


# ---- check of the settings ------------------------------------------------------


def test_check_settings_lists_every_problem():
    bad = sw.options().replace(method1=9, flag1=7, npatches_fixed=0, B=0).as_dict()
    bad.update(typedecline2=[1, 3], DT=2, outbreakx=[0, 2])
    with pytest.raises(SpatialWaveError) as e:
        sw.checkSpatialWaveSettings(bad)
    assert identifier_of(e) == "SpatialWave:InvalidSettings"
    message = e.value.message
    assert message.startswith("The settings cannot run:\n  - ") and message.count("\n  - ") == 7
    for text in ("method1 must be", "flag1 must be ONE integer", "typedecline2 must be", "npatches_fixed must be",
                 "B (bootstrap realizations)", "DT must be", "outbreakx must hold"):  # fmt: skip
        assert text in message


@pytest.mark.parametrize(
    "change, text",
    [(dict(dist1=9), "dist1 must be an integer from 0 to 6."), (dict(flag1=[1, 1]), "a vector is not supported"),
     (dict(typedecline2=[1, 1]), "typedecline2 must be"), (dict(typedecline2=[]), "typedecline2 must be"),
     (dict(onset_fixed=2), "onset_fixed must be 0 or 1."), (dict(smoothfactor1=0), "smoothfactor1 must be"),
     (dict(smoothfactor1=2.5), "smoothfactor1 must be"), (dict(calibrationperiod1=0), "calibrationperiod1 must be"),
     (dict(numstartpoints=-1), "numstartpoints must be"), (dict(topmodelsx=0), "topmodelsx must be"),
     (dict(cumulative1=3), "cumulative1 must be 0 or 1."), (dict(outbreakx=2.5), "outbreakx must hold")],
)  # fmt: skip
def test_check_settings_single_problems(change, text):
    S = sw.options().as_dict()
    S.update(change)
    with pytest.raises(SpatialWaveError) as e:
        sw.checkSpatialWaveSettings(S)
    assert text in e.value.message and e.value.message.count("\n  - ") == 1


def test_check_settings_accepts_valid_combinations_and_warns_about_a_ggm_wave():
    for change in (dict(method1=1), dict(method1=2, dist1=1), dict(method1=5), dict(method1=6), dict(onset_fixed=1),
                   dict(typedecline2=[2]), dict(numstartpoints=0), dict(outbreakx=[1, 2, 52]), dict(DT=365)):  # fmt: skip
        sw.checkSpatialWaveSettings(sw.options().replace(**change))
    with pytest.warns(SpatialWaveWarning, match="GGMWave"):
        sw.checkSpatialWaveSettings(sw.options().replace(flag1=0))


# ---- fitted series ------------------------------------------------------------------

SERIES = np.array([3.0, 5, 4, 8, 7, 9, 12, 10, 14, 13])


def test_count_likelihoods_are_fitted_to_the_raw_counts():
    for method1 in (1, 3, 4, 5):
        ydata, info = sw.spatialWaveFitSeries(SERIES, 7, method1)
        assert np.array_equal(ydata, SERIES) and info.usedRawData and info.smoothingSpan == 1
        assert not info.smoothedCountLikelihood
    ydata, info = sw.spatialWaveFitSeries(SERIES, 7, 3, dict(countLikelihoodOnRawData=False))
    assert np.allclose(ydata, sw.movmean(SERIES, 7)) and info.smoothedCountLikelihood and not info.usedRawData


def test_least_squares_is_fitted_to_the_moving_average():
    for method1 in (0, 2, 6):
        ydata, info = sw.spatialWaveFitSeries(SERIES, 3, method1)
        assert np.allclose(ydata, sw.movmean(SERIES, 3)) and info.smoothingSpan == 3 and not info.usedRawData
    ydata, info = sw.spatialWaveFitSeries(SERIES, 1, 0)
    assert np.array_equal(ydata, SERIES) and info.usedRawData
    assert np.array_equal(sw.spatialWaveFitSeries(SERIES, None, 0)[0], SERIES)


def test_fit_series_errors_and_warning():
    for args, identifier in (
        (([], 1, 0), "SpatialWave:InvalidData"),
        (([1.0, np.inf], 1, 0), "SpatialWave:InvalidData"),
        ((SERIES, 1, 7), "SpatialWave:InvalidMethod"),
        ((SERIES, 0.5, 0), "SpatialWave:InvalidSmoothing"),
        ((-SERIES, 1, 1), "SpatialWave:NegativeCounts"),
    ):
        with pytest.raises(SpatialWaveError) as e:
            sw.spatialWaveFitSeries(*args)
        assert identifier_of(e) == identifier
    with pytest.warns(SpatialWaveWarning, match="NonIntegerCounts"):
        _, info = sw.spatialWaveFitSeries(SERIES + 0.5, 1, 3)
    assert info.nNonInteger == 10
    assert sw.lastwarn()[1] == "SpatialWave:NonIntegerCounts"  # the last warning is remembered
    sw.lastwarn("")
    assert sw.lastwarn() == ("", "")


# ---- day-of-week factors ----------------------------------------------------------

CYCLE = np.array([1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7])
ON = dict(weekdayAdjustment=True)


def test_weekday_factors_of_an_exact_weekly_cycle():
    wd = sw.spatialWaveWeekdayFactors(100 * np.tile(CYCLE, 4), ON)
    assert wd.applied and wd.reason == "" and np.allclose(wd.byPosition, CYCLE, atol=1e-12)
    assert np.mean(wd.byPosition) == pytest.approx(1) and wd.nRatios.tolist() == [3, 3, 3, 4, 3, 3, 3]
    curve = sw.spatialWaveWeekdayCurve(wd, 16)
    assert np.array_equal(curve, CYCLE[np.arange(16) % 7])  # the factors repeat beyond the calibration period
    assert sw.spatialWaveWeekdayCurve(wd, 0).size == 0
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveWeekdayCurve(wd, 2.5)
    assert identifier_of(e) == "SpatialWave:Weekday"


def test_weekday_factors_are_robust_and_scale_free():
    trend = np.exp(0.03 * np.arange(42))
    y = 50 * trend * np.tile(CYCLE, 6)
    wd = sw.spatialWaveWeekdayFactors(y, ON)
    assert np.max(np.abs(wd.byPosition - CYCLE)) < 0.02  # a smooth trend barely moves them
    holiday = 100 * np.tile(CYCLE, 6)
    holiday[17] = 5  # one day far too low: the median ignores it
    assert np.max(np.abs(sw.spatialWaveWeekdayFactors(holiday, ON).byPosition - CYCLE)) < 0.02
    assert np.allclose(sw.spatialWaveWeekdayFactors(7 * y, ON).byPosition, wd.byPosition)
    # a day of the week without reports: its factor is 0.05 before the factors are divided by their mean
    silent = 100 * np.tile([1.0, 1, 1, 1, 1, 1, 0], 5)
    f = sw.spatialWaveWeekdayFactors(silent, ON).byPosition
    assert f[6] == pytest.approx(0.05 / np.mean(np.append(np.full(6, 7 / 6), 0.05))) and np.mean(f) == pytest.approx(1)


def test_weekday_factors_are_estimated_only_when_they_can_be():
    y = 100 * np.tile(CYCLE, 4)
    for settings in (None, {}, dict(weekdayAdjustment=False), dict(weekdayAdjustment=np.array([[0]]))):
        off = sw.spatialWaveWeekdayFactors(y, settings)
        assert not off.applied and np.all(off.byPosition == 1) and off.reason == "weekdayAdjustment is not switched on"
        assert sw.spatialWaveWeekdayCurve(off, 10) is None
    assert sw.spatialWaveWeekdayFactors(y, dict(weekdayAdjustment=np.array([[1]]))).applied  # as read from a MAT file
    with pytest.warns(SpatialWaveWarning, match="WeekdayNotEstimated"):
        short = sw.spatialWaveWeekdayFactors(y[:20], ON)
    assert not short.applied and "20 observations; 21 are needed" in short.reason
    with pytest.warns(SpatialWaveWarning, match="WeekdayNotEstimated"):
        zeros = sw.spatialWaveWeekdayFactors(np.concatenate([np.zeros(20), y[:8]]), ON)
    assert not zeros.applied and "fewer than 2 usable weeks" in zeros.reason
    # the adjustment needs the series as reported, not a moving average
    _, smoothed = sw.spatialWaveFitSeries(y, 7, 0)
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveWeekdayFactors(y, ON, smoothed)
    assert identifier_of(e) == "SpatialWave:WeekdayWithSmoothing"
    assert sw.spatialWaveWeekdayFactors(y, ON, sw.spatialWaveFitSeries(y, 1, 0)[1]).applied
    with pytest.raises(SpatialWaveError) as e:
        sw.spatialWaveWeekdayFactors([1.0, np.nan] * 12, ON)
    assert identifier_of(e) == "SpatialWave:Weekday"


def test_empirical_dispersion_by_rank():
    from spatialwavepredict.noise import _bootstrap_dispersion

    settings = sw.spatialWaveFitSettings
    assert settings({}).dispersionMethod == "pearson"
    assert settings(dict(dispersionMethod="legacy")).dispersionMethod == "legacy"
    with pytest.raises(SpatialWaveError, match="dispersionMethod"):
        settings(dict(dispersionMethod="typo"))
    y, mu = [8, 1, 4, 8, 10], [8, .1, 1, 4, 10]
    first = _bootstrap_dispersion(y, mu, 1, "pearson")
    assert first.nUsed == 3 and first.dof == 2 and first.excludedSmallMean == 1
    assert first.phi == first.factor1 == 6.5 and not first.poissonFallback
    second = _bootstrap_dispersion(y, y, 1, "pearson")
    assert second.poissonFallback and second.factor1 == 1 and second.phi == 0
    short = _bootstrap_dispersion(y, mu, 3, "pearson")
    assert short.poissonFallback and short.factor1 == 1 and np.isnan(short.phi)
    legacy = _bootstrap_dispersion(np.arange(1, 9), np.arange(1, 9), 0, "legacy")
    assert legacy.factor1 == pytest.approx(7 / 6)


@pytest.mark.parametrize("name,rows,horizon,method,noise", [
    ("usa", 75, 30, 0, 2), ("usa6", 75, 30, 0, 2), ("tutorial", 75, 30, 0, 2), ("sars", 56, 14, 1, 1),
    ("fmd", 58, 14, 4, 4), ("mpox", 28, 4, 0, 2), ("mpx", 29, 4, 0, 2),
    ("yearly", 28, 4, 0, 2),
])
def test_example_observed_horizons(input_dir, name, rows, horizon, method, noise):
    from spatialwavepredict.io import load_area_series, snapshot_rows

    o, f, overrides = sw.example_options(name)
    s = sw.spatialWaveFitSettings(overrides)
    assert (o.method1, o.dist1, o.B, f.forecastingperiod, f.getperformance) == (method, noise, 300, horizon, 1)
    assert s.plotThresholdSensitivity and s.adaptiveThreshold and s.adaptiveMultiStart and s.checkPatchLimit
    assert s.modelErrorIntervals and s.countLikelihoodOnRawData and s.dispersionMethod == "pearson"
    assert not s.weekdayAdjustment and s.rngSeed == 1
    assert o.calibrationperiod1 >= rows
    base = (o.cumulative1, o.cadtemporal, o.caddisease, o.datatype, o.cadregion)
    y, _ = load_area_series(data_file_name(*base, o.caddate1), o.outbreakx, o.cumulative1, input_dir)
    stamp = sw.datestr(sw.datenum(o.datevecend1))
    truth, _ = load_area_series(data_file_name(*base, stamp), o.outbreakx, o.cumulative1, input_dir)
    assert snapshot_rows(o.datevecfirst1, o.DT, o.caddate1, len(y)) == rows
    snapshot_rows(o.datevecfirst1, o.DT, stamp, len(truth), publication=True)
    np.testing.assert_array_equal(y, truth[:rows])
    assert len(truth) >= rows + horizon
    assert np.isfinite(truth[:rows + horizon]).all()
    assert np.all(truth[:rows + horizon] >= 0)
    if name == "usa":
        assert sw.example_options("usa6")[0] == o.replace(npatches_fixed=6)
        baseline = np.mean(y[-7:])
        assert round(baseline, 2) == 23802.14
        assert round(np.mean(np.abs(truth[rows:rows+horizon] - baseline)), 2) == 2956.69
