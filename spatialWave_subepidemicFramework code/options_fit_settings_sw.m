function U = options_fit_settings_sw()
U = struct();
U.useParallel = true;
U.weekdayAdjustment = false;
U.modelErrorIntervals = true;
U.adaptiveMultiStart = true;
U.enhancedStarts = 60;
U.adaptiveThreshold = true;
U.plotThresholdSensitivity = false;
U.checkPatchLimit = true;
end
