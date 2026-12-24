function U = options_fit_settings_sw()
U = struct();
U.useParallel = true;
U.weekdayAdjustment = false;
U.modelErrorIntervals = true;
U.adaptiveThreshold = false;
U.plotThresholdSensitivity = false;
U.checkPatchLimit = true;
end
