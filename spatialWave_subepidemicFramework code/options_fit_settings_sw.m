function U = options_fit_settings_sw()
% Shipped examples. The remaining optimizer and reporting defaults are
% defined in spatialWaveFitSettings. Use false to force a serial run.
U = struct();
U.useParallel = ~exist('OCTAVE_VERSION','builtin') && ...
    ~isempty(ver('parallel')) && license('test','Distrib_Computing_Toolbox');
U.rngSeed = 1;

% Search both the initial grid and the neighborhoods of local optima.
U.adaptiveMultiStart = true;
U.enhancedStarts = 60;
U.adaptiveThreshold = true;
U.checkPatchLimit = true;
U.plotThresholdSensitivity = true;  % when an adaptive profile is available

% Keep the fitted series and the simulated observation noise distinct.
U.countLikelihoodOnRawData = true;  % methods 1, 3, 4 and 5
U.dispersionMethod = 'pearson';     % method 0 with dist1 = 2
U.weekdayAdjustment = false;        % enable only for unsmoothed daily data
U.modelErrorIntervals = true;       % rolling evaluation only
end
