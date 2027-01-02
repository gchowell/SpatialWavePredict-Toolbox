function U = options_fit_settings_sw_example()
%OPTIONS_FIT_SETTINGS_SW_EXAMPLE Template for optional fit settings.
%   Edit the assignments in the shipped options_fit_settings_sw.m.
%   Copy individual overrides from this reference. Replacing that file
%   with an empty struct restores the lower-level defaults.

U = struct();

% ---- speed ------------------------------------------------------------------
% Run the local solves of the search and the bootstrap refits on a parallel
% pool (Parallel Computing Toolbox):
% U.useParallel = true;
%
% Looser fmincon tolerances (faster, slightly less precise optima):
% U.optimOptions = struct('StepTolerance',1e-8,'FunctionTolerance',1e-8);
%
% One MultiStart pass per candidate, and no polish:
% U.fitMaxAttempts = 1;  U.polish = false;

% ---- bounds (empty or absent = the default bound, see spatialWaveSearchSpace.m)
% Cap the first sub-epidemic at 5 million:
% U.KUB = 5e6;
%
% Fix p at 1 (lower bound = upper bound):
% U.pLB = 1;  U.pUB = 1;
%
% Use the SW-17 limits, subject to active capacity checks:
% U.legacyBounds = true;
%
% Disable the peak term in the count-based upper limit on r:
% U.rUpperBoundFactor = 0;
%
% Logistic, Gompertz and Richards (p = 1) use a rate per time step
% from rRateBounds, default [1e-3 10] (Richards: lower end only). Another rate
% interval, or the count-scaled bounds of the other models:
% U.rRateBounds = [1e-4 20];
% U.rBoundsByKernel = false;

% ---- search -------------------------------------------------------------------
% The regular grid of onset thresholds alone, as before revision SW-2:
% U.thresholdLowPoints = 0;
%
% Fit every threshold from the common start set only:
% U.continuationStart = false;
%
% SW-22 repeats selected fits and checks the winner independently.
% To reproduce the original grid, set both adaptive switches to false.
% U.adaptiveMultiStart = true;
% U.enhancedStarts = 60;
% U.adaptiveThreshold = true;
% U.refineMaxMinima = 3;
% U.refineMaxRounds = 10;
% U.refineAICcTol = 0.01;
% U.refineOnsetTol = 0.1;
% U.plotThresholdSensitivity = true;
% U.checkPatchLimit = true;

% ---- behaviour ----------------------------------------------------------------
% Fit Poisson and negative-binomial likelihoods to the moving average of span
% smoothfactor1, as the toolbox did before (default: the raw counts):
% U.countLikelihoodOnRawData = false;
%
% For method1 = 0 and dist1 = 2 the examples use per-rank dispersion:
% U.dispersionMethod = 'pearson';  % 'legacy' uses the older rolling estimate
%
% More exploration in each bootstrap refit:
% U.bootstrapStarts = 3;

% ---- daily data with a weekly reporting cycle (revision SW-5) -------------------
% Estimate day-of-week factors from the calibration data and multiply the
% model curve by them in the fit, the bootstrap and the forecast. Needs daily
% data (DT = 1) and smoothfactor1 = 1. Fits saved without it are fitted again:
% U.weekdayAdjustment = true;
%
% ---- forecast scores (revision SW-3) ----------------------------------------------
% Number of last observations the flat baseline averages (default: 7 for
% daily data, 1 otherwise). Not a fit setting:
% U.baselineWindow = 14;

% ---- identifiability report (PII; revision SW-6) -----------------------------------
% Report-only settings: saved fits stay valid. A parameter whose 95% bootstrap
% interval covers at least this share of what the search bounds allow is
% reported as not identified (default 0.5):
% U.notIdentifiedRatio = 0.5;
% On the log scale, an interval spanning at least this many decades is
% reported as weakly identified (default 1, a factor of 10):
% U.weaklyIdentifiedPII = 1;
% Pairs of parameters with a rank correlation of at least this size over the
% refits are listed as trading off (default 0.9):
% U.tradeoffCorrelation = 0.9;
% Headline measure per parameter [r p a K q alpha d]: 1 = PII on the log
% scale, 0 = share of the search range, NaN = automatic:
% U.PIIscale = [NaN NaN NaN NaN NaN NaN NaN];

% ---- forecast intervals that allow for model error (revision SW-8) -------------------
% In a rolling forecast, also report the scores of intervals widened by the
% model's own earlier forecast errors. Changes scores only, never a fit:
% U.modelErrorIntervals = true;
% Fewer past errors than this for a step: that step is not widened (default 10):
% U.modelErrorMinErrors = 10;

% ---- repeatable runs ------------------------------------------------------------
% The random number generator is reset with this seed at the start of the fit
% and of the forecast script (default 1). Empty leaves the generator alone:
% U.rngSeed = [];
end
