function [getperformance, deletetempfiles, forecastingperiod, weight_type1] = options_forecast

% <==============================================================================>
% <=========================== Forecasting Parameters ==========================>
% <==============================================================================>
% This section defines parameters related to the forecasting configuration.

getperformance = 1; % Boolean variable to enable/disable forecasting performance metrics:
                    % 1 = Calculate performance metrics (e.g., error, accuracy).
                    % 0 = Skip performance metric calculations.

deletetempfiles = 0; % Boolean variable to determine whether temporary forecast files should be deleted:
                     % 1 = Delete "Forecast..mat" files from the output folder after use.
                     % 0 = Retain "Forecast..mat" files for further analysis.

forecastingperiod = 30; % Days for the U.S. quick start. runSpatialWaveExample
                        % supplies a separate horizon for each named preset.
                        % Number of time units to predict ahead.

% <==============================================================================>
% <================== Weighting Scheme for Ensemble Model ======================>
% <==============================================================================>
% This section defines the weighting scheme used to construct an ensemble model 
% from the top-ranked individual models.

weight_type1 = 1; % Integer variable specifying the weighting scheme for the ensemble:
                  % -1 = Equally weighted ensemble from the top models.
                  %  0 = Same as 1. It used to be 1/AICc, which is not a weight; the code now warns and uses Akaike weights.
                  %  1 = Weighted ensemble based on ranking-score differences (Akaike for likelihood fits, exponential Pearson for method 2).
                  %  2 = Weighted ensemble based on the Weighted Interval Score during calibration (WISC).
                  %  3 = Softmax of calibration WIS, scaled by its median.
                  % Codes 2 and 3 require finite, positive calibration scores.
