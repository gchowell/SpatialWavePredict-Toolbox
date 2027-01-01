function revision = spatialWaveFitRevision()
%SPATIALWAVEFITREVISION Name of the revision of the fitting layer.
%   It is saved with every fit (variable fitRevision) and changes only when a
%   revision changes what a fit computes. Revisions SW-3 to SW-11 left the
%   name at 'SW-2': they added scoring and reports, or settings that the fit
%   signature compares by themselves (spatialWaveFitSignature.m).
%
%   'SW-12' (December 2026). The AICc changed (getAICc.m, get_nparams.m,
%   spatialWaveAICcAdjustment.m): complete likelihood, the first point not
%   counted, the variance of least squares counted for every dist1. The
%   fitted parameters of a candidate do not change; its AICc does, and with
%   it the ranking of close candidates, the weights of the ensemble and the
%   largest candidate a short series allows. A fit saved with 'SW-2' holds
%   the earlier AICc, so spatialWaveRollingForecast.m fits it again.
%
%   'SW-13' (December 2026). The generalized Richards model (flag1 = 2) is
%   r*C^p*(1-(C/K)^a), with the exponent on C/K (modifiedLogisticGrowthPatch.m).
%   Fits with flag1 = 2 change; fits with any other flag1 do not.
% SW-14 repeats the fitted preprocessing in each bootstrap replicate.
% SW-15 fixes GGM activation, conditional NB fitting and AICc parameter counts.
% SW-16 adds optional local threshold refinement and a replay of the component cap.
% SW-17 locates activations independently of the observation grid.
% SW-18 aligns growth bounds, validates active capacities and preserves zeros.
% SW-19 isolates random streams and fixes q for one component.
% SW-20 estimates empirical dispersion from each ranked fit.
% SW-21 validates rolling input and completion of the full fit.
% SW-22 re-searches selected candidates and independently verifies the winner.
% SW-23 applies the model's parameter mask before bounds and validates annual origins.
revision = 'SW-23';
end
