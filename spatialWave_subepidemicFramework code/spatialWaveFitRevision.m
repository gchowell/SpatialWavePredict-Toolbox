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
revision = 'SW-12';
end
