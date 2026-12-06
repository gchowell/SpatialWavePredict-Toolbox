function weights = spatialWaveEnsembleWeights(weight_type1,RMSES,topmodels1,WISC,WISF)
%SPATIALWAVEENSEMBLEWEIGHTS Weights of the member models of an ensemble.
%   weights = spatialWaveEnsembleWeights(weight_type1,RMSES,topmodels1,WISC,WISF)
%
%   RMSES is the ranking matrix of the spatial-wave fits,
%       [npatches onset_thr typedecline1 AICc],
%   and topmodels1 holds the ranks (rows of RMSES) of the member models.
%   WISC supplies the calibration WIS of each member in the selected order.
%   The legacy WISF argument is ignored. A rule name can replace its code.
%
%   weight_type1
%     -1  equal weights
%      0  Akaike weights (see below)
%      1  Akaike weights: exp(-(AICc - min(AICc))/2), normalized
%      2  proportional to 1/WISC
%      3  softmax of calibration WIS, scaled by median(WISC)
%
%   Code 0 used to be (1/AICc)/sum(1/AICc). That is not a weight. AICc is
%   defined up to an additive constant, so only AICc differences carry
%   information: models whose AICc are large and close get almost equal
%   weights whatever their differences, and the code stopped with an error
%   whenever an AICc was zero or negative, which a likelihood-based fit can
%   give. Code 0 now returns Akaike weights and warns
%   (SpatialWave:WeightCodeZero); use code 1 for the same weights without
%   the warning, or -1 for equal weights. The inverse-AICc numbers are still
%   available from getSpatialWaveAICcWeights(RMSES,topmodels1,0).
%
%   Codes 2 and 3 require finite, strictly positive calibration WIS.
%
%   See also getensemblesubepidemics, getSpatialWaveAICcWeights, options_forecast

if nargin < 4, WISC=[]; end
weight_type1=ensembleWeightRule(weight_type1);
if ~(isnumeric(topmodels1) && isreal(topmodels1) && isvector(topmodels1) && ~isempty(topmodels1))
    error('SpatialWave:InvalidModelSelection', ...
        'topmodels1 must be a nonempty vector of distinct valid model ranks.');
end
k = numel(topmodels1);

switch weight_type1
    case -1
        weights = ones(k,1)/k;
    case {0,1}
        if weight_type1==0
            warning('SpatialWave:WeightCodeZero', ...
                'weight_type1 = 0 is a legacy alias for code 1. Both normalize exponential ranking-score differences.');
        end
        % AICc is read from column 4 of RMSES; the selection is validated there.
        weights = getSpatialWaveAICcWeights(RMSES,topmodels1,1);
    case {2,3}
        if ~(isnumeric(WISC) && isreal(WISC) && isvector(WISC) && numel(WISC)==k ...
                && all(isfinite(WISC(:))) && all(WISC(:)>0))
            error('SpatialWave:EnsembleWeights','Each selected member needs a finite, positive calibration WIS.');
        end
        relative = relativeWisWeights(double(WISC(:)),weight_type1);
        weights = relative/sum(relative);
end

weights = weights(:);
if ~(all(isfinite(weights)) && all(weights>=0) && abs(sum(weights)-1)<1e-12)
    error('SpatialWave:EnsembleWeights', ...
        'The ensemble weights are not finite, nonnegative numbers that sum to 1.');
end
end
