function [fvalAdjust,info] = spatialWaveAICcAdjustment(method1,ydata,firstFitted,alpha,d,conditionNB)
%SPATIALWAVEAICCADJUSTMENT Complete the fitting objective to the likelihood AICc needs.
%   [fvalAdjust,info] = spatialWaveAICcAdjustment(method1,ydata,firstFitted,alpha,d)
%
%   The default matches SW-15 NB fits, in which the first term is already
%   absent. Pass conditionNB=false for an earlier or explicitly all-row NB objective.
%
%   method1      estimation method (0 to 6)
%   ydata        the series the objective was fitted to (spatialWaveFitSeries.m):
%                the raw counts for the count likelihoods, the moving average
%                for least squares and absolute deviations
%   firstFitted  first value of the fitted curve, on the scale of ydata. The
%                model starts at the first observation, so this is I0 (times
%                the day-of-week factor of the first day, when that
%                adjustment applies) for every parameter vector
%                (spatialWaveIncidence.m).
%   alpha, d     fitted dispersion parameters (methods 3, 4, 5; otherwise
%                ignored and may be omitted)
%
%   fvalAdjust is added to the objective value fval in getAICc.m, so that
%   fval + fvalAdjust is the objective of the points that carry information
%   about the parameters, complete with its data-only term:
%
%       fvalAdjust = sum(gammaln(floor(y)+1)) over points 2..n     [methods 1, 3, 4, 5]
%                    - (term of the first point in fval)            [every method]
%
%   The data term. The Poisson and negative-binomial objectives leave out
%   sum(log(y!)), which does not depend on the parameters. That is harmless
%   for the fit, but without it 2*fval is not -2 log L: it cannot be compared
%   with the AICc of least squares, and it is a large negative number for
%   large counts. The term is written as in fitSpatialWaveModel.m, with
%   floor(y): for counts it is log(y!). A series with fractional values has no
%   count likelihood (the search warns), and floor keeps the convention of
%   spatialWaveNegativeBinomialNLL.m for it.
%
%   The first point. Its fitted value is the first observation for every
%   parameter vector, so it carries no information about the parameters and
%   is not counted in the sample size (nEff = n - 1 in getAICc.m). Its term is
%   taken out of fval as well, evaluated by getSpatialWaveObjective.m, the
%   function that computed fval (a fitted value of 0 is replaced by 0.001):
%       method1 = 0        (y1 - f1)^2
%       method1 = 6        abs(y1 - f1)
%       method1 = 1        f1 - y1*log(f1)
%       method1 = 2        (y1 - f1)^2/f1
%       method1 = 3, 4, 5  spatialWaveNegativeBinomialNLL(y1,f1,alpha,d,method1)
%   For least squares and absolute deviations the term is zero unless the
%   series is a moving average (smoothfactor1 > 1), whose first value is not
%   the first observation.
%
%   info  struct: logFactorialTerm, firstPointTerm, nInformative (n - 1).
%
%   After growthAICcCountAdjustment.m (GrowthPredict) and
%   quantdiffAICcCountAdjustment.m (QuantDiffForecast). Revision SW-12.
%
%   See also getAICc, getSpatialWaveObjective, spatialWaveFitSeries

if ~(isnumeric(method1) && isreal(method1) && isscalar(method1) && any(method1==0:6))
    error('SpatialWave:AICcAdjustment','method1 must be an integer from 0 to 6.');
end
if ~(isnumeric(ydata) && isreal(ydata) && isvector(ydata) && ~isempty(ydata) && all(isfinite(ydata(:))))
    error('SpatialWave:AICcAdjustment','ydata must be a nonempty finite real vector.');
end
if ~(isnumeric(firstFitted) && isreal(firstFitted) && isscalar(firstFitted) && isfinite(firstFitted))
    error('SpatialWave:AICcAdjustment','firstFitted must be one finite real number.');
end
if nargin<4 || isempty(alpha)
    alpha=0;
end
if nargin<5 || isempty(d)
    d=1;
end

y=double(full(ydata(:)));
y1=y(1);
f1=double(full(firstFitted));
if f1==0
    f1=0.001; % the objective's own replacement of a zero fitted value
end

logFactorialTerm=0;
if any(method1==[1 3 4 5])
    logFactorialTerm=sum(gammaln(max(floor(y(2:end)),0)+1));
end

firstPointTerm=0;
if nargin<6, conditionNB=true; end
if ~conditionNB || ~ismember(method1,[3 4 5])
    firstPointTerm=getSpatialWaveObjective(y1,f1,method1,alpha,d);
end
if ~(isscalar(firstPointTerm) && isreal(firstPointTerm) && isfinite(firstPointTerm))
    error('SpatialWave:AICcAdjustment', ...
        ['The term of the first point is not a finite real number (method1 = %d, first value %g, ', ...
         'first fitted value %g).'],method1,y1,f1);
end

fvalAdjust=logFactorialTerm-firstPointTerm;
info=struct('logFactorialTerm',logFactorialTerm,'firstPointTerm',firstPointTerm, ...
    'nInformative',numel(y)-1);
end
