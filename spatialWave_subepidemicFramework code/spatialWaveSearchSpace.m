function [LB,UB,isLog,z0] = spatialWaveSearchSpace(data,flag1,method1,settings,initialSeed,npatches)
%SPATIALWAVESEARCHSPACE Bounds, coordinate scales and seed of the fit.
%   [LB,UB,isLog,z0] = spatialWaveSearchSpace(data,flag1,method1,settings,initialSeed,npatches)
%
%   Layout of every vector: [r p a K q alpha d], 7 entries.
%
%   data      calibration incidence (the unsmoothed series), a vector
%   flag1     growth model, 0 to 5
%   method1   estimation method, 0 to 6
%   settings  spatialWaveFitSettings.m (optional)
%
%   initialSeed  initial state of the first patch (default first count).
%           For a joint search, use the smallest such state across candidates.
%   npatches  configured candidate count, independent of how many activate.
%           Omit to use the historical joint search box. A single component
%           always has q fixed at zero and uses the SubEpiPredict seed.
%   LB, UB  SW-18 introduced the shared growth bounds. legacyBounds
%           restores SW-17 limits subject to capacity feasibility. Only
%           bounds for parameters in the selected equation apply. Each
%           activated patch must satisfy its own capacity constraint.
%   isLog   true for the coordinates searched on a log scale: r, K and
%           alpha, when the setting is on, the lower bound is positive and
%           the parameter is free. With K between 20 and 1e8 on a linear
%           scale, 20 of 21 random start points lie above 5e6.
%   z0      Initial parameter vector, projected into the search box.
%           A wave starts at r = 0.2 and q = 0.3. For a single component
%           r starts at 0.1 except for the data-based Gompertz guess.
%
%   No global variables are used.
%
%   Revision SW-2 (after subepidemicSearchSpace.m of the SubEpiPredict toolbox).
%
%   See also spatialWaveFitSettings, fitSpatialWaveModel, getSpatialWaveBounds

if nargin<4 || isempty(settings)
    settings = spatialWaveFitSettings();
end
if ~(isnumeric(data) && isreal(data) && isvector(data) && ~isempty(data) && all(isfinite(data(:))))
    error('SpatialWave:InvalidData','data must be a nonempty finite real vector.');
end
if ~(isnumeric(method1) && isscalar(method1) && any(method1==0:6))
    error('SpatialWave:InvalidMethod','method1 must be an integer from 0 to 6.');
end
if nargin<6, npatches=[]; end
if ~isempty(npatches) && ~(isnumeric(npatches) && isreal(npatches) && isscalar(npatches) ...
        && isfinite(npatches) && npatches>=1 && fix(npatches)==npatches)
    error('SpatialWave:InvalidPatchCount','npatches must be a positive integer.');
end
singlePatch = ~isempty(npatches) && npatches==1;
data = double(data(:));

% bounds of [alpha d] by estimation method
switch method1
    case {0,1,2,6}
        LBe = [0 0];      UBe = [0 0];
    case {3,4}
        LBe = [1e-8 0];   UBe = [1e5 0];
    case 5
        LBe = [1e-8 0.2]; UBe = [1e5 1e2];
end
[LB,UB] = getSpatialWaveBounds(flag1,data,LBe,UBe);

% SW-18. A large first count must still allow slow growth near p=1.
legacy = isfield(settings,'legacyBounds') && settings.legacyBounds;
peak = max(abs(data));
if legacy
    if flag1~=5, UB(1) = max(UB(1),settings.rUpperBoundFactor*peak); end
else
    first = abs(data(1:min(2,end)));
    LB(1) = mean(first)/200;
    if flag1<=2, LB(1) = 1e-4; end
    UB(1) = max(50*max(first),settings.rUpperBoundFactor*max(1,peak));
end
if settings.rBoundsByKernel && (any(flag1==[3 4]) || (flag1==5 && ~legacy))
    LB(1) = settings.rRateBounds(1);
    if flag1~=4, UB(1) = settings.rRateBounds(2); end
end
if flag1~=0
    if nargin<5 || isempty(initialSeed), initialSeed = data(1); end
    if ~(isnumeric(initialSeed) && isreal(initialSeed) && isscalar(initialSeed) && isfinite(initialSeed) && initialSeed>=0)
        error('SpatialWave:InvalidI0','Initial state must be finite and nonnegative.');
    end
    feasibleK = initialSeed + 1e-6*max(1,initialSeed);
    if ~legacy
        LB(4) = feasibleK;
        UB(4) = min(1e9,1e3*max(1,sum(abs(data))));
    end
end

% Ignore overrides for absent parameters before validating the box.
[used,neutral] = spatialWaveParameterMask(flag1,method1,npatches);
LB(~used)=neutral(~used); UB(~used)=neutral(~used);
names = {'r','p','a','K','q'};
for k = 1:numel(names)
    if ~used(k), continue, end
    lower = settings.([names{k} 'LB']);
    upper = settings.([names{k} 'UB']);
    if ~isempty(lower), LB(k) = lower(1); end
    if ~isempty(upper), UB(k) = upper(1); end
end
if flag1~=0
    LB(4) = max(LB(4),feasibleK);
    if UB(4)<feasibleK
        error('SpatialWave:KBounds','KUB must be at least %.16g (initial state plus gap).',feasibleK);
    end
end
if any(~isfinite(LB)) || any(~isfinite(UB)) || any(LB>UB)
    error('SpatialWave:ReversedBounds', ...
        'Bounds must be finite with lower <= upper. Check rLB ... qUB in options_fit_settings_sw.m.');
end

isLog = false(1,7);
isLog(1) = settings.logScaleR;
isLog(4) = settings.logScaleK;
isLog(6) = settings.logScaleAlpha;
isLog = isLog & LB>0 & UB>LB;

z0 = [0.2 0.9 1 sum(data) 0.3 1 1];
if singlePatch
    z0(1)=0.1; z0(5)=0;
    if flag1==5
        total=sum(data);
        z0(1)=1-data(1)/total;
    end
end
z0 = min(max(z0,LB),UB);
z0(~isfinite(z0)) = LB(~isfinite(z0));
end
