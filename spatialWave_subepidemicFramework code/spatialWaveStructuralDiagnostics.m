function S = spatialWaveStructuralDiagnostics(fitResult, LB, UB)
%SPATIALWAVESTRUCTURALDIAGNOSTICS Decline information in the calibration curve.
%   S = spatialWaveStructuralDiagnostics(fitResult, LB, UB) uses only the
%   accepted cumulative component curves and fitted parameters. LB and UB
%   are optional seven-parameter bounds, shared across the two families.
%   Positive increments after the initial row determine which components
%   contributed. Dormant seeds and activation at the final time do not count.
%
%   rho = K2/K1. Two contributing components can have exactly the same
%   capacities in both families. matchedQ is the OTHER family's exponent
%   and matchInBounds checks the allowed q range. When q = 0 the families
%   agree for all components. 'assess' means the data may discriminate
%   between the families, without guaranteeing identification.
%
%   qStatus = 'conditional' means the practical verdict assumes the fitted
%   family and onset threshold. 'unknown' signals missing or inconsistent
%   support. This check leaves all fitted parameters and scores unchanged.
%
%   See also makeSpatialWaveAcceptedFit, spatialWaveIdentifiability
S = struct('nContributing',NaN,'family',NaN,'qStatus','unknown', ...
    'familyStatus','unknown','rho',NaN,'rhoLower',NaN,'rhoUpper',NaN, ...
    'matchedQ',NaN,'matchInBounds',NaN);
if ~isstruct(fitResult) || ~isscalar(fitResult), return, end
if isfield(fitResult,'componentCurves')
    x = fitResult.componentCurves;
    if isnumeric(x) && isreal(x) && ismatrix(x) && size(x,1)>=2 && ...
            size(x,2)>=1 && all(isfinite(x(:)))
        % Scale separately for each component. A large first wave should
        % not remove a small later contribution from the count.
        dx = diff(double(x),1,1);
        tol = 1e-8*max(1,max(abs(double(x)),[],1));
        contributes = max(dx,[],1)>tol;
        % The two-family transformation assumes a contiguous prefix.
        n = nnz(contributes);
        if all(min(dx,[],1)>=-tol) && all(contributes(1:n))
            S.nContributing = n;
        end
    end
end
if (isfield(fitResult,'growthModel') && isequal(fitResult.growthModel,0)) || ...
        (isfield(fitResult,'patchCap') && isequal(fitResult.patchCap,1))
    S.qStatus = 'not applicable';
    S.familyStatus = 'not applicable';
    return
end
if isfield(fitResult,'modelSpec') && isnumeric(fitResult.modelSpec) && ...
        numel(fitResult.modelSpec)>=3 && ...
        ismember(fitResult.modelSpec(3),[1 2])
    S.family = double(fitResult.modelSpec(3));
end
if isnan(S.nContributing) || ~isfield(fitResult,'growthModel') || ...
        ~isnumeric(fitResult.growthModel) || ~isscalar(fitResult.growthModel) || ...
        ~ismember(fitResult.growthModel,1:5)
    return
end
% A flat component known to be active earlier can be at equilibrium.
% Its capacity may still constrain q. Avoid declaring equivalence here.
n = S.nContributing;
if n>0 && n<size(x,2)
    simultaneous = isfield(fitResult,'onsetFixed') && isequal(fitResult.onsetFixed,1);
    crossed = isfield(fitResult,'modelSpec') && isnumeric(fitResult.modelSpec) && ...
        numel(fitResult.modelSpec)>=2 && x(end,n)>fitResult.modelSpec(2)+tol(n);
    if simultaneous || crossed, return, end
end
if S.nContributing<2
    S.qStatus = 'uninformed';
    S.familyStatus = 'uninformed';
    return
end
if isnan(S.family) || ~isfield(fitResult,'parameters') || ...
        ~isnumeric(fitResult.parameters) || numel(fitResult.parameters)<5
    return
end
q = double(fitResult.parameters(5));
if ~isreal(q) || ~isfinite(q), return, end
% A log-capacity ratio avoids estimating the two capacities separately.
if S.family==1
    rho = exp(-q);
    other = q/log(2);
else
    rho = 2^(-q);
    other = q*log(2);
end
if ~isfinite(rho) || rho<=0, return, end
S.qStatus = 'conditional';
S.rho = rho;
if S.nContributing>=3 && q~=0
    S.familyStatus = 'assess';
    return
end
lo = -Inf; hi = Inf;
if nargin>=2 && numel(LB)>=5, lo = LB(5); end
if nargin>=3 && numel(UB)>=5, hi = UB(5); end
S.matchedQ = other;
tol = 1e-12*max(1,abs(other));
S.matchInBounds = double(other>=lo-tol && other<=hi+tol);
if S.matchInBounds
    S.familyStatus = 'equivalent';
else
    S.familyStatus = 'bounds restricted';
end
end
