function [objfunction,yfit] = getSpatialWaveObjective(ydata,yfit,method1,alpha,d,conditionNB)
%GETSPATIALWAVEOBJECTIVE Score a fitted incidence curve in its original units.
% The second output preserves the exact means, including zero. A zero mean
% contributes zero to a count score if the observation is zero and +Inf if
% the observation is positive. Least squares and absolute loss use the
% unmodified residuals. Count likelihoods omit the data-only constant.
% Set conditionNB=true to exclude the initializing observation for methods 3-5.

if nargin<6, conditionNB=false; end
objfunction=Inf;
if ~isnumeric(ydata) || ~isvector(ydata) || isempty(ydata) || ...
        ~isnumeric(yfit) || ~isvector(yfit) || numel(ydata)~=numel(yfit) || ...
        ~isreal(ydata) || any(~isfinite(ydata(:))) || ...
        ~isreal(yfit) || any(~isfinite(yfit(:)) | yfit(:)<0)
    return
end
y=double(ydata(:));
mu=double(yfit(:));
switch method1
    case 0
        objfunction=sum((y-mu).^2);
    case {1,2}
        if any(y<0) || any(y>0 & mu==0), return, end
        positive=mu>0;
        y=y(positive);
        mu=mu(positive);
        if method1==1
            objfunction=sum(mu-y.*log(mu));
        else
            % Pearson chi-squared. For y=0, (y-mu)^2/mu tends to 0.
            objfunction=sum((y-mu).^2./mu);
        end
    case {3,4,5}
        first=1+logical(conditionNB);
        objfunction=spatialWaveNegativeBinomialNLL(y(first:end),mu(first:end),alpha,d,method1);
    case 6
        objfunction=sum(abs(y-mu));
    otherwise
        error('SpatialWave:InvalidMethod','method1 must be an integer from 0 to 6.');
end
end
