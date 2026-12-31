function dist1=spatialWaveErrorStructure(method1,dist1)
%SPATIALWAVEERRORSTRUCTURE The error structure that goes with an estimation method.
%   dist1 = spatialWaveErrorStructure(method1,dist1) returns the value of
%   dist1 every script must use, and stops when the pair cannot run:
%
%     method1 = 0 (least squares)            dist1 = 0, 1 or 2, as given
%     method1 = 2 (Pearson chi-squared)      dist1 = 1
%     method1 = 1 (Poisson likelihood)       dist1 = 1
%     method1 = 3, 4, 5 (negative binomial)  dist1 = method1
%     method1 = 6 (absolute deviations)      dist1 = 1 if requested, otherwise 6
%
%   WHY. For methods 3, 4 and 5 the search changed dist1 to the value of
%   method1 while it ran, so the fit files were named '...-method-3-dist-3'.
%   The plotting and forecast scripts read dist1 from options.m; unless the
%   user had also set it there, they looked for '...-method-3-dist-0' and
%   stopped with a missing file. The fit driver and the three scripts now
%   call this function right after options.m, so they agree whatever
%   options.m says about dist1 for these methods.
%
%   Method 2 with dist1 = 0 or 2 is refused. Nothing sets the noise scale of
%   the bootstrap for that pair: the fit read the global factor1, which is
%   empty in a new session (the error generator then stopped after the
%   search) and otherwise holds the value an earlier run left there.
%
%   See also options, Run_SW_subepidemicFramework

if ~(isnumeric(method1) && isscalar(method1) && any(method1==[0 1 2 3 4 5 6]))
    error('SpatialWave:InvalidSettings','method1 must be 0, 1, 2, 3, 4, 5 or 6.');
end
switch method1
    case 0
        if ~(isnumeric(dist1) && isscalar(dist1) && any(dist1==[0 1 2]))
            error('SpatialWave:InvalidSettings', ...
                ['method1 = %d needs dist1 = 0 (normal), 1 (Poisson) or 2 (negative binomial with ', ...
                 'VAR = factor*mean). Set dist1 in options.m.'],method1);
        end
    case 2
        if ~(isnumeric(dist1) && isscalar(dist1) && dist1==1)
            error('SpatialWave:InvalidSettings', ...
                ['method1 = 2 (Pearson chi-squared) needs dist1 = 1 (Poisson). With dist1 = 0 or 2 ', ...
                 'nothing sets the noise scale of the bootstrap. Set dist1 = 1 in options.m.']);
        end
    case 1
        dist1=1;
    case {3,4,5}
        dist1=method1;
    case 6
        % Preserve the Laplace default. Explicit Poisson draws use the
        % same absolute-deviation fit and AICc as Laplace draws.
        if ~(isnumeric(dist1) && isscalar(dist1) && dist1==1)
            dist1=6;
        end
end
end
