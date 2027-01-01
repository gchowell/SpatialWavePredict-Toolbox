function k=get_nparams(method1,dist1,npatches,flag1,fixI0,onset_fixed,freeMask)
%GET_NPARAMS Count estimated parameters of a candidate on its active components.
% freeMask = UB > LB for [r p a K q alpha d]. Omit it for default bounds.
% dist1 selects bootstrap noise and does not enter the fitted likelihood.
if ~isscalar(flag1) || ~ismember(flag1,0:5)
    error('SpatialWave:InvalidModelFlag','flag1 must be an integer from 0 to 5.');
end
applicable=spatialWaveParameterMask(flag1,method1,npatches);
if nargin>=7 && ~isempty(freeMask)
    if numel(freeMask)~=7
        error('SpatialWave:ParameterDimensionMismatch','freeMask must have seven entries.');
    end
    applicable=applicable & logical(freeMask(:)');
end
% The threshold is grid-selected. Gaussian variance / Laplace scale are profiled.
k=nnz(applicable)+(npatches>1 && onset_fixed==0)+(fixI0==0)+ismember(method1,[0 6]);
end
