function [used,neutral] = spatialWaveParameterMask(flag1,method1,npatches)
%SPATIALWAVEPARAMETERMASK Coordinates in [r p a K q alpha d] order.
% For optimization pass the configured patch cap. For AICc pass the active
% count. [] preserves legacy report coordinates when metadata is absent.
% Only unused coordinates take the finite placeholders in neutral.
used = true(1,7);
if ~isempty(flag1)
    if ~isscalar(flag1) || ~ismember(flag1,0:5)
        error('SpatialWave:InvalidModelFlag','flag1 must be an integer from 0 to 5.');
    end
    used(2) = ismember(flag1,[0 1 2]);
    used(3) = ismember(flag1,[2 4]);
    used(4:5) = flag1~=0;
end
if ~isempty(npatches) && npatches<=1
    used(5) = false;
end
if ~isempty(method1)
    used(6:7) = [ismember(method1,[3 4 5]) method1==5];
end
neutral = [0 1 1 1 0 0 0];
end
