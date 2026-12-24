function row=spatialWaveFirstActivation(activation,patchCap,unlockTime,horizonEnd)
%SPATIALWAVEFIRSTACTIVATION First new component in one forecast simulation.
%   Row = [one-based component index, model time, immediateAtUnlock].
%   Starts within the fitted cap at the cutoff belong to calibration.
%   A component held back by the cap and released at the cutoff counts.
times=activation.time(:);
immediate=logical(activation.immediateAtUnlock);
released=immediate & (1:numel(times))'>patchCap & times==unlockTime;
index=find((times>unlockTime | released) & times<=horizonEnd,1);
row=[NaN NaN double(immediate)];
if ~isempty(index)
    row(1:2)=[index times(index)];
end
end
