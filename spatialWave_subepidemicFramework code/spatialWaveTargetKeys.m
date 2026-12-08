function [keys,names] = spatialWaveTargetKeys(firstDate, DT, skipped, n)
% Calendar keys shared by trajectory and quantile CSVs.
index = skipped + (0:n-1)';
if DT == 365
    keys = firstDate(1) + index;
    names = {'year'};
else
    dates = datevec(datenum(firstDate) + DT*index);
    keys = dates(:,1:3);
    names = {'year','month','day'};
end
end
