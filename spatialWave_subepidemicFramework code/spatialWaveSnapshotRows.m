function rows = spatialWaveSnapshotRows(firstDate, DT, stamp, actualRows, publication)
% Count rows before calibration trimming. Only annual verification files
% may be published between observations or contain fewer elapsed rows.
if nargin < 4, actualRows = []; end
if nargin < 5, publication = false; end
if DT == 365
    [~,first] = annualDate(firstDate);
    [number,current] = annualDate(stamp);
    % Reference the original month and day each year, including after February 28.
    yr = current(1);
    anniversary = datenum(yr,first(2),min(first(3),eomday(yr,first(2))));
    if ~publication && number ~= anniversary
        error('SpatialWave:SnapshotDateMismatch', ...
            'Forecast date %s is off the annual observation grid. Use %s for this year.', ...
            datestr(number,'mm-dd-yyyy'),datestr(anniversary,'mm-dd-yyyy'));
    end
    rows = yr - first(1) + 1 - (number < anniversary);
else
    if ischar(stamp) || isstring(stamp)
        stamp = datevec(datenum(char(stamp),'mm-dd-yyyy'));
    end
    number = datenum(stamp);
    elapsed = number - datenum(firstDate);
    if mod(elapsed,DT) ~= 0
        error('SpatialWave:SnapshotDateMismatch','Snapshot date is off the observation grid.');
    end
    rows = elapsed/DT + 1;
end
if ~isempty(actualRows) && publication && DT == 365
    if actualRows > rows
        error('SpatialWave:SnapshotDateMismatch', ...
            'Annual publication contains %d rows but only %d have elapsed.',actualRows,rows);
    end
elseif ~isempty(actualRows) && actualRows ~= rows
    error('SpatialWave:SnapshotDateMismatch','Snapshot %s has %d rows but its calendar requires %d.', ...
        datestr(number,'mm-dd-yyyy'),actualRows,rows);
end
end

function [number,parts] = annualDate(stamp)
% datenum can silently normalize invalid dates. Require an exact round trip.
try
    if ischar(stamp) || isstring(stamp)
        number = datenum(char(stamp),'mm-dd-yyyy');
        valid = strcmp(datestr(number,'mm-dd-yyyy'),char(stamp));
    elseif isscalar(stamp)
        number = stamp;
        valid = isfinite(number) && number == fix(number);
    else
        number = datenum(reshape(stamp(1:3),1,3));
        back = datevec(number);
        valid = ismember(numel(stamp),[3 6]) && all(stamp(4:end)==0) && ...
            isequal(back(1:3),reshape(stamp(1:3),1,3));
    end
    parts = datevec(number);
    valid = valid && parts(1)>=1 && parts(1)<=9999;
catch
    valid = false;
end
if ~valid
    error('SpatialWave:SnapshotDateMismatch','Annual dates must be valid whole calendar dates.');
end
end
