function rows = spatialWaveSnapshotRows(firstDate, DT, stamp, actualRows)
% Count rows from the first observation, before calibration trimming.
if ischar(stamp) || isstring(stamp)
    stamp = datevec(datenum(char(stamp),'mm-dd-yyyy'));
end
if DT == 365
    rows = stamp(1) - firstDate(1) + 1;
else
    elapsed = datenum(stamp) - datenum(firstDate);
    if mod(elapsed,DT) ~= 0
        error('SpatialWave:SnapshotDateMismatch','Snapshot date is off the observation grid.');
    end
    rows = elapsed/DT + 1;
end
if nargin == 4 && actualRows ~= rows
    error('SpatialWave:SnapshotDateMismatch','Snapshot %s has %d rows but its calendar requires %d.', ...
        datestr(datenum(stamp),'mm-dd-yyyy'),actualRows,rows);
end
end
