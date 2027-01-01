function data2=getData(cumulative1,cadtemporal,caddisease,datatype,cadregion,DT,datevecfirst1,datevecend1,date1,outbreak1,forecastingperiod)

if cumulative1==1
    filename1=strcat('./input/cumulative-',cadtemporal,'-',caddisease,'-',datatype,'-',cadregion,'-',datestr(datenum(datevecend1),'mm-dd-yyyy'),'.txt');
else
    filename1=strcat('./input/',cadtemporal,'-',caddisease,'-',datatype,'-',cadregion,'-',datestr(datenum(datevecend1),'mm-dd-yyyy'),'.txt');
end

data=load(filename1);

dataprov=data';

data1=dataprov(outbreak1,:)';

if cumulative1==1
    data1=[data1(1);diff(data1)];
end

spatialWaveSnapshotRows(datevecfirst1,DT,datevecend1,numel(data1),true);
% Annual callers pass the exact origin, daily and weekly callers the first target.
first = spatialWaveSnapshotRows(datevecfirst1,DT,date1) + (DT==365);
if first < 1
    error('SpatialWave:SnapshotDateMismatch','Forecast target precedes the first observation.');
end
data2 = NaN(forecastingperiod,1);
available = data1(first:min(first+forecastingperiod-1,numel(data1)));
data2(1:numel(available)) = available;
end
