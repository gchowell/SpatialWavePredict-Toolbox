function testAnnualOrigins()
% SW-23. Reject annual look-ahead in both the driver and rolling evaluation.
% The test runs with its own data, scoring settings and output directory.
oldDir=pwd;
oldPath=path;
code=fileparts(mfilename('fullpath'));
work=tempname;
mkdir(work);
cleanup=onCleanup(@() restore(oldDir,oldPath,work)); %#ok<NASGU>
addpath(code);
cd(work);
mkdir input
mkdir output
copyfile(fullfile(code,'option_presets','options_yearly.m'),'options.m');
writeLines('options_forecast.m',{ ...
    'function [score,remove,horizon,weight]=options_forecast()'
    'score=1; remove=1; horizon=1; weight=-1;'
    'end'});
writeLines('options_fit_settings_sw.m',{ ...
    'function U=options_fit_settings_sw()'
    'U=struct();'
    'end'});
clear options options_forecast options_fit_settings_sw
rehash
assert(options_forecast()==1,'Temporary scoring settings were not loaded.');
[~,~,origin,~,~,~,DT,first,latest]=options();
assert(DT==365 && strcmp(origin,'07-20-2049'));
stem='cumulative-yearly-monkeypox-cases-USA-';
name=[stem '07-20-2079.txt'];
copyfile(fullfile(code,'input',name),fullfile('input',name));
series=load(fullfile('input',name));
snapshot=load(fullfile(code,'input',[stem origin '.txt']));
assert(isequal(snapshot,series(1:28)));
assert(spatialWaveSnapshotRows(first,365,origin,numel(snapshot))==28);
truth=getData(1,'yearly','monkeypox','cases','USA',365,first,latest,[2049 7 20],1,1);
assert(truth==series(29)-series(28));

% One valid earlier origin cannot trigger a snapshot write before an invalid origin fails.
reject(@() spatialWaveRollingForecast({'07-20-2048','01-01-2049'},1,1,-1),'RollingInput');
reject(@() spatialWaveRollingForecast(datenum(2049,7,19),1,1,-1),'RollingInput');
reject(@() spatialWaveRollingForecast(datenum(2049,7,20)-0.25,1,1,-1),'RollingInput');
reject(@() Run_SW_subepidemicFramework(1,'01-01-2049'),'SnapshotDateMismatch');
assert(numel(dir('input/*.txt'))==1 && isempty(dir('output/*.mat')));
% One valid duplicate date. No data exist after that date, so no refit is attempted.
evalc('result=spatialWaveRollingForecast({''07-20-2079'',''07-20-2079''},1,1,-1);');
assert(size(result.status,1)==1 && result.status(1,2)==58 && result.status(1,5)==0);

% A January publication can contain December's count but never next December's.
anchor=[2000 12 31];
stamp=[2020 1 1];
reject(@() spatialWaveSnapshotRows(anchor,365,'01-01-2019',20),'SnapshotDateMismatch');
reject(@() spatialWaveSnapshotRows(anchor,365,'12-31-2019',21),'SnapshotDateMismatch');
assert(spatialWaveSnapshotRows(anchor,365,stamp,20,true)==20);
reject(@() spatialWaveSnapshotRows(anchor,365,stamp,21,true),'SnapshotDateMismatch');
dlmwrite('input/yearly-demo-cases-test-01-01-2020.txt',[(1:19)';42]);
truth=getData(0,'yearly','demo','cases','test',365,anchor,stamp,[2018 12 31],1,2);
assert(truth(1)==42 && isnan(truth(2)));
reject(@() getData(0,'yearly','demo','cases','test',365,anchor,stamp,[2019 1 1],1,1),'SnapshotDateMismatch');

leap=[2020 2 29];
assert(spatialWaveSnapshotRows(leap,365,'02-28-2023')==4);
assert(spatialWaveSnapshotRows(leap,365,'02-29-2024')==5);
assert(spatialWaveSnapshotRows(leap,365,'02-28-2024',[],true)==4);
reject(@() spatialWaveSnapshotRows(leap,365,'02-28-2024'),'SnapshotDateMismatch');
reject(@() spatialWaveSnapshotRows([2020 3 1],365,'02-29-2021'),'SnapshotDateMismatch');
reject(@() spatialWaveSnapshotRows([2020 3 1],365,[2021 2 29]),'SnapshotDateMismatch');
fprintf('PASS testAnnualOrigins\n');
end

function reject(action,code)
try
    action();
catch err
    if strcmp(err.identifier,['SpatialWave:' code]), return, end
    rethrow(err)
end
error('Expected SpatialWave:%s.',code);
end

function writeLines(file,lines)
fid=fopen(file,'w');
assert(fid>=0);
fprintf(fid,'%s\n',lines{:});
fclose(fid);
end

function restore(oldDir,oldPath,work)
cd(oldDir);
path(oldPath);
clear options options_forecast options_fit_settings_sw
rmdir(work,'s');
end
