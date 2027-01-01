function testSpatialWaveRollingSafeguards(withForecast)
%TESTSPATIALWAVEROLLINGSAFEGUARDS SW-21 regression on real fitted files.
% The default exercises the public forecast and rolling drivers in MATLAB.
% Use false on Octave without MATLAB tables to check the same fit records,
% validation and skipped refit, omitting the scored forecast and CSV reports.
% Fixed parameters avoid a dependency on MultiStart or a parallel pool.
if nargin<1, withForecast=true; end
assert(isempty(findall(0,'Type','figure')), ...
    'Run this test in a fresh session to preserve open figures.');
oldDir=pwd;
oldPath=path;
oldRng=rng;
oldVisibility=get(0,'DefaultFigureVisible');
folder=tempname;
mkdir(folder);
cleanup=onCleanup(@() restore(oldDir,oldPath,oldRng,oldVisibility,folder)); %#ok<NASGU>
set(0,'DefaultFigureVisible','off');
addpath(fileparts(mfilename('fullpath')));
cd(folder);
mkdir input
mkdir output
writeSettings();
clear options options_fit_settings_sw options_forecast
rehash
if exist('OCTAVE_VERSION','builtin') && exist('normrnd','file')~=2
    pkg('load','statistics');
end

tag='daily-demo-cases-test-state-1-01-20-2020';
files=spatialWaveFitRecord('files',tag,3,1,1,1,1,0,0,18);
middle=[files.prefix '2.mat'];
daily=[2 3 3 5 8 10 12 15 19 24 22 20 18 16 12 8 5 3 3 2]';
raw=cumsum(daily);
future=[2 2 2]';
key=snapshots(raw,future,tag);
marker=fit(files,key);
initial=marker.fitRunId;

% The verification file affects scores only. One earlier raw value outside
% the calibration window and its predecessor must not invalidate the fit.
if withForecast, a=rolling(2,false); end
future(1)=22;
raw(1)=1;
key=snapshots(raw,future,tag);
if withForecast
    b=rolling(2,false);
    assert(~isequaln(a.scores,b.scores));
end
marker=check(files,key,true);
assert(strcmp(marker.fitRunId,initial));

% Change just the cumulative predecessor. The first incidence changes by 1.
raw(2)=raw(2)-1;
key=snapshots(raw,future,tag);
if withForecast, rejectForecast(); end
marker=recover(files,key,withForecast,initial);
assert(marker.fits{1}.data(1,2)==daily(3)+1);
fprintf('PASS  Calibration changes refit, including the cumulative predecessor.\n');
if withForecast, fprintf('PASS  Verification changes only rescore.\n'); end

% Simulate an interrupted publication at the second of three writes.
copyfile(middle,'oldRank.mat');
copyfile(files.screen,'oldScreen.mat');
delete(middle);
mkdir(middle);
try
    evalc('Run_SW_subepidemicFramework(1,''01-20-2020'');');
    error('Publication at a directory path should have failed.');
catch problem
    if ~strcmp(problem.identifier,'SpatialWave:FinalFitSaveFailed'), rethrow(problem); end
end
rmdir(middle);
first=load([files.prefix '1.mat'],'fitRunId');
assert(~strcmp(first.fitRunId,marker.fitRunId) && exist(files.complete,'file')~=2);
copyfile('oldRank.mat',middle);
marker=recover(files,key,withForecast,marker.fitRunId);
writeLines(files.complete,{'incomplete'});
marker=recover(files,key,withForecast,marker.fitRunId);
fprintf('PASS  Interrupted publication and corrupt completion records cannot be reused.\n');

% Same data and seed, but a different run. No middle rank or mismatched
% screen may slip through validation even when first and last ranks agree.
copyfile('oldRank.mat',middle,'f');
if withForecast, rejectForecast(); end
marker=recover(files,key,withForecast,marker.fitRunId);
copyfile('oldScreen.mat',files.screen,'f');
if withForecast, rejectForecast(); end
marker=recover(files,key,withForecast,marker.fitRunId);
delete(middle);
recover(files,key,withForecast,marker.fitRunId);
fprintf('PASS  Mixed or missing middle ranks and mismatched ABC screens require a new fit.\n');

% A forced refit with seven usable observations once silently scored old files.
snapshots(cumsum([zeros(13,1); (1:7)']),future,tag);
R=rolling(0,true);
assert(~isempty(strfind(R.notes{1},'skipped')) && isempty(R.scores) && ... %#ok<STREMP>
    isempty(R.forecasts) && isempty(R.summary) && exist(files.complete,'file')~=2);
evalc('outcome=Run_SW_subepidemicFramework(1,''01-20-2020'');');
assert(~outcome.success && outcome.area==1 && ~isempty(outcome.reason));
fprintf('PASS  A skipped refit yields an explicit reason and zero score rows.\n');
fprintf('PASS testSpatialWaveRollingSafeguards\n');
end

function marker=fit(files,key)
evalc('outcome=Run_SW_subepidemicFramework(1,''01-20-2020'');');
assert(outcome.success && outcome.area==1 && ~isempty(outcome.runId));
marker=check(files,key,true);
assert(strcmp(marker.fitRunId,outcome.runId));
end

function marker=check(files,key,expected)
[marker,reason]=spatialWaveFitRecord('check',files,key,[3 1 3]);
if expected
    assert(~isempty(marker) && marker.numModels==3,'Invalid record. %s',reason);
else
    assert(isempty(marker) && ~isempty(reason),'Invalid files accepted for reuse.');
end
end

function marker=recover(files,key,withForecast,previousId)
check(files,key,false);
if withForecast
    rolling(1,false);
    marker=check(files,key,true);
else
    marker=fit(files,key);
end
assert(~strcmp(marker.fitRunId,previousId));
end

function R=rolling(expected,force)
evalc('R=spatialWaveRollingForecast({''01-20-2020''},3,1,-1,''quiet'',true,''refit'',force);');
assert(R.status(1,4)==expected && R.status(1,5)==double(expected~=0), ...
    'Unexpected fit or scoring status %s. %s',mat2str(R.status(1,4:5)),R.notes{1});
if expected~=0
    % Three ranks, two ensembles and a baseline at three leads.
    assert(size(R.scores,1)==18 && all(isfinite(R.scores(:,7))));
end
end

function rejectForecast()
try
    evalc('plotForecast_SW_subepidemicFramework(1,''01-20-2020'',3,-1);');
catch problem
    if strcmp(problem.identifier,'SpatialWave:IncompleteFit'), return, end
    rethrow(problem)
end
error('A direct forecast accepted mismatched files.');
end

function key=snapshots(raw,future,tag)
latest=[raw; raw(end)+cumsum(future)]; %#ok<NASGU>
save('input/cumulative-daily-demo-cases-test-01-20-2020.txt','raw','-ascii');
save('input/cumulative-daily-demo-cases-test-01-23-2020.txt','latest','-ascii');
key=spatialWaveFitRecord('fingerprint',raw,1,[2020 1 1],1,1,18,tag);
end

function writeSettings()
writeLines('options.m',{ ...
    'function [cum,area,stamp,region,disease,kind,dt,start,stop,n,top,B,flag,family]=options()'
    'global method1 npatches_fixed onset_fixed dist1 smoothfactor1 calibrationperiod1'
    'cum=1; area=1; stamp=''01-20-2020''; region=''test''; disease=''demo''; kind=''cases''; dt=1;'
    'start=[2020 1 1]; stop=[2020 1 23]; n=1; top=3; B=3; flag=1; family=1;'
    'method1=0; dist1=0; npatches_fixed=3; onset_fixed=1; smoothfactor1=1; calibrationperiod1=18;'
    'end'});
writeLines('options_fit_settings_sw.m',{ ...
    'function U=options_fit_settings_sw()'
    'U=struct(''useParallel'',false,''rLB'',.54,''rUB'',.54,''pLB'',.6,''pUB'',.6,''rngSeed'',1307);'
    'U.KLB=280; U.KUB=280; U.qLB=.11; U.qUB=.11;'
    'U.adaptiveMultiStart=false; U.adaptiveThreshold=false; U.modelErrorIntervals=false;'
    'end'});
writeLines('options_forecast.m',{ ...
    'function [getperformance,deletetempfiles,horizon,weights]=options_forecast()'
    'getperformance=1; deletetempfiles=0; horizon=3; weights=-1;'
    'end'});
end

function writeLines(file,lines)
fid=fopen(file,'w');
assert(fid>=0,'Cannot write temporary file %s.',file);
fprintf(fid,'%s\n',lines{:});
fclose(fid);
end

function restore(oldDir,oldPath,oldRng,oldVisibility,folder)
close all
set(0,'DefaultFigureVisible',oldVisibility);
cd(oldDir);
path(oldPath);
clear options options_fit_settings_sw options_forecast
rng(oldRng);
rmdir(folder,'s');
end
