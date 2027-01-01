function testRunExports()
%TESTRUNEXPORTS SW-23. No graphical or table support required.
% testSpatialWaveRollingSafeguards(true) also tests the actual MATLAB drivers.
here=pwd;
previous=path;
work=tempname;
mkdir(work);
cleanup=onCleanup(@() restore(here,previous,work)); %#ok<NASGU>
addpath(fileparts(mfilename('fullpath')));
cd(work);
mkdir output
id='fit_23';
a=spatialWaveRunExport('start','forecast',id);
assert(~isfile(fullfile(a,'manifest.json')));
scoreNames={'performance-forecasting-topRanked-demo.csv', ...
    'performance-forecasting-Ensemble-demo.csv','performance-forecasting-byHorizon-demo.csv'};
for j=1:3, writeText(fullfile(a,scoreNames{j}),'first'); end
writeText(fullfile(a,'trajectory.csv'),'observed');
spatialWaveRunExport('finish',a,'forecast',id,struct('scored',true));
info=jsondecode(fileread(fullfile(a,'manifest.json')));
assert(info.scored && strcmp(info.fitRunId,id) && numel(info.files)==4);
assert(strcmp(info.fitRevision,spatialWaveFitRevision()));
other=fullfile('output','performance-forecasting-byHorizon-other.csv');
writeText(other,'other horizon');
b=spatialWaveRunExport('start','forecast',id);
assert(~strcmp(a,b));
writeText(fullfile(b,'trajectory.csv'),'unscored');
spatialWaveRunExport('finish',b,'forecast',id,struct('scored',false),scoreNames);
for j=1:3
    assert(~isfile(fullfile('output',scoreNames{j})));
    assert(strcmp(fileread(fullfile(a,scoreNames{j})),'first'));
end
assert(strcmp(fileread(other),'other horizon'));
assert(strcmp(fileread(fullfile('output','trajectory.csv')),'unscored'));
assert(strcmp(fileread(fullfile(a,'trajectory.csv')),'observed'));
assert(numel(dir(fullfile('output','runs','superseded-*')))==1);
try
    spatialWaveRunExport('finish',b,'forecast',id,struct());
    error('A second publication succeeded.');
catch err
    assert(strcmp(err.identifier,'SpatialWave:RunExport'));
end
try
    spatialWaveRunExport('start','fit','../escape');
    error('An invalid fit ID was accepted.');
catch err
    assert(strcmp(err.identifier,'SpatialWave:RunExport'));
end
fprintf('PASS testRunExports\n');
end

function writeText(file,body)
fid=fopen(file,'w');
assert(fid>=0);
fprintf(fid,'%s',body);
assert(fclose(fid)==0);
end

function restore(here,previous,work)
cd(here);
path(previous);
rmdir(work,'s');
end
