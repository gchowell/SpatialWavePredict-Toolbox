function R = runSpatialWaveExample(name,mode)
%RUNSPATIALWAVEEXAMPLE Check or fit a bundled example and export its diagnostics.
%   R = runSpatialWaveExample()                % active options.m, normally USA
%   R = runSpatialWaveExample('sars','check') % settings and data only
%   R = runSpatialWaveExample('mpox')         % fresh fit, reports and forecast
%   Names: usa, usa6, tutorial, sars, fmd, mpox, mpx, yearly.
%
% The active run uses the code folder. Named alternatives run in a new
% working directory under output/examples without replacing your options.
% All paths returned by a completed run are absolute. Use a fresh session
% for plotting because the toolbox reuses numbered figures.

if nargin<1 || isempty(name), name='usa'; end
if nargin<2 || isempty(mode), mode='run'; end
name=validatestring(name,{'usa','usa6','tutorial','sars','fmd','mpox','mpx','yearly'});
mode=validatestring(mode,{'check','run'});
code=fileparts(mfilename('fullpath'));
oldFolder=pwd;
oldPath=path;
checkOnly=strcmp(mode,'check');
work=code;
temporary='';
if ~strcmp(name,'usa')
    if checkOnly
        work=tempname;
        temporary=work;
    else
        parent=fullfile(code,'output','examples');
        if ~isfolder(parent), mkdir(parent); end
        [~,stamp]=fileparts(tempname(parent));
        work=fullfile(parent,[name '-' stamp]);
    end
    mkdir(work);
end
global method1 npatches_fixed onset_fixed dist1 smoothfactor1 calibrationperiod1 factor1
savedGlobals={method1,npatches_fixed,onset_fixed,dist1,smoothfactor1,calibrationperiod1,factor1};
restore=onCleanup(@() leaveExample(oldFolder,oldPath,temporary,savedGlobals)); %#ok<NASGU>
addpath(code,'-begin');
if ~strcmp(name,'usa')
    preset=name;
    if strcmp(name,'sars'), preset='SARS'; end
    copyfile(fullfile(code,'option_presets',['options_' preset '.m']),fullfile(work,'options.m'));
end
cd(work);
clear options options_forecast options_fit_settings_sw
rehash
if ~strcmp(which('options'),fullfile(pwd,'options.m'))
    error('SpatialWave:ExamplePath','MATLAB resolved a different options.m.');
end

[cum,area,origin,region,disease,kind,dt,first,last,starts,top,B,flag,decline]=options();
[score,~,horizon,weight]=options_forecast();
switch name
    case {'sars','fmd'}, horizon=14;
    case {'mpox','mpx','yearly'}, horizon=4;
    case {'usa6','tutorial'}, horizon=30;
end
S=spatialWaveFitSettings();
dist1=spatialWaveErrorStructure(method1,dist1);
cfg=struct('method1',method1,'dist1',dist1,'flag1',flag,'typedecline2',decline, ...
    'npatches_fixed',npatches_fixed,'onset_fixed',onset_fixed,'smoothfactor1',smoothfactor1, ...
    'calibrationperiod1',calibrationperiod1,'numstartpoints',starts,'topmodelsx',top, ...
    'B',B,'DT',dt,'cumulative1',cum,'outbreakx',area);
checkSpatialWaveSettings(cfg);
validateattributes(area,{'numeric'},{'scalar','positive','integer'});
validateattributes(horizon,{'numeric'},{'scalar','positive','integer'});
weight=ensembleWeightRule(weight);
if S.weekdayAdjustment && (dt~=1 || smoothfactor1~=1)
    error('SpatialWave:ExampleWeekday','Use weekday adjustment only for unsmoothed daily examples.');
end
freq={'daily','weekly','yearly'};
unit=freq{find([1 7 365]==dt,1)};
stem=strjoin({unit,disease,kind,region},'-');
if cum, stem=['cumulative-' stem]; end
sources={[stem '-' origin '.txt']};
if score, sources{2}=[stem '-' datestr(datenum(last),'mm-dd-yyyy') '.txt']; end
y=load(fullfile(code,'input',sources{1}));
n=size(y,1);
spatialWaveSnapshotRows(first,dt,origin,n);
y=y(:,area);
if cum, y=[y(1);diff(y)]; end
y=y(max(1,end-calibrationperiod1+1):end);
firstPositive=find(y>0,1);
assert(~isempty(firstPositive),'No positive calibration observations.');
y=y(firstPositive:end);
assert(numel(y)>=8 && all(isfinite(y)), 'Insufficient usable calibration observations.');
[~,info]=spatialWaveFitSeries(y,smoothfactor1,method1,S);
spatialWaveWeekdayFactors(y,S,info);
if score
    v=load(fullfile(code,'input',sources{2}));
    spatialWaveSnapshotRows(first,dt,last,size(v,1),true);
    v=v(:,area);
    if cum, v=[v(1);diff(v)]; end
    if numel(v)<n+horizon || any(~isfinite(v(n+(1:horizon))))
        error('SpatialWave:ExampleTargets','The requested example horizon lacks complete verification data.');
    end
end
R=struct('name',name,'area',area,'origin',origin,'rows',n,'fittedRows',numel(y), ...
    'horizon',horizon,'weight',weight,'options',cfg,'fitSettings',S,'scoring',logical(score));
fprintf('%s, column %d through %s. Fit %d observations, forecast %d. Method %d, noise %d, B=%d.\n', ...
    name,area,origin,numel(y),horizon,method1,dist1,B);
if checkOnly, return, end

if ~strcmp(work,code)
    mkdir('input');
    for k=1:numel(sources)
        copyfile(fullfile(code,'input',sources{k}),fullfile('input',sources{k}));
    end
end
if ~isfolder('output'), mkdir('output'); end
R.workDir=work;
fit=Run_SW_subepidemicFramework(area,origin);
if ~fit.success, error('SpatialWave:ExampleFit','The fit did not complete. %s',fit.reason); end
runDir=fullfile(work,'output','runs',fit.runId);
R.fitDir=fullfile(runDir,'fit');
R.figureDir=fullfile(runDir,'figures');
[R.files,issue,R.scores]=make_readme_figures(area,origin,horizon,weight,R.figureDir);
if ~strcmp(issue.fitRunId,fit.runId)
    error('SpatialWave:ExampleFit','A different fit was used during export. Use separate working folders.');
end
R.forecastDir=fullfile(runDir,issue.forecast);
R.fullHorizon=[];
if ~isempty(R.scores), R.fullHorizon=R.scores(R.scores(:,2)==horizon,:); end
fprintf('Example figures saved in %s\n',R.figureDir);
end

function leaveExample(folder,oldPath,temporary,previous)
global method1 npatches_fixed onset_fixed dist1 smoothfactor1 calibrationperiod1 factor1
[method1,npatches_fixed,onset_fixed,dist1,smoothfactor1,calibrationperiod1,factor1]=previous{:};
cd(folder);
path(oldPath);
clear options options_forecast options_fit_settings_sw
if ~isempty(temporary) && isfolder(temporary), rmdir(temporary,'s'); end
end
