function testSpatialWaveAdaptiveThreshold(native,checkExport)
%TESTSPATIALWAVEADAPTIVETHRESHOLD Exercise the actual search and saved files.
%   testSpatialWaveAdaptiveThreshold() uses fixed rates in MATLAB or Octave.
%   testSpatialWaveAdaptiveThreshold(false,true) also verifies PNG export.
%   testSpatialWaveAdaptiveThreshold(true) exercises MATLAB MultiStart.
if nargin<1, native=false; end
if nargin<2, checkExport=false; end
previous=pwd;
oldPath=path;
state=rng;
globals=captureGlobals();
folder=tempname;
mkdir(folder);
cleanup=onCleanup(@() restore(previous,oldPath,state,globals,folder)); %#ok<NASGU>
addpath(fileparts(mfilename('fullpath')));
cd(folder);
mkdir output
fid=fopen('options_fit_settings_sw.m','w');
assert(fid>=0);
fprintf(fid,'function U=options_fit_settings_sw()\nload(''controls.mat'',''U'');\nend\n');
fclose(fid);
clear options_fit_settings_sw
rehash
U=struct('useParallel',false,'rLB',2,'rUB',2,'pLB',0,'pUB',0);
checkSettings(U);
U.adaptiveThreshold=true;
U.plotThresholdSensitivity=checkExport;
if native
    U.rLB=1.9;
    U.rUB=2.1;
end

% With r=2, p=0 each active component grows linearly. At threshold 8
% component 2 starts at 3.5 and contributes exactly one case in (3,4].
y=[1;2;2;2;3;4*ones(11,1)];
[s,file]=screen(U,y,2,0,0,1,'adaptive');
assert(size(s.RMSES,1)==size(s.coarseRMSES,1));
assert(s.patchCap==2 && s.npatches==2 && s.typedecline1==1);
assert(all(s.RMSES(:,3)==1)); % generalized growth has one family
% With a fitted rate, the stopping tolerances may be met while the grid
% fit is still best. The fixed-rate fixture must improve its grid score.
assert(s.AICmin<=s.coarseRMSES(1,4));
if ~native, assert(s.AICmin<s.coarseRMSES(1,4)); end
assert(isequal(s.P,s.PS(1,:)));
trace=s.refinementProfile;
summary=s.refinementSummary;
assert(~isempty(trace) && size(trace,2)==20 && size(summary,2)==10);
assert(sum(trace(:,10))==size(summary,1));
assert(all(summary(:,6)<=summary(:,5)));
assert(all(summary(:,7)<=s.fitSettings.refineMaxRounds));
assert(all(ismember(summary(:,8),[1 2 3])));
assert(all(trace(trace(:,4)>0,5)>1));
assert(strcmp(s.refinementProfileColumns{6},'AICc'));
for j=1:size(summary,1)
    rows=trace(trace(:,3)==summary(j,3),:);
    assert(rows(1,4)==0 && size(rows,1)<=1+2*summary(j,7));
    chosen=rows(rows(:,10)==1,:);
    assert(size(chosen,1)==1 && chosen(5)==summary(j,4) && chosen(6)==summary(j,6));
    assert(chosen(6)==min(rows(rows(:,8)==1,6)));
    if chosen(6)==rows(1,6), assert(chosen(4)==0 && chosen(5)==rows(1,5)); end
    assert(ismember(chosen([9 5 2 6]),s.RMSES,'rows'));
end
for name={'refinementProfile','refinementSummary'}
    target=[file(1:end-4) '-' name{1} '.csv'];
    fid=fopen(target,'r');
    assert(fid>=0 && strcmp(fgetl(fid),strjoin(s.([name{1} 'Columns']),',')));
    fclose(fid);
    actual=dlmread(target,',',1,0);
    source=s.(name{1});
    assert(isequal(isnan(actual),isnan(source)));
    assert(all(abs(actual(isfinite(source))-source(isfinite(source)))<1e-9));
end
png=[file(1:end-4) '-thresholdSensitivity.png'];
if checkExport
    fid=fopen(png,'rb');
    assert(fid>=0);
    magic=fread(fid,8,'uint8');
    fclose(fid);
    assert(isequal(magic(:).',[137 80 78 71 13 10 26 10]));
else
    assert(~isfile(png));
end

% Compare the score against an independent analytic Poisson likelihood.
t=(0:numel(y)-1)';
rate=s.P(1);
onset=(s.onset_thr-1)/rate;
lambda=rate*(1+diff(max(t-onset,0)));
n=numel(y)-1;
k=1+double(native);
score=2*sum(lambda-y(2:end).*log(lambda)+gammaln(y(2:end)+1))+2*k+2*k*(k+1)/(n-k-1);
assert(abs(score-s.AICmin)<1e-5);
best=trace(trace(:,10)==1 & trace(:,5)==s.onset_thr,:);
assert(size(best,1)==1 && abs(best(7)-onset)<1e-5 && best(11)==best(7));
assert(best(6)==s.AICmin);
assert(any(trace(:,3)==best(3) & trace(:,4)>0 & trace(:,8)==1));
assert(best(17)==2 && best(18)==0 && best(19)==0 && best(20)==best(7));
assert(best(12)==1 && abs(best(13)-2*onset)<1e-5 && abs(best(14)-(n-2*onset))<1e-5);
fprintf('Cap 2, threshold %.8f, score %.8f -> %.8f, second onset %.8f.\n', ...
    s.onset_thr,s.coarseRMSES(1,4),s.AICmin,best(7));
if native
    assert(abs(rate-2)<.02 && any(s.fitDiagnostics(:,11)>0));
    return
end
assert(abs(s.onset_thr-7.95625)<1e-8);
assert(any(trace(:,9)==1) && all(all(isnan(trace(trace(:,9)==1,[7 11])))));
checkBrackets(s);

% Reusing a name must clear old profiles and restore the original grid.
if ~isfile(png), fid=fopen(png,'w'); fclose(fid); end
U.adaptiveThreshold=false;
U.plotThresholdSensitivity=false;
[disabled,sameFile]=screen(U,y,2,0,0,1,'adaptive');
assert(strcmp(sameFile,file));
assert(isequal(disabled.RMSES,s.coarseRMSES) && isequal(disabled.PS,s.coarsePS));
assert(isempty(disabled.refinementProfile) && isempty(disabled.refinementSummary));
assert(~isfile(png) && ~isfile([file(1:end-4) '-refinementProfile.csv']) ...
    && ~isfile([file(1:end-4) '-refinementSummary.csv']));

% A valid wave under a cap of six need not activate six components.
U.adaptiveThreshold=true;
partial=screen(U,[1;2;2;2;2;2;3;4;4;4],6,0,0,1,'partial');
assert(partial.patchCap==6 && partial.npatches==2);
assert(abs(partial.onset_thr-11.9375)<1e-8);
assert(partial.AICmin<partial.coarseRMSES(1,4));
assert(all(partial.refinementProfile(:,1)==6));
row=partial.refinementProfile(partial.refinementProfile(:,5)==partial.onset_thr,:);
assert(row(17)==2 && all(isnan(row(21:24))));
fprintf('Cap 6, two active, threshold %.8f, score %.8f -> %.8f.\n', ...
    partial.onset_thr,partial.coarseRMSES(1,4),partial.AICmin);
single=screen(U,y,1,0,0,1,'single');
sync=screen(U,[3;y(2:end)],3,1,0,1,'sync');
assert(isempty(single.refinementProfile) && isequal(single.coarseRMSES,single.RMSES));
assert(isempty(sync.refinementProfile) && isequal(sync.coarseRMSES,sync.RMSES));
assert(isequal(sort(sync.RMSES(:,1)),[1;2;3]));

% Both decline families get independent budgets under penalized Pearson.
U.rLB=.4; U.rUB=.4; U.pLB=1; U.pUB=1;
U.KLB=100; U.KUB=100; U.qLB=.3; U.qUB=.3;
U.refineMaxMinima=1; U.refineMaxRounds=1;
U.checkPatchLimit=false;
two=screen(U,[1;1;1;2;3;4;6;7;9;11;13;15],3,0,3,2,'pearson');
assert(strcmp(two.refinementProfileColumns{6},'penalized_pearson_chi2'));
assert(strcmp(two.refinementSummaryColumns{5},'coarse_penalized_pearson_chi2'));
assert(isequal(two.refinementSummary(:,2),[1;2]));
assert(all(all(isnan(two.refinementProfile(:,12:14)))));
assert(size(two.RMSES,1)==size(two.coarseRMSES,1));
fprintf('Spatial wave adaptive threshold checks passed.\n');
end

function [s,file]=screen(U,y,cap,fixed,flag,method,name)
global method1 dist1 npatches_fixed onset_fixed smoothfactor1 calibrationperiod1
method1=method; dist1=1; npatches_fixed=cap; onset_fixed=fixed; smoothfactor1=1;
calibrationperiod1=numel(y);
save('controls.mat','U','-mat');
rng(1);
[ranks,params,active,threshold,family,p]=fittingModifiedLogisticFunctionPatchABC( ...
    [name '.txt'],[(0:numel(y)-1)' y],1,1:numel(y),1,flag,[1 2],2,false);
out=dir(fullfile('output',['ABC-*-' name '-*.mat']));
assert(numel(out)==1);
file=fullfile('output',out.name);
s=load(file);
assert(isequal(ranks,s.RMSES) && isequal(params,s.PS));
assert(isequal([active threshold family],ranks(1,1:3)) && isequal(p,params(1,:)));
end

function checkSettings(U)
save('controls.mat','U','-mat');
cfg=spatialWaveFitSettings();
assert(~cfg.adaptiveThreshold && cfg.refineMaxMinima==3 && cfg.refineMaxRounds==10);
assert(~cfg.plotThresholdSensitivity && cfg.checkPatchLimit);
base=struct('fitRevision',spatialWaveFitRevision(),'fitSettings',cfg);
U.plotThresholdSensitivity=true;
U.refineMaxMinima=1;
save('controls.mat','U','-mat');
assert(spatialWaveFitSignature(base));
U.checkPatchLimit=false;
save('controls.mat','U','-mat');
assert(~spatialWaveFitSignature(base));
U.checkPatchLimit=true;
U.adaptiveThreshold=true;
save('controls.mat','U','-mat');
assert(~spatialWaveFitSignature(base));
base.fitSettings.adaptiveThreshold=true;
assert(~spatialWaveFitSignature(base));
base.fitSettings.refineMaxMinima=1;
assert(spatialWaveFitSignature(base));
base.fitSettings=rmfield(base.fitSettings,'refineMaxRounds');
assert(~spatialWaveFitSignature(base));
bad={'adaptiveThreshold',2;'plotThresholdSensitivity',-1;'checkPatchLimit',NaN; ...
    'refineMaxRounds',0;'refineMaxMinima',1.5;'refineAICcTol',Inf;'refineOnsetTol',-1};
for k=1:size(bad,1)
    U.(bad{k,1})=bad{k,2};
    save('controls.mat','U','-mat');
    rejected=false;
    try
        spatialWaveFitSettings();
    catch err
        rejected=strcmp(err.identifier,'SpatialWave:FitSettings');
    end
    assert(rejected);
    U=rmfield(U,bad{k,1});
end
end

function checkBrackets(s)
ctx=s.context;
ctx.dist1=s.dist1;
ctx.firstFitted=s.firstFitted;
ctx.upper=s.thresholdUpper;
ctx.z0=s.z0; ctx.LB=s.LB; ctx.UB=s.UB; ctx.isLog=s.isLog;
cfg=s.fitSettings;
cfg.refineMaxRounds=1;
cfg.refineOnsetTol=1e4;
cfg.refineAICcTol=1e4;
% Failed coarse fits still define the bracket. The ordinary midpoint 0.75
% would duplicate 0. The midpoint above a one-case seed is 1.25.
zero=find(s.fitDiagnostics(:,1)==2 & s.fitDiagnostics(:,2)==0);
info=s.candidateFitInfo(zero);
row=s.coarseRMSES(s.coarseRMSES(:,1)==2 & s.coarseRMSES(:,2)==0,:);
trials=[2 0 1 1;2 1.5 1 0];
[~,~,trace,~,summary]=spatialWaveRefineThresholds(row,s.P,trials,[info;{[]}],ctx,cfg);
assert(isequal(trace(:,5),[0;1.25]) && summary(8)==2);
cfg.checkPatchLimit=false;
[~,~,~,~,summary]=spatialWaveRefineThresholds(row,s.P,trials,[info;{[]}],ctx,cfg);
assert(summary(8)==1);
cfg.checkPatchLimit=true;
% An active-count change must prevent early stopping even with loose
% tolerances. A dormant candidate still receives a finite score.
trials(2,2)=70;
[~,~,trace,~,summary]=spatialWaveRefineThresholds(row,s.P,trials,[info;{[]}],ctx,cfg);
assert(trace(2,9)==1 && isfinite(trace(2,6)) && isnan(trace(2,7)) && summary(8)==2);
% Keep two active components and change only the cap status. At the left
% minimum, a third would activate before the cutoff. At the right probe,
% two remain active but a third would start only after the cutoff.
k=find(s.fitDiagnostics(:,1)==2 & s.fitDiagnostics(:,2)==s.coarseRMSES(1,2));
parent=s.coarseRMSES(1,:);
bounded=[2 parent(2) 1 1;2 28 1 0];
[~,~,probes,~,report]=spatialWaveRefineThresholds(parent,s.P,bounded, ...
    [s.candidateFitInfo(k);{[]}],ctx,cfg);
assert(all(probes(:,9)==2) && probes(1,12)==1 && probes(end,12)==0);
assert(report(8)==2);
% No possible midpoint above the seed.
ctx.upper=1;
[~,~,trace,~,summary]=spatialWaveRefineThresholds(row,s.P,trials(1,:),info,ctx,cfg);
assert(size(trace,1)==1 && isequal(summary(7:8),[0 3]));
% A failed integration contributes no score or onset and cannot win.
ctx.odeOptions.Events=@sin;
[after,~,trace,~,summary]=spatialWaveRefineThresholds(row,s.P,trials,[info;{[]}],ctx,cfg);
assert(isequal(after,row) && trace(2,8)==0 && all(isnan(trace(2,[6 7 11]))));
assert(summary(8)==2);
ctx.odeOptions=s.odeOptions;
cfg.refineOnsetTol=0;
cfg.refineAICcTol=0;
cfg.checkPatchLimit=false;
trials(2,2)=1.5;
for rounds=[5 10]
    cfg.refineMaxRounds=rounds;
    [~,~,~,~,summary]=spatialWaveRefineThresholds(row,s.P,trials,[info;{[]}],ctx,cfg);
    assert(isequal(summary(7:8),[rounds 2]));
end
end

function saved=captureGlobals()
names={'flag1','method1','timevect','ydata','yfit','I0','npatches','onset_thr','typedecline1', ...
    'invasions','timeinvasions','Cinvasions','npatches_fixed','onset_fixed','dist1','factor1', ...
    'smoothfactor1','calibrationperiod1','LBe','UBe'};
existing=whos('global');
saved=struct('names',{names},'existed',ismember(names,{existing.name}),'values',{cell(size(names))});
for i=find(saved.existed)
    eval(['global ' names{i}]);
    saved.values{i}=eval(names{i});
end
end

function restore(previous,oldPath,state,saved,folder)
cd(previous);
clear options_fit_settings_sw
path(oldPath);
rng(state);
for i=1:numel(saved.names)
    name=saved.names{i};
    if saved.existed(i)
        eval(['global ' name]);
        eval([name ' = saved.values{i};']);
    else
        eval(['clear global ' name]);
    end
end
rmdir(folder,'s');
end
