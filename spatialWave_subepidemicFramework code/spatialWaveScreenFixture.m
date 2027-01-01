function [screen,cleanup]=spatialWaveScreenFixture()
%SPATIALWAVESCREENFIXTURE Run production searches in a temporary directory.
% Keep cleanup alive for the whole test so paths, globals, settings and the
% random state are restored, including when a test assertion fails.
previous=pwd;
oldPath=path;
state=rng;
globals=captureGlobals();
folder=tempname;
mkdir(folder);
cleanup=onCleanup(@() restore(previous,oldPath,state,globals,folder));
addpath(fileparts(mfilename('fullpath')));
cd(folder);
mkdir output
fid=fopen('options_fit_settings_sw.m','w');
assert(fid>=0);
fprintf(fid,'function U=options_fit_settings_sw()\nload(''controls.mat'',''U'');\nend\n');
fclose(fid);
clear options_fit_settings_sw
rehash
screen=@runScreen;
end

function [s,file]=runScreen(U,y,cap,fixed,flag,method,name)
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
