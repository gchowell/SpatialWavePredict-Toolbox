function [files,issue,scores] = make_readme_figures(outbreakx,caddate1,forecastingperiod,weight_type1,folder,includeRt)
%MAKE_README_FIGURES Regenerate a gallery from one completed SpatialWave fit.
%   [files,issue,scores] = make_readme_figures()
%   files = make_readme_figures(area,origin,horizon,weight,folder,includeRt)
%
% Run Run_SW_subepidemicFramework first. Empty or omitted inputs use options.m
% and options_forecast.m. The default folder is ../docs/images/sw23-matlab.
% The plotting drivers reuse their standard numbered windows. Use a fresh
% MATLAB session if you have other work in those windows.
%
% files contains only PNGs made by this call. The historical name ensembles.png
% is figure 11 (individual ranks with prediction intervals). The actual mixtures
% are in ensemble_forecasts.png (forecast figure 500). The threshold panel
% comes from this fit's saved numeric profile when refinement was possible.
% Set includeRt=true only after configuring the generation interval in
% options_Rt_sw.m. The default is false.
%
% issue identifies the new forecast archive in output/runs/<fitRunId>/<forecast>.
% scores is the by-horizon score matrix, empty for an unscored forecast.

global method1 npatches_fixed onset_fixed dist1 smoothfactor1 calibrationperiod1
[cumulative,area,origin,region,disease,kind,DT,firstDate,~,starts,top,B,flag,decline]=options();
[~,~,horizon,weight]=options_forecast();
if nargin<1 || isempty(outbreakx), outbreakx=area; end
if nargin<2 || isempty(caddate1), caddate1=origin; end
if nargin<3 || isempty(forecastingperiod), forecastingperiod=horizon; end
if nargin<4 || isempty(weight_type1), weight_type1=weight; end
if nargin<5 || isempty(folder), folder=fullfile('..','docs','images','sw23-matlab'); end
if nargin<6 || isempty(includeRt), includeRt=false; end
validateattributes(outbreakx,{'numeric'},{'scalar','integer','positive','finite'});
validateattributes(forecastingperiod,{'numeric'},{'scalar','integer','nonnegative','finite'});
validateattributes(includeRt,{'numeric','logical'},{'scalar','binary'});
weight_type1=ensembleWeightRule(weight_type1);
caddate1=char(caddate1);

% Check both the completed rank set and the active search and bootstrap
% settings. Some settings (including the seed) are absent from the filename.
switch DT
    case 1, unit='daily';
    case 7, unit='weekly';
    case 365, unit='yearly';
    otherwise, error('SpatialWave:InvalidSettings','Use DT = 1, 7 or 365.');
end
tag=strcat(unit,'-',disease,'-',kind,'-',region,'-state-',num2str(outbreakx),'-',caddate1);
fit=spatialWaveFitRecord('files',tag,npatches_fixed,onset_fixed,decline,smoothfactor1, ...
    flag,method1,spatialWaveErrorStructure(method1,dist1),calibrationperiod1);
record=spatialWaveFitRecord('read',fit,cumulative,outbreakx,firstDate,DT,caddate1,region,disease,kind);
spatialWaveFitRecord('validate',fit,record,record.calibrationFingerprint,[B starts top]);
screen=load(fit.screen,'-mat','fitRunId','refinementProfile');
checkRun(record,screen);

% Stage the images so a failed fit report or forecast leaves the old gallery
% undisturbed. Never search ./output for a similarly named or recent PNG.
if ~isfolder(folder), mkdir(folder); end
stage=tempname(folder);
mkdir(stage);
clean=onCleanup(@() rmdir(stage,'s')); %#ok<NASGU>
windows=protectWindows(record.numModels,includeRt); %#ok<NASGU>
names={};
plotRankings_SW_subepidemicFramework(outbreakx,caddate1);
names=savePanel(names,99,stage,'relativelikelihood.png',[1500 450]);
names=savePanel(names,100,stage,'rankings.png',[1500 900]);

plotFit_SW_subepidemicFramework(outbreakx,caddate1);
names=savePanel(names,101,stage,'model_fit.png',[1700 850]);
names=savePanel(names,300,stage,'performance_calibration.png',[1200 800]);
names=savePanel(names,400,stage,'parameters.png',[1200 900]);

% Fit figures 400 and 500 have different meanings in a forecast. Remove
% them explicitly, including when a one-rank forecast has no ensemble.
delete(findobj(0,'Type','figure','Number',400));
delete(findobj(0,'Type','figure','Number',500));
[~,~,~,scores,~,~,~,issue]=plotForecast_SW_subepidemicFramework( ...
    outbreakx,caddate1,forecastingperiod,weight_type1);
checkRun(record,issue);
names=savePanel(names,10,stage,'forecasts.png',[1500 900]);
names=savePanel(names,11,stage,'ensembles.png',[1500 900]);
if record.numModels>1
    names=savePanel(names,500,stage,'ensemble_forecasts.png',[1500 500*ceil((record.numModels-1)/3)]);
end
if ~isempty(scores)
    names=savePanel(names,400,stage,'performance_forecast.png',[1200 800]);
    if record.numModels>1
        names=savePanel(names,401,stage,'performance_ensemble.png',[1200 800]);
    end
end
if includeRt
    plotReproductionNumber_SW(outbreakx,caddate1,forecastingperiod);
    names=savePanel(names,600,stage,'reproductionnumber.png',[1500 900]);
end
if isfield(screen,'refinementProfile') && ~isempty(screen.refinementProfile)
    fig=plotSpatialWaveThresholdSensitivity(screen.refinementProfile,method1,[],[],[],'off');
    closeProfile=onCleanup(@() delete(fig)); %#ok<NASGU>
    names{end+1,1}='threshold_sensitivity.png';
    writePng(fig,fullfile(stage,names{end}));
end
checkRun(record,loadSpatialWaveFinalRanking(fit.screen));
files=cell(size(names));
for j=1:numel(names)
    files{j}=fullfile(folder,names{j});
    movefile(fullfile(stage,names{j}),files{j},'f');
end
fprintf('\n%d figure file(s) written to %s for fit %s and issue %s:\n', ...
    numel(files),folder,issue.fitRunId,issue.forecast);
fprintf('  %s\n',files{:});
end

function checkRun(record,other)
if ~strcmp(record.fitRunId,other.fitRunId)
    error('SpatialWave:IncompleteFit','The fit changed during figure generation. Run the exporter again.');
end
end

function names=savePanel(names,number,folder,name,sz)
fig=findobj(0,'Type','figure','Number',number);
if ~isscalar(fig)
    error('SpatialWave:GalleryFigure','Expected figure %d for %s.',number,name);
end
set(fig,'Color','w','Units','pixels','Position',[100 100 sz]);
writePng(fig,fullfile(folder,name));
names{end+1,1}=name;
end

function writePng(fig,target)
drawnow
if exist('exportgraphics','file')
    exportgraphics(fig,target,'Resolution',150);
else
    set(fig,'PaperPositionMode','auto');
    driver='-dpng';
    if exist('OCTAVE_VERSION','builtin') && strcmp(graphics_toolkit(fig),'gnuplot')
        driver='-dpngcairo';
    end
    print(fig,target,driver,'-r150');
end
end

function guard=protectWindows(n,includeRt)
% The ranking and forecast drivers call close all. Hide unrelated handles
% for the duration of those calls and restore their visibility even on error.
reserved=[10 11 99 100 (101:100+n) (201:200+n) 300 400 401 500];
if includeRt, reserved(end+1)=600; end
prior=findall(0,'Type','figure');
keep=false(size(prior));
for j=1:numel(prior)
    number=get(prior(j),'Number');
    if isempty(number) || ~ismember(number,reserved)
        keep(j)=strcmp(get(prior(j),'HandleVisibility'),'on');
    elseif ~strcmp(get(prior(j),'HandleVisibility'),'on')
        error('SpatialWave:GalleryFigure','Figure %d is in use by a hidden window.',number);
    end
end
prior=prior(keep);
show=get(0,'ShowHiddenHandles');
guard=onCleanup(@() restoreWindows(prior,show));
set(0,'ShowHiddenHandles','off');
if ~isempty(prior), set(prior,'HandleVisibility','off'); end
end

function restoreWindows(prior,show)
set(0,'ShowHiddenHandles',show);
for j=1:numel(prior)
    if ishghandle(prior(j)), set(prior(j),'HandleVisibility','on'); end
end
end
