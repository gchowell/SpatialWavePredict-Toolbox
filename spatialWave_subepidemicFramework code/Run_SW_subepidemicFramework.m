
% <============================================================================>
% < Author: Gerardo Chowell  ==================================================>
% <============================================================================>

function outcome=Run_SW_subepidemicFramework(outbreakx_pass,caddate1_pass)
% Optional result, one per area. A successful fit has a new runId and
% archiveDir pointing to its complete files and manifest.json.
% A skipped fit returns success=false and explains why no model was saved.

% <============================================================================>
% <=================== Declare global variables =======================================>
% <============================================================================>

global method1 %LSQ=0, MLE Poisson=1, Pearson chi-squared=2, MLE (Neg Binomial)=3,MLE (Neg Binomial)=4, MLE (Neg Binomial)=5

global npatches_fixed

global onset_fixed

global dist1
global factor1
global smoothfactor1
global calibrationperiod1


% <============================================================================>
% <=================== Load parameter values supplied by user =================>
% <============================================================================>

[cumulative1_INP,outbreakx_INP, caddate1_INP, cadregion_INP, caddisease_INP,datatype_INP, DT_INP, datevecfirst1_INP, datevecend1_INP, numstartpoints_INP,topmodelsx_INP, M_INP,flag1_INP,typedecline2_INP]=options


% <=================================================================================>
% <================================ Datasets properties =============================>
% <==================================================================================>


if exist('outbreakx_pass','var')==1

    outbreakx=outbreakx_pass;
else
    outbreakx=outbreakx_INP;

end

if exist('caddate1_pass','var')==1

    caddate1=caddate1_pass;
else
    caddate1=caddate1_INP;

end


% Revision SW-1. Several areas: each area is fitted and saved as if the driver
% had been called for that area alone. Before, the data matrix was cleared
% after the first area, so the second one failed, and the output file names
% were built from the whole vector outbreakx.
outcome=repmat(struct('area',[],'success',false,'reason','','runId','','archiveDir',''),1,numel(outbreakx));
if numel(outbreakx)>1
    for iArea=1:numel(outbreakx)
        outcome(iArea)=Run_SW_subepidemicFramework(outbreakx(iArea),caddate1);
    end
    return
end

% Revision SW-1. The error structure that goes with the estimation method,
% the same in the fit and in the plotting and forecast scripts, and a check
% of all settings before anything is fitted.
dist1=spatialWaveErrorStructure(method1,dist1);
labels=spatialWaveCriterionLabels(method1);
% Revision SW-5: the day-of-week adjustment is for daily data.
weekdayCheck=spatialWaveFitSettings();
if weekdayCheck.weekdayAdjustment && DT_INP~=1
    error('SpatialWave:InvalidSettings', ...
        'weekdayAdjustment = true (options_fit_settings_sw.m) is for daily data; options.m has DT = %g.',DT_INP);
end
checkSpatialWaveSettings(struct('method1',method1,'dist1',dist1,'flag1',flag1_INP, ...
    'typedecline2',typedecline2_INP,'npatches_fixed',npatches_fixed,'onset_fixed',onset_fixed, ...
    'smoothfactor1',smoothfactor1,'calibrationperiod1',calibrationperiod1, ...
    'numstartpoints',numstartpoints_INP,'topmodelsx',topmodelsx_INP,'B',M_INP,'DT',DT_INP, ...
    'cumulative1',cumulative1_INP,'outbreakx',outbreakx));

cadregion=cadregion_INP; % string indicating the region of the time series (USA, Chile, Mexico, Nepal, etc)

caddisease=caddisease_INP; % string indicating the name of the disease

datatype=datatype_INP; % string indicating the nature of the data (cases, deaths, hospitalizations, etc)

DT=DT_INP; % temporal resolution in days (1=daily data, 7=weekly data, 365= yearly data).

cumulative1=cumulative1_INP;

if DT==1
    cadtemporal='daily';
elseif DT==7
    cadtemporal='weekly';
elseif DT==365
    cadtemporal='yearly';
end


if cumulative1==1
    % Name of the file containing the cumulative time series data (rows=time, cols=regions)
    datafilename1=strcat('cumulative-',cadtemporal,'-',caddisease,'-',datatype,'-',cadregion,'-',caddate1,'.txt'); %data file with all time series across areas/regions
else
    datafilename1=strcat(cadtemporal,'-',caddisease,'-',datatype,'-',cadregion,'-',caddate1,'.txt'); %data file with all time series across areas/regions
end

% Name of the file for the adjusted incidence data file for a specific region and
% after removing early zeros.
datafilename2=strcat(cadtemporal,'-',caddisease,'-',datatype,'-',cadregion,'-state-',num2str(outbreakx),'-',caddate1,'.txt'); % specific adjusted data file for a given region/area

datevecfirst1=datevecfirst1_INP; % date corresponding to the first data point in time series data
if DT==365
    spatialWaveSnapshotRows(datevecfirst1,DT,caddate1);
end

datevecend1=datevecend1_INP; % date of the most recent data file in format [year_number month_number day_number]. This data file is accessed to assess forecast performance

% <============================================================================>
% <============================Adjustments to data =================================>
% <============================================================================>

%smoothfactor1=1; % <smoothfactor1>-day rolling average smoothing of the case series

%calibrationperiod1=90; % calibrates model using the most recent <calibrationperiod1> days  where calibrationperiod1<length(data1)

% <=============================================================================>
% <=========================== Statistical method ====================================>
% <=============================================================================>

%method1=0; % Type of estimation method: 0 = LSQ

% LSQ=0,
% MLE Poisson=1,
% Pearson chi-squared=2,
% MLE (Neg Binomial)=3, with VAR=mean+alpha*mean;
% MLE (Neg Binomial)=4, with VAR=mean+alpha*mean^2;
% MLE (Neg Binomial)=5, with VAR=mean+alpha*mean^d;

% Define dist1 which is the type of error structure:
% switch method1
%
%     case 0
%
%         dist1=0; % Normnal distribution to model error structure
%
%        %dist1=1; % error structure type (Poisson=1; NB=2)
%
%         %factor1=1; % scaling factor for VAR=factor1*mean
%
%     case 3
%         dist1=3; % VAR=mean+alpha*mean;
%
%     case 4
%         dist1=4; % VAR=mean+alpha*mean^2;
%
%     case 5
%         dist1=5; % VAR=mean+alpha*mean^d;
%
% end

numstartpoints=numstartpoints_INP; % Number of initial guesses for optimization procedure using MultiStart

topmodelsx=topmodelsx_INP; % number of best fitting models (based on AICc) that will be generated to derive an ensemble model

M=M_INP; % number of bootstrap realizations to characterize parameter uncertainty


% <==============================================================================>
% <========================= Mathematical model =====================================>
% <==============================================================================>

%npatches_fixed=4; % maximum number of subepidemics considered in epidemic wave model fit

if npatches_fixed==1
    topmodelsx=1;
end


flag1=flag1_INP; %type of growth model used to describe a subepidemic

% 0 = GGM
% 1 = GLM
% 2 = GRM
% 3 = LM
% 4 = Richards

%onset_fixed=0; % flag to indicate if the onset timing of subepidemics fixed at time 0 (onset_fixed=1) or not (onset_fixed=0).

typedecline2=typedecline2_INP; % 1=exponential decline in subepidemic size; 2=power-law decline in subepidemic size



% <==============================================================================>
% <============ Load data and proceed to parameter estimation ================================>
% <==============================================================================>

% SW-21. Invalidate the old completion record before any skip or new write.
outcome.area=outbreakx;
fitFiles=spatialWaveFitRecord('files',datafilename2(1:end-4),npatches_fixed,onset_fixed, ...
    typedecline2,smoothfactor1,flag1,method1,dist1,calibrationperiod1);
fitRunId=spatialWaveFitRecord('begin',fitFiles);
data=load(strcat('./input/',datafilename1)); % load time series dataset (rows=time, cols=regions/areas)

if isempty(data)
    error('The dataset is empty')
end
if outbreakx>size(data,2)
    error('SpatialWave:InvalidSettings', ...
        'outbreakx = %d, but the data file %s has %d column(s).',outbreakx,datafilename1,size(data,2));
end

dataprov=data';

spatialWaveSnapshotRows(datevecfirst1,DT,caddate1,size(data,1));
timelags=0; % keeps track of the epidemic onset timing (nonzero case)

for outbreak1=outbreakx

    close all

    % Revision SW-2. Random seed (setting rngSeed) and the settings of the
    % fitting layer; both are saved with the results of each ranked model.
    rngInfo=spatialWaveSeed(sprintf('Fit of area %d',outbreak1));
    fitSettings=spatialWaveFitSettings();
    fitRevision=spatialWaveFitRevision();
    % Revision SW-3: the number of top models asked for, before it is reduced
    % to the number of candidates; spatialWaveRollingForecast.m compares it.
    topmodelsRequested=topmodelsx;

    % Use the same validated input flag as the filename builder and getData.
    data1=dataprov(outbreak1,:)';
    calibrationFingerprint=spatialWaveFitRecord('fingerprint',data1,outbreak1,datevecfirst1, ...
        DT,cumulative1,calibrationperiod1,datafilename2(1:end-4));
    if cumulative1==1
        data1=[data1(1);diff(data1)]; % Convert cumulative counts to incidence.
    end

    clear dataprov
    clear data

    % <==================================================================================>
    % <========================= select length of the calibration period ==============================>
    % <==================================================================================>

    % select length of the calibration period
    if calibrationperiod1<length(data1)

        data1(1:1:end-calibrationperiod1)=0;

    end

    %plot(data1)
    %hold on

    % <=============================================================================================>
    % <========== remove early zeros until a non-zero data point is found in the time series===============================>
    % <=============================================================================================>

    index1=find(data1>0);

    if isempty(index1)
        error('SpatialWave:EmptySeries', ...
            'Area %d has no positive observation in the calibration period.',outbreak1);
    end

    data1=data1(index1(1):end,1);

    timelags=index1(1)-1;


    %     if 0
    %         % remove early low testing period and start from the monotonic increasing trend
    %
    %         [max2, index2]=max(data1);
    %
    %         [min1, index1]=min(data1(1:index2));
    %         [max2, index2]=max(data1(index1:end));
    %
    %         index2=index1+index2-1;
    %
    %         [index1, min1]=find(data1(1:index2)==min1);
    %         index1=index1(length(index1));
    %
    %
    %         if index1<index2
    %             data1=data1(index1:end);
    %
    %             timelags=timelags+index1(1)-1;
    %
    %         else
    %             data1=[];
    %             length(data1)
    %             outbreak1
    %             'small number of data points..1'
    %
    %             continue
    %         end
    %
    %         if data1(1)==0
    %             data1=data1(2:end,1);
    %             timelags=timelags+1;
    %         end
    %     end

    outbreakx

    caddate1

    data1



    % <=============================================================================================>
    % <================ If time series is too short, do not proceed further ==========================================>
    % <=============================================================================================>

    if length(data1)<8
        % Distinguish an insufficient configured window from a short series.
        [lowerBound,upperBound]=spatialWaveSearchSpace(data1,flag1,method1,fitSettings);
        k=get_nparams(method1,dist1,1,flag1,1,onset_fixed,upperBound>lowerBound);
        if calibrationperiod1-1<=k+1
            error('SpatialWave:TooManyParameters', ...
                'The calibration period must contain at least %d observations for this model.',k+3);
        end
        outcome.reason=sprintf(['Area %d has only %d observations after trimming. ' ...
            'At least eight are required. No fit was saved.'],outbreak1,length(data1));
        warning('SpatialWave:SeriesTooShort','%s',outcome.reason);
        continue
    end


    % <==============================================================================================>
    % <================ Save adjusted incidence data file for further analysis ========================================>
    % <==============================================================================================>

    data1=[(0:1:length(data1)-1)' data1];

    %save(datafilename1,'data1','-ascii')

    data=data1;

    t_window=1:length(data(:,1));

    data1=data(t_window',:)

    %plot(data(:,1),data(:,2),'ko')


    % <=======================================================================================>
    % <===================== Derive the best fitting sub-epidemic models ==================================>
    % <=======================================================================================>

    [RMSESx,PS,npatches,onset_thr,typedecline1,~]=fittingModifiedLogisticFunctionPatchABC(datafilename2,data1,DT,t_window,M,flag1,typedecline2,numstartpoints,true,fitRunId,calibrationFingerprint);

    % Deduplicate the search table once, with parameter/score alignment.
    [RMSESx,searchUniqueIndex]=unique(RMSESx,'rows','stable');
    PS=PS(searchUniqueIndex,:);
    % Candidates the data cannot support (AICc = Inf, more parameters than
    % n-1 observations allow) are never selected (revision SW-1).
    supportedRows=isfinite(RMSESx(:,4));
    RMSESx=RMSESx(supportedRows,:);
    PS=PS(supportedRows,:);
    topmodelsx=min(topmodelsx,size(RMSESx,1));
    if topmodelsx<1
        error('SpatialWave:NoSelectedFits','No valid selected models are available.');
    end
    AICmin=min(RMSESx(:,4));
    relativelik_i=exp((AICmin-RMSESx(:,4))/2);

    % Stage in search-selection order. Final rank names are assigned only
    % after ALL selected accepted curves have their own recomputed AICc.
    % No additional model optimization or bootstrap pass is introduced.
    stageDir=tempname('./output');
    mkdir(stageDir);
    stagedFiles=cell(topmodelsx,1);
    finalFiles=cell(topmodelsx,1);

    for rank1=1:topmodelsx
        
        [Phatss,npatches,onset_thr,typedecline1,curves,bestfit,data1,P0,AICc_best,RelLik_best,factor1,d,fitResult,bootstrapDiagnostics]=fittingModifiedLogisticFunctionPatchMultiple(RMSESx,relativelik_i,PS,data1,DT,t_window,M,flag1,numstartpoints,rank1);
  
        cadfilename1=[fitFiles.prefix num2str(rank1) '.mat'];
        finalFiles{rank1}=cadfilename1;
        stageFile=fullfile(stageDir,sprintf('selected-%d.mat',rank1));
        stagedFiles{rank1}=stageFile;
        save(stageFile,'-mat')
        
        strcat('selected-model-',num2str(rank1),'-complete!')
    end

    finalRanking=finalizeSpatialWaveFits(stagedFiles,finalFiles,fitFiles.complete,fitFiles);
    % Keep the committed rank set, including the original screen and settings.
    archiveInfo=struct('area',outbreakx,'origin',caddate1,'source',datafilename1, ...
        'fitSettings',fitSettings,'numstartpoints',numstartpoints,'B',M, ...
        'flag1',flag1,'method1',method1,'dist1',dist1,'calibrationperiod1',calibrationperiod1, ...
        'npatches_fixed',npatches_fixed,'onset_fixed',onset_fixed, ...
        'typedecline2',typedecline2,'smoothfactor1',smoothfactor1);
    try
        outcome.archiveDir=spatialWaveRunExport('fit',fitFiles,finalRanking,archiveInfo);
    catch archiveError
        delete(fitFiles.complete);
        rethrow(archiveError);
    end
    outcome.success=true;
    outcome.runId=finalRanking.fitRunId;
    rmdir(stageDir,'s');

    % Revision SW-2. Report (do not remove) ranked models with the same curve
    % over the calibration period, including matched decline laws.
    % See spatialWaveSameCurveModels.m.
    sameCurvePairs=spatialWaveSameCurveModels(finalRanking.fits);
    if ~isempty(sameCurvePairs)
        warning('SpatialWave:SameCurveModels', ...
            ['Ranked models %s have the same fitted curve over the calibration period. Unreached thresholds ', ...
             'or equivalent decline laws can give the same curve but different forecasts. ', ...
             'Check the structural diagnostics before interpreting the ranking.'], ...
            strjoin(arrayfun(@(k) sprintf('%d and %d',sameCurvePairs(k,1),sameCurvePairs(k,2)), ...
            (1:size(sameCurvePairs,1)),'UniformOutput',false),', '));
    end
    fprintf(['Final ranks cover %d selected/refitted models. ' ...
        'The complete search-stage ranking remains in the ABC file.\n'], ...
        finalRanking.numModels);
    RMSESx=finalRanking.RMSES;
    PS=finalRanking.PS;
    relativelik_i=finalRanking.relativelik_i;
    evidenceRatio=finalRanking.evidenceRatio;
    % Display FINAL scores and likelihoods, not stale search-stage values.
    if 1  %plot relative likelihoods of the models

        figure(99)

        subplot(1,3,1)
        line1=plot(RMSESx(1:topmodelsx,4),'ko-')

        set(line1,'LineWidth',2)

        xlabel('Rank among selected refits')
        ylabel(labels.score_title)
        set(gca,'FontSize', 24);
        set(gcf,'color','white')


        subplot(1,3,2)

        line1=plot(relativelik_i(1:topmodelsx),'ko-')

        set(line1,'LineWidth',2)

        xlabel('Rank among selected refits')
        ylabel(labels.support_title)
        set(gca,'FontSize', 24);
        set(gcf,'color','white')


        subplot(1,3,3)

        %deltas=AICc_bests-AICc_bests(1);

        evidenceRatio=1./relativelik_i(1:topmodelsx);

        line1=plot(evidenceRatio,'ko-')

        set(line1,'LineWidth',2)

        xlabel('Rank among selected refits')
        ylabel(labels.ratio_title)
        set(gca,'FontSize', 24);
        set(gcf,'color','white')


    end


    
end

clear RMSESx PS P
clear Phatss curves bestfit data1 P0 AICc_best RelLik_best d relativelik_i evidenceRatio
