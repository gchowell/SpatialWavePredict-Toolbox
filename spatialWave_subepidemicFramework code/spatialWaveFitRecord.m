function varargout=spatialWaveFitRecord(action,varargin)
%SPATIALWAVEFITRECORD SW-21 identity of a complete calibration run.
% A run starts by invalidating its old FinalFit. The runner writes the
% screen and ranks under one ID, checks them, then publishes FinalFit last.
% Reuse checks the origin file independently of the later verification file.
switch action
    case 'files'
        varargout{1}=fitFiles(varargin{:});
    case 'fingerprint'
        varargout{1}=fingerprint(varargin{:});
    case 'begin'
        files=varargin{1};
        if exist(files.complete,'file')==2
            delete(files.complete);
            if exist(files.complete,'file')==2
                error('SpatialWave:IncompleteFit','Cannot invalidate %s.',files.complete);
            end
        end
        [~,nonce]=fileparts(tempname);
        varargout{1}=[datestr(now,'yyyymmddTHHMMSSFFF') '-' nonce];
    case 'validate'
        validateFiles(varargin{:});
    case 'read'
        varargout{1}=readCompletedFit(varargin{:});
    case 'profile'
        checkProfile(varargin{:});
    case 'check'
        files=varargin{1};
        reason='';
        try
            record=loadSpatialWaveFinalRanking(files.screen);
            validateFiles(files,record,varargin{2:end});
        catch problem
            record=[];
            reason=problem.message;
        end
        varargout={record,reason};
    otherwise
        error('SpatialWave:FitRecord','Unknown fit record action %s.',action);
end
end

function files=fitFiles(tag,n,fixed,decline,smoothing,flag,method,dist,period,folder)
if nargin<10, folder='./output'; end
stem=strcat('original-npatchesfixed-',num2str(n),'-onsetfixed-',num2str(fixed), ...
    '-typedecline-',num2str(sum(decline)),'-smoothing-',num2str(smoothing),'-',tag, ...
    '-flag1-',num2str(flag(1)),'-method-',num2str(method),'-dist-',num2str(dist), ...
    '-calibrationperiod-',num2str(period));
files.screen=fullfile(folder,['ABC-' stem '.mat']);
files.complete=fullfile(folder,['FinalFit-' stem '.mat']);
files.prefix=fullfile(folder,['modifiedLogisticPatch-' stem '-rank-']);
files.tag=tag;
files.period=period;
files.decline=decline(:)';
end

function record=readCompletedFit(files,cumulative,area,firstDate,DT,stamp,region,disease,kind)
% SW-23. Check the complete fit, including ranks outside the requested
% subset, before producing any report. Only the dated origin determines
% calibration. A later verification snapshot is allowed to change.
try
    record=loadSpatialWaveFinalRanking(files.screen);
    if isempty(DT), DT=record.DT; end  % standalone ensemble call
    switch DT
        case 1, frequency='daily';
        case 7, frequency='weekly';
        case 365, frequency='yearly';
        otherwise, error('SpatialWave:IncompleteFit','Unrecognized time step.');
    end
    prefix=strcat(frequency,'-',disease,'-',kind,'-',region);
    tag=strcat(prefix,'-state-',num2str(area),'-',stamp);
    if ~strcmp(files.tag,tag)
        error('SpatialWave:IncompleteFit','Report inputs refer to different origins.');
    end
    originName=strcat(prefix,'-',stamp,'.txt');
    if cumulative, originName=['cumulative-' originName]; end
    path=fullfile('input',originName);
    if exist(path,'file')==2
        origin=load(path);
        key=fingerprint(origin(:,area),area,firstDate,DT,cumulative,files.period,tag);
    else
        % Self-contained archives may lack the source file. The requested
        % area, origin and calendar must still agree with the stored values.
        key=record.calibrationFingerprint;
        key.tag=tag;
        key.area=area;
        key.DT=DT;
        key.firstDate=firstDate(:)';
        key.cumulative=logical(cumulative);
    end
    spatialWaveSnapshotRows(firstDate,DT,stamp,key.nRows);
    validateFiles(files,record,key);
catch problem
    if strcmp(problem.identifier,'SpatialWave:FinalFitResultsRequired'), rethrow(problem); end
    error('SpatialWave:IncompleteFit','Cannot use this saved fit. Rerun Run_SW_subepidemicFramework. %s',problem.message);
end
end

function checkProfile(file,values,method)
% Standalone CSVs remain usable. When the adjacent screen belongs to a
% completed driver fit, require its identity, calibration and numeric trace.
[folder,name,ext]=fileparts(file);
suffix='-refinementProfile';
if ~strncmp(name,'ABC-original-',13) || ~strcmp(ext,'.csv') || ...
        numel(name)<numel(suffix) || ~strcmp(name(end-numel(suffix)+1:end),suffix)
    return
end
stem=name(5:end-numel(suffix));
abc=fullfile(folder,['ABC-' stem '.mat']);
marker=fullfile(folder,['FinalFit-' stem '.mat']);
if ~isfile(abc) && ~isfile(marker), return; end
try
    saved=load(abc,'-mat','fitRunId','refinementProfile');
    if (~isfield(saved,'fitRunId') || isempty(saved.fitRunId)) && ~isfile(marker)
        return  % a low-level screen without a driver run
    end
    first=load(fullfile(folder,['modifiedLogisticPatch-' stem '-rank-1.mat']), ...
        '-mat','calibrationFingerprint','npatches_fixed','onset_fixed','typedecline2', ...
        'smoothfactor1','flag1','method1','dist1','calibrationperiod1','cumulative1', ...
        'outbreak1','datevecfirst1','DT','caddate1','cadregion','caddisease','datatype');
    files=fitFiles(first.calibrationFingerprint.tag,first.npatches_fixed,first.onset_fixed, ...
        first.typedecline2,first.smoothfactor1,first.flag1,first.method1,first.dist1, ...
        first.calibrationperiod1,folder);
    if ~strcmp(files.screen,abc)
        error('SpatialWave:IncompleteFit','Profile filename disagrees with saved fit.');
    end
    record=readCompletedFit(files,first.cumulative1,first.outbreak1,first.datevecfirst1, ...
        first.DT,first.caddate1,first.cadregion,first.caddisease,first.datatype);
    expected=saved.refinementProfile;
    if ~strcmp(record.fitRunId,saved.fitRunId) || (method==2)~=(first.method1==2) || ...
            ~isequal(size(values),size(expected)) || ~isequaln(values(~isfinite(expected)),expected(~isfinite(expected))) || ...
            any(~isfinite(values(isfinite(expected)))) || ...
            any(abs(values(:)-expected(:))>1e-13*abs(expected(:)))
        error('SpatialWave:IncompleteFit','Threshold profile disagrees with its ABC file.');
    end
catch problem
    error('SpatialWave:IncompleteFit','Cannot verify the saved threshold profile. %s',problem.message);
end
end

function key=fingerprint(raw,area,firstDate,DT,cumulative,period,tag)
% Keep the exact input window, including the predecessor for differencing.
% Other areas, earlier counts and verification-only changes do not enter it.
raw=raw(:);
n=numel(raw);
first=max(1,n-period+1-double(cumulative));
key=struct('tag',char(tag),'area',area,'firstDate',firstDate(:)', ...
    'DT',DT,'cumulative',logical(cumulative),'nRows',n,'counts',raw(first:end));
end

function ok=sameFingerprint(saved,current)
% MAT writers can encode vectors as rows or columns.
saved.counts=saved.counts(:);
current.counts=current.counts(:);
saved.firstDate=saved.firstDate(:)';
current.firstDate=current.firstDate(:)';
ok=isequaln(saved,current);
end

function validateFiles(files,record,key,request)
% An optional request [B starts topModels] also checks current fitting settings
% for rolling reuse. Direct forecasts may change forecast/report settings.
if nargin<4, request=[]; end
if ~isfield(record,'calibrationFingerprint') || ~isfield(record,'fitRevision') || ...
        ~isequal(record.fitRevision,spatialWaveFitRevision()) || ...
        ~ischar(record.fitRunId) || isempty(record.fitRunId)
    error('SpatialWave:IncompleteFit','Missing completion data or obsolete fit revision. Rerun fitting.');
end
if ~sameFingerprint(record.calibrationFingerprint,key) || ~isequal(record.DT,key.DT)
    error('SpatialWave:IncompleteFit','Calibration observations or calendar changed. Rerun fitting.');
end
y=key.counts(:);
if key.cumulative, y=[y(1);diff(y)]; end
y=y(max(1,end-files.period+1):end);
first=find(y>0,1);
if isempty(first), error('SpatialWave:IncompleteFit','No usable calibration observations.'); end
y=y(first:end);
expected=[(0:numel(y)-1)' y];

screen=load(files.screen,'-mat','fitRunId','fitRevision','calibrationFingerprint', ...
    'RMSES','PS','data1','M','numstartpoints','fitSettings','typedecline2');
if ~isequal(screen.fitRunId,record.fitRunId) || ~isequal(screen.fitRevision,record.fitRevision) || ...
        ~sameFingerprint(screen.calibrationFingerprint,key) || ~isequaln(screen.data1,expected) || ...
        ~isequal(screen.typedecline2(:)',files.decline) || ...
        size(screen.RMSES,2)~=4 || ~isequal(size(screen.PS),[size(screen.RMSES,1) 7])
    error('SpatialWave:IncompleteFit','The ABC screen does not match the completed fit.');
end
if ~isempty(request)
    [same,why]=spatialWaveFitSignature(screen);
    if ~same, error('SpatialWave:IncompleteFit','%s.',strjoin(why,', ')); end
end
% The driver first removes duplicate/unsupported search rows, then reorders
% selected fits by accepted score. A search rank need not be a final rank.
[rows,ix]=unique(screen.RMSES,'rows','stable');
ok=isfinite(rows(:,4));
rows=rows(ok,:);
params=screen.PS(ix(ok),:);
n=record.numModels;
if n<1 || n>size(rows,1) || ~isequal(sort(record.sourceSelectionOrder(:)),(1:n)') || ...
        ~isequal(size(record.RMSES),[n 4]) || ~isequal(size(record.PS),[n 7]) || ...
        any(~isfinite(record.relativelik_i(:))) || ...
        any(abs(record.relativelik_i(:)-exp(-0.5*(record.RMSES(:,4)-min(record.RMSES(:,4)))))>1e-12)
    error('SpatialWave:IncompleteFit','Invalid final rank count, order or support.');
end
for j=1:n
    rank=load([files.prefix num2str(j) '.mat'],'-mat','fitRunId','fitResult','rank1', ...
        'topmodelsx','topmodelsRequested','fitRevision','fitSettings','calibrationFingerprint', ...
        'M','numstartpoints','DT','data1','Phatss','curves','bestfit','P0','PS','RMSES', ...
        'RMSES_search','PS_search','RMSESx','patchCap','relativelik_i','outbreak1','npatches','onset_thr','typedecline1','AICc_best');
    assertSpatialWaveFitIdentity(rank,j,record);
    f=rank.fitResult;
    s=record.sourceSelectionOrder(j);
    % Integer MAT fields from Python would round a floating threshold
    % or score on concatenation. Promote them before comparing the row.
    rankRow=[double(rank.npatches) double(rank.onset_thr) double(rank.typedecline1) double(rank.AICc_best)];
    if ~isequal(rank.rank1,j) || ~isequal(rank.topmodelsx,n) || ...
            n~=min(rank.topmodelsRequested,size(rows,1)) || ...
            ~isequal(rank.fitRevision,record.fitRevision) || ...
            ~isequaln(rank.fitSettings,screen.fitSettings) || ...
            ~sameFingerprint(rank.calibrationFingerprint,key) || ~isequal(rank.DT,key.DT) || ...
            ~isequal(rank.M,screen.M) || ~isequal(rank.numstartpoints,screen.numstartpoints) || ...
            (~isempty(request) && ~isequal([rank.M rank.numstartpoints rank.topmodelsRequested],request)) || ...
            ~isequaln(rank.data1,expected) || ~isequaln(f.data,expected) || ...
            ~isequaln(rank.RMSES_search,rows) || ~isequaln(rank.PS_search,params) || ...
            ~isequal(f.searchRank,s) || ~isequaln(f.searchAICc,rows(s,4)) || ...
            ~isequaln(f.initialParameters,params(s,:)) || ...
            ~isequaln(rank.RMSES,record.RMSES) || ~isequaln(rank.RMSESx,record.RMSES) || ...
            ~isequaln(rank.PS,record.PS) || ~isequal(rank.patchCap,f.patchCap) || ...
            ~isequaln(rank.relativelik_i(:),record.relativelik_i(:)) || ~isequal(rank.outbreak1,key.area) || ...
            ~isequaln([f.modelSpec f.AICc],record.RMSES(j,:)) || ...
            ~isequaln(rankRow,record.RMSES(j,:)) || ...
            ~isequaln(f.parameters,record.PS(j,:)) || ~isequaln(rank.P0,f.parameters) || ...
            ~isequaln(rank.bestfit(:),f.bestfit(:)) || ~isequal(size(rank.Phatss),[rank.M 7]) || ...
            ~isequal(size(rank.curves),[numel(y) rank.M]) || any(~isfinite(rank.Phatss(:))) || ...
            any(~isfinite(rank.curves(:)))
        error('SpatialWave:IncompleteFit','Rank %d does not match its screen, settings or completed fit.',j);
    end
end
end
