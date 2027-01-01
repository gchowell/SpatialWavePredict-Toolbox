function [fig,rows] = plotSpatialWaveThresholdSensitivity(profile,method1,patchCap,declineFamily,parentThreshold,visible)
%PLOTSPATIALWAVETHRESHOLDSENSITIVITY Plot one spatial wave threshold search.
%   fig = plotSpatialWaveThresholdSensitivity(profile,method1) accepts a
%   numeric refinementProfile matrix or a refinementProfile CSV file.
%   CSV headers identify the score. For numeric Pearson profiles pass 2.
%   Driver CSVs beside their fit files are checked against the completed run.
%   [fig,rows] = plotSpatialWaveThresholdSensitivity(profile,0,6,2,[],'off')
%   displays the best local search for cap 6 and decline family 2 off screen.
%   [] leaves a selector unrestricted. Exact score ties prefer the smaller
%   cap, family code and original threshold, in that order. The best local
%   score is the reference for both differences. Rows include partial waves.
%   A wave with one active component has no subsequent activation to plot.
%   Empty input returns no figure and a zero-row matrix.
%
% See also spatialWaveRefineThresholds, spatialWavePatchDiagnostic
if nargin<2 || isempty(method1), method1=0; end
if nargin<3, patchCap=[]; end
if nargin<4, declineFamily=[]; end
if nargin<5, parentThreshold=[]; end
if nargin<6 || isempty(visible), visible='on'; end
if isstring(visible) && isscalar(visible), visible=char(visible); end
if ~ischar(visible) || ~any(strcmpi(visible,{'on','off'}))
    error('SpatialWave:SensitivityVisibility','Use ''on'' or ''off'' for visibility.');
end
if isstring(profile) && isscalar(profile), profile=char(profile); end
if ischar(profile)
    file=profile;
    [profile,method1]=readCSV(file);
    spatialWaveFitRecord('profile',file,profile,method1);
end
if ~isnumeric(method1) || ~isscalar(method1) || ~ismember(method1,0:6)
    error('SpatialWave:InvalidMethod','method1 must be an integer from 0 to 6.');
end
if ~isnumeric(profile) || ~isreal(profile) || ~ismatrix(profile) || ...
        ~(size(profile,2)>=18 || isequal(size(profile),[0 0]))
    error('SpatialWave:SensitivityProfile','Expected a numeric refinement profile.');
end
fig=[];
rows=zeros(0,size(profile,2));
if isempty(profile), return; end
profile=full(double(profile));
if ~isempty(patchCap)
    validateattributes(patchCap,{'numeric'},{'scalar','real','finite','integer','>=',2});
end
if ~isempty(declineFamily) && ~(isnumeric(declineFamily) && isscalar(declineFamily) && ismember(declineFamily,[1 2]))
    error('SpatialWave:SensitivitySelection','Use decline family 1 or 2.');
end
if ~isempty(parentThreshold)
    validateattributes(parentThreshold,{'numeric'},{'real','finite','scalar','nonnegative'});
end
% Optional fields such as capBinding can be missing on otherwise valid fits.
n=profile(:,9);
valid=all(isfinite(profile(:,1:6)),2) & profile(:,1)>=2 & ismember(profile(:,2),[1 2]) & ...
    profile(:,8)==1 & n>=1 & n<=profile(:,1) & n==floor(n);
match=valid & profile(:,10)==1;
if ~isempty(patchCap), match=match & profile(:,1)==patchCap; end
if ~isempty(declineFamily), match=match & profile(:,2)==declineFamily; end
if ~isempty(parentThreshold)
    q=profile(:,3);
    same=q==parentThreshold;
    if ~any(match & same)
        % Permit rounding in exported CSVs without merging local searches.
        same=abs(q-parentThreshold)<=1e-13*abs(parentThreshold);
    end
    match=match & same;
end
winners=sortrows(profile(match,:),[6 1 2 3]);
if isempty(winners)
    error('SpatialWave:SensitivitySelection','No selected fit matches this local search.');
end
group=all(bsxfun(@eq,profile(:,1:3),winners(1,1:3)),2);
rows=profile(group & valid,:);
parent=rows(:,4)==0;
chosen=rows(:,10)==1;
if sum(parent)~=1 || sum(chosen)~=1 || rows(parent,5)~=rows(parent,3) || rows(chosen,6)~=min(rows(:,6))
    error('SpatialWave:SensitivityProfile','Expected one grid parent and one selected minimum.');
end
previous=get(0,'CurrentFigure');
fig=figure('Name','Onset threshold sensitivity','NumberTitle','off','Visible',visible, ...
    'Color','w','Units','pixels','Position',[60 90 1360 530], ...
    'PaperPositionMode','auto','Tag','SpatialWaveThresholdSensitivity');
try
    drawPanels(fig,rows,parent,chosen,sum(group)==size(rows,1),method1);
catch err
    delete(fig);
    rethrow(err)
end
if strcmpi(visible,'off') && ~isempty(previous) && ishghandle(previous)
    set(0,'CurrentFigure',previous);
end
end

function [values,method]=readCSV(file)
fid=fopen(file,'r');
if fid<0, error('SpatialWave:SensitivitySource','Cannot open %s.',file); end
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
expected=['patchCap,declineFamily,parentThreshold,round,onset_thr,%s,lastOnset,' ...
   'success,nActive,selected,secondOnset,capBinding,nextOnset,delay,q,exitflag,nContributing,activeChanged'];
head=fgetl(fid);
if ~ischar(head), error('SpatialWave:SensitivityProfile','Missing CSV header.'); end
width=1+nnz(head==',');
for j=1:width-18
    expected=[expected sprintf(',activationTime%d',j)]; %#ok<AGROW>
end
if strcmp(head,sprintf(expected,'AICc'))
    method=0;
elseif strcmp(head,sprintf(expected,'penalized_pearson_chi2'))
    method=2;
else
    error('SpatialWave:SensitivityProfile','Expected the refinementProfile CSV header.');
end
values=zeros(0,width);
while true
    record=fgetl(fid);
    if ~ischar(record), break; end
    if isempty(strtrim(record)), continue; end
    fields=strsplit(record,',','CollapseDelimiters',false);
    row=str2double(fields);
    if numel(fields)~=width || any(isnan(row) & ~strcmpi(fields,'NaN'))
        error('SpatialWave:SensitivityProfile','Profile row and header lengths differ or a field is nonnumeric.');
    end
    values(end+1,:)=row; %#ok<AGROW>
end
end

function drawPanels(fig,rows,parent,chosen,complete,method)
navy=[25 50 75]/255;
teal=[0 124 128]/255;
orange=[196 72 29]/255;
purple=[119 71 161]/255;
cap=rows(1,1);
families={'Exponential decline','Power-law decline'};
family=families{rows(1,2)};
% A placeholder family code for generalized growth implies no decline.
if ~any(isfinite(rows(:,15)) & rows(:,15)~=0)
    family=sprintf('Family %d',rows(1,2));
end
delta=rows(:,6)-rows(chosen,6);
height=max(delta);
if height==0, height=1; end
active=rows(:,9);
times=rows(:,7);
times(active==1)=NaN;
score='\DeltaAICc';
if method==2, score='\Delta penalized Pearson \chi^2'; end
xlabels={'Onset threshold','Last activation time','Onset threshold'};
ylabels={score,score,'Active components'};
[~,order]=sort(rows(:,5));
for j=1:3
    x=rows(:,5);
    y=delta;
    yl=[-0.085 1.09]*height;
    if j==2, x=times; end
    if j==3
        y=active;
        yl=[max(1,min(y)-1)-0.25 min(cap,max(y)+1)+0.25];
    end
    show=isfinite(x);
    xl=[0 1];
    if any(show)
        xl=[min(x(show)) max(x(show))];
        margin=0.085*diff(xl);
        if margin==0, margin=max(0.5,abs(xl(1))*0.05); end
        xl=xl+[-margin margin];
    end
    ax=axes('Parent',fig,'Units','normalized', ...
        'Position',[0.065+0.321*(j-1) 0.235 0.264 0.495], ...
        'Color','w','XColor',navy,'YColor',navy,'FontSize',10,'Box','off', ...
        'TickDir','out','XLim',xl,'YLim',yl,'Tag',sprintf('SensitivityPanel%d',j));
    if j==3
        step=max(1,ceil((floor(yl(2))-ceil(yl(1)))/6));
        set(ax,'YTick',ceil(yl(1)):step:floor(yl(2)));
    end
    if exist('OCTAVE_VERSION','builtin')
        for tick=get(ax,'YTick')
            line(ax,xl,[tick tick],'Color',[0.87 0.91 0.93],'LineWidth',0.8);
        end
    else
        set(ax,'YGrid','on','GridAlpha',0.14);
    end
    xlabel(ax,xlabels{j},'FontSize',11,'FontWeight','bold','Color',navy)
    ylabel(ax,ylabels{j},'FontSize',11,'Color',navy)
    value=x;
    if j==3, value=y; end
    text(ax,0,1.107,['Grid   ' shown(value(parent))],'Units','normalized', ...
        'Color',navy,'FontWeight','bold','FontSize',11);
    text(ax,0.47,1.107,['Selected   ' shown(value(chosen))],'Units','normalized', ...
        'Color',orange,'FontWeight','bold','FontSize',11);
    if j==1
        text(ax,0,1.37,'Onset threshold sensitivity','Units','normalized', ...
            'Color',navy,'FontWeight','bold','FontSize',17);
    elseif j==3
        text(ax,1,1.37,sprintf('%s   /   Component limit %d',family,cap), ...
            'Units','normalized','HorizontalAlignment','right','Color',navy,'FontSize',12,'Tag','SensitivityFamily');
    end
    if ~any(show)
        set(ax,'XTick',[]);
        text(ax,.5,.52,'No later activation','Units','normalized','Color',navy,'HorizontalAlignment','center');
        continue
    end
    % No connecting lines across failures, changing counts or reversed times.
    dx=diff(x(order));
    if j<3 && complete && all(show) && ~isempty(dx) && all(active==active(1)) && ...
            (all(dx>0) || all(dx<0))
        line(ax,x(order),y(order),'Color',[0.49 0.74 0.74],'LineWidth',1.3,'Tag','SensitivityTrace');
    end
    dots=line(ax,x(show),y(show),'LineStyle','none','Marker','o','MarkerSize',6.5, ...
        'MarkerEdgeColor','w','MarkerFaceColor',teal,'Tag','SensitivityProbes');
    bound=rows(:,12)==1;
    if j==3 && any(bound)
        flags=line(ax,x(bound),y(bound),'LineStyle','none','Marker','^','MarkerSize',8, ...
            'MarkerEdgeColor','w','MarkerFaceColor',purple,'Tag','SensitivityBinding');
    end
    if show(parent)
        first=line(ax,x(parent),y(parent),'LineStyle','none','Marker','s','MarkerSize',12, ...
            'MarkerEdgeColor',navy,'MarkerFaceColor','w','LineWidth',1.8,'Tag','SensitivityParent');
    end
    if show(chosen)
        best=line(ax,x(chosen),y(chosen),'LineStyle','none','Marker','d','MarkerSize',9, ...
            'MarkerEdgeColor','w','MarkerFaceColor',orange,'Tag','SensitivitySelected');
    end
    if j==3
        handles=[dots first best];
        labels={'Evaluated fit','Grid fit','Selected fit'};
        if any(bound)
            handles(end+1)=flags;
            labels{end+1}='Limit delayed activation';
            ring=bound & (parent | chosen);
            if any(ring)
                line(ax,x(ring),y(ring),'LineStyle','none','Marker','o','MarkerSize',18, ...
                    'MarkerEdgeColor',purple,'MarkerFaceColor','none','LineWidth',1.2);
            end
        end
    end
end
if exist('OCTAVE_VERSION','builtin')
    key=axes('Parent',fig,'Position',[.2 .027 .66 .065],'Visible','off', ...
        'XLim',[0 numel(handles)+.35],'YLim',[0 1],'Tag','SensitivityLegend');
    for j=1:numel(handles)
        sample=copyobj(handles(j),key);
        set(sample,'XData',j-.95,'YData',.5,'Tag','');
        text(key,j-.85,.5,labels{j},'Color',navy,'FontSize',11);
    end
else
    key=legend(ax,handles,labels,'Orientation','horizontal','Box','off','FontSize',10);
    set(key,'Units','normalized','Position',[.21 .036 .58 .065]);
end
end

function str=shown(value)
if isfinite(value), str=sprintf('%.6g',value); else, str='n/a'; end
end
