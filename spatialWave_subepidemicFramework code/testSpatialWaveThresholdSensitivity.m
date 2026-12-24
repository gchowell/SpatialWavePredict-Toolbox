function testSpatialWaveThresholdSensitivity()
%TESTSPATIALWAVETHRESHOLDSENSITIVITY Plot selection and headless export.
% Run in MATLAB or Octave with a graphics toolkit from the code directory.
folder=tempname;
mkdir(folder);
original=get(0,'CurrentFigure');
before=findall(0,'Type','figure');
cleanup=onCleanup(@() restore(folder,before,original)); %#ok<NASGU>
sentinel=figure('Visible','off');
N=NaN;
% As in the Python test, the best scores tie across caps and families.
data=[...
    6 1 8 0 8 10 6 1 3 1 3 0 N 0 .3  1
    4 2 8 0 8 10 7 1 2 1 7 0 N 0 .3  1
    4 1 8 0 8 13 6 1 3 0 2 0 N 0 .3  1
    4 1 8 1 7 10 5 1 4 1 2 1 9 3 .3  1
    4 1 8 1 9 12 N 1 1 0 N 0 N 0 .3  1
    4 1 8 2 6  9 3 0 4 0 1 0 N 0 .3  0
    4 1 8 2 5  N N 0 N 0 N N N N  N -1
    4 1 0 0 0 17 0 1 4 1 0 N N N .3  1];
data=[data data(:,9) zeros(size(data,1),1)];
[fig,rows]=plotSpatialWaveThresholdSensitivity(data,0,[],[],[],'off');
assert(isequaln(rows,data(3:5,:)) && isequal(get(0,'CurrentFigure'),sentinel));
a=findobj(fig,'Tag','SensitivityPanel1');
b=findobj(fig,'Tag','SensitivityPanel2');
c=findobj(fig,'Tag','SensitivityPanel3');
assert(isequal(get(a,'YLim'),get(b,'YLim')));
checkPoints(a,'SensitivityProbes',[8 3; 7 0; 9 2]);
checkPoints(b,'SensitivityProbes',[6 3; 5 0]);
checkPoints(c,'SensitivityProbes',[8 3; 7 4; 9 1]);
checkPoints(c,'SensitivityBinding',[7 4]);
checkPoints(a,'SensitivityParent',[8 3]);
checkPoints(b,'SensitivitySelected',[5 0]);
assert(isempty(findobj(fig,'Tag','SensitivityTrace')));
assert(~isempty(strfind(get(get(a,'YLabel'),'String'),'AICc')));
png=fullfile(folder,'check.png');
device='-dpng';
if exist('OCTAVE_VERSION','builtin') && strcmp(graphics_toolkit(fig),'gnuplot')
    device='-dpngcairo';
end
print(fig,png,device,'-r90');
fid=fopen(png,'rb');
assert(fid>=0)
signature=fread(fid,8,'uint8');
fclose(fid);
assert(isequal(signature(:)',[137 80 78 71 13 10 26 10]));
delete(fig);

[fig,rows]=plotSpatialWaveThresholdSensitivity(data,0,4,2,8+eps(8),'off');
assert(isequaln(rows,data(2,:)));
assert(strncmp(get(findobj(fig,'Tag','SensitivityFamily'),'String'),'Power-law decline',17));
delete(fig);
noDecline=data;
noDecline(:,15)=0;
fig=plotSpatialWaveThresholdSensitivity(noDecline,0,4,1,[],'off');
assert(strncmp(get(findobj(fig,'Tag','SensitivityFamily'),'String'),'Family 1',8));
delete(fig);
[fig,rows]=plotSpatialWaveThresholdSensitivity(data,0,[],[],0,'off');
assert(isequaln(rows,data(8,:)));
delete(fig);
tied=data(3:4,:);
tied(:,6)=10;
tied(:,10)=[1;0];
fig=plotSpatialWaveThresholdSensitivity(tied,0,[],[],[],'off');
checkPoints(findobj(fig,'Tag','SensitivityPanel1'),'SensitivitySelected',[8 0]);
delete(fig);

% Do not invent the onset of a second component.
one=data(5,:);
one([4 5 7 10])=[0 8 0 1];
fig=plotSpatialWaveThresholdSensitivity(one,0,[],[],[],'off');
ax=findobj(fig,'Tag','SensitivityPanel2');
assert(isempty(findobj(ax,'Tag','SensitivityProbes')));
delete(fig);

file=fullfile(folder,'profile.csv');
head=['patchCap,declineFamily,parentThreshold,round,onset_thr,penalized_pearson_chi2,' ...
      'lastOnset,success,nActive,selected,secondOnset,capBinding,nextOnset,delay,q,exitflag,nContributing,activeChanged'];
fid=fopen(file,'w');
fprintf(fid,'%s\n',head);
fclose(fid);
assert(isempty(plotSpatialWaveThresholdSensitivity(file)));
dlmwrite(file,data,'-append','delimiter',',','precision','%.15g');
[fig,rows]=plotSpatialWaveThresholdSensitivity(file,0,[],[],[],'off');
assert(isequaln(rows,data(3:5,:)));
ax=findobj(fig,'Tag','SensitivityPanel1');
assert(~isempty(strfind(get(get(ax,'YLabel'),'String'),'Pearson')));
delete(fig);
assert(isempty(plotSpatialWaveThresholdSensitivity([])));
expect(@()plotSpatialWaveThresholdSensitivity(data,0,5),'SpatialWave:SensitivitySelection');
expect(@()plotSpatialWaveThresholdSensitivity(data(:,1:8)),'SpatialWave:SensitivityProfile');
expect(@()plotSpatialWaveThresholdSensitivity(data(4,:)),'SpatialWave:SensitivityProfile');
assert(ishghandle(sentinel) && numel(findall(0,'Type','figure'))==numel(before)+1);
fprintf('Spatial wave threshold sensitivity figures passed.\n');
end

function checkPoints(ax,tag,expected)
h=findobj(ax,'Tag',tag);
x=get(h,'XData');
y=get(h,'YData');
assert(isequal([x(:) y(:)],expected));
end

function expect(fn,id)
try
    fn();
catch err
    assert(strcmp(err.identifier,id),err.message);
    return
end
error('SpatialWave:ExpectedError','Expected %s.',id);
end

function restore(folder,before,original)
for f=reshape(findall(0,'Type','figure'),1,[])
    if ~any(f==before), delete(f); end
end
if ~isempty(original) && ishghandle(original), set(0,'CurrentFigure',original); end
rmdir(folder,'s');
end
