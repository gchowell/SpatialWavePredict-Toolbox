function spatialWaveWriteRefinement(abcFile,profile,profileColumns,summary,summaryColumns,method,settings)
%SPATIALWAVEWRITEREFINEMENT Keep threshold diagnostics paired with the saved fit.
stem=abcFile(1:end-4);
files={[stem '-refinementProfile.csv'],[stem '-refinementSummary.csv'], ...
    [stem '-thresholdSensitivity.png']};
% Rerunning a grid-only fit at the same origin must leave no stale profile.
for i=1:numel(files)
    if isfile(files{i}), delete(files{i}); end
end
if ~settings.adaptiveThreshold || isempty(profile), return; end
writeNumeric(files{1},profileColumns,profile);
writeNumeric(files{2},summaryColumns,summary);
if ~settings.plotThresholdSensitivity, return; end
state=rng;
restoreState=onCleanup(@() rng(state)); %#ok<NASGU>
try
    fig=plotSpatialWaveThresholdSensitivity(profile,method,[],[],[],'off');
    if isempty(fig), return; end
    closePlot=onCleanup(@() delete(fig)); %#ok<NASGU>
    driver='-dpng';
    if exist('OCTAVE_VERSION','builtin') && strcmp(graphics_toolkit(fig),'gnuplot')
        driver='-dpngcairo';
    end
    print(fig,files{3},driver,'-r150');
catch err
    if isfile(files{3}), delete(files{3}); end
    warning('SpatialWave:SensitivityExport','Could not export %s (%s).',files{3},err.message);
end
end

function writeNumeric(filename,columns,rows)
fid=fopen(filename,'w');
if fid<0
    error('SpatialWave:RefinementWrite','Cannot open %s for writing.',filename);
end
closeFile=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',strjoin(columns,','));
format=[repmat('%.17g,',1,numel(columns)-1) '%.17g\n'];
fprintf(fid,format,rows.');
[message,number]=ferror(fid);
if number~=0
    error('SpatialWave:RefinementWrite','Cannot write %s (%s).',filename,message);
end
end
