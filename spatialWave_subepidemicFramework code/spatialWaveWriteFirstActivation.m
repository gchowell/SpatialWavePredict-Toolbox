function spatialWaveWriteFirstActivation(filename,rows)
%SPATIALWAVEWRITEFIRSTACTIVATION Preserve numeric NaNs and original draw IDs.
fid=fopen(filename,'w');
if fid<0
    error('SpatialWave:ActivationWrite','Cannot open %s for writing.',filename);
end
closeFile=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'realization,simulationOK,componentIndex,activationTime,immediateAtUnlock\n');
fprintf(fid,'%.15g,%.15g,%.15g,%.15g,%.15g\n',rows.');
[message,number]=ferror(fid);
if number~=0
    error('SpatialWave:ActivationWrite','Cannot write %s (%s).',filename,message);
end
end
