function testSpatialWaveFirstActivation()
% Test the forecast sidecar in MATLAB or Octave without refitting a model.
check=@(times,cap,immediate) spatialWaveFirstActivation( ...
    struct('time',times,'immediateAtUnlock',immediate),cap,4,8);
assert(isequal(check([0 2 4 6],4,false),[4 6 0]));
assert(isequaln(check([0 4 NaN],3,false),[NaN NaN 0]));
assert(isequal(check([0 2 4 8],2,true),[3 4 1]));
assert(isequal(check([0 4.5 8 NaN],4,false),[2 4.5 0]));
assert(isequal(check([0 8],2,false),[2 8 0]));
assert(isequaln(check([0 8.1],2,false),[NaN NaN 0]));
assert(isequaln(check([0 0 0],3,false),[NaN NaN 0]));

% A sequential wave starting every four time units. Component 3 is
% held back until t=10 when the fitted cap is 2. At cap 4, component 3
% already started during calibration and the first future one is 4.
ext=struct('extraPatches',10,'unlockTime',10);
rows=[(1:3)' zeros(3,1) nan(3,3)];
for j=[1 3]
    cap=j+1;
    [~,~,~,~,a]=simulateSpatialWave(0:15,1,cap,0,5,0,1,1,0,1,1,0,[],ext);
    rows(j,2:5)=[1 spatialWaveFirstActivation(a,cap,ext.unlockTime,15)];
end
assert(isequal(rows(1,:),[1 1 3 10 1]));
assert(max(abs(rows(3,:)-[3 1 4 12 0]))<1e-6);
file=[tempname '.csv'];
cleanup=onCleanup(@()delete(file)); %#ok<NASGU>
spatialWaveWriteFirstActivation(file,rows);
header='realization,simulationOK,componentIndex,activationTime,immediateAtUnlock';
assert(strncmp(fileread(file),header,length(header)));
received=dlmread(file,',',1,0);
assert(isequaln(received(2,:),[2 0 NaN NaN NaN]));
assert(max(max(abs(received([1 3],:)-rows([1 3],:))))<1e-10);
fprintf('Forecast activation checks passed.\n');
end
