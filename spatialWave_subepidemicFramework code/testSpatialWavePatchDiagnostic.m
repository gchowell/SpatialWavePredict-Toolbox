function testSpatialWavePatchDiagnostic()
% Run from the toolbox code directory in MATLAB or GNU Octave.
global invasions timeinvasions Cinvasions
saved={invasions,timeinvasions,Cinvasions};
cleanup=onCleanup(@()restoreGlobals(saved)); %#ok<NASGU>
invasions=[1;1]; timeinvasions=[17;21]; Cinvasions=[0;5];
original={invasions,timeinvasions,Cinvasions};

% Unit-slope generalized growth reaches 5 after four time units. K is unused.
t=(17:29)'; P=[1 0 1 1 0 0 0];
d=spatialWavePatchDiagnostic(t,1,2,0,5,0,1,P);
assert(strcmp(d.status,'ok') && d.applicable && d.capBinding);
assert(abs(d.nextOnset-25)<1e-5 && abs(d.delay-4)<1e-5);
assert(isequal(original,{invasions,timeinvasions,Cinvasions}));

d=spatialWavePatchDiagnostic(t(1:9),1,2,0,5,0,1,P);
assert(strcmp(d.status,'ok') && d.applicable && ~d.capBinding && d.delay==0);
assert(isnan(d.nextOnset) || abs(d.nextOnset-25)<1e-5);
d=spatialWavePatchDiagnostic(t,1,4,0,5,0,1,P);
assert(d.applicable && ~d.capBinding && d.delay==0 && isnan(d.nextOnset));

for c=[1 0 5 0; 2 1 5 0; 2 0 1 0; 2 0 0 0; 2 0 5 3]'
    d=spatialWavePatchDiagnostic(t,1,c(1),c(2),c(3),c(4),1,P);
    assert(strcmp(d.status,'not_applicable') && ~d.applicable && ~d.capBinding);
    assert(isnan(d.delay) && isnan(d.nextOnset));
end
bad=odeset('Events',@sin); % events are reserved for the simulator
d=spatialWavePatchDiagnostic(t,1,2,0,5,0,1,P,bad);
assert(strcmp(d.status,'failed') && ~isempty(d.message) && d.applicable);
assert(isnan(d.capBinding) && isnan(d.delay) && isnan(d.nextOnset));
assert(isequal(original,{invasions,timeinvasions,Cinvasions}));

% An event a few ULPs below the grid should not force a tiny ode15s
% restart. A genuinely distinct within-interval event retains its time.
[~,~,~,~,a]=simulateSpatialWave(t,1,2,0,5,0,1,1,0,1,1,0);
assert(abs(a.time(2)-21)<1e-8);
[~,~,~,~,a]=simulateSpatialWave(t,1,2,0,4.9999,0,1,1,0,1,1,0);
assert(abs(a.time(2)-20.9999)<1e-8);

t=(0:50)'; P=[.5 1 1 1000 .3 0 0];
for family=1:2
    [~,~,~,~,a]=simulateSpatialWave(t,1,3,0,500,3,family,.5,1,1,1000,.3);
    d=spatialWavePatchDiagnostic(t,1,2,0,500,3,family,P);
    assert(d.capBinding && abs(d.nextOnset-a.time(3))<1e-5);
    assert(abs(d.delay-(t(end)-a.time(3)))<1e-5);
end
% Archived US case fit in python/docs/validation/quickstart_vs_matlab.txt.
P=[.5498815713 .9243431348 1 328101.7025 .2100302777 0 0];
d=spatialWavePatchDiagnostic(0:74,17,6,0,73.04063196,1,2,P);
[~,~,~,~,a]=simulateSpatialWave(0:74,17,7,0,73.04063196,1,2,P(1),P(2),1,P(4),P(5));
assert(d.capBinding && abs(d.nextOnset-a.time(7))<1e-5 && abs(d.delay-(74-a.time(7)))<1e-5);
% The original observation grid and a finer grid must agree.
assert(abs(d.nextOnset-49.5726)<.001 && abs(d.delay-24.4274)<.001);
dailyOnset=d.nextOnset;
d=spatialWavePatchDiagnostic(0:.025:74,17,6,0,73.04063196,1,2,P);
assert(d.capBinding && abs(d.nextOnset-49.5726)<.001 && abs(d.delay-24.4274)<.001);
assert(abs(d.nextOnset-dailyOnset)<1e-8);
fprintf('Component limit diagnostic checks passed.\n');
end

function restoreGlobals(saved)
global invasions timeinvasions Cinvasions
invasions=saved{1};
timeinvasions=saved{2};
Cinvasions=saved{3};
end
