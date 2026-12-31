function testSW18()
%TESTSW18 Regression checks for single-wave bounds, trajectories and scoring.
% Run testSW18 from the SpatialWavePredict code folder in MATLAB or Octave.
% No optimizer, random count generators, external data or second toolbox needed.
assert(spatialWaveErrorStructure(6,1)==1);
assert(spatialWaveErrorStructure(6,0)==6 && spatialWaveErrorStructure(6,6)==6);
checkSmoothing();
checkIncidenceAndNoise();
checkScores();
checkSimulation();
checkBounds();
fprintf('PASS SW-18: incidence, noise, objectives, AICc, activation and search bounds.\n');
end

function checkSmoothing()
% Match the shortened edges of the screen and the refit, including even
% spans and windows wider than the calibration sample.
raw=[2;5;8;1;6];
assert(isequal(spatialWaveMovingMean(raw,4),[3.5;5;4;5;5]));
assert(isequal(spatialWaveMovingMean(raw,11),repmat(mean(raw),5,1)));
S=spatialWaveFitSettings();
for method=0:6
    S.countLikelihoodOnRawData=true;
    [target,info]=spatialWaveFitSeries(raw,3,method,S);
    if ismember(method,[1 3 4 5])
        assert(isequal(target,raw) && info.smoothingSpan==1);
    else
        assert(isequal(target,[3.5;5;14/3;5;3.5]) && info.smoothingSpan==3);
    end
    S.countLikelihoodOnRawData=false;
    [target,info]=spatialWaveFitSeries(raw,3,method,S);
    assert(isequal(target,[3.5;5;14/3;5;3.5]) && info.smoothingSpan==3);
end
end

function checkIncidenceAndNoise()
% A small dip followed by a rebound cannot manufacture new cases.
raw=[5 1; 10 1; 10-5e-8 1; 10 1; 11 2];
[total,patch,x]=spatialWaveIncidence(raw,0);
assert(isequal(x,[5 1;10 1;10 1;10 1;11 2]));
assert(isequal(patch,[5 0;5 0;0 0;0 0;1 1]));
assert(isequal(total,[5;5;0;0;2]));
assert(isequal(spatialWaveIncidence(raw,1),[6;5;0;0;2]));
bad='SpatialWave:InvalidTrajectory';
% Two small steps can together exceed the tolerance from a running peak.
mustFail(@() spatialWaveIncidence([10;10-6e-8;10-12e-8],1),bad);
% An increase elsewhere must not hide a decline in a smaller patch.
mustFail(@() spatialWaveIncidence([1e8 2;1e8+1 2-1e-6],1),bad);
for v=[-1 NaN Inf]
    mustFail(@() spatialWaveIncidence([v;1],1),bad);
end

% All seven noise laws must reject material declines, even before any draw.
% A corrected plateau needs no Poisson or NB generator. Set the continuous
% scales to zero to test their means directly, and restore the RNG state.
previous=rng;
cleanup=onCleanup(@() rng(previous)); %#ok<NASGU>
for dist=0:6
    scale=2*ismember(dist,1:5);
    mustFail(@() AddPoissonError([5;4],3,dist,scale,1.5),bad);
    curves=AddPoissonError([1e8;1e8-.5;1e8],3,dist,scale,1.5);
    assert(isequal(curves,repmat([1e8;0;0],1,3)));
end
end

function checkScores()
alpha=.5; d=1.5;
for method=0:6
    score=@(y,mu) getSpatialWaveObjective(y,mu,method,alpha,d);
    [v,mu]=score([0;0],[0;0]);
    assert(v==0 && isequal(mu,[0;0]));
    for invalid=[-1e-15 NaN Inf]
        assert(score([0;1],[invalid;1])==Inf);
    end
    if method==0
        assert(score([0;2],[0;0])==4);
    elseif method==6
        assert(score([0;2],[0;0])==2);
    else
        assert(score([0;2],[0;0])==Inf);
    end
    % Include a true zero among positive observations. The first observation
    % is removed exactly once, including for a conditioned NB objective.
    for first=[0 7]
        y=[first;0;3;1;2;1;2;1;1;2];
        mu=[first;0;2;1;2;1;2;1;1;2];
        % A moving average can differ from the initial observation.
        if first>0 && ismember(method,[0 6]), y(1)=first+2; end
        [v,returned]=getSpatialWaveObjective(y,mu,method,alpha,d,true);
        [adjust,info]=spatialWaveAICcAdjustment(method,y,first,alpha,d);
        assert(isequal(returned,mu) && info.nInformative==9);
        expected=score(y(2:end),mu(2:end));
        if ismember(method,[1 3 4 5])
            expected=expected+log(6*2^3); % factorials of informative counts
        end
        assert(abs(v+adjust-expected)<1e-11);
        if first==0, assert(info.firstPointTerm==0); end
        [criterion,~,~,~,nEff]=getAICc(method,method,1,3,1,v,numel(y),0,adjust);
        assert(nEff==9 && isfinite(criterion));
    end
end
assert(abs(getSpatialWaveObjective([0;3],[0;2],1)-(2-3*log(2)))<1e-12);
assert(getSpatialWaveObjective([0;3],[0;2],2)==.5);
for method=3:5
    % The NB distribution with alpha=0 is the Poisson limit.
    assert(abs(getSpatialWaveObjective([0;3],[0;2],method,0,d)-(2-3*log(2)))<1e-12);
end
end

function checkSimulation()
bad='SpatialWave:InvalidTrajectory';
t=(0:4)';
ctx=struct('timevect',t,'I0',2,'ydata',[2;0;0;0;0],'npatches',1, ...
    'onset_fixed',0,'onset_thr',0,'flag1',3,'typedecline1',1, ...
    'method1',0,'odeOptions',spatialWaveOdeOptions());
for flag=1:5
    ctx.flag1=flag;
    for K=[1 2]
        mustFail(@() simulateSpatialWave(t,2,1,0,0,flag,1,.3,1,1,K,0),bad);
        [v,detail]=spatialWaveObjective([.3 1 1 K 0 0 0],ctx);
        assert(~detail.success && v==1e10);
    end
    [v,detail]=spatialWaveObjective([.3 1 1 8 0 0 0],ctx);
    assert(detail.success && isfinite(v) && all(detail.curve>0));
end
% The GGM has no carrying capacity. A flat nonzero initial state has exact
% zero increments. Adding a case at one of these times is impossible.
ctx.flag1=0;
for method=1:5
    ctx.method1=method;
    P=[0 1 1 1 0 .5 1.5];
    [~,detail]=spatialWaveObjective(P,ctx);
    assert(detail.success && isequal(detail.curve,ctx.ydata));
    wrong=ctx; wrong.ydata(3)=1;
    [v,detail]=spatialWaveObjective(P,wrong);
    assert(~detail.success && v==1e10);
end
ctx.I0=0; ctx.method1=0;
[v,detail]=spatialWaveObjective(P,ctx);
assert(~detail.success && v==1e10);
ctx.ydata(:)=0;
[v,detail]=spatialWaveObjective(P,ctx);
assert(detail.success && v==0);

% Synchronous patches start at I0/n. Compare each capacity to its own seed.
[~,~,inc,~,act]=simulateSpatialWave(t,4,2,1,0,3,2,.4,1,1,3,0);
assert(act.nActive==2 && inc(1)==4);
mustFail(@() simulateSpatialWave(t,4,2,1,0,3,2,.4,1,1,8,2),bad);
% K2=1 is harmless until patch 1 crosses 3 at log(3)/.4.
[~,~,~,inc,act]=simulateSpatialWave(t(1:3),2,2,0,3,3,2,.4,1,1,4,2);
assert(act.nActive==1 && all(inc(:,2)==0));
mustFail(@() simulateSpatialWave(t,2,2,0,3,3,2,.4,1,1,4,2),bad);
% K=[16,3.2,.64]. Patch 2 has crossed 2 by t=3. The forecast-only
% third patch stays dormant until the cap is unlocked at t=4.
ext=struct('extraPatches',1,'unlockTime',4);
[~,~,~,~,act]=simulateSpatialWave(t(1:4),2,2,0,2,3,1,.6,1,1,16,log(5),[],ext);
assert(act.nActive==2 && act.extraPatches==1);
mustFail(@() simulateSpatialWave(t,2,2,0,2,3,1,.6,1,1,16,log(5),[],ext),bad);
end

function checkBounds()
S=spatialWaveFitSettings();
assert(isfield(S,'legacyBounds') && ~S.legacyBounds);
y=[10;8;20;5];
% Independent one-component reference for [r,p,a,K,alpha,d].
rMin=[1e-4 1e-4 1e-4 .001 .001 .001];
rMax=[500 500 500 10 500 10];
oldMin=[.045 .045 .045 .001 .001 .0001];
oldMax=[200 200 200 10 200 1e3];
for flag=0:5
    j=flag+1;
    [lo,hi,isLog,z]=spatialWaveSearchSpace(y,flag,5,S);
    assert(lo(1)==rMin(j) && hi(1)==rMax(j));
    assert(lo(2)==(flag>=3) && hi(2)==1);
    shape=ismember(flag,[2 4]);
    assert(lo(3)==(~shape) && hi(3)==1+9*shape);
    assert(isequal(lo(6:7),[1e-8 .2]) && isequal(hi(6:7),[1e5 100]));
    assert(all(z>=lo & z<=hi) && isLog(1) && isLog(6));
    legacy=S; legacy.legacyBounds=true;
    [oldLo,oldHi]=spatialWaveSearchSpace(y,flag,5,legacy);
    assert(oldLo(1)==oldMin(j) && oldHi(1)==oldMax(j));
    if flag==0
        assert(lo(4)==hi(4) && ~isLog(4) && oldLo(4)==oldHi(4));
    else
        assert(abs(lo(4)-10.00001)<1e-12 && hi(4)==43000 && isLog(4));
        assert(oldLo(4)==20 && oldHi(4)==1e8);
    end
end
% For two synchronous components the first seed is I0/2.
[lo,hi]=spatialWaveSearchSpace(y,3,0,S,y(1)/2);
assert(abs(lo(4)-5.000005)<1e-12 && hi(4)==43000);
mustFail(@() spatialWaveSearchSpace(y,3,0,S,-1),'SpatialWave:InvalidI0');
[lo,hi]=spatialWaveSearchSpace([0;0;0],1,0,S);
assert(lo(4)==1e-6 && hi(4)==1e3 && hi(1)==10);
[~,hi]=spatialWaveSearchSpace([2;2;2e6],1,0,S);
assert(hi(4)==1e9 && hi(1)==2e7);
for legacy=[false true]
    S.legacyBounds=legacy; S.KLB=1; S.KUB=11;
    [lo,hi]=spatialWaveSearchSpace(y,3,0,S);
    assert(abs(lo(4)-10.00001)<1e-12 && hi(4)==11);
    S.KLB=11;
    [lo,hi,isLog]=spatialWaveSearchSpace(y,3,0,S);
    assert(lo(4)==11 && hi(4)==11 && ~isLog(4));
    S.KLB=[]; S.KUB=10+5e-6; % above I0 but below the required gap
    mustFail(@() spatialWaveSearchSpace(y,3,0,S),'SpatialWave:KBounds');
end
end

function mustFail(f,id)
try
    f();
catch ME
    if ~strcmp(ME.identifier,id), rethrow(ME); end
    return
end
error('SpatialWave:MissingError','Expected %s.',id);
end
