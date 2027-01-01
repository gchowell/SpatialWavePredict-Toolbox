function testSpatialWaveMultiStart(native)
%TESTSPATIALWAVEMULTISTART Check the SW-22 screen, scores and verification.
%   Use fixed rates in Octave or MATLAB. Pass true for MATLAB MultiStart.
if nargin<1, native=false; end
[screen,cleanup]=spatialWaveScreenFixture(); %#ok<ASGLU>
U=struct('useParallel',false,'rLB',2,'rUB',2,'pLB',0,'pUB',0);
checkSettings(U);
U.enhancedStarts=3;
if native
    U.rLB=1.9; U.rUB=2.1;
    y=[1;2;2;2;3;4*ones(11,1)];
    cap=2;
else
    % A valid two-component fit with four available, dormant components.
    y=[1;2;2;2;2;2;3;4;4;4];
    cap=6;
end
s=screen(U,y,cap,0,0,1,'multi');
after=rng;
audit(s,native);
assert(s.patchCap==cap && s.npatches==2 && s.multiStartDiagnostics(end,17)==1);
assert(s.AICmin<=s.coarseRMSES(1,4) && isequal(s.P,s.PS(1,:)));
assert(~isempty(s.refinementSummary));
if native
    assert(any(s.fitDiagnostics(:,11)>0) && abs(s.P(1)-2)<.02);
else
    assert(abs(s.onset_thr-11.9375)<1e-8 && s.AICmin<s.coarseRMSES(1,4));
end
% Independent analytic reconstruction for linear growth and Poisson noise.
rate=s.P(1);
onset=(s.onset_thr-1)/rate;
t=(0:numel(y)-1)';
lambda=rate*(1+diff(max(t-onset,0)));
k=1+double(native);
n=numel(y)-1;
score=2*sum(lambda-y(2:end).*log(lambda)+gammaln(y(2:end)+1))+2*k+2*k*(k+1)/(n-k-1);
assert(abs(score-s.AICmin)<1e-5);
assert(abs(s.multiStartDiagnostics(end,7+s.multiStartDiagnostics(end,16))-onset)<1e-5);

% Toggling extra fits must leave the original design, ranking and random
% stream unchanged. The original candidate parameters stay in coarsePS.
off=U; off.adaptiveMultiStart=false; off.adaptiveThreshold=false;
coarse=screen(off,y,cap,0,0,1,'plain');
assert(isequal(after,rng) && isempty(coarse.multiStartDiagnostics));
assert(isequal(coarse.RMSES,s.coarseRMSES) && isequal(coarse.PS,s.coarsePS));
assert(isequaln(coarse.fitDiagnostics,s.fitDiagnostics));
if native
    fprintf('PASS SW-22 native MultiStart and independent confirmation.\n');
    return
end

% Zero residual variance has no finite Gaussian AICc. Reproduce the
% exact trajectory, so this works independently of ODE solver rounding.
[~,~,perfect]=simulateSpatialWave((0:9)',1,1,0,0,0,1,2,0,1,1,0);
invalid=false;
try
    screen(U,perfect,1,0,0,0,'exact');
catch err
    invalid=strcmp(err.identifier,'SpatialWave:NoValidCandidates');
end
assert(invalid);
mixed=screen(U,perfect,2,0,0,0,'mixed');
assert(mixed.fitDiagnostics(1,4)==0 && mixed.fitDiagnostics(1,14)==0);
assert(mixed.rejectedCandidates>=1 && all(isfinite(mixed.coarseRMSES(:,4))));
assert(all(isfinite(mixed.RMSES(:,4))) && all(mixed.multiStartDiagnostics(:,2)==2));
assert(size(mixed.coarseRMSES,1)==nnz(mixed.fitDiagnostics(:,4)));

% Method 2 uses a penalized Pearson score. Check the two families, all
% extra low points, the absence of an AICc band and no refinement.
U.adaptiveThreshold=false;
U.checkPatchLimit=false;
U.rLB=.4; U.rUB=.4; U.pLB=1; U.pUB=1;
U.KLB=100; U.KUB=100; U.qLB=.3; U.qUB=.3;
two=screen(U,[1;1;1;2;3;4;6;7;9;11;13;15],3,0,3,2,'families');
audit(two,false);
assert(numel(two.lowThresholds)==6 && isempty(two.refinementSummary));
assert(all(all(isnan(two.multiStartDiagnostics(:,13:14)))));
assert(isequal(unique(two.multiStartDiagnostics(:,3)),[1;2]));
checkCap(s);
fprintf('PASS SW-22 low thresholds, partial activation, cap changes, winner verification and disabled rerun.\n');
end

function audit(s,native)
trace=s.multiStartDiagnostics;
assert(size(trace,2)==17 && numel(s.multiStartDiagnosticsColumns)==17);
assert(strcmp(s.multiStartDiagnosticsColumns{17},'stable'));
assert(all(trace(1:end-1,1)==1) && trace(end,1)==2);
assert(all(isnan(trace(1:end-1,17))) && trace(end,15)==1);
assert(all(trace(:,15)==isfinite(trace(:,6))) && any(trace(1:end-1,15)==1));
if ~native, assert(all(trace(:,15)==1)); end
assert(all(trace(:,16)==(trace(:,6)<trace(:,5))));
assert(isequal(trace(end,2:4),[s.patchCap s.typedecline1 s.onset_thr]));
assert(min(trace(end,5:6))==s.AICmin);
assert(trace(end,9+trace(end,16))==s.npatches);
assert(trace(end,11+trace(end,16))==s.npatches);
assert(isequal(trace(1,2:4),[1 1 0]));
assert(trace(1,7)==0);
if trace(1,15), assert(trace(1,8)==0); end
if native
    % A bounded optimizer can reject individual coarse or repeated fits.
    % The fixed cases below exercise the complete target-selection rule.
    assert(all(ismember(trace(1:end-1,[2 4 3]),s.fitDiagnostics(s.fitDiagnostics(:,4)==1,1:3),'rows')));
    return
end
% Determine required rows directly from the original ranking. These
% asynchronous fixtures have a single wave cap and no failed fits.
assert(all(s.fitDiagnostics(:,4)==1));
regular=spatialWaveThresholdGrid(s.data,1,s.I0,0);
expected=[1 1 0];
for f=unique(s.coarseRMSES(:,3)).'
    ix=s.coarseRMSES(:,3)==f & (s.coarseRMSES(:,2)>0 | s.coarseRMSES(:,1)>1);
    rows=sortrows(s.coarseRMSES(ix,:),2);
    for k=1:size(rows,1)
        theta=rows(k,2);
        local=(k==1 || rows(k,4)<rows(k-1,4)) && ...
            (k==size(rows,1) || rows(k,4)<=rows(k+1,4));
        near=s.method1~=2 && rows(k,4)<=s.coarseRMSES(1,4)+6;
        if k<=2 || ~ismember(theta,regular) || local || near
            expected(end+1,:)=[s.npatches_fixed f theta]; %#ok<AGROW>
        end
    end
end
assert(isequal(expected,trace(1:end-1,2:4)));
end

function checkSettings(U)
save('controls.mat','U','-mat');
cfg=spatialWaveFitSettings();
assert(cfg.adaptiveMultiStart && cfg.adaptiveThreshold && cfg.enhancedStarts==60);
base=struct('fitRevision',spatialWaveFitRevision(),'fitSettings',cfg);
assert(spatialWaveFitSignature(base));
U.enhancedStarts=3;
save('controls.mat','U','-mat');
assert(~spatialWaveFitSignature(base));
base.fitSettings=rmfield(base.fitSettings,'enhancedStarts');
assert(~spatialWaveFitSignature(base));
U.adaptiveMultiStart=false;
save('controls.mat','U','-mat');
assert(~spatialWaveFitSignature(base));
base.fitSettings.adaptiveMultiStart=false;
assert(spatialWaveFitSignature(base));
bad={'adaptiveMultiStart',2; 'enhancedStarts',0; 'enhancedStarts',1.5; 'enhancedStarts',Inf};
for j=1:size(bad,1)
    U.(bad{j,1})=bad{j,2};
    save('controls.mat','U','-mat');
    ok=false;
    try
        spatialWaveFitSettings();
    catch err
        ok=strcmp(err.identifier,'SpatialWave:FitSettings');
    end
    assert(ok);
    U=rmfield(U,bad{j,1});
end
end

function checkCap(s)
% A slightly higher rate brings a third activation inside the window.
% The fits agree on score, active count and onset within tolerance. The
% change of cap status alone must still prevent a stability claim.
ctx=s.context;
ctx.npatches=2; ctx.onset_thr=10; ctx.typedecline1=1;
ctx.ydata=[1;2;2;2;2;3;4;4;4;4];
ctx.dist1=1; ctx.firstFitted=1; ctx.lowThresholds=[];
cfg=s.fitSettings; cfg.adaptiveThreshold=false;
p=s.P; p(1)=2;
[obj,d]=spatialWaveObjective(p,ctx);
assert(d.success && d.nActive==2);
score=getAICc(1,1,2,0,1,obj,10,0,spatialWaveAICcAdjustment(1,ctx.ydata,1),false(1,7));
parent=[2 10 1 score];
info=struct('activationTime',d.activation.time,'nActive',2,'nContributing',2);
alt=p; alt(1)=2.001;
ctx.waveMap=spatialWaveUnitMap('make',struct('z0',alt,'LB',alt,'UB',alt,'isLog',false(1,7)));
id='SpatialWave:UnstableOptimization';
state=warning('on',id);
guard=onCleanup(@() warning(state)); %#ok<NASGU>
lastwarn('');
[r,params,~,~,~,~,logRows]=spatialWaveAdaptiveSearch(parent,p,[2 10 1 1],{info},ctx,cfg);
[~,issued]=lastwarn;
assert(strcmp(issued,id) && isequal(r,parent) && isequal(params,p));
row=logRows(end,:);
assert(row(17)==0 && isequal(row(13:14),[0 1]));
assert(abs(row(5)-row(6))<.1 && abs(row(7)-row(8))<.5 && all(row(9:12)==2));
% Reversing the candidates replaces the poorer valid fit and independently
% confirms the replacement. Scores and parameter rows stay paired.
ctx.waveMap=spatialWaveUnitMap('make',struct('z0',p,'LB',p,'UB',p,'isLog',false(1,7)));
parent(4)=row(6); info.activationTime(2)=row(8);
[r,params,~,~,~,~,logRows]=spatialWaveAdaptiveSearch(parent,alt,[2 10 1 1],{info},ctx,cfg);
assert(isequal(r,[2 10 1 score]) && isequal(params,p));
assert(logRows(1,16)==1 && logRows(end,17)==1);
end
