function testStructuralDiagnostics()
%TESTSTRUCTURALDIAGNOSTICS Run from the MATLAB code directory with MATLAB
% or GNU Octave with ode15s. No optimizer, table support or input files needed.
% Synthetic trajectories use the production simulator. Deterministic draws
% exercise the report path without fitting new models.
settings=spatialWaveFitSettings();
LB=[.001 1 1 20 0 0 0];
UB=[10 1 1 1e8 2 0 0];
P=[.5 1 1 1000 log(2) 0 0];
t=(0:40)';
[~,X,E]=simulateSpatialWave(t,1,6,0,350,3,1,.5,1,1,1000,log(2));
[~,Y,W]=simulateSpatialWave(t,1,6,0,350,3,2,.5,1,1,1000,1);
% Both have K2/K1 = 1/2. They differ only after wave three contributes.
assert(max(abs(E(1:24)-W(1:24)))<1e-6 && max(abs(E-W))>1);
draws=repmat(P,24,1);
draws(:,1)=linspace(.48,.52,24)';
draws(:,5)=linspace(.6,.8,24)';
report=@(fit,D) spatialWaveIdentifiability(D,LB,UB,fit.parameters, ...
    settings,30,[],fit.patchCap,fit.growthModel,fit);

% Only the first wave contributes. Narrow, correlated draws cannot
% confer identifiability on q, even if the cap allows six components.
one=struct('parameters',P,'modelSpec',[1 350 1],'patchCap',6, ...
    'growthModel',3,'onsetFixed',0,'componentCurves',X(1:11,1));
A=report(one,draws);
q=find(strcmp(A.name,'q'));
assert(A.structural.nContributing==1 && strcmp(A.verdict{q},'uninformed'));
assert(strcmp(A.structural.familyStatus,'uninformed') && isnan(A.structural.rho));
assert(all(isnan([A.estimate(q),A.CI_LB(q),A.CI_UB(q),A.PII(q),A.correlation(q,:)])));
assert(A.nFree==2 && A.nIdentified==2 && isempty(A.tradeoffPairs));
constant=draws; constant(:,5)=P(5);
B=report(one,constant);
assert(strcmp(B.verdict{q},'uninformed') && B.nFree==A.nFree);
% Activation at the last time leaves the dormant seed with no incidence.
edge=one; edge.modelSpec(1)=2; edge.componentCurves(:,2)=1;
R=spatialWaveStructuralDiagnostics(edge,LB,UB);
assert(R.nContributing==1 && strcmp(R.qStatus,'uninformed'));
edge.componentCurves(end,2)=1+1e-11;
B=report(edge,draws);
assert(B.structural.nContributing==1 && strcmp(B.verdict{q},'uninformed'));
singleFit=one; singleFit.patchCap=1; singleFit.modelSpec(2)=0;
B=report(singleFit,draws);
assert(strcmp(B.verdict{q},'not applicable') && isnan(B.structural.rho));
ggm=one; ggm.growthModel=0;
B=report(ggm,draws);
assert(strcmp(B.verdict{q},'not applicable') && strcmp(B.verdict{4},'not applicable'));
assert(strcmp(B.structural.familyStatus,'not applicable') && isnan(B.structural.rho));

% Use a real accepted-fit record to check the parameter and family layout.
y=round(E(1:24));
two=makeSpatialWaveAcceptedFit(P,P,E(1:24),X(1:24,1:2),[t(1:24) y],y, ...
    0,0,2,3,350,1,0,sum((E(1:24)-y).^2),1,struct(),1,NaN,1,6,UB>LB);
C=report(two,draws);
S=C.structural;
assert(C.nFree==3 && C.nIdentified==3 && strcmp(S.qStatus,'conditional'));
assert(S.nContributing==2 && S.family==1 && strcmp(S.familyStatus,'equivalent'));
assert(abs(S.rho-.5)<1e-12 && S.matchInBounds && abs(S.matchedQ-1)<1e-12);
assert(abs(S.rhoLower-exp(-C.CI_UB(q)))<1e-12 && abs(S.rhoUpper-exp(-C.CI_LB(q)))<1e-12);
assert(S.rhoLower<S.rho && S.rho<S.rhoUpper);
pow=two; pow.modelSpec(3)=2; pow.parameters(5)=1; pow.componentCurves=Y(1:24,1:2);
powerDraws=draws; powerDraws(:,5)=draws(:,5)/log(2);
D=report(pow,powerDraws);
assert(strcmp(D.structural.familyStatus,'equivalent') && D.structural.matchInBounds);
assert(abs(D.structural.matchedQ-log(2))<1e-12 && abs(D.structural.rho-.5)<1e-12);
assert(abs(D.structural.rhoLower-S.rhoLower)<1e-12 && abs(D.structural.rhoUpper-S.rhoUpper)<1e-12);
tight=UB; tight(5)=.9;
R=spatialWaveStructuralDiagnostics(two,LB,tight);
assert(~R.matchInBounds && strcmp(R.familyStatus,'bounds restricted'));
% Reject a match below the lower bound too. Equality is allowed.
tight=LB; tight(5)=.8;
R=spatialWaveStructuralDiagnostics(pow,tight,UB);
assert(~R.matchInBounds && strcmp(R.familyStatus,'bounds restricted'));
tight(5)=log(2);
R=spatialWaveStructuralDiagnostics(pow,tight,UB);
assert(R.matchInBounds && strcmp(R.familyStatus,'equivalent'));
% Without component trajectories, an active count alone cannot prove support.
R=spatialWaveStructuralDiagnostics(rmfield(two,'componentCurves'),LB,UB);
assert(strcmp(R.qStatus,'unknown') && isnan(R.rho));

% A flat component after an earlier activation may be at equilibrium.
flat=two; flat.componentCurves(:,2)=1;
B=report(flat,draws);
assert(strcmp(B.verdict{q},'unknown') && isnan(B.estimate(q)));
flat.onsetFixed=1; flat.modelSpec(2)=900;
B=report(flat,draws);
assert(strcmp(B.verdict{q},'unknown'));
flat.componentCurves=[1 1;2 .5];
B=report(flat,draws);
assert(strcmp(B.verdict{q},'unknown') && isnan(B.structural.nContributing));

% Three contributions allow a comparison, but do not prove identification.
three=one; three.modelSpec(1)=3; three.componentCurves=X(:,1:3);
R=spatialWaveStructuralDiagnostics(three,LB,UB);
assert(R.nContributing==3 && strcmp(R.familyStatus,'assess'));
three.parameters(5)=0;
R=spatialWaveStructuralDiagnostics(three,LB,UB);
assert(strcmp(R.familyStatus,'equivalent') && R.rho==1);

% Saved and fresh reports agree. No fit metadata retains the legacy API.
boot=struct('searchLB',LB,'searchUB',UB,'growthModel',3,'patchCap',6);
saved=spatialWaveSavedIdentifiability(draws,P,boot,6,two);
assert(isequaln(saved.structural,S) && isequal(saved.verdict,C.verdict));
saved=spatialWaveSavedIdentifiability(draws,P,boot,6,one);
assert(strcmp(saved.verdict{q},'uninformed') && saved.nFree==A.nFree);
legacy=spatialWaveSavedIdentifiability(draws,P,boot,6);
assert(legacy.nFree==3 && abs(legacy.correlation(1,q)-1)<1e-12);
boot.identifiability=A;
cached=spatialWaveSavedIdentifiability(draws,P,boot);
assert(isequaln(cached.structural,A.structural) && strcmp(cached.verdict{q},'uninformed'));
% Current fit metadata takes precedence over a cached assessment.
refreshed=spatialWaveSavedIdentifiability(draws,P,boot,6,two);
assert(isequaln(refreshed.structural,S) && refreshed.nFree==C.nFree);
txt=evalc('spatialWavePrintPII(A)');
assert(~isempty(strfind(lower(txt),'uninformed'))); %#ok<STREMP>

file=[tempname '.csv'];
cleanup=onCleanup(@() delete(file)); %#ok<NASGU>
spatialWaveWritePII(file,{A,C},[1 2]);
lines=regexp(strtrim(fileread(file)),'\r?\n','split');
assert(numel(lines)==1+numel(A.name)+numel(C.name));
headers=regexp(lines{1},',','split');
assert(isequal(headers(end-8:end),{'n_contributing','decline_family','q_status', ...
    'family_status','rho','rho_lower','rho_upper','matched_q','match_in_bounds'}));
a=regexp(lines{1+q},',','split');
c=regexp(lines{1+numel(A.name)+q},',','split');
assert(numel(a)==numel(headers) && numel(c)==numel(headers));
assert(strcmp(a{end-6},'uninformed') && isnan(str2double(a{end-4})));
assert(strcmp(c{end-5},'equivalent') && abs(str2double(c{end-4})-.5)<1e-12);
disp('Structural diagnostics passed. One wave, matched decline families, three waves, saved reports and CSV.');
end
