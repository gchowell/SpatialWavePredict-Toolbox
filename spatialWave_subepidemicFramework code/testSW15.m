function testSW15()
% Run in MATLAB or GNU Octave from the toolbox code folder.
t=(0:12)';
for model=[1 0 1;100 2 2]'
    K=model(1); q=model(2); family=model(3);
    [~,~,inc,~,act]=simulateSpatialWave(t,1,3,0,5,0,family,.9,0,1,K,q);
    assert(act.nActive==3 && max(abs(act.time(:)-[0;4/.9;8/.9]))<1e-5);
    assert(abs(inc(end)-2.7)<1e-6);
    [~,~,~,~,act]=simulateSpatialWave(t,1,2,0,5,0,family,.9,0,1,K,q,[], ...
        struct('extraPatches',1,'unlockTime',10));
    assert(abs(act.time(3)-10)<1e-5);
end

% Constant incidence 10 from the GGM with r=10 and p=0.
y=[10;2;18;4;16;2;18;5;15;5];
t=(0:numel(y)-1)';
ctx=struct('timevect',t,'I0',10,'ydata',y,'flag1',0,'method1',3, ...
    'npatches',1,'onset_fixed',0,'onset_thr',0,'typedecline1',1,'odeOptions',spatialWaveOdeOptions());
obj=@(a) spatialWaveObjective([10 0 1 1 0 a 0],ctx);
opt=optimset('TolX',1e-8);
a=fminbnd(obj,.1,15,opt);
allRows=fminbnd(@(v) spatialWaveNegativeBinomialNLL(y,10*ones(size(y)),v,0,3),.1,15,opt);
assert(abs(a-4.82287)<1e-4 && abs(allRows-4.19433)<1e-4);
P=[10 0 1 1 0 a 0];
free=logical([0 0 0 0 0 1 0]);
for method=3:5
    ctx.method1=method; P(7)=1.4;
    [f,detail]=spatialWaveObjective(P,ctx);
    assert(detail.success && numel(detail.curve)==numel(y));
    expected=spatialWaveNegativeBinomialNLL(y(2:end),10*ones(numel(y)-1,1),a,P(7),method);
    assert(abs(f-expected)<1e-7);
end
ctx.method1=3; P(7)=0;
fit=makeSpatialWaveAcceptedFit(P,P,10*ones(size(t)),10*(1+t),[t y],y,3,3,1,0,0,1,0, ...
    obj(a),1,struct(),1,NaN,1,1,free);
% Independent complete NB log probability for rows 2:n, including factorials.
n=10/a; z=y(2:end); prob=1/(1+a);
ll=sum(gammaln(z+n)-gammaln(n)-gammaln(z+1)+n*log(prob)+z*log1p(-prob));
assert(fit.numParameters==1 && abs(fit.AICc-(-2*ll+2+4/7))<1e-7);
adjust=spatialWaveAICcAdjustment(3,y,10,a,0);
assert(abs(obj(a)+adjust+ll)<1e-7);
% Call the toolbox's bootstrap path with the same later counts and a changed first row.
curves=[y y]; curves(1,2)=100;
settings=spatialWaveFitSettings();
[~,diag]=spatialWaveBootstrapRefits(ctx,curves,P,P,P,false(1,7),{P;P},settings,false);
assert(max(abs(diag.fval-obj(a)))<1e-7);

% Equivalent fitted logistic curves on thirty U.S. observations. Use core
% fminsearch so that the numerical regression can also run under Octave.
file=fullfile(fileparts(mfilename('fullpath')),'input','cumulative-daily-coronavirus-cases-USA-05-11-2020.txt');
cum=load(file); daily=diff(cum(:,52)); y=daily(end-29:end);
t=(0:29)'; ctx.I0=y(1); ctx.ydata=y; ctx.timevect=t; ctx.method1=0;
settings.rLB=.01; settings.rUB=10; settings.pLB=1; settings.pUB=1;
final=zeros(2,3); flags=[3 1];
for j=1:2
    flag=flags(j); ctx.flag1=flag;
    [lo,hi]=spatialWaveSearchSpace(y,flag,0,settings);
    makeP=@(u) [.2*exp(u(1)) 1 1 7e5*exp(u(2)) 0 0 0];
    u=fminsearch(@(v) spatialWaveObjective(makeP(v),ctx), [0 0], ...
        optimset('TolX',1e-8,'TolFun',1e-5,'MaxIter',300));
    P=makeP(u);
    [~,x,inc]=simulateSpatialWave(t,y(1),1,0,0,flag,1,P(1),1,1,P(4),0);
    f=spatialWaveObjective(P,ctx);
    result=makeSpatialWaveAcceptedFit(P,P,inc,x,[t y],y,0,0,1,flag,0,1,0,f,1,struct(),1,NaN,1,1,hi>lo);
    assert(result.numParameters==3 && abs(result.AICc-629.2974)<1e-3);
    assert(abs(result.AICc-getAICc(0,0,1,flag,1,f,numel(y),0,0,hi>lo))<1e-7);
    final(j,:)=[P(1) P(4) result.AICc];
end
assert(max(abs(final(1,:)-final(2,:))./max(1,abs(final(1,:))))<1e-6);
fprintf('GGM starts 0, 4.44444, 8.88889. NB dispersion %.5f. Logistic / fixed-p GLM AICc %.6f / %.6f.\n', ...
    a,final(1,3),final(2,3));
end
