function testSpatialWaveParameterMask()
%TESTSPATIALWAVEPARAMETERMASK SW-23 unused bounds, starts and bootstrap.
% Isolate settings, files, globals and the random stream from the user's run.
[~,cleanup]=spatialWaveScreenFixture(); %#ok<ASGLU>
U=struct('useParallel',false);
save('controls.mat','U','-mat');
S=spatialWaveFitSettings();
y=[2;3;3;5;8;10;12;15;19;24;22;20;18;16;12;8;5;3;3;2];
growth={'rp','rpKq','rpaKq','rKq','raKq','rKq'};
names='rpaKq';
for flag=0:5
    for cap=[1 3]
        active=ismember(names,growth{flag+1});
        if cap==1, active(5)=false; end
        custom=S;
        for c=names(~active)
            custom.([c 'LB'])=.2;
            custom.([c 'UB'])=.8;
        end
        for method=0:6
            [lo,hi,lg,z]=spatialWaveSearchSpace(y,flag,method,custom,[],cap);
            [lo0,hi0,lg0,z0]=spatialWaveSearchSpace(y,flag,method,S,[],cap);
            assert(isequal(lo,lo0) && isequal(hi,hi0) && isequal(lg,lg0) && isequal(z,z0));
            expected=[active ismember(method,[3 4 5]) method==5];
            assert(isequal(hi>lo,expected));
            k=get_nparams(method,0,cap,flag,1,1,hi>lo);
            assert(k==nnz(expected)+ismember(method,[0 6]));
        end
        assert(isequal(starts(y,flag,cap,S),starts(y,flag,cap,custom)));
    end
end
% Explicitly fixed parameters remain meaningful. Check a free logistic
% fit even with old, varying p, a and q columns in the bootstrap table.
custom=S; custom.aLB=.5; custom.aUB=.5;
[~,~,~,z]=spatialWaveSearchSpace(y,2,0,custom);
assert(z(3)==.5);
custom.rLB=.1; custom.rUB=1; custom.KLB=50; custom.KUB=1000;
custom.pLB=.2; custom.pUB=.8; custom.aLB=.3; custom.aUB=2;
[lo,hi]=spatialWaveSearchSpace(y,3,0,custom,[],1);
assert(get_nparams(0,0,1,3,1,0,hi>lo)==3 && nnz(hi>lo)==2);
lo=[.4 .2 .3 20 0 0 0]; hi=[.4 .8 2 200 2 0 0];
draws=repmat(linspace(.4,.7,20)',1,7);
draws(:,1)=.4; draws(:,4)=100*draws(:,4);
pii=spatialWaveIdentifiability(draws,lo,hi,draws(1,:),S,20,[],1,3);
assert(strcmp(pii.verdict{1},'fixed') && pii.nFree==1 && isempty(pii.tradeoffPairs));
unused=[2 3 5];
assert(all(strcmp(pii.verdict(unused),'not applicable')) && ~any(pii.fixed(unused)));
assert(all(isnan(pii.CI_LB(unused))) && all(all(isnan(pii.correlation(unused,:)))));
spatialWaveWritePII('report.csv',pii);
csv=fileread('report.csv');
assert(numel(strfind(csv,',0,not applicable,'))==3);

% Even a direct call with nondegenerate bounds on all unused coordinates
% must leave a fixed r,K logistic fit with no optimization or bound hits.
ctx=struct('timevect',(0:numel(y)-1)','I0',y(1),'ydata',y,'flag1',3,'method1',0, ...
    'npatches',1,'onset_fixed',0,'onset_thr',0,'typedecline1',1,'odeOptions',spatialWaveOdeOptions());
P=[.4 1 1 200 0 0 0];
lb=[.4 .2 .3 200 .1 .05 .1]; ub=[.4 .8 2 200 1 1 1];
seed=(lb+ub)/2;
[fit,~,info]=fitSpatialWaveModel(ctx,seed,lb,ub,false(1,7),seed,0,S);
assert(info.success && info.nFree==0 && isequal(fit,P));
[params,diag]=spatialWaveBootstrapRefits(ctx,[y y+1],seed,lb,ub,false(1,7),{seed;seed},S,false);
assert(isequal(params,[P;P]) && all(diag.success) && all(diag.nAtBound==0));
fprintf('PASS SW-23 model-specific parameters, starts, AICc, bootstrap and identifiability.\n');
end

function points=starts(y,flag,cap,S)
[lo,hi,lg,z]=spatialWaveSearchSpace(y,flag,0,S,[],cap);
map=spatialWaveUnitMap('make',struct('z0',z,'LB',lo,'UB',hi,'isLog',lg));
rng(12);
points=spatialWaveStartPoints(map,4,2,z);
end
