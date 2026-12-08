function testForecastRevisions()
% Run from the code folder. These checks evaluate the MATLAB implementation directly.
first=[2003 2 25]; last=[2003 5 5];
y=getData(0,'daily','SARS','cases','Singapore',1,first,last,[2003 4 22],1,4);
assert(isequal(y,[2;1;1;1]));
y=getData(0,'daily','SARS','cases','Singapore',1,first,last,[2003 5 6],1,4);
assert(all(isnan(y)));
y=getData(0,'daily','SARS','cases','Singapore',1,first,last,[2003 5 5],1,2);
assert(isfinite(y(1)) && isnan(y(2)));
try
    spatialWaveSnapshotRows(first,1,first,70);
    error('Expected a date mismatch');
catch err
    assert(strcmp(err.identifier,'SpatialWave:SnapshotDateMismatch'));
end
[keys,names]=spatialWaveTargetKeys([2008 1 1],365,13,2);
assert(isequal(keys,[2021;2022]) && isequal(names,{'year'}));
[keys,names]=spatialWaveTargetKeys([2020 2 22],7,1,2);
assert(isequal(keys,[2020 2 29;2020 3 7]) && isequal(names,{'year','month','day'}));

[~,~,~,d]=getDoublingTimeCurve([5 3 2],1); assert(isequal(d,2));
[~,~,~,d]=getDoublingTimeCurve([5 5 0 0 10 1],1); assert(isequal(d,[1;3]));
[~,~,~,d]=getDoublingTimeCurve([5 12],7); assert(abs(d-35/12)<1e-12);
[~,~,~,d]=getDoublingTimeCurve([1 8],1); assert(isequal(d,[1;2;4]/8));

P=[0.2 1 1 200 0.3 0 0];
time=(0:19)';
ctx=struct('timevect',time,'ydata',ones(size(time)),'I0',5,'npatches',1, ...
    'onset_fixed',0,'onset_thr',0,'typedecline1',1,'flag1',3,'method1',0, ...
    'odeOptions',spatialWaveOdeOptions(),'smoothingSpan',7);
settings=spatialWaveFitSettings();
raw=[5+mod(time*3,11),5+mod(time*7,13)];
% Fix the parameter vector so the objective records exactly which observations were refitted.
[~,diag]=spatialWaveBootstrapRefits(ctx,raw,P,P,P,false(1,7),{P;P},settings,false);
for j=1:2
    ctx.ydata=spatialWaveFitSeries(raw(:,j),7,0,settings);
    [expected,detail]=spatialWaveObjective(P,ctx);
    assert(detail.success && abs(diag.fval(j)-expected)<1e-9);
    ctx.ydata=raw(:,j);
    assert(abs(expected-spatialWaveObjective(P,ctx))>1e-3);
end
draws=repmat((1:24)'/24,1,7);
R=spatialWaveIdentifiability(draws,zeros(1,7),ones(1,7),P,settings,30,[],1);
q=strcmp(R.name,'q');
assert(strcmp(R.verdict{q},'not applicable') && R.nFree==6 && isnan(R.CI_LB(q)));
assert(all(isnan(R.correlation(q,:))));
R=spatialWaveIdentifiability(draws,zeros(1,7),ones(1,7),P,settings,30,[],2);
assert(R.nFree==7 && abs(R.correlation(1,q)-1)<1e-12);
disp('Forecast revision checks passed.');
end
