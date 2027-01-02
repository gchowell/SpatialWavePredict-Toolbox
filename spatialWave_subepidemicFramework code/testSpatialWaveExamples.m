function testSpatialWaveExamples()
% Verify the shipped presets and observed targets without optimization.
names={'usa','usa6','tutorial','sars','fmd','mpox','mpx','yearly'};
caps=[12 6 3 2 4 4 3 3];
expected=[75 30 0 2;75 30 0 2;75 30 0 2;56 14 1 1;58 14 4 4;28 4 0 2;29 4 0 2;28 4 0 2];
before=pwd;
active=which('options');
options();
tag=spatialWaveOutputTag();
for j=1:numel(names)
    R=runSpatialWaveExample(names{j},'check');
    assert(isequal([R.rows R.horizon R.options.method1 R.options.dist1],expected(j,:)));
    assert(R.options.npatches_fixed==caps(j) && strcmp(tag,spatialWaveOutputTag()));
    assert(R.scoring && R.options.B==300 && R.options.calibrationperiod1>=R.rows);
    S=R.fitSettings;
    assert(S.adaptiveThreshold && S.adaptiveMultiStart && S.checkPatchLimit && S.plotThresholdSensitivity);
    assert(S.modelErrorIntervals && ~S.weekdayAdjustment && S.rngSeed==1);
    assert(strcmp(S.dispersionMethod,'pearson') && S.countLikelihoodOnRawData);
    assert(strcmp(before,pwd) && strcmp(active,which('options')));
end
fprintf('PASS testSpatialWaveExamples\n');
end
