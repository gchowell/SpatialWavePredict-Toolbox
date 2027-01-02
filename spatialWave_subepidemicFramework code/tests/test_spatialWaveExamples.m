function tests = test_spatialWaveExamples
% Include the bundled data and configuration checks in runtests('tests').
tests = functiontests(localfunctions);
end

function testBundledExamples(testCase)
code=fileparts(fileparts(mfilename('fullpath')));
testCase.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture(code));
testSpatialWaveExamples();
end
