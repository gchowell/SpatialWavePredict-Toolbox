function testSpatialWaveActivationAccuracy()
%TESTSPATIALWAVEACTIVATIONACCURACY Replay all 13 U.S. local fits.
%   Independent reference onsets integrate 1/f(C) to each threshold.
%   Separate DOP853 solutions of the component curves supply the daily
%   Gaussian score. No optimizer or table support is required.
global invasions timeinvasions Cinvasions
saved={invasions,timeinvasions,Cinvasions};
cleanup=onCleanup(@()restoreGlobals(saved)); %#ok<NASGU>
checkKernels();
codeDir=fileparts(mfilename('fullpath'));
fixture=fullfile(fileparts(codeDir),'docs','validation','USA-activation-reference.csv');
fits=dlmread(fixture,',',1,0);
assert(isequal(size(fits),[13 9]));
cum=load(fullfile(codeDir,'input','cumulative-daily-coronavirus-cases-USA-05-11-2020.txt'));
y=[cum(1,52); diff(cum(:,52))];
assert(numel(y)==75 && y(1)==17);
% Centered seven-day mean with shorter windows at the endpoints.
target=movmean(y,7,'Endpoints','shrink');
daily=(0:numel(y)-1)';
sparseTimes=[daily(1:7:end);daily(end)];
% r, p, K, q, searched threshold and profiled Gaussian variance.
n=numel(y)-1;
k=6;
scores=nan(size(fits,1),1);
sixth=scores;
[~,best]=min(fits(:,7));
seventhError=[];
for i=1:size(fits,1)
    theta=fits(i,1);
    P=[fits(i,2:6) 0 0];
    [t,states,curve,~,act]=simulateSpatialWave(daily,y(1),6,0,theta,1,2, ...
        P(1),P(2),P(3),P(4),P(5));
    assert(isequal(t,daily) && isequal(size(states),[75 6]) && act.nActive==6);
    mse=mean((curve(2:end)-target(2:end)).^2);
    scores(i)=n*(log(mse)+log(2*pi)+1)+2*k+2*k*(k+1)/(n-k-1);
    sixth(i)=act.time(6);
    if i==1 || i==best
        % Check the extra component on both daily and sparse output grids.
        for grid={daily,sparseTimes}
            d=spatialWavePatchDiagnostic(grid{1},y(1),6,0,theta,1,2,P);
            assert(strcmp(d.status,'ok') && d.capBinding && isfinite(d.nextOnset));
            seventhError(end+1)=abs(d.nextOnset-fits(i,9)); %#ok<AGROW>
        end
    end
end
[~,winner]=min(scores);
scoreError=abs(scores-fits(:,7));
onsetError=[abs(sixth-fits(:,8));seventhError(:)];
fprintf('U.S. 13-fit replay: threshold %.9g, max AICc error %.6g, max onset error %.6g days.\n', ...
    fits(winner,1),max(scoreError),max(onsetError));
assert(winner==best && abs(fits(best,1)-41.73468766)<1e-7);
assert(all(scoreError<.003) && all(onsetError<.001));
end

function checkKernels()
% Compare time-to-threshold formulas against the actual derivative for
% all kernels, including zero and unit growth exponents.
% On a long plateau ode15s can briefly overshoot K and settle back.
% Resolve this fixture more accurately than the production decline guard.
% The 13-fit replay above still uses the toolbox defaults.
plateauOptions=odeset(spatialWaveOdeOptions(),'RelTol',1e-10,'AbsTol',1e-12, ...
    'InitialStep',1e-6,'MaxStep',1);
for flag=0:5
    for p=[0 .8 1]
        r=.55; K=120; a=.7;
        slope=@(c) modifiedLogisticGrowthPatch(0,c,r,p,a,K,flag,true);
        expected=quadgk(@(x) arrayfun(@(c) 1/slope(c),x),2,19);
        actual=spatialWaveActivationDelay(2,19,r,p,a,K,flag);
        assert(abs(actual-expected)<1e-8*max(1,expected));
    end
    if flag>0
        % A simulation from below cannot reach its asymptote. Numerical
        % overshoot must not activate a successor even over a long horizon.
        assert(isinf(spatialWaveActivationDelay(1,100,.9,.85,1.2,100,flag)), ...
            'Reaching capacity from below must take infinite time (flag %d).',flag);
        [~,~,~,~,act]=simulateSpatialWave(0:10:150,1,3,0,100,flag,1,.9,.85,1.2,100,.2, ...
            plateauOptions);
        assert(act.nActive==1 && all(isnan(act.time(2:end))), ...
            'Unexpected successor at the capacity threshold (flag %d).',flag);
    end
end
assert(isinf(spatialWaveActivationDelay(1,20,0,.7,1,100,1)));
assert(isinf(spatialWaveActivationDelay(1,20,1,.7,0,100,2)));
assert(isinf(spatialWaveActivationDelay(0,20,1,.7,1,100,1)));
assert(spatialWaveActivationDelay(0,20,2,0,1,1,0)==10);
assert(abs(spatialWaveActivationDelay(0,20,2,0,1,100,1)+50*log(.8))<1e-10);
% A threshold already met at the seed activates immediately.
[~,~,~,~,act]=simulateSpatialWave(0:10,100,2,0,100,3,1,.5,1,1,101,0);
assert(act.nActive==2 && act.time(2)==0);
fprintf('Activation times for all six growth laws passed.\n');
end

function restoreGlobals(saved)
global invasions timeinvasions Cinvasions
invasions=saved{1}; timeinvasions=saved{2}; Cinvasions=saved{3};
end
