function D=spatialWavePatchDiagnostic(timevect,I0,patchCap,onset_fixed,onset_thr,flag1,typedecline1,P,odeOptions)
%SPATIALWAVEPATCHDIAGNOSTIC Check whether a component limit delayed an onset.
%   Replay the fitted parameters P on the calibration times with one extra
%   component available from the start. Use the configured cap and the
%   latent initial state after any weekday adjustment. Output onset and
%   delay use the input time units. No optimization or rescoring occurs.
%
%   A crossing at the cutoff has zero delay. An absent crossing has NaN
%   onset and zero delay. Inapplicable models have NaN delay. Failed
%   simulations have NaN capBinding, status 'failed' and an explanatory
%   message. The accepted curve and its legacy globals remain unchanged.

D=struct('applicable',true,'capBinding',NaN,'nextOnset',NaN,'delay',NaN, ...
    'status','failed','message','');
try
    % Match the forecast extension. Generalized growth ignores K.
    if patchCap==1 || onset_fixed==1 || onset_thr<=1 || (flag1~=0 && onset_thr>P(4))
        D.applicable=false;
        D.capBinding=false;
        D.status='not_applicable';
        return
    end
    if nargin<9 || isempty(odeOptions)
        odeOptions=spatialWaveOdeOptions();
    end
    global invasions timeinvasions Cinvasions
    saved={invasions,timeinvasions,Cinvasions};
    cleanup=onCleanup(@()restoreActivation(saved)); %#ok<NASGU>
    [t,~,~,~,activation]=simulateSpatialWave(timevect,I0,patchCap,onset_fixed,onset_thr, ...
        flag1,typedecline1,P(1),P(2),P(3),P(4),P(5),odeOptions,struct('extraPatches',1));
    onset=activation.time(patchCap+1);
    % Scale by elapsed time and account for roundoff at large absolute dates.
    tol=max(16*eps(t(end)),odeget(odeOptions,'RelTol',1e-8)*max(1,t(end)-t(1)));
    D.nextOnset=onset;
    D.capBinding=isfinite(onset) && t(end)-onset>tol;
    D.delay=0;
    if D.capBinding
        D.delay=t(end)-onset;
    end
    D.status='ok';
catch err
    % An additional simulation failure must not invalidate the selected fit.
    D.message=err.message;
end
end

function restoreActivation(saved)
global invasions timeinvasions Cinvasions
invasions=saved{1};
timeinvasions=saved{2};
Cinvasions=saved{3};
end
