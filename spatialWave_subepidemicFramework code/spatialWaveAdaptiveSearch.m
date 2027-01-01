function [ranks,params,profile,profileColumns,summary,summaryColumns,trace,columns] = ...
    spatialWaveAdaptiveSearch(ranks,params,trials,infos,ctx,settings)
%SPATIALWAVEADAPTIVESEARCH Enhance selected grid candidates and verify the winner.
%   Keep the original trials and optimizer diagnostics in the caller. Here
%   the fit info of an improved grid point follows it into refinement.
%   Stage 1 repeats grid fits. Stage 2 checks the winning row after any
%   refinement. The "After" fields describe the independent trial even when
%   the incumbent is retained. A missing stability flag denotes stage 1.

columns={'stage','patchCap','declineFamily','threshold','scoreBefore','scoreAfter', ...
    'lastOnsetBefore','lastOnsetAfter','activeBefore','activeAfter', ...
    'contributingBefore','contributingAfter','capBindingBefore','capBindingAfter', ...
    'valid','improved','stable'};
trace=zeros(0,numel(columns));
if settings.adaptiveMultiStart
    % Keep verification independent of the number of stage-1 candidates.
    % Derive both designs from the post-grid state, restoring the caller's
    % generator on every exit, including when the user supplies no seed.
    savedState=rng;
    guard=onCleanup(@() rng(savedState)); %#ok<NASGU>
    seeds=1+floor((2^32-1)*rand(1,2));
    rng(seeds(1),'twister');
    accepted=find(trials(:,4)==1);
    if numel(accepted)~=size(ranks,1) || ~isequal(trials(accepted,2:3),ranks(:,2:3)) ...
            || size(params,1)~=size(ranks,1) || numel(infos)~=size(trials,1)
        error('SpatialWave:MultiStartOrder','The coarse fits must be in original search order.');
    end
    rows=enhancementRows(ranks,trials,accepted,ctx);
    [ranks,params,infos,trace]=repeatFits(ranks,params,infos,trials,accepted,rows,1,ctx,settings);
end
[ranks,params,profile,profileColumns,summary,summaryColumns]= ...
    spatialWaveRefineThresholds(ranks,params,trials,infos,ctx,settings);
if ~settings.adaptiveMultiStart, return, end

% Refinement may change thresholds and active counts but preserves row
% identity. Resolve ties by score and then active count as in the final sort.
[~,order]=sortrows(ranks,[4 1]);
rng(seeds(2),'twister');
[ranks,params,~,check]=repeatFits(ranks,params,infos,trials,accepted,order(1),2,ctx,settings);
trace=[trace;check];
if ~check(end)
    % MATLAB warning requires a scalar argument for each numeric placeholder.
    warning('SpatialWave:UnstableOptimization', ...
        ['Independent verification did not confirm the winner (cap %g, family %g, threshold %g). ' ...
         'Scores %g and %g, last onsets %g and %g, active counts %g and %g. ' ...
         'The best valid fit was retained. Review multiStartDiagnostics.'], ...
        check(2),check(3),check(4),check(5),check(6),check(7),check(8),check(9),check(10));
end
end

function rows=enhancementRows(ranks,trials,accepted,ctx)
% Use the original scores for the whole selection. A failed fit separates
% neighboring minima. Added log-grid points can hide a better solution
% even when far from the best coarse score.
scores=inf(size(trials,1),1);
scores(accepted)=ranks(:,4);
selected=trials(:,2)==0 | ismember(trials(:,2),ctx.lowThresholds);
if ctx.method1~=2
    selected=selected | scores<=min(ranks(:,4))+6;
end
groups=unique(trials(:,[1 3]),'rows');
for g=1:size(groups,1)
    ix=find(trials(:,1)==groups(g,1) & trials(:,3)==groups(g,2));
    [~,order]=sort(trials(ix,2));
    ix=ix(order);
    first=find(trials(ix,2)>0 & trials(ix,4)==1,1);
    if ~isempty(first), selected(ix(first))=true; end
    s=scores(ix);
    local=isfinite(s) & s<[Inf;s(1:end-1)] & s<=[s(2:end);Inf];
    selected(ix(local))=true;
end
rows=find(selected(accepted));
end

function [ranks,params,infos,logRows]=repeatFits(ranks,params,infos,trials,accepted,rows,stage,ctx,settings)
% One independent design per candidate. Retain partly active waves and
% recompute each penalty with the actual number activated at the cutoff.
settings.fitMaxAttempts=1;
onsetTol=0.5*median(diff(ctx.timevect));
logRows=nan(numel(rows),17);
for j=1:numel(rows)
    i=rows(j);
    k=accepted(i);
    ctx.npatches=trials(k,1);
    ctx.typedecline1=ranks(i,3);
    ctx.onset_thr=ranks(i,2);
    prior=ranks(i,4);
    if ctx.npatches==1
        map=ctx.singleMap;
    else
        map=ctx.waveMap;
    end
    if stage==1
        original=infos{k};
    else
        % The refinement trace can describe a different threshold than the
        % coarse row. Re-evaluate the actual winner at its final threshold.
        [~,d]=spatialWaveObjective(params(i,:),ctx);
        if ~d.success || d.nActive~=ranks(i,1)
            error('SpatialWave:MultiStartParentMismatch','Could not reconstruct the winning candidate.');
        end
        support=spatialWaveStructuralDiagnostics(d);
        original=struct('nActive',d.nActive,'activationTime',d.activation.time, ...
            'nContributing',support.nContributing);
    end
    before=original.activationTime(original.nActive);
    [binding,status]=capCheck(ctx,params(i,:),settings);
    % Never include the incumbent or a neighboring solution among the starts.
    starts=spatialWaveStartPoints(map,settings.enhancedStarts,0,map.z0);
    [p,obj,info]=fitSpatialWaveModel(ctx,map.z0,map.LB,map.UB,map.isLog,starts,settings.enhancedStarts,settings);
    score=NaN; active=NaN; after=NaN; contributing=NaN;
    trialBinding=NaN; trialStatus='failed';
    if info.success && isfinite(obj) && all(isfinite(p)) && ...
            info.nActive>=1 && info.nActive<=ctx.npatches
        adjust=spatialWaveAICcAdjustment(ctx.method1,ctx.ydata,ctx.firstFitted,p(6),p(7),true);
        value=getAICc(ctx.method1,ctx.dist1,info.nActive,ctx.flag1,1,obj, ...
            numel(ctx.ydata),ctx.onset_fixed,adjust,map.UB>map.LB);
        if isfinite(value)
            score=value;
            active=info.nActive;
            after=info.activationTime(active);
            contributing=info.nContributing;
            [trialBinding,trialStatus]=capCheck(ctx,p,settings);
        end
    end
    valid=isfinite(score) && isfinite(after);
    improved=valid && score<prior;
    if improved
        ranks(i,[1 4])=[active score];
        params(i,:)=p;
        infos{k}=info;
    end
    stable=NaN;
    if stage==2
        stable=valid && abs(score-prior)<=0.1 && abs(after-before)<=onsetTol && ...
            active==original.nActive && contributing==original.nContributing && ...
            ~strcmp(status,'failed') && strcmp(status,trialStatus) && isequaln(binding,trialBinding);
    end
    logRows(j,:)=[stage ctx.npatches ctx.typedecline1 ctx.onset_thr prior score before after ...
        original.nActive active original.nContributing contributing binding trialBinding ...
        valid improved stable];
end
end

function [binding,status]=capCheck(ctx,p,settings)
binding=NaN; status='off';
if settings.checkPatchLimit
    diag=spatialWavePatchDiagnostic(ctx.timevect,ctx.I0,ctx.npatches,ctx.onset_fixed, ...
        ctx.onset_thr,ctx.flag1,ctx.typedecline1,p,ctx.odeOptions);
    binding=diag.capBinding;
    status=diag.status;
end
end
