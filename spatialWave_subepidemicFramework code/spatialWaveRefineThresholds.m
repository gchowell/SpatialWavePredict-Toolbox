function [ranks,params,profile,profileColumns,summary,summaryColumns] = ...
    spatialWaveRefineThresholds(ranks,params,trials,fitInfo,ctx,settings)
%SPATIALWAVEREFINETHRESHOLDS Refine grid minima within cap and decline family.
%   Ranks and parameters must be in original search order. TRIALS and
%   FITINFO cover the entire grid, including failed fits. Refinement only
%   replaces a parent on strict improvement. Trial midpoints do not get
%   additional ranking slots. The caller sorts ranks and parameters together.
%
%   Round 0 records the parent. The selected row is the winner within that
%   bracket. Stop codes: 1 score and onset tolerances met, 2 round limit,
%   3 no distinct midpoint. Times are in observation intervals. A profile
%   describes sensitivity to the threshold, not a confidence interval.

labels=spatialWaveCriterionLabels(ctx.method1);
coarseLabel='coarseAICc';
if ctx.method1==2, coarseLabel=['coarse_' labels.score]; end
profileColumns={'patchCap','declineFamily','parentThreshold','round','onset_thr', ...
    labels.score,'lastOnset','success','nActive','selected','secondOnset', ...
    'capBinding','nextOnset','delay','q','exitflag','nContributing','activeChanged'};
ctx.profileWidth=0;
if settings.adaptiveThreshold && ctx.onset_fixed==0 && any(trials(:,1)>1)
    ctx.profileWidth=max(trials(:,1));
    for j=1:ctx.profileWidth
        profileColumns{end+1}=sprintf('activationTime%d',j); %#ok<AGROW>
    end
end
summaryColumns={'patchCap','declineFamily','parentThreshold','threshold', ...
    coarseLabel,labels.score,'rounds','stopCode','nActive','capBinding'};
profile=zeros(0,numel(profileColumns));
summary=zeros(0,numel(summaryColumns));
if ~settings.adaptiveThreshold || ctx.onset_fixed~=0 || ~any(trials(:,1)>1)
    return
end

% Every successful screen fit entered the unsorted arrays once. Record the
% mapping explicitly, since column 1 of ranks holds nActive, not patchCap.
accepted=find(trials(:,4)==1);
if numel(accepted)~=size(ranks,1) || ~isequal(trials(accepted,2:3),ranks(:,2:3)) ...
        || size(params,1)~=size(ranks,1) || numel(fitInfo)~=size(trials,1)
    error('SpatialWave:RefinementOrder','The grid results must be in original search order.');
end
owner=zeros(size(trials,1),1);
owner(accepted)=1:numel(accepted);
coarseP=params;
% Only deterministic warm starts. No new random retries or changes to the
% bootstrap stream are allowed, even when a probe fails.
state=rng;
cleanup=onCleanup(@() rng(state)); %#ok<NASGU>
settings.fitMaxAttempts=1;
cutoff=min(ctx.I0,1);
groups=unique(trials(trials(:,1)>1,[1 3]),'rows');
for g=1:size(groups,1)
    ctx.npatches=groups(g,1);
    ctx.typedecline1=groups(g,2);
    rows=find(trials(:,1)==ctx.npatches & trials(:,3)==ctx.typedecline1);
    [theta,order]=sort(trials(rows,2));
    rows=rows(order);
    idx=owner(rows);
    % A failed fit still sets the edge of its neighbor's bracket.
    score=inf(size(theta));
    score(idx>0)=ranks(idx(idx>0),4);
    score(~isfinite(score))=Inf;
    local=find(isfinite(score) & score<[Inf;score(1:end-1)] & score<=[score(2:end);Inf]);
    [~,order]=sortrows([score(local) theta(local)],[1 2]);
    for k=local(order(1:min(end,settings.refineMaxMinima))).'
        lo=boundary(0);
        hi=boundary(max(theta(k),ctx.upper));
        if k>1, lo=endpoint(k-1,theta,idx,coarseP); end
        if k<numel(theta), hi=endpoint(k+1,theta,idx,coarseP); end
        best=endpoint(k,theta,idx,coarseP);
        best.score=score(k);
        best=describe(best,fitInfo{rows(k)},ctx,settings);
        ctx.parentActive=best.nActive;
        best.row=size(profile,1)+1;
        profile(end+1,:)=record(best,ctx,theta(k),0); %#ok<AGROW>
        stopCode=2;
        rounds=0;
        for step=1:settings.refineMaxRounds
            probes=[midpoint(lo.theta,best.theta,cutoff),midpoint(best.theta,hi.theta,cutoff)];
            probes=probes(isfinite(probes));
            if isempty(probes)
                stopCode=3;
                break
            end
            rounds=step;
            starts=unique([best.p;lo.p;hi.p;ctx.z0],'rows','stable');
            old=best;
            nextLo=lo;
            nextHi=hi;
            stable=true;
            for value=probes
                ctx.onset_thr=value;
                probe=boundary(value);
                [p,fval,info]=fitSpatialWaveModel(ctx,ctx.z0,ctx.LB,ctx.UB,ctx.isLog,starts,0,settings);
                probe.exitflag=info.exitflag;
                if info.success
                    % Use the same conditioning and active-count penalty as
                    % the original grid, including for a partially active wave.
                    adjust=spatialWaveAICcAdjustment(ctx.method1,ctx.ydata,ctx.firstFitted,p(6),p(7),true);
                    s=getAICc(ctx.method1,ctx.dist1,info.nActive,ctx.flag1,1, ...
                        fval,numel(ctx.ydata),ctx.onset_fixed,adjust,ctx.UB>ctx.LB);
                    if isfinite(s)
                        probe.p=p;
                        probe.score=s;
                        probe=describe(probe,info,ctx,settings);
                    end
                end
                probe.row=size(profile,1)+1;
                profile(end+1,:)=record(probe,ctx,theta(k),step); %#ok<AGROW>
                % All probes must agree on the active count and cap status.
                % Failed probes and missing onsets cannot establish stability.
                stable=stable && probe.nActive==old.nActive && ...
                    abs(probe.last-old.last)<=settings.refineOnsetTol && ...
                    ~strcmp(probe.status,'failed') && strcmp(probe.status,old.status) && ...
                    isequaln(probe.binding,old.binding);
                if probe.score<best.score, best=probe; end
                if value<old.theta
                    nextLo=probe;
                else
                    nextHi=probe;
                end
            end
            if best.theta<old.theta
                hi=old;
            elseif best.theta>old.theta
                lo=old;
            else
                lo=nextLo;
                hi=nextHi;
            end
            if stable && old.score-best.score<=settings.refineAICcTol
                stopCode=1;
                break
            end
        end
        profile(best.row,10)=1;
        summary(end+1,:)=[ctx.npatches ctx.typedecline1 theta(k) best.theta ...
            score(k) best.score rounds stopCode best.nActive best.binding]; %#ok<AGROW>
        if best.score<score(k)
            ranks(idx(k),:)=[best.nActive best.theta ctx.typedecline1 best.score];
            params(idx(k),:)=best.p;
        end
    end
end
end

function b=boundary(value)
b=struct('theta',value,'p',[],'score',NaN,'nActive',NaN,'second',NaN, ...
    'last',NaN,'binding',NaN,'next',NaN,'delay',NaN,'status','off', ...
    'q',NaN,'exitflag',NaN,'row',0,'nContributing',NaN,'times',[]);
end

function b=endpoint(k,theta,idx,params)
b=boundary(theta(k));
if idx(k)>0, b.p=params(idx(k),:); end
end

function b=describe(b,info,ctx,settings)
b.nActive=info.nActive;
b.nContributing=info.nContributing;
b.times=info.activationTime(:).';
b.exitflag=info.exitflag;
b.q=b.p(5);
if b.nActive>=2
    b.second=info.activationTime(2);
    b.last=info.activationTime(b.nActive);
end
if settings.checkPatchLimit
    d=spatialWavePatchDiagnostic(ctx.timevect,ctx.I0,ctx.npatches,ctx.onset_fixed, ...
        b.theta,ctx.flag1,ctx.typedecline1,b.p,ctx.odeOptions);
    b.status=d.status;
    b.binding=d.capBinding;
    b.next=d.nextOnset;
    b.delay=d.delay;
end
end

function row=record(b,ctx,parent,step)
times=nan(1,ctx.profileWidth);
times(1:numel(b.times))=b.times;
changed=NaN;
if isfinite(b.score), changed=double(b.nActive~=ctx.parentActive); end
row=[ctx.npatches ctx.typedecline1 parent step b.theta b.score b.last ...
    isfinite(b.score) b.nActive 0 b.second b.binding b.next b.delay b.q b.exitflag ...
    b.nContributing changed times];
end

function mid=midpoint(a,b,cutoff)
% A seed-equivalent positive threshold duplicates threshold zero.
mid=a+(b-a)/2;
if mid<=cutoff, mid=cutoff+(b-cutoff)/2; end
if ~(mid>a && mid<b && mid>cutoff), mid=NaN; end
end
