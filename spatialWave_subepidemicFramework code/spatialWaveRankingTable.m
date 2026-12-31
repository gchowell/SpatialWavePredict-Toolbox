function T = spatialWaveRankingTable(performanceTop,fits,method1)
labels=spatialWaveCriterionLabels(method1);
components=cellfun(@(f) [f.AICcFitTerm f.AICcPenaltyTerm],fits,'UniformOutput',false);
T=array2table([performanceTop vertcat(components{:})],'VariableNames', ...
    {'i_th-ranked model',labels.score,labels.support,labels.fit_term,'complexity_penalty'});
if method1 == 2
    T.pearson_denominators_valid=reshape(cellfun(@validPearson,fits),[],1);
end
end

function valid=validPearson(fit)
% Use the same zero/zero limit as the accepted score. A summary without
% observations cannot establish that a zero mean had a matching zero.
mu=fit.scoringCurve(:);
if isfield(fit,'target')
    valid=isfinite(getSpatialWaveObjective(fit.target,mu,2));
else
    valid=~isempty(mu) && isreal(mu) && all(isfinite(mu) & mu>0);
end
end
