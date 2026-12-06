function T = spatialWaveRankingTable(performanceTop,fits,method1)
labels=spatialWaveCriterionLabels(method1);
components=cellfun(@(f) [f.AICcFitTerm f.AICcPenaltyTerm],fits,'UniformOutput',false);
T=array2table([performanceTop vertcat(components{:})],'VariableNames', ...
    {'i_th-ranked model',labels.score,labels.support,labels.fit_term,'complexity_penalty'});
if method1 == 2
    T.pearson_denominators_valid=reshape(cellfun(@(f) all(f.scoringCurve(:)>0),fits),[],1);
end
end
