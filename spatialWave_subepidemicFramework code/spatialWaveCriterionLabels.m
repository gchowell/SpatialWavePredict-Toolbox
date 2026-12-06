function labels = spatialWaveCriterionLabels(method1)
% Headers and captions for the selected ranking statistic.
if method1 == 2
    labels.score = 'penalized_pearson_chi2';
    labels.support = 'relative_score_support';
    labels.fit_term = 'twice_adjusted_pearson_chi2';
    labels.score_title = 'Penalized Pearson chi-squared';
    labels.support_title = 'Relative score support';
    labels.ratio_title = 'Inverse relative score support';
else
    labels.score = 'AICc';
    labels.support = 'RelativeLikelihood';
    labels.fit_term = 'neg2_log_likelihood';
    labels.score_title = 'AICc';
    labels.support_title = 'Relative likelihood';
    labels.ratio_title = 'Evidence ratio';
end
end
