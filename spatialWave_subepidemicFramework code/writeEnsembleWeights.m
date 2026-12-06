function writeEnsembleWeights(path,members,code,weights,aicc,calibrationWIS,method1)
% Record the weights in the order used by the pool.
if nargin < 7, method1 = 0; end
labels = spatialWaveCriterionLabels(method1);
[~,rule] = ensembleWeightRule(code);
if method1 == 2 && strcmp(rule,'akaike'), rule = 'exponential_pearson_score'; end
fid = fopen(path,'wt');
if fid < 0, error('writeEnsembleWeights:open','Could not open %s',path); end
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'member,weight_code,weight_rule,weight,%s,calibration_wis\n',lower(labels.score));
for k=1:numel(weights)
    if isnumeric(members), name = num2str(members(k)); else, name = char(members{k}); end
    fprintf(fid,'"%s",%d,%s,%.17g,%.17g,%.17g\n',strrep(name,'"','""'), ...
        code,rule,weights(k),aicc(k),calibrationWIS(k));
end
end
