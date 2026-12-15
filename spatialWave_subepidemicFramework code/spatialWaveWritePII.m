function spatialWaveWritePII(filename, pii, ranks)
%SPATIALWAVEWRITEPII Write identifiability reports to a CSV file.
%   spatialWaveWritePII(filename, pii) writes one report
%   (spatialWaveIdentifiability.m); with a cell array of reports and RANKS,
%   one block per ranked model with its rank in the first column.
%
%   One row per parameter: the columns of the printed table at full
%   precision, the search bounds, whether the parameter is fixed, the
%   verdict, and the parameter it is most strongly correlated with over the
%   refits (rank correlation). If available, model-level structural
%   diagnostics follow the parameter columns, repeated for each row.
%
%   Revision SW-6 (after subepidemicWritePII.m of the SubEpiPredict toolbox).
%
%   See also spatialWaveIdentifiability, spatialWavePrintPII

if isstruct(pii)
    pii = {pii};
end
withRank = nargin>=3 && ~isempty(ranks);
if withRank && numel(ranks)~=numel(pii)
    error('SpatialWave:PIIRanks','ranks must have one entry per report.');
end
cols = {'estimate','median','CI_LB','CI_UB','PII','PII_rangeFrac','PII_scale','PII_box', ...
    'PII_ratio','fracLB','fracUB','MCSE_CI_LB','MCSE_CI_UB','MCSE_PII','bound_LB','bound_UB'};
fid = fopen(filename,'w');
if fid<0
    error('SpatialWave:PIIFile','The file %s could not be opened for writing.',filename);
end
if withRank
    fprintf(fid,'ranked_model,');
end
fprintf(fid,'parameter');
fprintf(fid,',%s',cols{:});
fprintf(fid,',fixed,verdict,most_correlated_with,rank_correlation');
withStructural = any(cellfun(@(s) isfield(s,'structural'),pii(:)));
if withStructural
    fprintf(fid,',n_contributing,decline_family,q_status,family_status,rho,rho_lower,rho_upper,matched_q,match_in_bounds');
end
fprintf(fid,'\n');
for m = 1:numel(pii)
    S = pii{m};
    extra = '';
    if isfield(S,'structural')
        d = S.structural;
        extra = sprintf(',%s,%s,%s,%s,%s,%s,%s,%s,%s',localNumber(d.nContributing), ...
            localNumber(d.family),d.qStatus,d.familyStatus,localNumber(d.rho), ...
            localNumber(d.rhoLower),localNumber(d.rhoUpper),localNumber(d.matchedQ), ...
            localNumber(d.matchInBounds));
    elseif withStructural
        extra = ',NaN,NaN,unknown,unknown,NaN,NaN,NaN,NaN,NaN';
    end
    for k = 1:numel(S.name)
        if withRank
            fprintf(fid,'%d,',ranks(m));
        end
        fprintf(fid,'%s',S.name{k});
        for c = 1:numel(cols)
            fprintf(fid,',%s',localNumber(S.(cols{c})(k)));
        end
        other = abs(S.correlation(k,:));
        other(k) = NaN;
        if all(isnan(other))
            partner = ''; rho = NaN;
        else
            [~,j] = max(other);          % max ignores NaN
            partner = S.name{j}; rho = S.correlation(k,j);
        end
        fprintf(fid,',%d,%s,%s,%s%s\n',S.fixed(k),S.verdict{k},partner,localNumber(rho),extra);
    end
end
fclose(fid);
end

% -----------------------------------------------------------------------------
function s = localNumber(x)
if isnan(x)
    s = 'NaN';
elseif isinf(x)
    if x>0, s = 'Inf'; else, s = '-Inf'; end
else
    s = sprintf('%.10g',x);
end
end
