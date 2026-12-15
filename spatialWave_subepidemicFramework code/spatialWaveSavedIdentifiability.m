function pii = spatialWaveSavedIdentifiability(Phatss, P0, bootstrapDiagnostics, patchCap, fitResult)
%SPATIALWAVESAVEDIDENTIFIABILITY Identifiability report of a saved fit.
%   pii = spatialWaveSavedIdentifiability(Phatss, P0, bootstrapDiagnostics)
%   computes spatialWaveIdentifiability.m from what the file of a ranked
%   model holds: the bootstrap refits, the ranked fit and the search bounds
%   (bootstrapDiagnostics.searchLB/searchUB, saved since revision SW-2).
%   The report settings in force now are used (PIIscale,
%   notIdentifiedRatio, weaklyIdentifiedPII, tradeoffCorrelation), so no fit has to be repeated
%   to change them. If supplied, fitResult provides the cumulative curves
%   for the structural check. Otherwise reuse saved structural diagnostics
%   if present. Older calls without either retain the earlier report.
%
%   Returns [] for a fit that does not hold its search bounds (made before
%   revision SW-2) or whose arrays do not have 7 columns.
%
%   Revision SW-6.
pii = [];
if ~(isstruct(bootstrapDiagnostics) && isfield(bootstrapDiagnostics,'searchLB') && isfield(bootstrapDiagnostics,'searchUB'))
    return
end
if ~(isnumeric(Phatss) && size(Phatss,2)==7 && size(Phatss,1)>=1 && numel(P0)==7 && ...
        numel(bootstrapDiagnostics.searchLB)==7 && numel(bootstrapDiagnostics.searchUB)==7)
    return
end
if nargin<4
    patchCap = [];
    if isfield(bootstrapDiagnostics,'patchCap'), patchCap = bootstrapDiagnostics.patchCap; end
end
flag1=[];
if isfield(bootstrapDiagnostics,'growthModel'), flag1=bootstrapDiagnostics.growthModel; end
if nargin<5 || isempty(fitResult)
    fitResult = [];
    if isfield(bootstrapDiagnostics,'identifiability') && ...
            isfield(bootstrapDiagnostics.identifiability,'structural')
        fitResult = bootstrapDiagnostics.identifiability.structural;
    end
end
pii = spatialWaveIdentifiability(Phatss,bootstrapDiagnostics.searchLB,bootstrapDiagnostics.searchUB, ...
    P0,[],[],[],patchCap,flag1,fitResult);
end
