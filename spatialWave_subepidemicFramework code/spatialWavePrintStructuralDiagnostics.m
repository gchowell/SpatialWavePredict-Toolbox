function spatialWavePrintStructuralDiagnostics(S)
%SPATIALWAVEPRINTSTRUCTURALDIAGNOSTICS Explain support for q and its family.
%   Use the structural field of a spatialWaveIdentifiability report.
fprintf('  Contributing subepidemics = %g, q %s, decline families %s.\n', ...
    S.nContributing,S.qStatus,S.familyStatus);
if isfinite(S.rho)
    fprintf('  rho (K2/K1) = %.5g (conditional 95%% interval %.5g to %.5g).\n', ...
        S.rho,S.rhoLower,S.rhoUpper);
end
if isfinite(S.matchedQ)
    if S.family==1, other = 'power law'; else, other = 'exponential'; end
    fprintf('  The matching %s has q = %.5g',other,S.matchedQ);
    if ~S.matchInBounds
        fprintf(' (outside the specified bounds)');
    end
    fprintf('.\n');
elseif strcmp(S.familyStatus,'assess')
    fprintf('  Compare decline families before inferring a preference.\n');
end
end
