"""Compare the quick-start fit of the Python port with the MATLAB toolbox.

The MATLAB numbers are those of the repository: the two data checks of the
main README (flat baseline 23,802.14 cases per day; MAE 2,956.69 over the 30
days after May 11, 2020) and the four ranked models of
docs/images/rankings.png (active sub-epidemics, onset threshold and AICc as
printed in the titles and legends of that figure).

For every ranked model of the Python fit the script also recomputes the AICc
from the saved parameters with a second simulator (tests/reference_simulator.py,
a line-by-line port of simulateSpatialWave.m that integrates all
sub-epidemics together and restarts at each threshold crossing), so the
ranking does not rest on the simulator the fit used.

Run from the ``python`` folder (the fit takes several minutes)::

    python docs/validation/quickstart_vs_matlab.py                    # fit in ./output, then compare
    python docs/validation/quickstart_vs_matlab.py --output ./output  # compare a fit that is already there
    python docs/validation/quickstart_vs_matlab.py --parallel

The comparison is printed and written to quickstart_vs_matlab.txt in the chosen output folder.

The figure was made again with fit revision SW-15 (2026-12-10). Its values,
below, are unchanged since revision SW-12. Before that revision the AICc of the same four models was
1343.27, 1345.32, 1346.88 and 1353.92 (n*log(SSE) for all n points).
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
sys.path.insert(0, PYTHON)
sys.path.insert(0, os.path.join(PYTHON, "tests"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import numpy as np  # noqa: E402
from reference_simulator import reference_simulation  # noqa: E402

import spatialwavepredict as sw  # noqa: E402
from spatialwavepredict.ranking import load_rank_file  # noqa: E402

# read off docs/images/rankings.png: active sub-epidemics, C_thr, AICc
MATLAB_RANKING = [(4, "18397.1632", "1217.06"), (4, "18397.1632", "1219.08"), (6, "220.6997", "1220.62"),
                  (6, "220.6997", "1227.57")]  # fmt: skip
MATLAB_BASELINE = 23802.14
MATLAB_BASELINE_MAE = 2956.69


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="./output")
    parser.add_argument("--parallel", action="store_true")
    args = parser.parse_args()

    area, origin, horizon = 52, "05-11-2020", 30
    opts = sw.options().replace(npatches_fixed=6, dist1=0)  # archived MATLAB figures used Gaussian noise
    settings = dict(sw.options_fit_settings_sw(), useParallel=args.parallel)
    names = sw.OutputNames(opts, area, origin, args.output)
    if not os.path.isfile(names.finalfit_mat()):
        sw.Run_SW_subepidemicFramework(area, origin, options=opts, fit_settings=settings, output_dir=args.output,
                                       plot=False)  # fmt: skip
        sw.shutdown_pool()

    lines = []

    def say(text=""):
        print(text)
        lines.append(text)

    say("SpatialWavePredict quick start: Python port against the MATLAB toolbox")
    say("area %d, data to %s, archived Gaussian noise (seed 1), fit revision %s" % (area, origin, sw.spatialWaveFitRevision()))
    say()

    # ------------------------------------------------------------------ data checks
    top, ens, base, scores, ident, quantiles = sw.plotForecast_SW_subepidemicFramework(
        area, origin, horizon, 1, options=opts, fit_settings=settings, output_dir=args.output, plot=False,
        verbose=False,
    )  # fmt: skip
    baseline = quantiles[quantiles[:, 0] == 0]
    flat = float(baseline[0, 3 + 11])
    say("1. Data checks of the main README (independent of the optimizer and the bootstrap)")
    say("   flat baseline, cases per day     MATLAB %.2f   Python %.2f   %s"
        % (MATLAB_BASELINE, flat, "ok" if abs(flat - MATLAB_BASELINE) < 0.005 else "DIFFERENT"))  # fmt: skip
    say("   baseline MAE over 30 days        MATLAB %.2f    Python %.2f    %s"
        % (MATLAB_BASELINE_MAE, base[0], "ok" if abs(base[0] - MATLAB_BASELINE_MAE) < 0.005 else "DIFFERENT"))  # fmt: skip
    say()

    # ------------------------------------------------------------------ ranking
    ranking = sw.loadSpatialWaveFinalRanking(names.abc_mat())
    abc = sw.load_mat(names.abc_mat())
    searchRMSES = np.asarray(abc["RMSES"], dtype=float)
    say("2. Final Python search, top %d of %d candidates" % (min(8, len(searchRMSES)), len(searchRMSES)))
    say("   %-4s %-8s %-14s %-7s %s" % ("row", "active", "C_thr", "family", "AICc"))
    for k in range(min(8, len(searchRMSES))):
        say("   %-4d %-8d %-14.4f %-7d %.4f" % (k + 1, searchRMSES[k, 0], searchRMSES[k, 1], searchRMSES[k, 2],
                                                 searchRMSES[k, 3]))  # fmt: skip
    say()
    log = np.asarray(abc["multiStartDiagnostics"], dtype=float)
    if log.size:
        check = log[-1]
        say("   Independent verification at threshold %.8g, scores %.6f and %.6f, stable %d"
            % (check[3], check[4], check[5], check[16]))
    # The published figure predates adaptive search. Refinement can replace
    # a threshold, so look up its original score in the retained coarse grid.
    searchRMSES = np.asarray(abc["coarseRMSES"], dtype=float)
    say("3. Archived MATLAB ranking (docs/images/rankings.png) compared with the original Python grid")
    say("   %-12s %-8s %-12s %-10s | %-10s %-12s %s" % ("MATLAB rank", "active", "C_thr", "AICc", "Python row",
                                                         "AICc", "agreement"))  # fmt: skip
    used = set()
    allFound = True
    for k, (active, thr, aicc) in enumerate(MATLAB_RANKING, start=1):
        match = None
        for row in range(searchRMSES.shape[0]):
            if row in used:
                continue
            if (int(searchRMSES[row, 0]) == active and "%.4f" % searchRMSES[row, 1] == thr
                    and "%.2f" % searchRMSES[row, 3] == aicc):  # fmt: skip
                match = row
                break
        if match is None:
            allFound = False
            say("   %-12d %-8d %-12s %-10s | %-10s %-12s %s" % (k, active, thr, aicc, "-", "-", "NOT FOUND"))
        else:
            used.add(match)
            say("   %-12d %-8d %-12s %-10s | %-10d %-12.4f %s" % (k, active, thr, aicc, match + 1, searchRMSES[match, 3],
                                                                  "same to all digits shown"))  # fmt: skip
    say("   All four MATLAB models are in the original Python grid with the same AICc: %s" % ("yes" if allFound else "NO"))
    say()

    # ------------------------------------------------------------------ independent AICc
    say("4. Final ranking of the Python fit, and its AICc recomputed with the second simulator")
    say("   %-5s %-7s %-12s %-7s %-12s %-14s %-12s %s" % ("rank", "active", "C_thr", "family", "AICc (fit)",
                                                           "SSE (2nd sim.)", "AICc (2nd)", "difference"))  # fmt: skip
    for k in range(1, ranking.numModels + 1):
        S = load_rank_file(names.ranked_mat(k))
        P = S.P0
        t = S.data1[:, 0]
        x, activation = reference_simulation(t, S.data1[0, 1], S.patchCap, 0, S.onset_thr, opts.flag1,
                                             S.typedecline1, P[0], P[1], P[2], P[3], P[4])  # fmt: skip
        total = np.sum(x, axis=1)
        curve = np.concatenate([[total[0] - (S.patchCap - 1)], np.diff(total)])
        target = sw.movmean(S.data1[:, 1], opts.smoothfactor1)
        sse = float(np.sum((target - curve) ** 2))
        adjust = sw.spatialWaveAICcAdjustment(opts.method1, target, curve[0], P[5], P[6])[0]  # revision SW-12
        aicc = sw.getAICc(opts.method1, opts.dist1, S.npatches, opts.flag1, 1, sse, target.size, opts.onset_fixed,
                          adjust)[0]  # fmt: skip
        say("   %-5d %-7d %-12.4f %-7d %-12.4f %-14.1f %-12.4f %.1e" % (k, S.npatches, S.onset_thr, S.typedecline1,
                                                                        S.AICc_best, sse, aicc, aicc - S.AICc_best))  # fmt: skip
    say()
    S1 = load_rank_file(names.ranked_mat(1))
    inMatlab = any("%.4f" % S1.onset_thr == thr and "%.2f" % S1.AICc_best == aicc for _, thr, aicc in MATLAB_RANKING)
    if inMatlab:
        say("   Ranked model 1 of the Python fit is one of the four models of the MATLAB figure.")
    else:
        say("   Python rank 1 differs from the four models in the archived MATLAB figure.")
        say("   Active components %d, cap %d, decline family %d, threshold %.10g."
            % (S1.npatches, S1.patchCap, S1.typedecline1, S1.onset_thr))
        say("   Parameters [r p a K q] = [%s]." % " ".join("%.10g" % v for v in S1.P0[:5]))
    say()

    # ------------------------------------------------------------------ scores
    say("5. Forecast scores over %d days (Python; random numbers differ from MATLAB's)" % horizon)
    say("   %-14s %10s %12s %10s %12s" % ("model", "MAE", "coverage %", "WIS", "WIS/baseline"))
    full = scores[scores[:, 1] == horizon]
    for row in full:
        m = int(row[0])
        label = "baseline" if m == 0 else ("Ensemble(%d)" % (m - 100) if m > 100 else "ranked %d" % m)
        say("   %-14s %10.2f %12.1f %10.2f %12.2f" % (label, row[2], row[4], row[5], row[6]))

    with open(os.path.join(args.output, "quickstart_vs_matlab.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
