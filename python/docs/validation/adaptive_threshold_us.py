"""Reproduce the U.S. three-point local threshold check without a full grid search.

Run from the python folder with the checked-out package or an editable install.
The two endpoints bound one local search. A fresh global optimization, bootstrap
and evaluation across forecast origins are separate analyses.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import spatialwavepredict as sw
from spatialwavepredict.io import load_area_series
from spatialwavepredict.refinement import refine_screen, write_refinement


def run(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    data, _ = load_area_series("cumulative-daily-coronavirus-cases-USA-05-11-2020.txt", 52, 1)
    cfg = sw.spatialWaveFitSettings(dict(adaptiveThreshold=True, refineMaxMinima=1,
                                         plotThresholdSensitivity=True, fitMaxAttempts=1))
    grid = sw.spatialWaveThresholdGrid(data, 7, data[0], cfg.thresholdLowPoints)
    target = sw.spatialWaveFitSeries(data, 7, 0, cfg)[0]
    lb, ub, scale, seed = sw.spatialWaveSearchSpace(data, 1, 0, cfg)
    ctx = sw.Struct(timevect=np.arange(len(data), dtype=float), ydata=target, I0=data[0],
                    npatches=6, onset_fixed=0, flag1=1, typedecline1=2, method1=0, dist1=0,
                    odeOptions=sw.spatialWaveOdeOptions(), weekdayFactor=None, firstFitted=data[0],
                    LB=lb, UB=ub, isLog=scale, z0=seed, upper=target.sum())
    # The published power-law fit in quickstart_vs_matlab.txt is a shared start.
    ref = np.array([.5498815713, .9243431348, 1., 328101.7025, .2100302777, 0., 0.])
    ranks, params, trials, infos = [], [], [], []
    for theta in grid[2:5]:
        ctx.onset_thr = theta
        p, obj, info = sw.fitSpatialWaveModel(ctx, seed, lb, ub, scale, np.vstack([ref, seed]),
                                             0, cfg, np.random.default_rng(1))
        if not info.success:
            raise RuntimeError(f"Failed to reproduce threshold {theta:.8g}")
        adj = sw.spatialWaveAICcAdjustment(0, target, data[0])[0]
        score = sw.getAICc(0, 0, info.nActive, 1, 1, obj, len(data), 0, adj, ub > lb)[0]
        ranks.append([info.nActive, theta, 2, score])
        params.append(p)
        trials.append([6, theta, 2, 1])
        infos.append(info)
    ranks, params = np.array(ranks), np.array(params)
    if np.argmin(ranks[:, 3]) != 1 or abs(ranks[1, 3]-1202.157) > .01:
        raise RuntimeError(f"The starting bracket differs from the reference. Grid results\n{ranks}")
    out = refine_screen(ranks, params, np.array(trials), infos, ctx, cfg, sw.fitSpatialWaveModel)
    out.update(file=str(folder / "USA.mat"), method1=0)
    write_refinement(out, cfg)
    # Independently recompute the selected score on the calibration grid.
    row = out.refinementProfile[out.refinementProfile[:, 9] == 1][0]
    _, _, curve, _, act = sw.simulateSpatialWave(ctx.timevect, data[0], 6, 0, row[4], 1, 2, *params[1, :5])
    n = len(data)-1
    k = sw.get_nparams(0, 0, act.nActive, 1, 1, 0, ub > lb)
    score = n*(np.log(np.mean((curve[1:]-target[1:])**2)) + np.log(2*np.pi)+1) + 2*k + 2*k*(k+1)/(n-k-1)
    np.testing.assert_allclose([score, act.time[act.nActive-1]], row[[5, 6]], rtol=1e-7)
    print(out.refinementSummaryColumns)
    print(out.refinementSummary)
    print("Selected row", row)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/threshold-demo"))
    run(parser.parse_args().output)
