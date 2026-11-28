"""Compare the count-scaled bounds of r with the bounds by growth model (revision SW-11).

usage: python r_bounds_by_kernel.py <python_folder> <input_folder> <out_csv>

Fits the logistic and Richards models to calibration windows of the bundled
series twice: "old" with fit_settings = {'rBoundsByKernel': False} (r from
mean(first two counts)/200 for every model) and "new" with the defaults
(logistic: r in [1e-3, 10] per time step; Richards: r from 1e-3). Every fit:
up to 6 sub-epidemics, both decline families, 10 start points, seed 1.
About 30 fits of 1 to 2 minutes and 6 Richards fits of up to 20 minutes on one core;
two run at a time. Summary: python r_bounds_by_kernel_summary.py <out_csv>
"""
import sys, os, time, warnings, csv, itertools
import numpy as np
from multiprocessing import Pool
PKG, INP, OUT = sys.argv[1:4]
sys.path.insert(0, PKG)
import matplotlib; matplotlib.use("Agg")
import spatialwavepredict as sw
from spatialwavepredict.fitting import fittingModifiedLogisticFunctionPatchABC
from spatialwavepredict.model import simulateSpatialWave
from spatialwavepredict.settings import spatialWaveFitSettings
from spatialwavepredict.search import spatialWaveSearchSpace
NP, NSTART = 6, 10

def inc(fname, col, cum=True):
    d = np.loadtxt(os.path.join(INP, fname), ndmin=2)[:, col - 1].astype(float)
    return np.maximum(np.concatenate(([d[0]], np.diff(d))), 0) if cum else d

def jobs():
    y = inc("cumulative-daily-coronavirus-cases-USA-05-31-2021.txt", 52)
    W = np.loadtxt(os.path.join(INP, "cumulative-daily-coronavirus-cases-World13-05-31-2021.txt"), ndmin=2)
    wc = lambda c: np.maximum(np.concatenate(([W[0, c - 1]], np.diff(W[:, c - 1]))), 0)
    ym = inc("cumulative-weekly-monkeypox-cases-USA-07-20-2023.txt", 1)
    usa = lambda e: ("covid cases USA", y, e, 90, 14, 7)
    ys = inc("daily-SARS-cases-Singapore-02-25-2003.txt", 1, False)
    mpox = ("mpox weekly USA", ym, 28, 16, 4, 1)
    # logistic, least squares: 15 windows
    L = [(usa(e), 3, 0) for e in (75, 110, 150, 190, 230, 270, 310, 350, 390, 430)]
    L += [(("covid World13 col%d" % c, wc(c), 300, 90, 14, 7), 3, 0) for c in (1, 2, 3)]
    L += [(mpox, 3, 0), (("SARS Singapore", ys, 45, 90, 10, 1), 3, 0)]
    # logistic, Poisson and negative binomial likelihoods
    L += [(usa(e), 3, m) for m in (1, 3) for e in (190, 350)]
    # Richards, least squares (slow: see the note)
    L += [(mpox, 4, 0), (usa(350), 4, 0), (usa(190), 4, 0)]
    return [(j, f, m, mode) for (j, f, m) in L for mode in ("old", "new")]

def run(job):
    (lab, y, end, cal, h, sm), flag1, METHOD, mode = job
    warnings.simplefilter("ignore")
    S = spatialWaveFitSettings({"rBoundsByKernel": mode == "new"})
    win = y[max(0, end - cal):end].copy(); win = win[np.flatnonzero(win > 0)[0]:]
    data1 = np.column_stack([np.arange(win.size, dtype=float), win])
    t0 = time.time()
    try:
        R, PS, n, thr, td, P, se = fittingModifiedLogisticFunctionPatchABC("x", data1, 1, np.arange(1, win.size + 1), 0, flag1,
            [1, 2], NSTART, method1=METHOD, dist1=METHOD, npatches_fixed=NP, onset_fixed=0, smoothfactor1=sm,
            calibrationperiod1=cal, fit_settings=S, save=False, plot=False, verbose=False, rng=np.random.default_rng(1))
    except Exception as ex:
        return dict(series=lab, end=end, flag1=flag1, method=METHOD, mode=mode, error=repr(ex)[:200])
    LB, UB, _, _ = spatialWaveSearchSpace(win, flag1, METHOD, S)
    r, p, a, K, q = [float(v) for v in P[:5]]
    tv = np.asarray(se.timevect, float); tf = np.concatenate([tv, tv[-1] + np.arange(1, h + 1)])
    n = int(n)
    _, x, tot, _, act = simulateSpatialWave(tf, se.I0, NP if n > 1 else 1, 0, thr, flag1, int(td), r, p, a, K, q)
    tot = np.asarray(tot, float).ravel(); fit = tot[:tv.size]; fc = tot[tv.size:]
    obs = y[end:end + h]; k = min(fc.size, obs.size)
    yd = np.asarray(se.ydata, float).ravel()
    return dict(series=lab, end=end, flag1=flag1, method=METHOD, mode=mode, y0=win[0], rLB=LB[0], rUB=UB[0], n=n, thr=float(thr), td=int(td),
                aicc=float(R[0, 3]), r=r, a=a, K=K, q=q, cases=float(win.sum()),
                r_atLB=int(np.isclose(r, LB[0], rtol=1e-3)), r_atUB=int(np.isclose(r, UB[0], rtol=1e-3)),
                fit_mae=float(np.mean(np.abs(fit - yd))), fc_mae=float(np.mean(np.abs(fc[:k] - obs[:k]))) if k else np.nan,
                secs=round(time.time() - t0, 1))

if __name__ == "__main__":
    J = jobs(); print(len(J), "fits", flush=True)
    keys = ["series","end","flag1","method","mode","y0","rLB","rUB","n","thr","td","aicc","r","a","K","q","cases","r_atLB","r_atUB","fit_mae","fc_mae","fc_sum","obs_sum","nActiveEnd","secs","error"]
    with Pool(2) as pool, open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore"); w.writeheader()
        for i, row in enumerate(pool.imap_unordered(run, J)):
            w.writerow(row); fh.flush()
            print(i + 1, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k in ("series","end","flag1","method","mode","y0","rLB","n","thr","td","aicc","r","a","K","q","cases","fit_mae","fc_mae","secs","error")}, flush=True)
