"""Local threshold, onset and component-count sensitivity plots for spatial waves."""

from __future__ import annotations

import csv
import os
from numbers import Real
from pathlib import Path

import numpy as np

from .errors import SpatialWaveError, spatialWaveWarning


def _read_profile(source, method):
    if isinstance(source, (str, os.PathLike)):
        from .refinement import profile_columns

        with Path(source).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = tuple(next(reader, []))
            width = len(header) - len(profile_columns())
            method = 2 if header == profile_columns(2, width) else 0
            if header != profile_columns(method, width):
                raise SpatialWaveError("SpatialWave:SensitivityProfile", "Expected the refinementProfile CSV header.")
            source = [row for row in reader if row]
            if any(len(row) != len(header) for row in source):
                raise SpatialWaveError("SpatialWave:SensitivityProfile", "Profile row and header lengths differ.")
    if method is None:
        method = 0
    if not isinstance(method, Real) or method not in range(7):
        raise SpatialWaveError("SpatialWave:InvalidMethod", "method1 must be an integer from 0 to 6.")
    try:
        if np.iscomplexobj(source):
            raise ValueError
        data = np.asarray(source, dtype=float)
        if data.shape in ((0,), (0, 0)):
            data = np.empty((0, 18))
        if data.ndim != 2 or data.shape[1] < 18:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise SpatialWaveError("SpatialWave:SensitivityProfile", "Expected a real numeric refinement profile.") from exc
    return data, method


def _bracket(data, cap, family, parent):
    """Select a single bracket by its stored choice. Missing optional diagnostics are valid."""
    for name, arg in (("patchCap", cap), ("declineFamily", family), ("parentThreshold", parent)):
        if arg is not None and (isinstance(arg, bool) or not isinstance(arg, Real)
                                or not np.isfinite(arg) or arg < 0):
            raise SpatialWaveError("SpatialWave:SensitivitySelection", f"Invalid {name}.")
    if ((cap is not None and (cap < 2 or cap != int(cap))) or
            (family is not None and family not in (1, 2))):
        raise SpatialWaveError("SpatialWave:SensitivitySelection", "Use an integer cap >= 2 and decline family 1 or 2.")

    # A partially active fit is legitimate. A single active component has no subsequent onset.
    active = data[:, 8]
    valid = (np.isfinite(data[:, :6]).all(axis=1) & (data[:, 0] >= 2)
             & np.isin(data[:, 1], [1, 2]) & (data[:, 7] == 1)
             & (active >= 1) & (active <= data[:, 0]) & (active == np.floor(active)))
    match = valid & (data[:, 9] == 1)
    if cap is not None:
        match &= data[:, 0] == cap
    if family is not None:
        match &= data[:, 1] == family
    if parent is not None:
        q = data[:, 2]
        exact = q == parent
        # Tolerate rounding in the CSV only when no exact match is available.
        match &= exact if (match & exact).any() else np.isclose(q, parent, rtol=1e-13, atol=0)
    winners = data[match]
    if not len(winners):
        raise SpatialWaveError("SpatialWave:SensitivitySelection", "No selected fit matches this local search.")
    winner = winners[np.lexsort((winners[:, 2], winners[:, 1], winners[:, 0], winners[:, 5]))[0]]
    group = (data[:, :3] == winner[:3]).all(axis=1)
    rows = data[group & valid]
    coarse = rows[rows[:, 3] == 0]
    if (len(coarse) != 1 or coarse[0, 4] != winner[2] or (rows[:, 9] == 1).sum() != 1
            or winner[5] != rows[:, 5].min()):
        raise SpatialWaveError("SpatialWave:SensitivityProfile", "Expected one grid parent and one selected minimum.")
    return rows, len(rows) == group.sum()


def _draw(fig, rows, complete, method):
    from matplotlib.ticker import MaxNLocator

    navy, teal, orange, purple = "#19324B", "#007C80", "#C4481D", "#7747A1"
    cap = int(rows[0, 0])
    family = "Exponential decline" if rows[0, 1] == 1 else "Power-law decline"
    # The generalized-growth kernel has no decline term, even though its
    # candidate rows keep a family code. At q = 0 the two families coincide.
    if not np.any(np.isfinite(rows[:, 14]) & (rows[:, 14] != 0)):
        family = f"Family {rows[0, 1]:.0f}"
    parent = np.flatnonzero(rows[:, 3] == 0)[0]
    chosen = np.flatnonzero(rows[:, 9] == 1)[0]
    delta = rows[:, 5] - rows[chosen, 5]
    height = delta.max() or 1.0
    active = rows[:, 8]
    times = np.where((active > 1) & np.isfinite(rows[:, 6]), rows[:, 6], np.nan)
    score = "Δ penalized Pearson χ²" if method == 2 else "ΔAICc"
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=.065, right=.976, bottom=.237, top=.729, wspace=.31)
    fig.suptitle("Onset threshold sensitivity", x=.065, y=.95, ha="left", color=navy, weight="bold", fontsize=18)
    fig.text(.976, .91, f"{family}   /   Component limit {cap}", ha="right", color=navy, fontsize=12)
    legend = []
    panels = [(rows[:, 4], delta, "Onset threshold", score), (times, delta, "Last activation time", score),
              (rows[:, 4], active, "Onset threshold", "Active components")]
    for idx, (ax, (x, y, xlabel, ylabel)) in enumerate(zip(axes, panels)):
        ax.set_axisbelow(True)
        ax.tick_params(colors=navy, labelsize=10, length=3)
        ax.grid(axis="y", color="#DDE7EB", linewidth=.8)
        ax.grid(axis="x", visible=False)
        for side, spine in ax.spines.items():
            spine.set_visible(side in ("left", "bottom"))
            spine.set_color("#AABCC5")
        ax.set_xlabel(xlabel, color=navy, weight="bold", labelpad=9, fontsize=11)
        ax.set_ylabel(ylabel, color=navy, labelpad=8, fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        if idx < 2:
            ax.set_ylim(-.085*height, 1.09*height)
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.set_ylim(max(1, active.min()-1)-.25, min(cap, active.max()+1)+.25)
        for offset, name, key, color in ((0, "Grid", parent, navy), (.47, "Selected", chosen, orange)):
            val = y[key] if idx == 2 else x[key]
            label = f"{val:.6g}" if np.isfinite(val) else "n/a"
            ax.text(offset, 1.094, f"{name}   {label}", color=color, fontsize=10.5,
                    weight="bold", transform=ax.transAxes)
        show = np.isfinite(x)
        if not show.any():
            ax.set_xticks([])
            ax.text(.5, .52, "No later activation", color=navy, ha="center", transform=ax.transAxes)
            continue
        margin = .085 * np.ptp(x[show]) or max(.5, .05 * abs(x[show][0]))
        ax.set_xlim(x[show].min()-margin, x[show].max()+margin)
        # Avoid connecting across missing fits, changes of count and reversed onsets.
        if idx < 2 and complete and show.all() and len(rows) > 1 and np.ptp(active) == 0:
            order = np.argsort(rows[:, 4])
            diff = np.diff(x[order])
            if (diff > 0).all() or (diff < 0).all():
                ax.plot(x[order], y[order], color="#7DBCBD", lw=1.3)
        dots, = ax.plot(x[show], y[show], "o", ms=6.5, color=teal, mec="white", mew=.7, label="Evaluated fit")
        if idx == 0:
            legend.append(dots)
        bound = rows[:, 11] == 1
        if idx == 2 and bound.any():
            flags, = ax.plot(x[bound], y[bound], "^", ms=8, mfc=purple, mec="white", mew=.6,
                             label="Limit delayed activation")
            legend.append(flags)
        for key, marker, size, face, edge, width, label in (
                (parent, "s", 12, "white", navy, 1.8, "Grid fit"),
                (chosen, "D", 8, orange, "white", .7, "Selected fit")):
            if show[key]:
                symbol, = ax.plot(x[key], y[key], marker, ms=size, mfc=face, mec=edge, mew=width, label=label)
                if idx == 0:
                    legend.append(symbol)
                if idx == 2 and bound[key]:
                    ax.plot(x[key], y[key], "o", ms=18, mfc="none", mec=purple, mew=1.2)
    fig.legend(handles=legend, ncol=len(legend), loc="lower center", bbox_to_anchor=(.5, .023),
               frameon=False, fontsize=10.5, labelcolor=navy)


def plotSpatialWaveThresholdSensitivity(profile, method1=0, patchCap=None, declineFamily=None, parentThreshold=None,
                                        *, input_dir="./input"):
    """Plot one local search from its numeric matrix or refinementProfile CSV.

    A CSV supplies its own score label. Pass method1=2 for a Pearson matrix.
    A driver CSV beside its fit files is checked against the completed run.
    Pass the original input_dir to check for corrected calibration counts.
    The lowest-scoring local winner matching the optional selectors determines
    the bracket. Ties favor smaller cap, family code, then parent threshold.
    A single active component has no subsequent activation to plot. Differences
    are local to this bracket. An empty profile returns None.
    """
    data, method = _read_profile(profile, method1)
    if isinstance(profile, (str, os.PathLike)):
        from .fit_guard import check_profile

        check_profile(profile, data, method, input_dir)
    if not len(data):
        return None
    rows, complete = _bracket(data, patchCap, declineFamily, parentThreshold)
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 5.2), facecolor="white")
    try:
        _draw(fig, rows, complete, method)
    except Exception:
        plt.close(fig)
        raise
    return fig


def write_threshold_sensitivity(stem, profile, enabled, method1=0):
    """Replace a fit's optional PNG without changing any existing pyplot figures."""
    path = Path(str(stem) + "-thresholdSensitivity.png")
    try:
        if path.is_file():
            path.unlink()
        if not enabled:
            return None
        data, method = _read_profile(profile, method1)
        if not len(data):
            return None
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        rows, complete = _bracket(data, None, None, None)
        fig = Figure(figsize=(14, 5.2), facecolor="white")
        FigureCanvasAgg(fig)
        _draw(fig, rows, complete, method)
        fig.savefig(path, dpi=160, facecolor="white")
        return str(path)
    except Exception as exc:
        spatialWaveWarning("SpatialWave:SensitivityExport", "Could not export %s (%s).", path, exc)
        return None
