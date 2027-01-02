"""Compare two completed SW-23 Python forecast archives, with no refitting.

From python/ run
    python docs/validation/compare_component_limits.py path/to/forecast-A path/to/forecast-B
Supply the 6-component issue first and the 12-component issue second.
Both inputs must be scored Akaike forecasts of the bundled May 11 U.S. example.
"""
import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np


def require(ok, what):
    if not ok:
        raise ValueError(what)


def read_issue(folder, cap):
    def manifest(directory):
        return json.loads((directory / "manifest.json").read_text(encoding="utf8"))

    fit = manifest(folder.parent / "fit")
    issue = manifest(folder)
    require(fit["kind"] == "fit" and issue["kind"] == "forecast" and
            fit["fitRunId"] == issue["fitRunId"] == folder.parent.name, "Mismatched run IDs")
    for record in (fit, issue):
        require(record["implementation"] == "Python" and record["fitRevision"] == "SW-23"
                and record["origin"] == "05-11-2020" and record["area"] == 52, "Wrong series or revision")
    require(fit["options"]["npatches_fixed"] == cap and fit["numModels"] == 4
            and issue["weight_type"] == 1 and issue["horizon"] == 30 and issue["scored"],
            "Expected a scored 30-day Akaike forecast with four ranks and the requested cap")

    def read(prefix):
        matches = [s for s in issue["files"] if s.startswith(prefix) and s.endswith(".csv")]
        require(len(matches) == 1, f"Expected one {prefix} file")
        with (folder / matches[0]).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    rows = read("Ensemble(4)-")
    dates = [dt.date(*(int(row[k]) for k in ("year", "month", "day"))) for row in rows]
    require(dates == [dt.date(2020, 2, 27) + dt.timedelta(days=i) for i in range(105)], "Wrong calendar")
    values = np.array([[float(row[k]) for k in ("data", "point_forecast", "LB", "UB")] for row in rows])
    require(np.isfinite(values).all(), "Incomplete series")
    scored = read("performance-forecasting-byHorizon-")
    summary = {int(row["model"]): row for row in scored if int(row["horizon"]) == 30}
    require(set(summary) == {0, 1, 2, 3, 4, 102, 103, 104}, "Incomplete scores")
    y, point, low, high = values[-30:].T
    require(np.all(low <= point) and np.all(point <= high), "Unordered prediction intervals")
    np.testing.assert_allclose(np.mean(abs(y - point)), float(summary[104]["MAE"]))
    np.testing.assert_allclose(np.mean((low <= y) & (y <= high)) * 100, float(summary[104]["Coverage 95%PI"]))
    np.testing.assert_allclose(float(summary[104]["WIS"]) / float(summary[0]["WIS"]),
                               float(summary[104]["WIS relative to baseline"]))
    checks = []
    weights = read("ensemble-weights(4)-")
    require([int(row["member"]) for row in weights] == [1, 2, 3, 4], "Missing ensemble weights")
    np.testing.assert_allclose(sum(float(row["weight"]) for row in weights), 1.0)
    for rank, member in enumerate(weights, 1):
        sims = read(f"firstActivation-ranked({rank})-")
        require(len(sims) == fit["options"]["B"] and all(int(s["simulationOK"]) for s in sims),
                f"Incomplete activation records for rank {rank}")
        hits = sum(int(s["immediateAtUnlock"]) for s in sims)
        checks.append([cap, rank, member["aicc"], member["weight"], hits, len(sims)])
    return fit, issue, dates, values, summary, checks


def compare(six, twelve, destination):
    cases = [read_issue(six, 6), read_issue(twelve, 12)]
    a, b = cases
    np.testing.assert_array_equal(a[3][:, 0], b[3][:, 0])
    for part, keys in [(0, ("fitSettings", "calibrationFingerprint")),
                       (1, ("rngSeed", "forecastSettings", "verificationDate"))]:
        for key in keys:
            require(a[part][key] == b[part][key], f"Different {key}")
    require(dict(a[0]["options"], npatches_fixed=12) == b[0]["options"], "Unmatched fit options")
    require(a[4][0] == b[4][0], "Different baseline scores")
    destination.mkdir(exist_ok=True, parents=True)
    with (destination / "component_limit_activations.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["component_limit", "rank", "AICc", "ensemble_weight", "immediate_activations", "draws"])
        for case in cases:
            writer.writerows(case[5])
    with (destination / "component_limit_scores.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        keys = ("model", "horizon", "MAE", "MSE", "Coverage 95%PI", "WIS", "WIS relative to baseline")
        writer.writerow(["component_limit", *keys, "fit_run", "forecast_issue"])
        for cap, case, folder in zip((6, 12), cases, (six, twelve)):
            for row in case[4].values():
                writer.writerow([cap, *(row[key] for key in keys), case[0]["fitRunId"], folder.name])
    with (destination / "component_limit_targets.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["date", "observed", "median_6", "lower_6", "upper_6", "median_12", "lower_12", "upper_12"])
        for date, x, y in zip(a[2][-30:], a[3][-30:], b[3][-30:]):
            writer.writerow([date, *x, *y[1:]])

    ink, gray = "#132F43", "#486377"
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), sharey=True)
    fig.subplots_adjust(left=.065, bottom=.20, right=.973, top=.69, wspace=.105)
    fig.text(.065, .918, "How the component limit changes the forecast", color=ink, weight="bold", fontsize=21)
    fig.text(.065, .857, "U.S. daily COVID-19 cases   /   May 11, 2020 forecast origin   /   Four-model Akaike ensemble",
             color=gray, fontsize=12)
    for ax, case, cap, color in zip(axes, cases, (6, 12), ("#AD4D1B", "#007C79")):
        dates, values, row = case[2][-30:], case[3][-30:] / 1000, case[4][104]
        observed, point, low, high = values.T
        ax.text(0, 1.14, f"Limit of {cap} components", transform=ax.transAxes, color=color, weight="bold", fontsize=15)
        rel = float(row["WIS relative to baseline"])
        covered = int(np.sum((low <= observed) & (observed <= high)))
        ax.text(0, 1.04, f"Relative WIS  {rel:.2f}     /     95% interval covers {covered} of 30 days",
                color=ink, transform=ax.transAxes, fontsize=11)
        ax.grid(axis="y", color="#E1E9EC")
        ax.set_axisbelow(True)
        ax.fill_between(dates, low, high, color=color, alpha=.17, linewidth=0)
        ax.plot(dates, point, color=color, linewidth=2.6)
        ax.scatter(dates, observed, color=ink, s=22, zorder=4, edgecolors="white", linewidths=.5)
        ax.set_xticks([dates[k] for k in (0, 7, 14, 21, 29)])
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.tick_params(length=0, colors=gray, labelsize=10, pad=7)
        ax.set_ylim(bottom=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Daily cases (thousands)", color=gray, labelpad=10, fontsize=11)
    fig.text(.065, .079, "Dots show reported counts. Lines show predictive medians. Shading shows 95% prediction intervals.",
             color=ink, fontsize=11)
    fig.text(.065, .034, "Relative WIS below 1 favors the ensemble over the seven-day mean baseline. The comparison uses one retrospective forecast.",
             color=gray, fontsize=10)
    fig.savefig(destination / "component_limits.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("six", type=Path)
    parser.add_argument("twelve", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("docs/images/sw23-python"))
    args = parser.parse_args()
    compare(args.six, args.twelve, args.destination)
