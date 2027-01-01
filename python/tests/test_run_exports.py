"""SW-23. Separate repeated fits, issues and reports while preserving flat copies."""
import json
from pathlib import Path

import numpy as np
import pytest

import spatialwavepredict as sw
from spatialwavepredict._exports import RunExport
from spatialwavepredict.io import load_mat
from test_rolling_safeguards import case, ORIGIN, roll


def manifest(folder):
    folder = Path(folder)
    doc = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert doc["fitRevision"] == sw.spatialWaveFitRevision()
    assert sorted(doc["files"]) == sorted(p.name for p in folder.iterdir() if p.name != "manifest.json")
    return doc


def snapshot(folder, pattern="*"):
    return {p.name: p.read_bytes() for p in folder.glob(pattern) if p.is_file()}


def issue(case, score, horizon=3):
    settings = sw.options_forecast().replace(getperformance=score, deletetempfiles=1)
    return sw.plotForecast_SW_subepidemicFramework(1, ORIGIN, horizon, 2, options_forecast=settings,
                                                   verbose=False, **case)


def test_only_committed_ranks_archived_and_refit_cannot_replace_them(case):
    a = sw.Run_SW_subepidemicFramework(**case)[0]
    original = Path(a.archiveDir)
    first = manifest(original)
    assert first["numModels"] == 3 and first["fitSettings"]["rngSeed"] == 1
    assert first["calibrationFingerprint"]["nRows"] == 20
    saved = snapshot(original)
    case["fit_settings"]["rngSeed"] = 2
    case["options"] = case["options"].replace(topmodelsx=1)
    b = sw.Run_SW_subepidemicFramework(**case)[0]
    fresh = Path(b.archiveDir)
    new = manifest(fresh)
    assert new["fitRunId"] == b.finalRanking.fitRunId != first["fitRunId"]
    assert new["numModels"] == 1 and new["fitSettings"]["rngSeed"] == 2
    assert len(list(fresh.glob("*.mat"))) == 3  # ABC, FinalFit, one rank
    for f in fresh.glob("*.mat"):
        assert load_mat(f).fitRunId == new["fitRunId"]
    assert snapshot(original) == saved


def test_repeated_forecasts_only_retire_matching_scores(case):
    root = case["output_dir"]
    folder = Path(sw.Run_SW_subepidemicFramework(**case)[0].archiveDir).parent
    scores = "performance-forecasting-*.csv"
    assert len(issue(case, 1)[3]) == 18
    first, = folder.glob("forecast-*")
    assert manifest(first)["scored"] and len(snapshot(first, scores)) == 3
    initial = snapshot(first)
    assert not list(first.glob("Forecast-*.mat"))
    weights = snapshot(root, "ensemble-weights*.csv")
    assert len(weights) == 2
    rows = np.genfromtxt(next(root.glob("ensemble-weights(3)*.csv")), names=True, delimiter=",")
    inv = 1 / rows["calibration_wis"]
    np.testing.assert_allclose(rows["weight"], inv / inv.sum())
    sw.plotFit_SW_subepidemicFramework(**case)
    assert snapshot(root, scores) == snapshot(first, scores)
    assert snapshot(root, "ensemble-weights*.csv") == weights
    assert manifest(next(folder.glob("fit-report-*")))["calibrationWIS"] == "bootstrap fit"
    report = {k: v for k, v in case.items() if k != "fit_settings"}
    sw.plotRankings_SW_subepidemicFramework(**report)
    sw.plotReproductionNumber_SW(1, ORIGIN, 3, **report)
    for kind in ("ranking", "rt"):
        assert manifest(next(folder.glob(kind + "-*")))["fitRunId"] == folder.name
    issue(case, 1, 2)
    other = snapshot(root, "performance-forecasting-*-horizon-2-*.csv")
    assert len(other) == 3
    assert not issue(case, 0)[3].size
    assert snapshot(root, scores) == other
    assert snapshot(first) == initial
    issued = [manifest(p) for p in folder.glob("forecast-*")]
    assert len(issued) == 3 and sum(d["scored"] for d in issued) == 2
    unscored, = [d for d in issued if not d["scored"]]
    assert unscored["horizon"] == 3 and unscored["weight_type"] == 2
    assert all(not f.startswith("performance-forecasting-") for f in unscored["files"])
    assert snapshot(next((root / "runs").glob("superseded-*")), scores) == snapshot(first, scores)


def test_rolling_manifests_link_the_exact_forecast_even_when_fit_is_reused(case):
    a = roll(case)
    b = roll(case, expected_fit=2)
    assert a.archiveDir != b.archiveDir
    assert Path(a.scoresFile).parent == Path(a.archiveDir)
    assert Path(a.summaryFile).parent == Path(a.archiveDir)
    x, y = manifest(a.archiveDir), manifest(b.archiveDir)
    first, second = x["issues"][0], y["issues"][0]
    assert first["fitRunId"] == second["fitRunId"] and first["forecast"] != second["forecast"]
    assert x["dates"] == [ORIGIN] and len(x["files"]) == 2
    for link in [first, second]:
        report = case["output_dir"] / "runs" / link["fitRunId"] / link["forecast"]
        assert manifest(report)["scored"]


def test_archive_is_not_published_until_finished(tmp_path):
    with pytest.raises(ValueError):
        RunExport(tmp_path, "fit", "../escape")
    a = RunExport(tmp_path, "fit", "test")
    assert not (a.folder / "manifest.json").exists()
    a.publish(mirror=False)
    with pytest.raises(FileExistsError):
        a.publish()
    with pytest.raises(FileExistsError):
        RunExport(tmp_path, "fit", "test")


def test_origin_without_later_observations_supersedes_old_scores(case):
    """A prospective issue can occur even with scoring requested."""
    root = case["output_dir"]
    run = Path(sw.Run_SW_subepidemicFramework(**case)[0].archiveDir).parent
    issue(case, 1)
    case["options"] = case["options"].replace(datevecend1=[2020, 1, 20])
    assert not issue(case, 1)[3].size
    assert not list(root.glob("performance-forecasting-*.csv"))
    assert sorted(manifest(p)["scored"] for p in run.glob("forecast-*")) == [False, True]


def test_archive_failure_cannot_authorize_cache_reuse(case, monkeypatch):
    def disk_failure(*args, **kwargs):
        raise OSError("archive unavailable")
    monkeypatch.setattr(sw.runners, "archive_fit", disk_failure)
    with pytest.raises(OSError, match="archive unavailable"):
        sw.Run_SW_subepidemicFramework(**case)
    assert not list(case["output_dir"].glob("FinalFit-*.mat"))
