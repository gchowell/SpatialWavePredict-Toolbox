"""SW-23. Publish only files produced by this invocation, with a completion manifest."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shutil
import tempfile

from .io import to_json
from .settings import spatialWaveFitRevision


class RunExport:
    """The flat output directory remains the working copy for legacy scripts."""

    def __init__(self, root, kind, run_id=""):
        self.root, self.kind, self.run_id = Path(root), kind, run_id
        if (kind != "rolling" or run_id) and not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
            raise ValueError("Invalid fit run ID")
        parent = self.root / "runs" / run_id
        parent.mkdir(parents=True, exist_ok=True)
        if kind == "fit":
            self.folder = parent / "fit"
            self.folder.mkdir()  # a second publication must never change the first
        else:
            self.folder = Path(tempfile.mkdtemp(prefix=kind + "-", dir=parent))

    def copy(self, path):
        shutil.copyfile(path, self.folder / Path(path).name)

    def publish(self, *, mirror=True, retire=(), **details):
        """Write the manifest last. Publish flat copies only from completed reports."""
        target = self.folder / "manifest.json"
        if target.exists():
            raise FileExistsError(target)
        files = sorted(p for p in self.folder.iterdir() if p.is_file())
        manifest = dict(kind=self.kind, fitRunId=self.run_id, fitRevision=spatialWaveFitRevision(),
                        createdUTC=datetime.now(timezone.utc).isoformat(), implementation="Python",
                        files=[p.name for p in files], **details)
        temp = self.folder / ".manifest.tmp"
        temp.write_text(to_json(manifest) + "\n", encoding="utf-8")
        os.replace(temp, target)
        if mirror:
            for source in files:
                with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as tmp:
                    dest = Path(tmp.name)
                try:
                    shutil.copyfile(source, dest)
                    os.replace(dest, self.root / source.name)
                finally:
                    dest.unlink(missing_ok=True)
        # Keep even pre-upgrade scores. Match the exact area, origin, horizon
        # and (for the two tables with ensemble results) weighting rule.
        retired = None
        for name in retire:
            old = self.root / Path(name).name
            if old.is_file():
                if retired is None:
                    retired = Path(tempfile.mkdtemp(prefix="superseded-", dir=self.root / "runs"))
                old.rename(retired / old.name)
        return str(self.folder)


def archive_fit(names, ranking, options, settings, source, fingerprint):
    """Copy the committed bundle only. Lower-ranked files may be from an older fit."""
    archive = RunExport(names.output_dir, "fit", ranking.fitRunId)
    screen = Path(names.abc_mat())
    archive.copy(screen)
    for rank in range(1, ranking.numModels + 1):
        archive.copy(names.ranked_mat(rank))
    for tail in ("-refinementProfile.csv", "-refinementSummary.csv", "-thresholdSensitivity.png"):
        sidecar = screen.with_name(screen.stem + tail)
        if sidecar.is_file():
            archive.copy(sidecar)
    archive.copy(names.finalfit_mat())
    actual = dict(options.as_dict(), outbreakx=names.outbreakx, caddate1=names.caddate1)
    return archive.publish(mirror=False, area=names.outbreakx, origin=names.caddate1, source=source,
                           numModels=ranking.numModels, options=actual, fitSettings=settings,
                           calibrationFingerprint=fingerprint)
