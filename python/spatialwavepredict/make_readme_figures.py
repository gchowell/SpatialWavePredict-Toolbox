"""Save the example figures shown in the README (``make_readme_figures.m``).

As a function::

    import spatialwavepredict as sw
    files = sw.make_readme_figures(52, '05-11-2020', 30, 1, 'output/figures')

or from the ``python`` folder::

    python -m spatialwavepredict.make_readme_figures                 # plot the fit in ./output (fit first if missing)
    python -m spatialwavepredict.make_readme_figures --parallel      # fit on a process pool
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import sys


def make_readme_figures(
    outbreakx=None,
    caddate1=None,
    forecastingperiod=None,
    weight_type1=None,
    folder=None,
    *,
    options=None,
    options_forecast=None,
    options_Rt=None,
    fit_settings=None,
    input_dir="./input",
    output_dir="./output",
    dpi=130,
    include_rt=False,
    verbose=False,
):
    """Save the example figures shown in the README.

    Port of ``make_readme_figures.m``. Runs the plotting functions of the
    toolbox on a fit that is already in ``output_dir`` and saves their
    figures as PNG files. Nothing is fitted: run
    :func:`Run_SW_subepidemicFramework` first, with the settings of the
    README's quick start (or your own).

    ``outbreakx``, ``caddate1``   area and date (None: the options)
    ``forecastingperiod``, ``weight_type1``   None: ``options_forecast``
    ``folder``   where the files go; default ``docs/images/sw23-python`` next to the package
    ``include_rt``   enable only after specifying an appropriate generation interval

    Files written (those whose figure the settings produce):
    ``relativelikelihood.png``, ``rankings.png``, ``model_fit.png``,
    ``performance_calibration.png``, ``parameters.png``, ``forecasts.png``
    (figure 10: ranked models with their sub-epidemics), ``ensembles.png``
    (figure 11: ranked models with prediction intervals; the name is that of
    the MATLAB file), ``ensemble_forecasts.png`` (figure 500: the ensemble
    forecasts),
    ``performance_forecast.png``, ``performance_ensemble.png`` and
    ``threshold_sensitivity.png`` (when refined) and optionally ``reproductionnumber.png``.

    Returns the list of the files written.
    """
    import matplotlib.pyplot as plt

    from .forecast import plotForecast_SW_subepidemicFramework
    from .plotting import (
        plotFit_SW_subepidemicFramework,
        plotRankings_SW_subepidemicFramework,
        plotReproductionNumber_SW,
    )

    from .fit_guard import check_bundle
    from .io import OutputNames, load_mat
    from .optionsets import options as default_options, resolve_options
    from .plotting import _area_and_date
    from .ranking import loadSpatialWaveFinalRanking
    from .settings import resolve_fit_settings
    from .threshold_plot import plotSpatialWaveThresholdSensitivity

    options = resolve_options(options, default_options)
    fit_settings = resolve_fit_settings(fit_settings)
    outbreakx, caddate1 = _area_and_date(options, outbreakx, caddate1)
    names = OutputNames(options, outbreakx, caddate1, output_dir)
    ranking = loadSpatialWaveFinalRanking(names.abc_mat())
    check_bundle(ranking, names, options, fit_settings, input_dir)
    screen = load_mat(names.abc_mat())
    if screen.fitRunId != ranking.fitRunId:
        raise RuntimeError("The active fit changed during export.")
    profile = screen.get("refinementProfile")
    if folder is None:
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "images", "sw23-python")
    os.makedirs(folder, exist_ok=True)
    files = []

    def save(number, name):
        # Save figure NUMBER if the plotting function made it.
        if not plt.fignum_exists(number):
            print("Figure %d was not produced with these settings; %s is not written." % (number, name))
            return
        fig = plt.figure(number)
        if name in ("ensembles.png", "forecasts.png", "ensemble_forecasts.png"):
            # Keep date labels legible at the width of a README.
            if name == "ensemble_forecasts.png":
                fig.set_size_inches(15, 4.8 * ((ranking.numModels + 1) // 3))
            for ax in fig.axes:
                tick = ax.get_xticks()
                labels = [label.get_text() for label in ax.get_xticklabels()]
                step = max(1, (len(tick) + 6) // 7)
                ax.set_xticks(tick[::step], labels[::step], rotation=0, fontsize=10)
                ax.set_xlabel("Year" if options.DT == 365 else "Date (month-day)", fontsize=10)
            fig.tight_layout(pad=1.5)
        elif name in ("relativelikelihood.png", "parameters.png", "performance_calibration.png",
                      "performance_forecast.png", "performance_ensemble.png"):
            from matplotlib.ticker import MaxNLocator, ScalarFormatter
            for ax in fig.axes:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            fig.tight_layout(pad=1.6)
        fig.savefig(Path(stage) / name, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=.15)
        files.append(os.path.join(folder, name))

    # Publish only after the ranking, fit and forecast reports all succeeded.
    with tempfile.TemporaryDirectory(dir=folder) as stage:
        plt.close("all")
        plotRankings_SW_subepidemicFramework(
            outbreakx, caddate1, options=options, input_dir=input_dir, output_dir=output_dir, verbose=verbose
        )
        save(99, "relativelikelihood.png")
        save(100, "rankings.png")

        plt.close("all")
        plotFit_SW_subepidemicFramework(
            outbreakx, caddate1, options=options, fit_settings=fit_settings, input_dir=input_dir, output_dir=output_dir, verbose=verbose
        )
        save(101, "model_fit.png")
        save(300, "performance_calibration.png")
        save(400, "parameters.png")

        plt.close("all")
        issue = {}
        plotForecast_SW_subepidemicFramework(
            outbreakx, caddate1, forecastingperiod, weight_type1, options=options, options_forecast=options_forecast,
            fit_settings=fit_settings, input_dir=input_dir, output_dir=output_dir, verbose=verbose,
            _archive_info=issue,
        )  # fmt: skip
        if issue["fitRunId"] != ranking.fitRunId:
            raise RuntimeError("The active fit changed during figure export. Repeat in a separate output folder.")
        save(10, "forecasts.png")
        save(11, "ensembles.png")
        save(500, "ensemble_forecasts.png")
        save(400, "performance_forecast.png")
        save(401, "performance_ensemble.png")

        plt.close("all")
        if profile is not None and profile.size:
            fig = plotSpatialWaveThresholdSensitivity(profile, options.method1)
            save(fig.number, "threshold_sensitivity.png")
            plt.close(fig)
        if include_rt:
            plotReproductionNumber_SW(
                outbreakx, caddate1, forecastingperiod, options=options, options_forecast=options_forecast,
                options_Rt=options_Rt, input_dir=input_dir, output_dir=output_dir, verbose=verbose,
            )
            save(600, "reproductionnumber.png")
            plt.close("all")

        if loadSpatialWaveFinalRanking(names.abc_mat()).fitRunId != ranking.fitRunId:
            raise RuntimeError("The active fit changed during export.")
        for target in files:
            os.replace(Path(stage) / Path(target).name, target)
    print("Fit %s, forecast %s" % (issue["fitRunId"], issue["forecast"]))
    print("\n%d figure file(s) written to %s:" % (len(files), folder))
    for path in files:
        print("  %s" % path)
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make the README figures from the quick-start fit.")
    parser.add_argument("--output", default="./output", help="folder of the fit files (fitted first if the fit is missing)")
    parser.add_argument("--images", default=None, help="folder for the figures (default: docs/images/sw23-python next to the package)")
    parser.add_argument("--parallel", action="store_true", help="run the fit on a process pool")
    parser.add_argument("--dpi", type=int, default=130)
    parser.add_argument("--refit", action="store_true", help="refit even if a final ranking exists")
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")

    import spatialwavepredict as sw

    area, origin = 52, "05-11-2020"
    opts = sw.options()
    names = sw.OutputNames(opts, area, origin, args.output)
    settings = dict(sw.options_fit_settings_sw(), useParallel=args.parallel)
    if args.refit or not os.path.isfile(names.finalfit_mat()):
        try:
            sw.Run_SW_subepidemicFramework(area, origin, options=opts, fit_settings=settings,
                                          output_dir=args.output, plot=False)
        finally:
            sw.shutdown_pool()
    make_readme_figures(area, origin, 30, 1, args.images, options=opts, fit_settings=settings,
                        output_dir=args.output, dpi=args.dpi)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
