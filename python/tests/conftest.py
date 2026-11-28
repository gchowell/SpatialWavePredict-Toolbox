"""Shared set-up of the tests.

The tests import the package from the folder above this one, so they run from
a checkout without installing anything: ``cd python && python -m pytest``.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")  # no windows

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.dirname(HERE)
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import spatialwavepredict as sw  # noqa: E402


def pytest_configure(config):
    # The toolbox's own warnings (parameters at a bound, same-curve models ...)
    # are expected with the small settings of the tests; tests that check for
    # one use pytest.warns.
    config.addinivalue_line("filterwarnings", "ignore::spatialwavepredict.errors.SpatialWaveWarning")


@pytest.fixture(autouse=True)
def _clean_state():
    """Every test starts with seed 1, no recorded warning and no figures."""
    import matplotlib.pyplot as plt

    sw.rng(1)
    sw.lastwarn("")
    yield
    plt.close("all")


@pytest.fixture(scope="session")
def input_dir():
    folder = sw.example_input_dir()
    if folder is None:
        pytest.skip("The example datasets (spatialWave_subepidemicFramework code/input) were not found.")
    return folder


@pytest.fixture(scope="session")
def covid_series(input_dir):
    """U.S. daily COVID-19 cases to 05-11-2020 (column 52) as incidence: 75 values."""
    data = np.loadtxt(os.path.join(input_dir, "cumulative-daily-coronavirus-cases-USA-05-11-2020.txt"), ndmin=2)
    c = data[:, 51]
    return np.concatenate(([c[0]], np.diff(c)))


def identifier_of(excinfo):
    """Identifier of the SpatialWaveError caught by pytest.raises."""
    return excinfo.value.identifier
