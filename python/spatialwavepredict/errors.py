"""Errors and warnings that carry the MATLAB message identifiers.

The MATLAB toolbox raises errors such as
``error('SpatialWave:InvalidModelFlag', ...)`` and warnings such as
``warning('SpatialWave:SameCurveModels', ...)``. The Python port keeps the
identifier on the exception and on the warning (``exc.identifier``,
``exc.message``), so code and tests can tell them apart the same way.

MATLAB's ``lastwarn`` is used by ``spatialWaveRollingForecast.m`` to note the
last toolbox warning of each forecast date; :func:`lastwarn` plays that role.
"""

from __future__ import annotations

import warnings


class SpatialWaveError(Exception):
    """Error with a MATLAB-style identifier, e.g. ``SpatialWave:InvalidModelFlag``."""

    def __init__(self, identifier, message=""):
        self.identifier = identifier
        self.message = message
        super().__init__("%s: %s" % (identifier, message) if message else identifier)

    def __reduce__(self):  # lets the error cross a process boundary (parallel fits)
        return (self.__class__, (self.identifier, self.message))


class SpatialWaveWarning(UserWarning):
    """Warning with a MATLAB-style identifier (``w.identifier``)."""

    def __init__(self, identifier, message=""):
        self.identifier = identifier
        self.message = message
        super().__init__("%s: %s" % (identifier, message) if message else identifier)


# The last toolbox warning: [message, identifier] (MATLAB lastwarn).
_LAST = ["", ""]


def spatialWaveWarning(identifier, messageFormat, *args, stacklevel=2):
    """Raise a warning of the toolbox: MATLAB ``warning(identifier, format, ...)``.

    The message is ``messageFormat % args``. The warning is remembered for
    :func:`lastwarn` whether or not the ``warnings`` filters show it.
    """
    message = messageFormat % args if args else messageFormat
    _LAST[0], _LAST[1] = message, identifier
    warnings.warn(SpatialWaveWarning(identifier, message), stacklevel=stacklevel + 1)


def lastwarn(reset=None):
    """The last toolbox warning as ``(message, identifier)``; ``lastwarn('')`` clears it."""
    if reset is not None:
        _LAST[0], _LAST[1] = "", ""
    return _LAST[0], _LAST[1]
