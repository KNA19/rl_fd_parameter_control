"""Console logging setup for scripts and the ``frsarl`` command.

Library modules only create loggers (``logging.getLogger(__name__)``) and never configure
logging themselves. Entry points call :func:`configure_logging` once, so the messages appear
on the console exactly as the old ``print`` output did (plain text on stdout).
"""

from __future__ import annotations

import logging
import sys

PLAIN_FORMAT = "%(message)s"
DEBUG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

_NOISY_THIRD_PARTY = ("matplotlib", "PIL", "fontTools")


def configure_logging(verbosity: int = 0) -> None:
    """Send log records to stdout.

    verbosity  < 0: warnings and errors only
    verbosity == 0: normal output (INFO), plain messages, same look as print()
    verbosity  > 0: DEBUG, with time, level and module name
    """
    if verbosity < 0:
        level, fmt = logging.WARNING, PLAIN_FORMAT
    elif verbosity == 0:
        level, fmt = logging.INFO, PLAIN_FORMAT
    else:
        level, fmt = logging.DEBUG, DEBUG_FORMAT

    logging.basicConfig(level=level, format=fmt, stream=sys.stdout, force=True)

    for name in _NOISY_THIRD_PARTY:
        logging.getLogger(name).setLevel(max(level, logging.WARNING))
