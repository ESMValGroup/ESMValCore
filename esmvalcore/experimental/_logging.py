"""Logging utilities."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from esmvalcore.config import CFG
from esmvalcore.config._logging import _HANDLER_IDS, configure_logging

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


def _log_to_stdout() -> None:
    """Print log messages to stdout.

    Messages look the same as those of the ``esmvaltool`` command and are
    shown from the level set by ``log_level`` in the configuration. Like
    :func:`logging.basicConfig`, this does nothing if logging has already
    been configured, e.g. by the ``esmvaltool`` command.
    """
    if not _HANDLER_IDS:
        configure_logging(console_log_level=CFG["log_level"])


@contextmanager
def log_to_dir(
    drc: Path,
    console_log_level: str | None = None,
) -> Generator[None]:
    """Log messages to the specified directory.

    This is a context manager to temporarily redirect the logging when
    running a recipe. Messages will be printed to the console, as well as
    the specified directory. At the end of the block, the log files are
    closed and the console shows messages from the level set by
    ``log_level`` in the configuration again.

    Messages will be logged to `<drc>/main_log.txt`,
    `<drc>/main_log_debug.txt`, and `<drc>/cmor_log.txt`.

    .. code-block python

        with log_to_dir(session.run_dir):
            logger.info('/home/user/some/path')

    Parameters
    ----------
    drc:
        Location where the logs should be stored.
    console_log_level:
        Level of the messages printed to the console inside the block. If
        `None`, use ``log_level`` from the configuration.
    """
    drc.mkdir(parents=True, exist_ok=True)
    if console_log_level is None:
        console_log_level = CFG["log_level"]
    configure_logging(output_dir=drc, console_log_level=console_log_level)
    try:
        yield
    finally:
        configure_logging(console_log_level=CFG["log_level"])
