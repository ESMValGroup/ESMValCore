"""Configure logging."""

from __future__ import annotations

import contextlib
import contextvars
import datetime as dt
import inspect
import logging
import os
import sys
import threading
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

import esmvalcore.exceptions

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from loguru import Record

_WARNINGS_SHOWN_IN_MAIN_LOG = [
    cls.__name__
    for cls in vars(esmvalcore.exceptions).values()
    if inspect.isclass(cls)
    and issubclass(cls, esmvalcore.exceptions.ESMValCoreUserWarning)
]

_HANDLER_IDS: list[int] = []
"""Loguru handlers added by :func:`configure_logging`."""

_OUR_NAMES = ("esmvalcore", "esmvaltool", "intake-esgf", "py.warnings")
_CMOR_NAMES = (
    "esmvalcore.cmor.check",
    "esmvalcore.cmor._fixes.fix.genericfix",
)


_TASK: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "esmvalcore_task",
    default=None,
)
"""Name of the task that is currently running."""


@contextlib.contextmanager
def _log_task(name: str) -> Generator[None]:
    """Show the task name with the messages logged inside this block."""
    token = _TASK.set(name)
    try:
        with logger.contextualize(task=name):
            yield
    finally:
        _TASK.reset(token)


def _console_prefix() -> tuple[str, str | None]:
    """Get the start of a console line, for output that is not logged.

    Returns
    -------
    :
        The local time and the INFO level, formatted like the log messages,
        and the name of the current task, if any.
    """
    time = dt.datetime.now(dt.UTC).astimezone().strftime("%H:%M:%S")
    return f"{time} {'INFO':<7}", _TASK.get()


def _task_prefix(record: Record) -> str:
    """Store the task name prefix of the message in the record's extra."""
    task = record["extra"].get("task")
    prefix = f"{task}: " if task else ""
    record["extra"]["_task_prefix"] = prefix
    return prefix


def _console_format(record: Record) -> str:
    """Format messages for the console and the main log file.

    Messages show the local time, the level, and the message, prefixed with
    the name of the task that logged it, if any. Continuation lines of
    multi-line messages are indented to the start of the message.
    """
    prefix = _task_prefix(record)
    time_width = len("HH:mm:ss ")
    level_width = max(7, len(record["level"].name)) + 1
    indent = " " * (time_width + level_width + len(prefix))
    if "\n" in record["message"]:
        first, *rest = record["message"].split("\n")
        # Do not indent empty lines, to avoid trailing whitespace.
        record["extra"]["_console_message"] = "\n".join(
            [first, *(indent + line if line else line for line in rest)],
        )
        message = "{extra[_console_message]}"
    else:
        # Use the message field when possible, because loguru only shows the
        # colors of messages logged with `logger.opt(colors=True)` there.
        message = "{message}"
    # Only use colors for the less common levels, so they stand out.
    start = {"INFO": "", "DEBUG": "<light-blue>"}.get(
        record["level"].name,
        "<level>",
    )
    end = start.replace("<", "</")
    return (
        f"{{time:HH:mm:ss}} {start}{{level: <7}}{end} "
        "<cyan>{extra[_task_prefix]}</cyan>"
        f"{start}{message}{end}\n"
        "{exception}"
    )


_CMOR_FORMAT = "{level: <7} [{process}] {message}"


def _debug_format(record: Record) -> str:
    """Format messages for the debug log file.

    Messages are prefixed with the name of the task that logged them, if any,
    like in the main log file.
    """
    _task_prefix(record)
    return (
        "{time:YYYY-MM-DD HH:mm:ss,SSS Z} [{process}] {level: <7} "
        "{name}:{line} {extra[_task_prefix]}{message}\n{exception}"
    )


def _has_name(record: Record, names: Iterable[str]) -> bool:
    """Check if the record comes from (a child of) one of the loggers."""
    return any(
        record["name"] == name or record["name"].startswith(f"{name}.")
        for name in names
    )


def _is_external_warning(record: Record) -> bool:
    """Check if the record is a warning issued by an external package."""
    if record["name"] != "py.warnings":
        return False
    return not any(
        f" {warning}: " in record["message"]
        for warning in _WARNINGS_SHOWN_IN_MAIN_LOG
    )


def _main_log_filter(record: Record) -> bool:
    """Filter for the console and the main log file."""
    return (
        _has_name(record, _OUR_NAMES)
        and not _has_name(record, _CMOR_NAMES)
        and not _has_name(record, ["intake-esgf"])
        and not _is_external_warning(record)
    )


def _debug_log_filter(record: Record) -> bool:
    """Filter for the debug log file."""
    return _has_name(record, _OUR_NAMES)


def _cmor_log_filter(record: Record) -> bool:
    """Filter for the CMOR log file."""
    return _has_name(record, _CMOR_NAMES)


_LOG_FILES = {
    # The main log file contains the same messages as the console.
    "main_log.txt": ("INFO", _console_format, _main_log_filter),
    "main_log_debug.txt": ("DEBUG", _debug_format, _debug_log_filter),
    "cmor_log.txt": ("INFO", _CMOR_FORMAT, _cmor_log_filter),
}
"""Log files: their level, format, and filter."""


class _InterceptHandler(logging.Handler):
    """Send log records from the standard library logging module to loguru.

    See https://loguru.readthedocs.io/en/stable/overview.html#entirely-compatible-with-standard-logging
    """

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        logger.patch(
            lambda r: r.update(name=record.name, line=record.lineno),
        ).opt(exception=record.exc_info).log(level, record.getMessage())


_FORK_IN_PROGRESS = threading.Event()
"""Set while the process forks, see :func:`os.register_at_fork`."""
os.register_at_fork(
    before=_FORK_IN_PROGRESS.set,
    after_in_parent=_FORK_IN_PROGRESS.clear,
    after_in_child=_FORK_IN_PROGRESS.clear,
)


def _log_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: object = None,  # noqa: ARG001
    line: str | None = None,
) -> None:
    """Send warnings to loguru, like :func:`logging.captureWarnings`."""
    text = warnings.formatwarning(message, category, filename, lineno, line)
    if _FORK_IN_PROGRESS.is_set():
        # Loguru holds the locks of its handlers while the process forks, so
        # logging now would deadlock. This happens on Python 3.12, which
        # warns about forking a multi-threaded process before releasing them.
        sys.stderr.write(text)
        return
    logger.patch(
        lambda r: r.update(name="py.warnings", line=lineno),
    ).warning(text.rstrip())


def configure_logging(
    output_dir: os.PathLike | str | None = None,
    console_log_level: str = "info",
) -> list[str]:
    """Configure logging for the whole process.

    This replaces the configuration made by previous calls of this function.

    Parameters
    ----------
    output_dir:
        Output directory for the log files. If `None`, log only to the console.
    console_log_level:
        Log level of the console, as in the ``log_level`` configuration
        option.

    Returns
    -------
    :
        Filenames that will be logged to.
    """
    # Only remove the handlers added by this function and the default
    # loguru handler, so other handlers (e.g. from pytest) keep working.
    # Ignore handlers that were already removed, e.g. by `logger.remove()`.
    for handler_id in [0, *_HANDLER_IDS]:
        with contextlib.suppress(ValueError):
            logger.remove(handler_id)
    _HANDLER_IDS.clear()

    _HANDLER_IDS.append(
        logger.add(
            sys.stdout,
            level=console_log_level.upper(),
            format=_console_format,
            filter=_main_log_filter,
            backtrace=False,
            diagnose=False,
        ),
    )
    log_files = []
    if output_dir is not None:
        for filename, (file_level, fmt, filter_) in _LOG_FILES.items():
            # Only show variable values in tracebacks in the debug log.
            diagnose = file_level == "DEBUG"
            path = str(Path(output_dir) / filename)
            log_files.append(path)
            _HANDLER_IDS.append(
                logger.add(
                    path,
                    level=file_level,
                    format=fmt,
                    filter=filter_,
                    encoding="utf-8",
                    mode="a",
                    backtrace=diagnose,
                    diagnose=diagnose,
                ),
            )

    logger.enable("esmvalcore")

    # Send messages from the standard library and warnings to loguru. Keep
    # the level of the root logger, so packages that are not ours do not
    # create debug messages that the filters of our handlers would discard.
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, _InterceptHandler):
            root.removeHandler(handler)
    root.addHandler(_InterceptHandler())
    for name in _OUR_NAMES:
        logging.getLogger(name).setLevel(logging.DEBUG)
    warnings.showwarning = _log_warning

    return log_files
