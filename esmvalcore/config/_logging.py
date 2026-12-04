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
    import queue
    from collections.abc import Generator, Iterable
    from typing import Any

    from loguru import Message, Record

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
    return (
        "{time:HH:mm:ss} <level>{level: <7}</level> "
        "<cyan>{extra[_task_prefix]}</cyan>"
        f"<level>{message}</level>\n"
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
    logger.patch(
        lambda r: r.update(name="py.warnings", line=lineno),
    ).warning(text.rstrip())


def _add_log_files(output_dir: os.PathLike | str) -> dict[str, int]:
    """Add handlers that write to log files in `output_dir`.

    Returns
    -------
    :
        A mapping from the path of each log file to its handler id.
    """
    handlers = {}
    for filename, (level, fmt, filter_) in _LOG_FILES.items():
        # Only show variable values in tracebacks in the debug log.
        diagnose = level == "DEBUG"
        path = str(Path(output_dir) / filename)
        handlers[path] = logger.add(
            path,
            level=level,
            format=fmt,
            filter=filter_,
            encoding="utf-8",
            mode="a",
            backtrace=diagnose,
            diagnose=diagnose,
        )
    return handlers


def _capture_external_messages() -> None:
    """Send messages from the standard library and warnings to loguru."""
    logging.basicConfig(handlers=[_InterceptHandler()], level=0, force=True)
    warnings.showwarning = _log_warning


def _to_dict(message: Message) -> dict[str, Any]:
    """Convert a log message to a dict that can be sent to another process.

    The message includes the traceback if there is an exception.
    """
    record = message.record
    return {
        "name": record["name"],
        "function": record["function"],
        "line": record["line"],
        "level": record["level"].name,
        "level_no": record["level"].no,
        "process": [record["process"].id, record["process"].name],
        # Convert the values to strings, so they can always be sent.
        "extra": {k: str(v) for k, v in record["extra"].items()},
        "message": str(message).rstrip("\n"),
    }


def _log_from_dict(msg: dict[str, Any]) -> None:
    """Log a message received from another process, see :func:`_to_dict`."""
    level: str | int = msg["level"]
    try:
        logger.level(level)
    except ValueError:
        # The level was not added to loguru in this process.
        level = msg["level_no"]

    def patch(record: Record) -> None:
        record.update(
            name=msg["name"],
            function=msg["function"],
            line=msg["line"],
            process=type(record["process"])(*msg["process"]),
        )
        record["extra"].update(msg["extra"])

    logger.patch(patch).log(level, msg["message"])


def _send_logs_to(log_queue: queue.Queue, main_pid: int) -> None:
    """Send log messages to `log_queue`, to be logged by the main process.

    This is used to initialize worker processes, so only the main process
    writes to the log files. Writing to the same file from several processes
    is not safe on network file systems.
    """
    if os.getpid() == main_pid:
        # The worker runs in the main process, e.g. in a thread pool.
        return
    # Remove the handlers inherited from the main process, if any.
    logger.remove()
    handler_id = logger.add(
        lambda message: log_queue.put(_to_dict(message)),
        level="DEBUG",
        format="{message}",
        filter=_debug_log_filter,
        backtrace=False,
        diagnose=False,
    )
    # Prevent the experimental API from adding a console handler.
    _HANDLER_IDS[:] = [handler_id]
    logger.enable("esmvalcore")
    _capture_external_messages()


def _log_all_from(log_queue: queue.Queue) -> None:
    """Log the messages from `log_queue` until it receives `None`."""
    while (msg := log_queue.get()) is not None:
        _log_from_dict(msg)


@contextlib.contextmanager
def _log_messages_from(log_queue: queue.Queue) -> Generator[None]:
    """Log the messages that other processes put on `log_queue`."""
    thread = threading.Thread(
        target=_log_all_from,
        args=(log_queue,),
        daemon=True,
    )
    thread.start()
    try:
        yield
    finally:
        log_queue.put(None)
        thread.join()


def configure_logging(
    output_dir: os.PathLike | str | None = None,
    console_log_level: str | None = None,
) -> list[str]:
    """Configure logging.

    Parameters
    ----------
    output_dir:
        Output directory for the log files. If `None`, log only to the console.
    console_log_level:
        If `None`, use the default (INFO).

    Returns
    -------
    :
        Filenames that will be logged to.
    """
    level = "INFO" if console_log_level is None else console_log_level.upper()
    logger.level(level)  # Raises ValueError for unknown levels.
    # Only use colors for the less common levels, so they stand out.
    logger.level("INFO", color="")
    logger.level("DEBUG", color="<light-blue>")

    # Only remove the handlers added by this function and the default
    # loguru handler, so other handlers (e.g. from pytest) keep working.
    for handler_id in _HANDLER_IDS:
        logger.remove(handler_id)
    _HANDLER_IDS.clear()
    with contextlib.suppress(ValueError):
        logger.remove(0)

    handler_id = logger.add(
        sys.stdout,
        level=level,
        format=_console_format,
        filter=_main_log_filter,
        backtrace=False,
        diagnose=False,
    )
    _HANDLER_IDS.append(handler_id)
    log_files = {}
    if output_dir is not None:
        log_files = _add_log_files(output_dir)
        _HANDLER_IDS.extend(log_files.values())

    logger.enable("esmvalcore")
    _capture_external_messages()

    return list(log_files)
