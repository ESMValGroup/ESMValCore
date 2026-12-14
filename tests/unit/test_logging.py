"""Tests for logging config submodule."""

import logging
import multiprocessing
import os
import re
import subprocess
import sys
import textwrap
import threading
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from loguru import logger

from esmvalcore.config import _logging
from esmvalcore.config._logging import (
    _WARNINGS_SHOWN_IN_MAIN_LOG,
    _has_name,
    _InterceptHandler,
    _is_external_warning,
    configure_logging,
)
from esmvalcore.exceptions import ESMValCoreUserWarning

if TYPE_CHECKING:
    import loguru


@pytest.mark.parametrize("level", ["INFO", "DEBUG"])
def test_logging_with_level(level: str) -> None:
    """Test log level configuration."""
    ret = configure_logging(console_log_level=level)
    assert isinstance(ret, list)
    assert len(ret) == 0


def test_logging_with_output_dir(tmp_path):
    """Test that the log files are written to the output directory."""
    ret = configure_logging(output_dir=tmp_path)
    assert isinstance(ret, list)
    assert len(ret) == 3
    for path in ret:
        assert tmp_path == Path(path).parent


def test_logging_log_level_invalid():
    """Test failure condition for invalid level specification."""
    with pytest.raises(ValueError, match="FAIL"):
        configure_logging(console_log_level="FAIL")


def test_log_files_content(tmp_path: Path) -> None:
    """Test that messages end up in the right log files."""
    configure_logging(output_dir=tmp_path, console_log_level="info")
    logger.patch(lambda r: r.update(name="esmvalcore.test")).info("ours")
    logger.patch(lambda r: r.update(name="esmvalcore.test")).debug("debug")
    logger.patch(lambda r: r.update(name="esmvalcore.cmor.check")).info("c")
    logging.getLogger("intake-esgf").info("from intake-esgf")
    logging.getLogger("other").warning("from other package")
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("external warning", UserWarning, stacklevel=1)
        warnings.warn("our warning", ESMValCoreUserWarning, stacklevel=1)
    configure_logging()  # Close the log files.

    main_log = (tmp_path / "main_log.txt").read_text(encoding="utf-8")
    debug_log = (tmp_path / "main_log_debug.txt").read_text(encoding="utf-8")
    cmor_log = (tmp_path / "cmor_log.txt").read_text(encoding="utf-8")

    assert "ours" in main_log
    assert "debug" not in main_log
    assert "from intake-esgf" not in main_log
    assert "external warning" not in main_log
    assert "our warning" in main_log
    assert "\nc\n" not in main_log

    assert "debug" in debug_log
    assert "from intake-esgf" in debug_log
    assert "external warning" in debug_log
    assert "from other package" not in debug_log

    assert cmor_log.strip().endswith(" c")


def test_configure_logging_keeps_root_logger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that other handlers and the level of the root logger are kept."""
    root = logging.getLogger()
    other_handler = logging.NullHandler()
    monkeypatch.setattr(root, "handlers", [other_handler])
    monkeypatch.setattr(root, "level", logging.WARNING)
    configure_logging()
    configure_logging()
    assert root.handlers[0] is other_handler
    assert len(root.handlers) == 2
    assert isinstance(root.handlers[1], _InterceptHandler)
    assert root.level == logging.WARNING
    assert not logging.getLogger("other").isEnabledFor(logging.DEBUG)
    assert logging.getLogger("esmvaltool.test").isEnabledFor(logging.DEBUG)


def test_intercept_handler_unknown_level() -> None:
    """Test that records with a level unknown to loguru are forwarded."""
    records: list[loguru.Message] = []
    handler_id = logger.add(records.append, level=0)
    record = logging.LogRecord(
        name="esmvalcore.test",
        level=15,
        pathname=__file__,
        lineno=42,
        msg="custom %s",
        args=("level",),
        exc_info=None,
    )
    try:
        _InterceptHandler().emit(record)
    finally:
        logger.remove(handler_id)
    (message,) = records
    assert message.record["level"].no == 15
    assert message.record["name"] == "esmvalcore.test"
    assert message.record["line"] == 42
    assert message.record["message"] == "custom level"


@pytest.mark.parametrize(
    ("names", "output"),
    [
        (["test"], False),
        (["test", "another.test"], False),
        (["test", "m.a.b.c"], False),
        (["a.b.c"], True),
        (["a"], True),
        (["a.b", "test"], True),
        (["a.b", "a.b.c"], True),
        (["a.b.c.d"], False),
        (["a.b.cd"], False),
    ],
)
def test_has_name(names: list[str], output: bool) -> None:
    """Test `_has_name`."""
    assert _has_name({"name": "a.b.c"}, names) is output


@pytest.mark.parametrize(
    ("name", "msg", "output"),
    [
        ("test.module", "warning", False),
        ("test.module", "1: ESMValCoreUserWarning: warning", False),
        ("py.warnings", "warning", True),
        ("py.warnings", "1: ESMValCoreUserWarning: warning", False),
        ("py.warnings", "1: ESMValCoreDeprecationWarning: warning", False),
        ("py.warnings", "1: MissingConfigParameter: warning", False),
    ],
)
def test_is_external_warning(name: str, msg: str, output: bool) -> None:
    """Test `_is_external_warning`."""
    assert _is_external_warning({"name": name, "message": msg}) is output


def test_warnings_shown_in_main_log():
    expected_warnings = {
        "ESMValCoreUserWarning",
        "ESMValCoreDeprecationWarning",
        "MissingConfigParameter",
        "ESMValCorePreprocessorWarning",
        "ESMValCoreLoadWarning",
    }
    assert len(_WARNINGS_SHOWN_IN_MAIN_LOG) == 5
    assert set(_WARNINGS_SHOWN_IN_MAIN_LOG) == expected_warnings


def test_no_messages_until_configured(tmp_path: Path) -> None:
    """Test that the package does not log anything until configured."""
    code = textwrap.dedent(
        f"""
        from esmvalcore._task import write_ncl_settings
        from esmvalcore.config._logging import configure_logging

        write_ncl_settings({{}}, "{tmp_path / "before.ncl"}")
        configure_logging(console_log_level="debug")
        write_ncl_settings({{}}, "{tmp_path / "after.ncl"}")
        """,
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        check=True,
        text=True,
    )
    assert "before.ncl" not in result.stdout + result.stderr
    assert "after.ncl" in result.stdout


def test_main_log_same_as_console(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that the main log file looks the same as the console output."""
    configure_logging(output_dir=tmp_path, console_log_level="info")
    logger.patch(lambda r: r.update(name="esmvalcore.test")).info("message")
    configure_logging()  # Close the log files.
    console = capsys.readouterr().out
    main_log = (tmp_path / "main_log.txt").read_text(encoding="utf-8")
    assert re.fullmatch(
        r"\d\d:\d\d:\d\d INFO    message\n",
        main_log,
    )
    assert console == main_log


def test_console_format_task_and_indent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that the task is shown and continuation lines are indented."""
    configure_logging(console_log_level="info")
    named = logger.patch(lambda r: r.update(name="esmvalcore.test"))
    with logger.contextualize(task="diag/variable"):
        named.info("first line\n\nthird line")
    with logger.contextualize(task="d/v"):
        named.warning("short task name")
    named.info("no task\ncontinued")
    lines = [
        line[len("HH:mm:ss ") :]
        for line in capsys.readouterr().out.splitlines()
    ]
    assert lines == [
        "INFO    diag/variable: first line",
        "",
        "                       third line",
        "WARNING d/v: short task name",
        "INFO    no task",
        "        continued",
    ]


def test_debug_log_task(tmp_path: Path) -> None:
    """Test that the debug log shows the task like the main log."""
    configure_logging(output_dir=tmp_path, console_log_level="info")
    named = logger.patch(lambda r: r.update(name="esmvalcore.test"))
    with logger.contextualize(task="diag/variable"):
        named.info("with task")
    named.info("without task")
    configure_logging()  # Close the log files.
    debug_log = (tmp_path / "main_log_debug.txt").read_text(encoding="utf-8")
    lines = debug_log.splitlines()
    assert lines[0].endswith(" diag/variable: with task")
    assert re.search(r":\d+ without task$", lines[1])


def test_colored_message_without_terminal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test that color markup in messages is removed without a terminal."""
    configure_logging(output_dir=tmp_path, console_log_level="info")
    logger.patch(lambda r: r.update(name="esmvalcore.test")).opt(
        colors=True,
    ).info("Creating task <cyan>{}</cyan>", "a<b>/c{}")
    configure_logging()  # Close the log files.
    main_log = (tmp_path / "main_log.txt").read_text(encoding="utf-8")
    assert main_log.endswith(" INFO    Creating task a<b>/c{}\n")
    assert capsys.readouterr().out == main_log


def test_configure_logging_stdlib_debug(tmp_path: Path) -> None:
    """Test that debug messages from the standard library are logged."""
    configure_logging(tmp_path)
    logging.getLogger("intake-esgf").debug("debug message")
    configure_logging()  # Close the log files.
    debug_log = (tmp_path / "main_log_debug.txt").read_text(encoding="utf-8")
    assert "debug message" in debug_log


def _log_in_worker() -> None:
    logger.patch(lambda r: r.update(name="esmvalcore.test")).info("loguru")
    logging.getLogger("esmvalcore.test").info("stdlib")


def test_forked_worker_inherits_logging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Test that forked workers log once without configuring logging."""
    # Remove the handlers that earlier calls of `configure_logging` added.
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    context = multiprocessing.get_context("fork")
    configure_logging(tmp_path, "info")
    with context.Pool(processes=1) as pool:
        pool.apply(_log_in_worker)
    configure_logging()  # Close the log files.
    main_log = (tmp_path / "main_log.txt").read_text(encoding="utf-8")
    assert main_log.count(" loguru\n") == 1
    assert main_log.count(" stdlib\n") == 1


def test_log_warning_while_forking(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Test that warnings are written to stderr while the process forks."""
    configure_logging(tmp_path, "info")
    monkeypatch.setattr(_logging, "_FORK_IN_PROGRESS", threading.Event())
    _logging._FORK_IN_PROGRESS.set()
    _logging._log_warning("message", UserWarning, "file.py", 1)
    configure_logging()  # Close the log files.
    debug_log = (tmp_path / "main_log_debug.txt").read_text(encoding="utf-8")
    assert "message" not in debug_log
    assert capsys.readouterr().err == "file.py:1: UserWarning: message\n"


def test_fork_multithreaded_process_does_not_deadlock(
    tmp_path: Path,
) -> None:
    """Test that forking a multi-threaded process does not deadlock.

    ``esmvaltool run`` forks worker processes to run tasks in parallel
    while other threads are running, e.g. the one that logs resource
    usage. Loguru acquires the locks of its handlers before a fork and
    releases them after it. Python 3.12 warns about forking a
    multi-threaded process in between, and :func:`configure_logging`
    sends warnings to loguru, so without precautions the parent process
    waits forever for a lock it holds itself. Python 3.13 and later warn
    after the locks are released, so there this test passes regardless.

    If this test hangs instead of passing, the deadlock is back.
    """
    # Send warnings to loguru, like `esmvaltool run` does.
    configure_logging(tmp_path, "info")
    # Start a thread so the process is multi-threaded and forking it warns.
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    try:
        with warnings.catch_warnings():
            # Make sure the warning is shown: deprecation warnings are
            # ignored by default and shown once with the "default" action.
            warnings.simplefilter("always", DeprecationWarning)
            pid = os.fork()
            if pid == 0:
                # Exit the child immediately, without running cleanup code
                # inherited from the parent such as the `finally` below.
                os._exit(0)
            os.waitpid(pid, 0)
    finally:
        stop.set()
        thread.join()
        configure_logging()  # Close the log files.
