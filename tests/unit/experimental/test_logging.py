"""Tests for :mod:`esmvalcore.experimental._logging`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from loguru import logger

from esmvalcore.config import CFG
from esmvalcore.experimental._logging import log_to_dir

if TYPE_CHECKING:
    from pathlib import Path


def test_log_to_dir(tmp_path: Path) -> None:
    """Test that messages are logged to files only inside the block."""
    named = logger.patch(lambda r: r.update(name="esmvalcore.test"))
    with log_to_dir(tmp_path / "run"):
        named.info("info inside")
        named.debug("debug inside")
    named.info("info after")

    main_log = (tmp_path / "run" / "main_log.txt").read_text(encoding="utf-8")
    debug_log = (tmp_path / "run" / "main_log_debug.txt").read_text(
        encoding="utf-8",
    )
    assert "info inside" in main_log
    assert "debug inside" not in main_log
    assert "info inside" in debug_log
    assert "debug inside" in debug_log
    assert "info after" not in main_log + debug_log
    assert (tmp_path / "run" / "cmor_log.txt").exists()


@pytest.mark.parametrize("console_log_level", [None, "debug"])
def test_log_to_dir_console_log_level(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    console_log_level: str | None,
) -> None:
    """Test the console log level inside and after the block."""
    monkeypatch.setitem(CFG, "log_level", "info")
    named = logger.patch(lambda r: r.update(name="esmvalcore.test"))
    with log_to_dir(tmp_path, console_log_level=console_log_level):
        named.debug("debug inside")
        named.info("info inside")
    named.warning("warning after")
    out = capsys.readouterr().out
    assert ("debug inside" in out) is (console_log_level == "debug")
    assert "info inside" in out
    assert "warning after" not in out
