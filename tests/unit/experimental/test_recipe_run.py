"""Tests for :meth:`esmvalcore.experimental.recipe.Recipe.run`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import esmvalcore.experimental.recipe
from esmvalcore.experimental.recipe import Recipe

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from esmvalcore.config import Config


@pytest.mark.parametrize("enable_logging", [True, False])
def test_run_enable_logging(
    mocker: MockerFixture,
    tmp_path: Path,
    cfg_default: Config,
    enable_logging: bool,
) -> None:
    """Test that logging is configured only if requested."""
    recipe_file = tmp_path / "recipe_test.yml"
    recipe_file.write_text("documentation: {}\n", encoding="utf-8")
    recipe = Recipe(recipe_file)
    session = cfg_default.start_session("recipe_test")
    session["output_dir"] = tmp_path / "output"
    session["log_level"] = "debug"
    session.run_dir.mkdir(parents=True)
    mocker.patch.object(Recipe, "_load")
    mocker.patch.object(Recipe, "get_output")
    configure_logging = mocker.patch.object(
        esmvalcore.experimental.recipe,
        "configure_logging",
    )

    recipe.run(session=session, enable_logging=enable_logging)

    if enable_logging:
        assert configure_logging.call_args_list == [
            mocker.call(session.run_dir, "debug"),
            mocker.call(console_log_level="debug"),
        ]
    else:
        configure_logging.assert_not_called()
