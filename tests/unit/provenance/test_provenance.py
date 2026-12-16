"""Tests for the provenance of recipes and tasks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from esmvalcore._provenance import get_recipe_provenance, get_task_provenance

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def test_get_recipe_provenance_path_with_space() -> None:
    entity = get_recipe_provenance({}, Path("/path with space/recipe.yml"))
    assert str(entity.identifier) == "recipe:/path%20with%20space/recipe.yml"


def test_get_task_provenance_name_with_space(mocker: MockerFixture) -> None:
    recipe_entity = get_recipe_provenance({}, Path("/path/recipe.yml"))
    task = mocker.Mock()
    task.name = "diagnostic with space/script"
    activity = get_task_provenance(task, recipe_entity)
    assert str(activity.identifier) == "task:diagnostic%20with%20space/script"
