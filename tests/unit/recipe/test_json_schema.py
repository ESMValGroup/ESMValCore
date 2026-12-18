"""Tests for :mod:`esmvalcore._recipe.json_schema`."""

from __future__ import annotations

from typing import Any

import jsonschema
import pytest
import yaml

from esmvalcore._recipe.json_schema import _join_or, generate_recipe_schema
from tests.unit.recipe.recipes import get_test_recipe


@pytest.fixture(scope="module")
def schema() -> dict[str, Any]:
    return generate_recipe_schema()


def test_schema_is_valid(schema: dict[str, Any]) -> None:
    jsonschema.Draft7Validator.check_schema(schema)


def test_recipe_is_valid(schema: dict[str, Any]) -> None:
    recipe = yaml.safe_load(get_test_recipe("example"))
    jsonschema.validate(recipe, schema)


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        (["a"], "a"),
        (["a", "b"], "a or b"),
        (["a", "b", "c"], "a, b, or c"),
    ],
)
def test_join_or(items: list[str], expected: str) -> None:
    assert _join_or(items) == expected
