"""Tests for :mod:`esmvalcore._recipe.validate`."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

import jsonschema
import pytest
import yaml

from esmvalcore._recipe import validate
from esmvalcore._recipe.validate import (
    RecipeIssue,
    ensure_valid_recipe,
    validate_recipe,
)
from esmvalcore.exceptions import RecipeError
from tests.unit.recipe.recipes import get_test_recipe

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


def _issues(recipe: object) -> list[RecipeIssue]:
    """Validate a recipe that is already loaded, so without positions."""
    return validate._validate(recipe, None, None)


def test_validate_recipe_valid() -> None:
    assert validate_recipe(get_test_recipe("example")) == []


@pytest.mark.parametrize(
    ("location", "value", "message"),
    [
        (
            ["documentation", "title"],
            None,
            "documentation > title: expected a string, got None.",
        ),
        (
            ["documentation", "authors"],
            [],
            "documentation > authors: expected at least 1 item, got [].",
        ),
        (
            ["datasets", 0, "dataset"],
            None,
            "datasets > 0 > dataset: expected a string, got None.",
        ),
        (
            ["datasets", 0, "exp"],
            1,
            "datasets > 0 > exp: expected a string or a list, got 1.",
        ),
        (
            ["datasets", 0, "exp"],
            ["historical", 1],
            "datasets > 0 > exp > 1: expected a string, got 1.",
        ),
        (
            ["datasets", 1, "tier"],
            7,
            "datasets > 1 > tier: expected at most 3, got 7.",
        ),
        (
            ["datasets", 1, "tier"],
            "3",
            "datasets > 1 > tier: expected an integer, got '3'.",
        ),
        (
            ["datasets", 0, "start_year"],
            -1,
            "datasets > 0 > start_year: expected at least 0, got -1.",
        ),
        (
            ["preprocessors", "pp"],
            None,
            "preprocessors > pp: expected a mapping, got None.",
        ),
        (
            ["diagnostics", "example", "variables", "pr"],
            "Amon",
            (
                "diagnostics > example > variables > pr: expected a "
                "mapping, got 'Amon'."
            ),
        ),
        (
            ["diagnostics", "example", "scripts", "plot", "script"],
            1,
            (
                "diagnostics > example > scripts > plot > script: expected a "
                "string, got 1."
            ),
        ),
        (
            ["diagnostics"],
            None,
            "diagnostics: expected a mapping, got None.",
        ),
    ],
)
def test_validate_recipe_invalid(
    location: list[str | int],
    value: object,
    message: str,
) -> None:
    recipe = yaml.safe_load(get_test_recipe("example"))
    parent = recipe
    for key in location[:-1]:
        parent = parent[key]
    parent[location[-1]] = value
    assert [str(i) for i in _issues(recipe)] == [message]


@pytest.mark.parametrize(
    ("key", "message"),
    [
        ("documentation", "recipe: missing required key 'documentation'."),
        ("diagnostics", "recipe: missing required key 'diagnostics'."),
    ],
)
def test_validate_recipe_missing_section(key: str, message: str) -> None:
    recipe = yaml.safe_load(get_test_recipe("example"))
    del recipe[key]
    assert [str(i) for i in _issues(recipe)] == [message]


def test_validate_recipe_missing_keys() -> None:
    recipe = yaml.safe_load(get_test_recipe("example"))
    recipe["documentation"] = {"title": "Example"}
    del recipe["diagnostics"]["example"]["scripts"]
    assert [str(i) for i in _issues(recipe)] == [
        ("documentation: missing required keys 'description', 'authors'."),
        "diagnostics > example: missing required key 'scripts'.",
    ]


def test_validate_recipe_unknown_keys_allowed() -> None:
    recipe = yaml.safe_load(get_test_recipe("example"))
    recipe["documentation"]["domains"] = ["global"]
    recipe["diagnostics"]["example"]["plot_types"] = ["map"]
    assert _issues(recipe) == []


def test_validate_recipe_not_a_mapping() -> None:
    assert _issues(None) == [
        RecipeIssue((), "expected a mapping, got None."),
    ]


def test_validate_recipe_from_empty_text() -> None:
    assert validate_recipe("") == _issues(None)


def test_describe_ambiguous_type() -> None:
    # Both options accept any type, so the error cannot be described in
    # terms of the expected types.
    schema = {
        "definitions": {"a": {"type": "string"}, "b": {"type": "object"}},
        "anyOf": [{"$ref": "#/definitions/a"}, {"$ref": "#/definitions/b"}],
    }
    error = next(jsonschema.Draft7Validator(schema).iter_errors(1))
    assert validate._describe(error) == [RecipeIssue((), error.message)]


def test_describe_other() -> None:
    schema = {"type": "string", "pattern": "^a"}
    error = next(jsonschema.Draft7Validator(schema).iter_errors("b"))
    assert validate._describe(error) == [RecipeIssue((), error.message)]


def test_validate_recipe_positions() -> None:
    issues = validate_recipe(get_test_recipe("invalid"))
    unknown_preprocessor = (
        "unknown value 'regird_to_1x1'. Not defined in the `preprocessors` "
        "section. Did you mean 'regrid_to_1x1'?"
    )
    assert issues == [
        RecipeIssue(
            ("datasets", 1),
            "missing required key 'dataset'.",
            line=5,
            column=5,
        ),
        RecipeIssue(
            ("datasets", 1, "tier"),
            "expected at most 3, got 7.",
            line=5,
            column=22,
        ),
        # Problems in an anchored mapping are found at the anchor, and where
        # an alias uses it.
        RecipeIssue(
            ("diagnostics", "example", "variables", "ta", "preprocessor"),
            unknown_preprocessor,
            line=12,
            column=27,
        ),
        RecipeIssue(
            ("diagnostics", "example", "variables", "tas", "preprocessor"),
            unknown_preprocessor,
            line=14,
            column=13,
        ),
        # Problems found by the schema and by other checks are sorted
        # together.
        RecipeIssue(
            ("diagnostics", "example", "scripts", "plot", "script"),
            "expected a string, got 1.",
            line=18,
            column=9,
        ),
    ]
    assert str(issues[0]) == (
        "line 5: datasets > 1: missing required key 'dataset'."
    )


MERGE_RECIPE = """\
invalid: &invalid {tier: 7}
valid: &valid {tier: 1}
datasets:
  - <<: [*invalid, *valid]
    dataset: ERA5
  - <<: *valid
    <<: *invalid
    dataset: ERA5
"""


def test_validate_recipe_positions_merge() -> None:
    positions = {
        issue.location: (issue.line, issue.column)
        for issue in validate_recipe(MERGE_RECIPE)
        if issue.location[-1:] == ("tier",)
    }
    # The problem is found at the alias that merges the anchored mapping. In
    # a sequence of mappings to merge, the first one has priority. With
    # repeated merge keys, the last one has priority.
    assert positions == {
        ("datasets", 0, "tier"): (4, 10),
        ("datasets", 1, "tier"): (7, 9),
    }


ALIAS_RECIPE = """\
datasets:
  - &dataset {dataset: CanESM2, project: CMIP5, tier: 7}
  - *dataset
diagnostics:
  base: &base
    variables:
      tas: &tas
        preprocessor: undefined
  derived:
    <<: *base
  value:
    variables:
      tas: *tas
"""


def test_validate_recipe_positions_alias() -> None:
    positions = {
        issue.location: (issue.line, issue.column)
        for issue in validate_recipe(ALIAS_RECIPE)
        if issue.location[-1:] in {("tier",), ("preprocessor",)}
    }
    # The value of the item at the alias in a sequence, of the item merged
    # in by an alias, and of the item with an alias as value are found at
    # the alias. Only the outermost alias matters.
    base = ("variables", "tas", "preprocessor")
    assert positions == {
        ("datasets", 0, "tier"): (2, 49),
        ("datasets", 1, "tier"): (3, 5),
        ("diagnostics", "base", *base): (8, 9),
        ("diagnostics", "derived", *base): (10, 9),
        ("diagnostics", "value", *base): (13, 12),
    }


@pytest.mark.parametrize("name", ["example", "invalid"])
def test_load(name: str) -> None:
    text = get_test_recipe(name)
    recipe, composed = validate._load(text)
    assert recipe == yaml.safe_load(text)
    assert composed is not None


def test_load_empty() -> None:
    assert validate._load("") == (None, None)


def test_validate_recipe_key_without_position() -> None:
    # The key is read as the number 16, which does not match its text.
    issues = validate_recipe("preprocessors:\n  0x10: null\n")
    assert issues[-1].location == ("preprocessors", 16)
    assert issues[-1].line is None


@pytest.mark.parametrize(
    ("location", "position"),
    [
        ((), []),
        (("b",), [0]),
        (("a", 10), [1, 10]),
        (("a", 2, "x"), [1, 2, 0]),
        (("c", "d"), [2, 0]),
        (("b", "y", "z"), [0, 1, 0]),
    ],
)
def test_dict_position(
    location: tuple[str | int, ...],
    position: list[int],
) -> None:
    recipe = {"b": {"x": 1}, "a": [{}] * 3}
    assert validate._dict_position(recipe, location) == position


def test_issues_sorted_by_position_in_recipe() -> None:
    """Test that issues are sorted by the recipe, not by the check."""
    recipe = yaml.safe_load(get_test_recipe("example"))
    diagnostic = recipe["diagnostics"]["example"]
    diagnostic["variables"]["ta"]["preprocessor"] = "p"
    diagnostic["scripts"]["plot"]["script"] = 1
    recipe["documentation"]["title"] = None
    assert [i.location for i in _issues(recipe)] == [
        ("documentation", "title"),
        ("diagnostics", "example", "variables", "ta", "preprocessor"),
        ("diagnostics", "example", "scripts", "plot", "script"),
    ]


def test_validate_recipe_from_invalid_text() -> None:
    issues = validate_recipe("documentation:\n  title: [\n")
    assert len(issues) == 1
    assert issues[0].location == ()
    assert issues[0].line == 3
    assert issues[0].message.startswith("invalid YAML: ")


def test_validate_recipe_from_unreadable_text() -> None:
    (issue,) = validate_recipe("documentation: \x07\n")
    assert issue.location == ()
    assert issue.line is None
    assert issue.message.startswith(
        "invalid YAML: unacceptable character #x0007",
    )


def test_yaml_error_issue_without_position() -> None:
    issue = validate.yaml_error_issue(yaml.YAMLError("problem"))
    assert issue == RecipeIssue((), "invalid YAML: problem.")


def test_recipe_issue_str() -> None:
    issue = RecipeIssue(("datasets", 0), "problem.", line=5, column=3)
    assert str(issue) == "line 5: datasets > 0: problem."
    assert str(RecipeIssue((), "problem.")) == "recipe: problem."


def test_validate_recipe_unknown_preprocessor() -> None:
    recipe = yaml.safe_load(get_test_recipe("example"))
    recipe["diagnostics"]["example"]["variables"]["ta"]["preprocessor"] = "p"
    assert _issues(recipe) == [
        RecipeIssue(
            ("diagnostics", "example", "variables", "ta", "preprocessor"),
            "unknown value 'p'. Not defined in the `preprocessors` section. "
            "Did you mean 'pp'?",
        ),
    ]


@pytest.mark.parametrize(
    ("location", "value"),
    [
        (("datasets", 0), "p"),
        (("datasets", 1), None),
        (
            (
                "diagnostics",
                "example",
                "variables",
                "ta",
                "additional_datasets",
                0,
            ),
            "p",
        ),
    ],
)
def test_validate_recipe_unknown_dataset_preprocessor(
    location: tuple[str | int, ...],
    value: str | None,
) -> None:
    recipe = yaml.safe_load(get_test_recipe("example"))
    node: Any = recipe
    for key in location:
        node = node[key]
    node["preprocessor"] = value
    suggestion = " Did you mean 'pp'?" if value == "p" else ""
    # Datasets in the `datasets` section belong to every variable group, but
    # the problem is only reported once.
    assert _issues(recipe) == [
        RecipeIssue(
            (*location, "preprocessor"),
            f"unknown value {value!r}. Not defined in the `preprocessors` "
            f"section.{suggestion}",
        ),
    ]


def test_validate_recipe_default_preprocessor() -> None:
    recipe = yaml.safe_load(get_test_recipe("example"))
    del recipe["preprocessors"]["default"]
    variable = recipe["diagnostics"]["example"]["variables"]["ta"]
    variable["preprocessor"] = "default"
    assert _issues(recipe) == []


def test_validate_recipe_null_variable_group() -> None:
    recipe = yaml.safe_load(get_test_recipe("example"))
    recipe["diagnostics"]["example"]["variables"]["pr"] = None
    assert _issues(recipe) == []


def test_failing_check_is_a_warning(mocker: MockerFixture) -> None:
    mocker.patch.object(
        validate,
        "_find_unknown_preprocessors",
        autospec=True,
        side_effect=KeyError("bug"),
    )
    recipe = yaml.safe_load(get_test_recipe("example"))
    recipe["documentation"]["title"] = None
    assert _issues(recipe) == [
        RecipeIssue(
            (),
            "failed to run check '_find_unknown_preprocessors': "
            "KeyError('bug'). This is a bug, please report it at "
            "https://github.com/ESMValGroup/ESMValCore/issues.",
            severity="warning",
        ),
        # The other checks still run.
        RecipeIssue(
            ("documentation", "title"),
            "expected a string, got None.",
        ),
    ]


def test_ensure_valid_recipe(tmp_path: Path) -> None:
    path = tmp_path / "recipe_test.yml"
    text = get_test_recipe("example")
    assert ensure_valid_recipe(text, path) == yaml.safe_load(text)


def test_ensure_valid_recipe_invalid(tmp_path: Path) -> None:
    path = tmp_path / "recipe_test.yml"
    msg = (
        f"Recipe {path} is invalid:\n"
        "- line 5: datasets > 1: missing required key 'dataset'.\n"
        "- line 5: datasets > 1 > tier: expected at most 3, got 7.\n"
    )
    with pytest.raises(RecipeError, match=re.escape(msg)):
        ensure_valid_recipe(get_test_recipe("invalid"), path)


def test_ensure_valid_recipe_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "recipe_test.yml"
    msg = f"Recipe {path} is invalid:\n- line 3: recipe: invalid YAML: "
    with pytest.raises(RecipeError, match=re.escape(msg)):
        ensure_valid_recipe("documentation:\n  title: [\n", path)


def test_ensure_valid_recipe_warnings(
    mocker: MockerFixture,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    mocker.patch.object(
        validate,
        "_find_unknown_preprocessors",
        autospec=True,
        side_effect=KeyError("bug"),
    )
    path = tmp_path / "recipe_test.yml"
    text = get_test_recipe("example")
    assert ensure_valid_recipe(text, path) == yaml.safe_load(text)
    (message,) = [r.getMessage() for r in caplog.records]
    assert message.startswith(
        f"Recipe {path}: line 2: recipe: failed to run check "
        "'_find_unknown_preprocessors'",
    )
