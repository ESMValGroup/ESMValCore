"""Validate recipes before the data is searched.

:func:`validate_recipe` checks a recipe against the JSON Schema from
:mod:`esmvalcore._recipe.json_schema` and for problems that the schema cannot
express, such as preprocessors that are used but not defined. These checks only
need the recipe, so they are fast, and all problems are reported at once.

Add a check here if it finds out whether the recipe itself is correct, unless
the schema can express it. Checks of whether the recipe can run on this
machine, for example because they need the input data, other files on disk
such as shapefiles, or the installed software, belong in
:mod:`esmvalcore._recipe.check`.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import difflib
import inspect
import logging
import typing
from typing import TYPE_CHECKING, Literal

import jsonschema
import yaml

from esmvalcore._recipe._io import _parse_yaml
from esmvalcore._recipe.json_schema import (
    JSONSchema,
    _generate_schema,
    _join_or,
)
from esmvalcore.config import CFG
from esmvalcore.exceptions import RecipeError

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from esmvalcore.config import Config, Session

logger = logging.getLogger(__name__)


def _format_location(location: Iterable[str | int]) -> str:
    return " > ".join(str(p) for p in location) or "recipe"


@dataclasses.dataclass(frozen=True)
class RecipeIssue:
    """A problem found in a recipe.

    Parameters
    ----------
    location:
        Keys and list indices that lead to the problem in the recipe, for
        example ``("datasets", 0, "tier")``.
    message:
        Description of the problem.
    line:
        Line number in the recipe file, starting at 1, if known.
    column:
        Column number in the recipe file, starting at 1, if known.
    severity:
        Errors prevent the recipe from running, warnings do not.
    """

    location: tuple[str | int, ...]
    message: str
    line: int | None = None
    column: int | None = None
    severity: Literal["error", "warning"] = "error"

    def __str__(self) -> str:
        text = f"{_format_location(self.location)}: {self.message}"
        if self.line is not None:
            text = f"line {self.line}: {text}"
        return text


def yaml_error_issue(exc: yaml.YAMLError) -> RecipeIssue:
    """Describe a YAML syntax error as an issue."""
    if isinstance(exc, yaml.MarkedYAMLError):
        mark = exc.problem_mark or exc.context_mark
        return RecipeIssue(
            (),
            f"invalid YAML: {exc.problem or exc.context}.",
            line=None if mark is None else mark.line + 1,
            column=None if mark is None else mark.column + 1,
        )
    return RecipeIssue((), f"invalid YAML: {exc}.")


TYPE_DESCRIPTIONS = {
    "array": "a list",
    "boolean": "true or false",
    "integer": "an integer",
    "null": "nothing",
    "number": "a number",
    "object": "a mapping",
    "string": "a string",
}


def _types(schema: JSONSchema) -> list[str] | None:
    """Get the types that a schema allows, if it says so."""
    if "type" not in schema:
        return None
    types = schema["type"]
    return types if isinstance(types, list) else [types]


def _allows_type(schema: JSONSchema, value: object) -> bool:
    """Check if a schema allows values of the type of `value`."""
    types = _types(schema)
    if types is None:
        return True
    checker = jsonschema.Draft7Validator.TYPE_CHECKER
    return any(checker.is_type(value, t) for t in types)


def _relevant_errors(
    error: jsonschema.ValidationError,
) -> list[jsonschema.ValidationError]:
    """Get the errors from the option of ``anyOf`` that matches the value."""
    if error.validator == "anyOf" and error.context:
        options = [
            i
            for i, option in enumerate(error.validator_value)
            if _allows_type(option, error.instance)
        ]
        if len(options) == 1:
            return [
                relevant
                for e in error.context
                if e.relative_schema_path[0] == options[0]
                for relevant in _relevant_errors(e)
            ]
    return [error]


def _suggest(name: object, choices: collections.abc.Iterable[object]) -> str:
    # Keys in YAML can be numbers, booleans, or null.
    close = difflib.get_close_matches(str(name), map(str, choices), n=1)
    return f" Did you mean '{close[0]}'?" if close else ""


def _describe_missing_keys(
    error: jsonschema.ValidationError,
) -> list[RecipeIssue]:
    location = tuple(error.absolute_path)
    missing = [k for k in error.validator_value if k not in error.instance]
    what = "keys" if len(missing) > 1 else "key"
    names = ", ".join(repr(k) for k in missing)
    return [RecipeIssue(location, f"missing required {what} {names}.")]


def _describe_wrong_type(
    error: jsonschema.ValidationError,
) -> list[RecipeIssue]:
    options = (
        error.validator_value
        if error.validator == "anyOf"
        else [{"type": error.validator_value}]
    )
    types = [_types(option) for option in options]
    if None in types:
        return _describe_other(error)
    expected = [TYPE_DESCRIPTIONS[t] for ts in types if ts for t in ts]
    expected = list(dict.fromkeys(expected))
    message = f"expected {_join_or(expected)}, got {error.instance!r}."
    return [RecipeIssue(tuple(error.absolute_path), message)]


def _describe_number_of_items(
    error: jsonschema.ValidationError,
) -> list[RecipeIssue]:
    bound = "at least" if error.validator == "minItems" else "at most"
    number = error.validator_value
    items = "item" if number == 1 else "items"
    message = f"expected {bound} {number} {items}, got {error.instance!r}."
    return [RecipeIssue(tuple(error.absolute_path), message)]


def _describe_out_of_range(
    error: jsonschema.ValidationError,
) -> list[RecipeIssue]:
    bound = "at least" if error.validator == "minimum" else "at most"
    message = (
        f"expected {bound} {error.validator_value}, got {error.instance!r}."
    )
    return [RecipeIssue(tuple(error.absolute_path), message)]


def _describe_other(error: jsonschema.ValidationError) -> list[RecipeIssue]:
    return [RecipeIssue(tuple(error.absolute_path), error.message)]


def _describe(error: jsonschema.ValidationError) -> list[RecipeIssue]:
    """Describe a validation error in terms of the recipe."""
    describers = {
        "anyOf": _describe_wrong_type,
        "maxItems": _describe_number_of_items,
        "maximum": _describe_out_of_range,
        "minItems": _describe_number_of_items,
        "minimum": _describe_out_of_range,
        "required": _describe_missing_keys,
        "type": _describe_wrong_type,
    }
    return describers.get(error.validator, _describe_other)(error)


def _find_schema_issues(
    recipe: object,
    config: Config | Session,
) -> list[RecipeIssue]:
    """Find the problems that the JSON Schema reports."""
    issues = []
    validator = jsonschema.Draft7Validator(_generate_schema(config))
    for error in validator.iter_errors(recipe):
        for relevant in _relevant_errors(error):
            issues.extend(_describe(relevant))
    return issues


def _mapping(data: object, key: str) -> dict:
    """Get a mapping from a recipe, or an empty one if it is not there."""
    value = data.get(key) if isinstance(data, dict) else None
    return value if isinstance(value, dict) else {}


def _list(data: object, key: str) -> list:
    """Get a list from a recipe, or an empty one if it is not there."""
    value = data.get(key) if isinstance(data, dict) else None
    return value if isinstance(value, list) else []


_Location = tuple[str | int, ...]
"""The keys and list indices that lead to an item in a recipe.

For example, in this recipe::

    datasets:
      - dataset: CanESM5
    diagnostics:
      air_temperature:
        variables:
          tas:
            preprocessor: regrid_to_1x1

the location of the first dataset is ``("datasets", 0)`` and the location of
the preprocessor of the ``tas`` variable group is
``("diagnostics", "air_temperature", "variables", "tas", "preprocessor")``.
The location of the recipe itself is ``()``.
"""


class _Dataset(typing.NamedTuple):
    """A dataset of a variable group."""

    location: _Location
    """Location of the dataset in the recipe."""
    entry: dict
    """The dataset as defined in the recipe."""


class _Group(typing.NamedTuple):
    """A variable group with the datasets that it uses."""

    location: _Location
    variable: dict
    datasets: list[_Dataset]
    """Datasets used by the variable group.

    These are the datasets in the ``datasets`` section, which every variable
    group uses, followed by the ``additional_datasets`` of the diagnostic and
    of the variable group.
    """


def _variable_groups(recipe: object) -> collections.abc.Iterator[_Group]:
    """Find the variable groups with their datasets."""
    datasets = [
        (("datasets", i), entry)
        for i, entry in enumerate(_list(recipe, "datasets"))
    ]
    for diagnostic_name, diagnostic in _mapping(recipe, "diagnostics").items():
        location: _Location = ("diagnostics", diagnostic_name)
        diagnostic_datasets = datasets + [
            ((*location, "additional_datasets", i), entry)
            for i, entry in enumerate(_list(diagnostic, "additional_datasets"))
        ]
        for name, variable in _mapping(diagnostic, "variables").items():
            group_location = (*location, "variables", name)
            group_datasets = diagnostic_datasets + [
                ((*group_location, "additional_datasets", i), entry)
                for i, entry in enumerate(
                    _list(variable, "additional_datasets"),
                )
            ]
            yield _Group(
                group_location,
                variable if isinstance(variable, dict) else {},
                [
                    _Dataset(dataset_location, entry)
                    for dataset_location, entry in group_datasets
                    if isinstance(entry, dict)
                ],
            )


def _find_unknown_preprocessors(recipe: object) -> list[RecipeIssue]:
    """Find datasets that use a preprocessor that is not defined."""
    preprocessors = {"default", *map(str, _mapping(recipe, "preprocessors"))}
    names: list[tuple[_Location, object]] = []
    for group in _variable_groups(recipe):
        # The schema reports preprocessors of variable groups that are not a
        # string.
        name = group.variable.get("preprocessor")
        if isinstance(name, str):
            names.append(((*group.location, "preprocessor"), name))
        names.extend(
            ((*d.location, "preprocessor"), d.entry["preprocessor"])
            for d in group.datasets
            if "preprocessor" in d.entry
        )
    return [
        RecipeIssue(
            location,
            f"unknown value {name!r}. Not defined in the `preprocessors` "
            "section." + _suggest(str(name), preprocessors),
        )
        for location, name in names
        # The preprocessor is converted to a string when running the recipe.
        if str(name) not in preprocessors
    ]


def validate_recipe(
    text: str,
    session: Session | None = None,
) -> list[RecipeIssue]:
    """Validate a recipe against the JSON Schema.

    Also runs checks that the schema cannot express, for example to check
    that the preprocessor of each variable group is defined in the
    ``preprocessors`` section.

    Parameters
    ----------
    text:
        The YAML text of the recipe.
    session:
        The session that the recipe will be run with.

    Returns
    -------
    :
        The problems found. The list is empty if the recipe is valid.
    """
    try:
        recipe = _parse_yaml(text)
    except yaml.YAMLError as exc:
        return [yaml_error_issue(exc)]
    return _validate(recipe, session)


_Check = collections.abc.Callable[..., list[RecipeIssue]]
"""A check of a recipe.

It takes the recipe as its first argument and, if it has a ``config``
argument, the configuration: the session that the recipe will be run with,
or :obj:`esmvalcore.config.CFG` if there is no session.
"""


def _run_checks(
    checks: list[_Check],
    recipe: object,
    config: Config | Session,
) -> list[RecipeIssue]:
    """Run checks, reporting a check that fails as a warning.

    A bug in a check should not stop a recipe from running, or hide the
    problems that the other checks find.
    """
    issues = []
    for find in checks:
        kwargs = (
            {"config": config}
            if "config" in inspect.signature(find).parameters
            else {}
        )
        try:
            issues.extend(find(recipe, **kwargs))
        except Exception as exc:
            name = find.__name__
            logger.debug("Check %s failed", name, exc_info=True)
            issues.append(
                RecipeIssue(
                    (),
                    f"failed to run check '{name}': {exc!r}. This is a bug, "
                    "please report it at "
                    "https://github.com/ESMValGroup/ESMValCore/issues.",
                    severity="warning",
                ),
            )
    return issues


def _validate(recipe: object, session: Session | None) -> list[RecipeIssue]:
    """Validate a recipe that has been loaded."""
    config = CFG if session is None else session
    checks: list[_Check] = [
        _find_schema_issues,
        _find_unknown_preprocessors,
    ]
    # Datasets in the `datasets` section belong to every variable group, so
    # checks of datasets can report the same issue repeatedly.
    return list(dict.fromkeys(_run_checks(checks, recipe, config)))


def ensure_valid_recipe(
    text: str,
    path: Path,
    session: Session | None = None,
) -> dict:
    """Load and validate a recipe, log the warnings, and raise if invalid."""
    logger.debug("Validating recipe %s", path)
    recipe = None
    try:
        recipe = _parse_yaml(text)
    except yaml.YAMLError as exc:
        issues = [yaml_error_issue(exc)]
    else:
        issues = _validate(recipe, session)
    for issue in issues:
        if issue.severity == "warning":
            logger.warning("Recipe %s: %s", path, issue)
    errors = [issue for issue in issues if issue.severity == "error"]
    if errors:
        msg = f"Recipe {path} is invalid:\n" + "\n".join(
            f"- {issue}" for issue in errors
        )
        raise RecipeError(msg)
    return typing.cast("dict", recipe)
