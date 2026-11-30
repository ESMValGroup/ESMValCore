"""Validate recipes before the data is searched.

:func:`validate_recipe` checks a recipe against the JSON Schema from
:mod:`esmvalcore._recipe.json_schema` and for problems that the schema cannot
express, such as preprocessors that are used but not defined. These checks only
need the recipe, so they are fast, and all problems are reported at once, with
their position in the recipe file.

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
from typing import TYPE_CHECKING, Any, Literal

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


# Positions of aliases, by the id of the node that contains the alias and
# the index of the alias in a sequence or the id of its key in a mapping.
_Aliases = dict[tuple[int, int], "_Mark"]


class _Mark(typing.Protocol):
    """A position in YAML text, from the parser of PyYAML or libyaml."""

    line: int
    column: int


@dataclasses.dataclass
class _Composed:
    """A tree of nodes with the positions of aliases."""

    root: yaml.Node
    aliases: _Aliases


# The C parser of libyaml is much faster than the one of PyYAML.
if TYPE_CHECKING:
    _Loader = yaml.CSafeLoader
else:
    _Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class _AliasLoader(yaml.composer.Composer, _Loader):
    """Loader that records where aliases are used.

    An alias composes to the node of its anchor, so the node itself does not
    tell where the alias is. The composer of PyYAML is used, also with the C
    parser, so this can be recorded.
    """

    def __init__(self, stream: str) -> None:
        _Loader.__init__(self, stream)
        yaml.composer.Composer.__init__(self)
        self.aliases: _Aliases = {}

    def compose_node(
        self,
        parent: yaml.Node | None,
        index: int,
    ) -> yaml.Node | None:
        # The index is the position in a sequence or, despite the type stubs
        # of PyYAML, the key node in a mapping, or None for a key or the root
        # node.
        event = None if parent is None or index is None else self.peek_event()
        if isinstance(event, yaml.AliasEvent) and event.start_mark is not None:
            child = index if isinstance(index, int) else id(index)
            self.aliases[id(parent), child] = event.start_mark
        return super().compose_node(parent, index)


def _mapping_items(
    node: yaml.MappingNode,
    aliases: _Aliases,
) -> list[tuple[yaml.Node, yaml.Node, _Mark | None]]:
    """Get the items of a mapping, including those from merge keys (``<<``).

    The items are in the order that PyYAML uses to construct the mapping, so
    if a key occurs more than once, the last item is the one that is used.
    Each item comes with the position of the alias that merged it into the
    mapping, if any.
    """
    merged: list[tuple[yaml.Node, yaml.Node, _Mark | None]] = []
    items = []
    for key_node, value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            sources = (
                [
                    (source, aliases.get((id(value_node), i)))
                    for i, source in enumerate(value_node.value)
                ]
                if isinstance(value_node, yaml.SequenceNode)
                else [(value_node, aliases.get((id(node), id(key_node))))]
            )
            # In a sequence of mappings to merge, the first one has priority.
            for source, alias in reversed(sources):
                if isinstance(source, yaml.MappingNode):
                    merged.extend(
                        (key, value, alias or inner)
                        for key, value, inner in _mapping_items(
                            source,
                            aliases,
                        )
                    )
        else:
            items.append((key_node, value_node, None))
    return merged + items


def _find_child(
    node: yaml.Node,
    key: str | int,
    aliases: _Aliases,
) -> tuple[_Mark, yaml.Node, _Mark | None] | None:
    """Find an item in a mapping or sequence.

    Returns the position of the item, its value node, and the position of
    the alias through which the value is reached, if any. Merge keys (``<<``)
    are followed, so an item that comes from an anchor is found at the alias
    that merges it.
    """
    found = None
    if isinstance(node, yaml.MappingNode):
        for key_node, value_node, merged in _mapping_items(node, aliases):
            if isinstance(key_node, yaml.ScalarNode) and (
                key_node.value == str(key)
            ):
                alias = merged or aliases.get((id(node), id(key_node)))
                found = merged or key_node.start_mark, value_node, alias
    elif (
        isinstance(node, yaml.SequenceNode)
        and isinstance(key, int)
        and key < len(node.value)
    ):
        item = node.value[key]
        alias = aliases.get((id(node), key))
        found = alias or item.start_mark, item, alias
    return found


def _yaml_position(
    root: yaml.Node,
    aliases: _Aliases,
    location: _Location,
) -> _Mark | None:
    """Find the position of a location in the YAML text of a recipe.

    For an item of a mapping, this is the position of its key. For an item
    inside an anchored node, this is the position of the alias that leads to
    it, so the problem is shown where the anchored node is used.
    """
    node = root
    position = root.start_mark
    via_alias = None
    for key in location:
        found = _find_child(node, key, aliases)
        if found is None:
            return None
        position, node, alias = found
        position = via_alias or position
        via_alias = via_alias or alias
    return position


def _dict_position(recipe: object, location: _Location) -> list[int]:
    """Find the position of a location in a loaded recipe.

    Keys that are not in the recipe come after the keys that are.
    """
    position = []
    node = recipe
    for key in location:
        if isinstance(node, dict):
            keys = list(node)
            position.append(keys.index(key) if key in keys else len(keys))
            node = node.get(key)
        elif isinstance(node, list) and isinstance(key, int):
            position.append(key)
            node = node[key] if key < len(node) else None
        else:
            position.append(0)
            node = None
    return position


def _locate(
    issues: list[RecipeIssue],
    composed: _Composed,
) -> list[RecipeIssue]:
    """Add line and column numbers to issues."""
    located = []
    for issue in issues:
        position = (
            None
            if issue.line is not None
            else _yaml_position(
                composed.root,
                composed.aliases,
                issue.location,
            )
        )
        located.append(
            issue
            if position is None
            else dataclasses.replace(
                issue,
                line=position.line + 1,
                column=position.column + 1,
            ),
        )
    return located


def _load(text: str) -> tuple[Any, _Composed | None]:
    """Load a recipe from YAML text, with the tree of nodes it is made of.

    The tree is None if the text is empty.

    Raises
    ------
    yaml.YAMLError
        If the text is not valid YAML.
    """
    recipe = _parse_yaml(text)
    loader = _AliasLoader(text)
    try:
        root = loader.get_single_node()
    finally:
        loader.dispose()
    if root is None:
        return recipe, None
    return recipe, _Composed(root, loader.aliases)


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
        The problems found, sorted by their position in the text. The list is
        empty if the recipe is valid.
    """
    try:
        recipe, composed = _load(text)
    except yaml.YAMLError as exc:
        return [yaml_error_issue(exc)]
    return _validate(recipe, composed, session)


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


def _validate(
    recipe: object,
    composed: _Composed | None,
    session: Session | None,
) -> list[RecipeIssue]:
    """Validate a recipe that has been loaded.

    If the tree of nodes that the recipe was loaded from is given, the
    issues get line and column numbers.
    """
    config = CFG if session is None else session
    checks: list[_Check] = [
        _find_schema_issues,
        _find_unknown_preprocessors,
    ]
    # Datasets in the `datasets` section belong to every variable group, so
    # checks of datasets can report the same issue repeatedly.
    issues = list(dict.fromkeys(_run_checks(checks, recipe, config)))
    if composed is not None:
        issues = _locate(issues, composed)
    return sorted(
        issues,
        key=lambda i: (
            i.line is None,
            i.line or 0,
            i.column or 0,
            _dict_position(recipe, i.location),
        ),
    )


def ensure_valid_recipe(
    text: str,
    path: Path,
    session: Session | None = None,
) -> dict:
    """Load and validate a recipe, log the warnings, and raise if invalid."""
    logger.debug("Validating recipe %s", path)
    recipe = None
    try:
        recipe, composed = _load(text)
    except yaml.YAMLError as exc:
        issues = [yaml_error_issue(exc)]
    else:
        issues = _validate(recipe, composed, session)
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
