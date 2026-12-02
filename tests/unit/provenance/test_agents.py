"""Tests for attributing provenance entities to authors and projects."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from prov.model import ProvDocument

from esmvalcore._provenance import (
    ESMVALTOOL_URI_PREFIX,
    attribute_to_authors,
    attribute_to_projects,
)
from esmvalcore.config._diagnostics import TAGS

if TYPE_CHECKING:
    import prov.model
    from pytest_mock import MockerFixture


@pytest.fixture
def entity() -> prov.model.ProvEntity:
    provenance = ProvDocument()
    for namespace in ("file", "attribute"):
        provenance.add_namespace(namespace, ESMVALTOOL_URI_PREFIX + namespace)
    return provenance.entity("file:test.nc")


def test_attribute_to_authors(
    mocker: MockerFixture,
    entity: prov.model.ProvEntity,
) -> None:
    author = {"name": "Last, First", "institute": "Institute, Country"}
    mocker.patch.dict(TAGS, {"authors": {"last_first": author}}, clear=True)

    attribute_to_authors(entity, ["last_first"])

    records = entity.bundle.get_record("author:last_first")
    assert len(records) == 1
    for key, value in author.items():
        assert records[0].get_attribute(f"attribute:{key}") == {value}


def test_attribute_to_authors_without_tags(
    mocker: MockerFixture,
    entity: prov.model.ProvEntity,
) -> None:
    mocker.patch.dict(TAGS, {}, clear=True)

    attribute_to_authors(entity, ["last_first"])

    records = entity.bundle.get_record("author:last_first")
    assert len(records) == 1
    assert not records[0].attributes


def test_attribute_to_authors_undefined_tag(
    mocker: MockerFixture,
    entity: prov.model.ProvEntity,
) -> None:
    mocker.patch.dict(TAGS, {"authors": {}}, clear=True)

    with pytest.raises(ValueError, match="Tag 'last_first' does not exist"):
        attribute_to_authors(entity, ["last_first"])


def test_attribute_to_projects(
    mocker: MockerFixture,
    entity: prov.model.ProvEntity,
) -> None:
    name = "EU Horizon 2020 project"
    mocker.patch.dict(TAGS, {"projects": {"proj": name}}, clear=True)

    attribute_to_projects(entity, ["proj"])

    records = entity.bundle.get_record("project:proj")
    assert len(records) == 1
    assert records[0].get_attribute("attribute:name") == {name}


def test_attribute_to_projects_without_tags(
    mocker: MockerFixture,
    entity: prov.model.ProvEntity,
) -> None:
    mocker.patch.dict(TAGS, {}, clear=True)

    attribute_to_projects(entity, ["proj"])

    records = entity.bundle.get_record("project:proj")
    assert len(records) == 1
    assert not records[0].attributes
