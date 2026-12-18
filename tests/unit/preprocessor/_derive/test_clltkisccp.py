"""Test derivation of `clltkisccp`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from esmvalcore.preprocessor._derive import clltkisccp

if TYPE_CHECKING:
    from esmvalcore.typing import Facets


@pytest.mark.parametrize(
    ("project", "out"),
    [
        ("OBS", [{"short_name": "clisccp"}]),
        ("CMIP5", [{"short_name": "clisccp"}]),
        ("CMIP6", [{"short_name": "clisccp"}]),
        (
            "CMIP7",
            [
                {
                    "short_name": "clisccp",
                    "branding_suffix": "tavg-p7c-hxy-air",
                    "mip": "atmos",
                },
            ],
        ),
    ],
)
def test_required(project: str, out: list[Facets]) -> None:
    """Test function ``required``."""
    derived_var = clltkisccp.DerivedVariable()
    output = derived_var.required({"project": project})
    assert output == out
