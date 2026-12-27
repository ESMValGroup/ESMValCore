"""Test derivation of `vegfrac`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from esmvalcore.preprocessor._derive import vegfrac

if TYPE_CHECKING:
    from esmvalcore.typing import Facets


@pytest.mark.parametrize(
    ("project", "out"),
    [
        (
            "CMIP5",
            [
                {"short_name": "baresoilFrac"},
                {"short_name": "residualFrac"},
                {"short_name": "sftlf", "mip": "fx", "ensemble": "r0i0p0"},
            ],
        ),
        (
            "CMIP6",
            [
                {"short_name": "baresoilFrac"},
                {"short_name": "residualFrac"},
                {"short_name": "sftlf", "mip": "fx"},
            ],
        ),
        (
            "CMIP7",
            [
                {
                    "short_name": "baresoilFrac",
                    "branding_suffix": "tavg-u-hxy-u",
                    "mip": "land",
                },
                {
                    "short_name": "residualFrac",
                    "branding_suffix": "tavg-u-hxy-u",
                    "mip": "land",
                },
                {
                    "short_name": "sftlf",
                    "branding_suffix": "ti-u-hxy-u",
                    "frequency": "fx",
                    "mip": "atmos",
                },
            ],
        ),
    ],
)
def test_required(project: str, out: list[Facets]) -> None:
    """Test function ``required``."""
    derived_var = vegfrac.DerivedVariable()
    output = derived_var.required({"project": project})
    assert output == out


def test_required_invalid_project() -> None:
    """Test function ``required``."""
    derived_var = vegfrac.DerivedVariable()
    msg = r"Project OBS cannot be used for derivation of 'vegfrac'"
    with pytest.raises(ValueError, match=msg):
        derived_var.required({"project": "OBS"})
