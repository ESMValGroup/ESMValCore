"""Test derivation of `et`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import iris
import numpy as np
import pytest
from cf_units import Unit

from esmvalcore.preprocessor._derive import et

if TYPE_CHECKING:
    from esmvalcore.typing import Facets


@pytest.mark.parametrize(
    ("project", "out"),
    [
        ("OBS", [{"short_name": "hfls", "mip": "Amon"}]),
        ("CMIP5", [{"short_name": "hfls", "mip": "Amon"}]),
        ("CMIP6", [{"short_name": "hfls", "mip": "Amon"}]),
        (
            "CMIP7",
            [
                {
                    "short_name": "hfls",
                    "branding_suffix": "tavg-u-hxy-u",
                    "mip": "atmos",
                    "frequency": "mon",
                },
            ],
        ),
    ],
)
def test_required(project: str, out: list[Facets]) -> None:
    """Test function ``required``."""
    derived_var = et.DerivedVariable()
    output = derived_var.required({"project": project})
    assert output == out


@pytest.fixture
def cubes():
    hfls_cube = iris.cube.Cube(
        [[1.0, 2.0], [0.0, -2.0]],
        standard_name="surface_upward_latent_heat_flux",
        attributes={"positive": "up", "test": 1},
    )
    ta_cube = iris.cube.Cube([1.0], standard_name="air_temperature")
    return iris.cube.CubeList([hfls_cube, ta_cube])


def test_et_calculation(cubes):
    derived_var = et.DerivedVariable()
    out_cube = derived_var.calculate(cubes)
    np.testing.assert_allclose(
        out_cube.data,
        np.array([[0.03505071, 0.07010142], [0.0, -0.07010142]]),
    )
    assert out_cube.units == Unit("mm day-1")
    assert "positive" not in out_cube.attributes


def test_et_calculation_no_positive_attr(cubes):
    cubes[0].attributes.pop("positive")
    assert cubes[0].attributes == {"test": 1}
    derived_var = et.DerivedVariable()
    out_cube = derived_var.calculate(cubes)
    assert "positive" not in out_cube.attributes
