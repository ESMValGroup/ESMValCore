"""Test derivation of `ctotal`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import iris
import numpy as np
import pytest
from cf_units import Unit

from esmvalcore.preprocessor._derive import ctotal

if TYPE_CHECKING:
    from esmvalcore.typing import Facets


@pytest.mark.parametrize(
    ("project", "out"),
    [
        (
            "CMIP5",
            [
                {"short_name": "cVeg", "mip": "Lmon"},
                {"short_name": "cSoil", "mip": "Lmon"},
            ],
        ),
        (
            "CMIP6",
            [
                {"short_name": "cVeg", "mip": "Lmon"},
                {"short_name": "cSoil", "mip": "Emon"},
            ],
        ),
        (
            "CMIP7",
            [
                {
                    "short_name": "cVeg",
                    "branding_suffix": "tavg-u-hxy-lnd",
                    "mip": "land",
                },
                {
                    "short_name": "cSoil",
                    "branding_suffix": "tavg-u-hxy-lnd",
                    "mip": "land",
                },
            ],
        ),
    ],
)
def test_required(project: str, out: list[Facets]) -> None:
    """Test function ``required``."""
    derived_var = ctotal.DerivedVariable()
    output = derived_var.required({"project": project})
    assert output == out


def test_required_not_supported_project():
    """Test function ``required``."""
    derived_var = ctotal.DerivedVariable()
    msg = r"Project XYZ cannot be used for derivation of 'ctotal'"
    with pytest.raises(ValueError, match=msg):
        derived_var.required({"project": "XYZ"})


@pytest.fixture
def cubes():
    c_soil_cube = iris.cube.Cube(
        [[1.0, 2.0], [0.0, 20.0]],
        units="kg m-2",
        var_name="cSoil",
    )
    c_veg_cube = iris.cube.Cube(
        [[10.0, 20.0], [50.0, 100.0]],
        units="kg m-2",
        var_name="cVeg",
    )
    return iris.cube.CubeList([c_soil_cube, c_veg_cube])


def _run_test(cubes):
    """Run the actual test on cubes list."""
    derived_var = ctotal.DerivedVariable()
    out_cube = derived_var.calculate(cubes)
    np.testing.assert_allclose(
        out_cube.data,
        np.array([[11.0, 22.0], [50.0, 120.0]]),
    )
    assert out_cube.units == Unit("kg m-2")


def test_ctotal_calculation(cubes):
    derived_var = ctotal.DerivedVariable()
    out_cube = derived_var.calculate(cubes)
    np.testing.assert_allclose(
        out_cube.data,
        np.array([[11.0, 22.0], [50.0, 120.0]]),
    )
    assert out_cube.units == Unit("kg m-2")
