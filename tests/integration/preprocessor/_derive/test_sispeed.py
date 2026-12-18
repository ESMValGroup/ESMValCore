"""Test derivation of `sispeed`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from unittest import mock

import numpy as np
import pytest
from iris.coords import AuxCoord
from iris.cube import Cube, CubeList

from esmvalcore.preprocessor._derive.sispeed import DerivedVariable

if TYPE_CHECKING:
    from esmvalcore.typing import Facets


@pytest.mark.parametrize(
    ("project", "out"),
    [
        ("CMIP5", [{"short_name": "usi"}, {"short_name": "vsi"}]),
        ("CMIP6", [{"short_name": "siu"}, {"short_name": "siv"}]),
        (
            "CMIP7",
            [
                {
                    "short_name": "siu",
                    "branding_suffix": "tavg-u-hxy-si",
                    "mip": "seaIce",
                },
                {
                    "short_name": "siv",
                    "branding_suffix": "tavg-u-hxy-si",
                    "mip": "seaIce",
                },
            ],
        ),
        ("OBS", [{"short_name": "usi"}, {"short_name": "vsi"}]),
    ],
)
def test_required(project: str, out: list[Facets]) -> None:
    """Test function ``required``."""
    derived_var = DerivedVariable()
    output = derived_var.required({"project": project})
    assert output == out


def get_cube(name, lat=((0.5, 1.5), (2.5, 3.5)), lon=((0.5, 1.5), (2.5, 3.5))):
    lat = np.array(lat)
    lon = np.array(lon)
    lat_bounds = np.array((lat - 0.5, lat + 0.5))
    lon_bounds = np.array((lon - 0.5, lon + 0.5))
    cube = Cube(np.ones((2, 2, 2)), name)
    cube.add_aux_coord(AuxCoord(lat, "latitude", bounds=lat_bounds), (1, 2))
    cube.add_aux_coord(AuxCoord(lon, "longitude", bounds=lon_bounds), (1, 2))
    return cube


@mock.patch(
    "esmvalcore.preprocessor._derive.sispeed.regrid",
    autospec=True,
)
def test_sispeed_calculation(mock_regrid):
    """Test calculation of `sispeed."""
    siu = get_cube("sea_ice_x_velocity")
    siv = get_cube("sea_ice_y_velocity")
    derived_var = DerivedVariable()
    sispeed = derived_var.calculate(CubeList((siu, siv)))
    assert np.all(sispeed.data == np.full_like(sispeed.data, 1 * math.sqrt(2)))
    assert mock_regrid.call_count == 0


@mock.patch(
    "esmvalcore.preprocessor._derive.sispeed.regrid",
    autospec=True,
)
def test_sispeed_calculation_coord_differ(mock_regrid):
    """Test calculation of `sispeed."""
    siu = get_cube("sea_ice_x_velocity")
    siv = get_cube(
        "sea_ice_y_velocity",
        lat=((0.25, 1.25), (2.25, 3.25)),
        lon=((0.25, 1.25), (2.25, 3.25)),
    )
    mock_regrid.return_value = siu
    derived_var = DerivedVariable()
    sispeed = derived_var.calculate(CubeList((siu, siv)))
    assert np.all(sispeed.data == np.full_like(sispeed.data, 1 * math.sqrt(2)))
    assert mock_regrid.call_count == 1
