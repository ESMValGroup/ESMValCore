"""Unit tests for generic fixes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import sentinel

import numpy as np
import pytest
from iris.coords import AuxCoord, DimCoord
from iris.cube import Cube, CubeList

from esmvalcore.cmor._fixes.fix import GenericFix
from esmvalcore.cmor.table import get_var_info

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


@pytest.fixture
def generic_fix():
    """Create a GenericFix object."""
    vardef = get_var_info("CMIP6", "CFmon", "ta")
    extra_facets = {"short_name": "ta", "project": "CMIP6", "dataset": "MODEL"}
    return GenericFix(vardef, extra_facets=extra_facets)


def test_generic_fix_empty_long_name(generic_fix, monkeypatch):
    """Test ``GenericFix``."""
    # Artificially set long_name to empty string for test
    monkeypatch.setattr(generic_fix.vardef, "long_name", "")

    cube = generic_fix._fix_long_name(sentinel.cube)

    assert cube == sentinel.cube


def test_generic_fix_empty_units(generic_fix, monkeypatch):
    """Test ``GenericFix``."""
    # Artificially set latitude units to empty string for test
    coord_info = generic_fix.vardef.coordinates["latitude"]
    monkeypatch.setattr(coord_info, "units", "")

    ret = generic_fix._fix_coord_units(
        sentinel.cube,
        coord_info,
        sentinel.cube_coord,
    )

    assert ret is None


def test_generic_fix_no_generic_lev_coords(generic_fix, monkeypatch):
    """Test ``GenericFix``."""
    # Artificially remove generic_lev_coords
    monkeypatch.setattr(
        generic_fix.vardef.coordinates["alevel"],
        "generic_lev_coords",
        {},
    )

    cube = generic_fix._fix_alternative_generic_level_coords(sentinel.cube)

    assert cube == sentinel.cube


def test_requested_levels_2d_coord(generic_fix, mocker):
    """Test ``GenericFix``."""
    cube_coord = AuxCoord([[0]], standard_name="latitude", units="rad")
    cmor_coord = mocker.Mock(requested=True)

    ret = generic_fix._fix_requested_coord_values(
        sentinel.cube,
        cmor_coord,
        cube_coord,
    )

    assert ret is None


def test_requested_levels_invalid_arr(generic_fix, mocker):
    """Test ``GenericFix``."""
    cube_coord = AuxCoord([0], standard_name="latitude", units="rad")
    cmor_coord = mocker.Mock(requested=["a", "b"])

    ret = generic_fix._fix_requested_coord_values(
        sentinel.cube,
        cmor_coord,
        cube_coord,
    )

    assert ret is None


def test_lon_no_fix_needed(generic_fix):
    """Test ``GenericFix``."""
    cube_coord = AuxCoord(
        [0.0, 180.0, 360.0],
        standard_name="longitude",
        units="rad",
    )

    ret = generic_fix._fix_longitude_0_360(
        sentinel.cube,
        sentinel.cmor_coord,
        cube_coord,
    )

    assert ret == (sentinel.cube, cube_coord)


def test_lon_too_low_to_fix(generic_fix):
    """Test ``GenericFix``."""
    cube_coord = AuxCoord(
        [-370.0, 0.0],
        standard_name="longitude",
        units="rad",
    )

    ret = generic_fix._fix_longitude_0_360(
        sentinel.cube,
        sentinel.cmor_coord,
        cube_coord,
    )

    assert ret == (sentinel.cube, cube_coord)


def test_lon_too_high_to_fix(generic_fix):
    """Test ``GenericFix``."""
    cube_coord = AuxCoord([750.0, 0.0], standard_name="longitude", units="rad")

    ret = generic_fix._fix_longitude_0_360(
        sentinel.cube,
        sentinel.cmor_coord,
        cube_coord,
    )

    assert ret == (sentinel.cube, cube_coord)


def test_fix_direction_2d_coord(generic_fix):
    """Test ``GenericFix``."""
    cube_coord = AuxCoord([[0]], standard_name="latitude", units="rad")

    ret = generic_fix._fix_coord_direction(
        sentinel.cube,
        sentinel.cmor_coord,
        cube_coord,
    )

    assert ret == (sentinel.cube, cube_coord)


def test_fix_direction_string_coord(generic_fix):
    """Test ``GenericFix``."""
    cube_coord = AuxCoord(["a"], standard_name="latitude", units="rad")

    ret = generic_fix._fix_coord_direction(
        sentinel.cube,
        sentinel.cmor_coord,
        cube_coord,
    )

    assert ret == (sentinel.cube, cube_coord)


def test_fix_direction_no_stored_direction(generic_fix, mocker):
    """Test ``GenericFix``."""
    cube = Cube(0)
    cube_coord = AuxCoord([0, 1], standard_name="latitude", units="rad")
    cmor_coord = mocker.Mock(stored_direction="")

    ret = generic_fix._fix_coord_direction(cube, cmor_coord, cube_coord)

    assert ret == (cube, cube_coord)


def test_fix_metadata_not_fail_with_empty_cube(generic_fix):
    """Generic fixes should not fail with empty cubes."""
    fixed_cubes = generic_fix.fix_metadata([Cube(0)])

    assert isinstance(fixed_cubes, CubeList)
    assert len(fixed_cubes) == 1
    assert fixed_cubes[0] == Cube(
        0,
        standard_name="air_temperature",
        long_name="Air Temperature",
    )


@pytest.mark.parametrize(
    "extra_facets",
    [{}, {"project": "P", "dataset": "D"}],
)
def test_fix_metadata_multiple_cubes_fail(extra_facets):
    """Generic fixes should fail when multiple invalid cubes are given."""
    vardef = get_var_info("CMIP6", "Amon", "ta")
    fix = GenericFix(vardef, extra_facets=extra_facets)
    with pytest.raises(ValueError):
        fix.fix_metadata([Cube(0), Cube(0)])


def test_fix_metadata_no_extra_facets():
    """Generic fixes should not fail when no extra facets are given."""
    vardef = get_var_info("CMIP6", "Amon", "ta")
    fix = GenericFix(vardef)
    fixed_cubes = fix.fix_metadata([Cube(0)])

    assert isinstance(fixed_cubes, CubeList)
    assert len(fixed_cubes) == 1
    assert fixed_cubes[0] == Cube(
        0,
        standard_name="air_temperature",
        long_name="Air Temperature",
    )


def test_fix_data_not_fail_with_empty_cube(generic_fix):
    """Generic fixes should not fail with empty cubes."""
    fixed_cube = generic_fix.fix_data(Cube(0))

    assert isinstance(fixed_cube, Cube)
    assert fixed_cube == Cube(0)


def test_fix_data_no_extra_facets():
    """Generic fixes should not fail when no extra facets are given."""
    vardef = get_var_info("CMIP6", "Amon", "ta")
    fix = GenericFix(vardef)
    fixed_cube = fix.fix_data(Cube(0))

    assert isinstance(fixed_cube, Cube)
    assert fixed_cube == Cube(0)


def test_fix_metadata_coord_long_names() -> None:
    """Test that coordinate long names are fixed."""
    vardef = get_var_info("CMIP6", "Amon", "ta")
    assert vardef is not None
    fix = GenericFix(vardef)
    coord_specs = [
        ("time", "time", "days since 2000-01-01"),
        ("air_pressure", "plev", "Pa"),
        ("latitude", "lat", "degrees_north"),
        ("longitude", "lon", "degrees_east"),
    ]
    coords = [
        (
            DimCoord(
                [1.0],
                standard_name=standard_name,
                long_name="wrong",
                var_name=var_name,
                units=units,
            ),
            i,
        )
        for i, (standard_name, var_name, units) in enumerate(coord_specs)
    ]
    cube = Cube(
        np.zeros((1, 1, 1, 1)),
        var_name="ta",
        units="K",
        dim_coords_and_dims=coords,
    )

    fixed_cube = fix.fix_metadata([cube])[0]

    assert fixed_cube.coord("time").long_name == "time"
    assert fixed_cube.coord("air_pressure").long_name == "Pressure"
    assert fixed_cube.coord("latitude").long_name == "Latitude"
    assert fixed_cube.coord("longitude").long_name == "Longitude"


@pytest.mark.parametrize(
    ("standard_name", "table_long_name", "expected"),
    [
        ("air_pressure", "pressure", "Pressure"),
        ("altitude", "altitude", "Altitude"),
        ("latitude", "latitude", "Latitude"),
        ("longitude", "longitude", "Longitude"),
        ("height", "height", "height"),
        ("height", "", ""),
    ],
)
def test_fix_coord_long_name(
    generic_fix: GenericFix,
    mocker: MockerFixture,
    standard_name: str,
    table_long_name: str,
    expected: str,
) -> None:
    """Test ``GenericFix._fix_coord_long_name``."""
    cmor_coord = mocker.Mock(
        standard_name=standard_name,
        long_name=table_long_name,
    )
    cube_coord = AuxCoord([0.0], long_name="original")

    generic_fix._fix_coord_long_name(cmor_coord, cube_coord)

    assert cube_coord.long_name == expected


def _make_2d_latlon_cube(with_bounds: bool = False) -> Cube:
    """Build a cube with a 2D lat/lon pair, optionally with bounds."""
    bounds = np.zeros((2, 2, 4)) if with_bounds else None
    lat = AuxCoord(
        np.array([[50.0, 51.0], [49.0, 50.0]]),
        standard_name="latitude",
        var_name="lat",
        units="degrees_north",
        bounds=bounds,
    )
    lon = AuxCoord(
        np.array([[5.0, 6.0], [5.2, 6.2]]),
        standard_name="longitude",
        var_name="lon",
        units="degrees_east",
        bounds=bounds,
    )
    return Cube(
        np.ones((2, 2)),
        var_name="ta",
        aux_coords_and_dims=[(lat, (0, 1)), (lon, (0, 1))],
    )


def test_fix_coord_bounds_2d(generic_fix: GenericFix) -> None:
    """Guess bounds for a 2D latitude/longitude pair."""
    cube = _make_2d_latlon_cube()
    cmor_coord = generic_fix.vardef.coordinates["latitude"]

    generic_fix._fix_coord_bounds(
        cube,
        cmor_coord,
        cube.coord("latitude"),
    )

    assert cube.coord("latitude").bounds.shape == (2, 2, 4)
    assert cube.coord("longitude").bounds.shape == (2, 2, 4)


def test_fix_coord_bounds_2d_existing_bounds(generic_fix: GenericFix) -> None:
    """Do not overwrite existing 2D bounds."""
    cube = _make_2d_latlon_cube(with_bounds=True)
    cmor_coord = generic_fix.vardef.coordinates["latitude"]
    original = cube.coord("latitude").bounds.copy()

    generic_fix._fix_coord_bounds(
        cube,
        cmor_coord,
        cube.coord("latitude"),
    )

    np.testing.assert_array_equal(cube.coord("latitude").bounds, original)
