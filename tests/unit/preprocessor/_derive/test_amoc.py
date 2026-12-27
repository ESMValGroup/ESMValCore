"""Test derivation of `amoc`."""

import iris
import iris.fileformats
import numpy as np
import pytest

from esmvalcore.preprocessor._derive import amoc

from .test_shared import get_cube


@pytest.fixture
def cubes():
    # standard names
    msftmyz_name = "ocean_meridional_overturning_mass_streamfunction"
    msftyz_name = "ocean_y_overturning_mass_streamfunction"

    msftmyz_cube = get_cube(
        [[[[100.0]], [[100.0]], [[100.0]]]],
        air_pressure_coord=False,
        depth_coord=True,
        standard_name=msftmyz_name,
    )
    msftyz_cube = get_cube(
        [[[[100.0]], [[100.0]], [[100.0]]]],
        air_pressure_coord=False,
        depth_coord=True,
        standard_name=msftyz_name,
    )
    rando_cube = get_cube(
        [[[[100.0]], [[100.0]], [[100.0]]]],
        air_pressure_coord=False,
        depth_coord=True,
        standard_name="air_temperature",
    )
    msftmyz_cube.coord("latitude").points = np.array([26.0])
    msftyz_cube.coord("latitude").points = np.array([26.0])
    msftyz_cube.coord("latitude").standard_name = "grid_latitude"

    return (
        iris.cube.CubeList([msftmyz_cube]),
        iris.cube.CubeList([msftyz_cube]),
        iris.cube.CubeList([rando_cube]),
    )


def test_amoc_preamble(cubes):
    derived_var = amoc.DerivedVariable()

    assert derived_var.required({"project": "CMIP5"}) == [
        {"short_name": "msftmyz", "mip": "Omon"},
    ]
    assert derived_var.required({"project": "CMIP6"}) == [
        {"short_name": "msftmz", "mip": "Omon", "optional": True},
        {"short_name": "msftyz", "mip": "Omon", "optional": True},
    ]
    assert derived_var.required({"project": "CMIP7"}) == [
        {
            "short_name": "msftm",
            "branding_suffix": "tavg-ol-hyb-sea",
            "mip": "ocean",
            "frequency": "mon",
        },
        {
            "short_name": "msfty",
            "branding_suffix": "tavg-ol-ht-sea",
            "mip": "ocean",
            "frequency": "mon",
        },
    ]
    assert derived_var.required({"project": "ICON"}) == [
        {"short_name": "msftmz", "mip": "Omon"},
    ]

    # if project s neither CMIP5 nor CMIP6
    with pytest.raises(ValueError, match="Project CMIPX can not be used"):
        derived_var.required({"project": "CMIPX"})

    cmip5_cubes = cubes[0]
    cmip6_cubes = cubes[1]
    rando_cubes = cubes[2]

    # other amoc-specific exceptions returned
    with pytest.raises(
        ValueError,
        match="doesn't contain atlantic_arctic_ocean",
    ):
        derived_var.calculate(cmip5_cubes)
    with pytest.raises(
        ValueError,
        match="doesn't contain atlantic_arctic_ocean",
    ):
        derived_var.calculate(cmip6_cubes)
    with pytest.raises(iris.exceptions.ConstraintMismatchError):
        derived_var.calculate(rando_cubes)


def build_ocean_cube(std_name):
    """Test the actual calculation of the amoc."""
    # assemble a decent cube this time
    coord_sys = iris.coord_systems.GeogCS(iris.fileformats.pp.EARTH_RADIUS)
    data = np.ones((5, 180, 360, 3), dtype=np.float32)
    lons = iris.coords.DimCoord(
        range(360),
        standard_name="longitude",
        bounds=None,
        units="degrees_east",
        coord_system=coord_sys,
    )
    lats = iris.coords.DimCoord(
        range(-90, 90),
        standard_name="latitude",
        bounds=None,
        units="degrees_north",
        coord_system=coord_sys,
    )
    depth = iris.coords.DimCoord(
        [i * 100.0 for i in range(2, 7)],
        standard_name="depth",
        long_name="depth",
        bounds=None,
    )
    basin = iris.coords.AuxCoord(
        ["atlantic_arctic_ocean", "indian_pacific_ocean", "global_ocean"],
        standard_name="region",
        long_name="atlantic_arctic_ocean",
        bounds=None,
    )
    coords_spec = [(depth, 0), (lats, 1), (lons, 2)]

    cube = iris.cube.Cube(
        data,
        dim_coords_and_dims=coords_spec,
        standard_name=std_name,
    )
    cube.add_aux_coord(
        basin,
        data_dims=[
            3,
        ],
    )

    return cube


def test_amoc_derivation():
    """Test the actual computation for amoc."""
    msftmyz_name = "ocean_meridional_overturning_mass_streamfunction"
    msftyz_name = "ocean_y_overturning_mass_streamfunction"

    derived_var = amoc.DerivedVariable()

    cmip5_cube = build_ocean_cube(msftmyz_name)
    cmip6_cube = build_ocean_cube(msftyz_name)

    cmip6_cube.coord("latitude").standard_name = "grid_latitude"

    cmip5_cubes = iris.cube.CubeList([cmip5_cube])
    cmip6_cubes = iris.cube.CubeList([cmip6_cube])

    der = derived_var.calculate(cmip6_cubes)
    assert der.coord("depth").points[0] == 550.0
    assert der.coord("grid_latitude").points[0] == 26

    der = derived_var.calculate(cmip5_cubes)
    assert der.coord("depth").points[0] == 550.0
    assert der.coord("latitude").points[0] == 26
