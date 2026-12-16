"""Tests for the fixes of CESM2."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from typing import TYPE_CHECKING

import iris
import iris.cube
import netCDF4
import numpy as np
import pandas as pd
import pytest
from cf_units import Unit

from esmvalcore.cmor._fixes.cmip6.cesm2 import (
    Cl,
    Cli,
    Clw,
    Fgco2,
    Msftmz,
    Omon,
    Pr,
    Sftlf,
    Sftof,
    Siconc,
    Tas,
    Tasmax,
    Tasmin,
    Tos,
)
from esmvalcore.cmor._fixes.common import SiconcFixScalarCoord
from esmvalcore.cmor._fixes.fix import GenericFix
from esmvalcore.cmor.fix import Fix
from esmvalcore.cmor.table import VariableInfo, get_var_info

if TYPE_CHECKING:
    from pathlib import Path


def test_get_cl_fix():
    """Test getting of fix."""
    fix = Fix.get_fixes("CMIP6", "CESM2", "Amon", "cl")
    assert fix == [Cl(None), GenericFix(None)]


AIR_PRESSURE_POINTS = np.array(
    [
        [
            [
                [2.0, 3.0, 4.0, 5.0],
                [6.0, 7.0, 8.0, 9.0],
                [10.0, 11.0, 12.0, 13.0],
            ],
            [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
        ],
    ],
)
AIR_PRESSURE_BOUNDS = np.array(
    [
        [
            [
                [[3.0, 1.5], [5.0, 2.0], [7.0, 2.5], [9.0, 3.0]],
                [[11.0, 3.5], [13.0, 4.0], [15.0, 4.5], [17.0, 5.0]],
                [[19.0, 5.5], [21.0, 6.0], [23.0, 6.5], [25.0, 7.0]],
            ],
            [
                [[1.5, 0.0], [2.0, -1.0], [2.5, -2.0], [3.0, -3.0]],
                [[3.5, -4.0], [4.0, -5.0], [4.5, -6.0], [5.0, -7.0]],
                [[5.5, -8.0], [6.0, -9.0], [6.5, -10.0], [7.0, -11.0]],
            ],
        ],
    ],
)


def test_cl_fix_file(tmp_path: Path, test_data_path: Path) -> None:
    """Test ``fix_file`` for ``cl``."""
    nc_path = test_data_path / "cesm2_cl.nc"
    cubes = iris.load(str(nc_path))

    # Raw cubes
    assert len(cubes) == 5
    var_names = [cube.var_name for cube in cubes]
    assert "cl" in var_names
    assert "a" in var_names
    assert "b" in var_names
    assert "p0" in var_names
    assert "ps" in var_names

    # Raw cl cube
    raw_cube = cubes.extract_cube("cloud_area_fraction_in_atmosphere_layer")
    assert not raw_cube.coords("air_pressure")

    # Apply fix
    vardef = get_var_info("CMIP6", "Amon", "cl")
    assert isinstance(vardef, VariableInfo)
    fix = Cl(vardef)
    fixed_cubes = fix.fix_file(nc_path, tmp_path)
    assert isinstance(fixed_cubes, Sequence)
    assert len(fixed_cubes) == 1
    fixed_cl_cube = fixed_cubes[0]
    assert fixed_cl_cube.var_name == "cl"
    assert (
        fixed_cl_cube.standard_name
        == "cloud_area_fraction_in_atmosphere_layer"
    )
    fixed_air_pressure_coord = fixed_cl_cube.coord("air_pressure")
    assert fixed_air_pressure_coord.points is not None
    assert fixed_air_pressure_coord.bounds is not None
    np.testing.assert_allclose(
        fixed_air_pressure_coord.points,
        AIR_PRESSURE_POINTS,
    )
    np.testing.assert_allclose(
        fixed_air_pressure_coord.bounds,
        AIR_PRESSURE_BOUNDS,
    )


# The bounds in cesm2_cl.nc are stored in reverse order of the levels, these
# reorderings turn them into the other orders found in the CESM2 data.
@pytest.mark.parametrize(
    "reorder",
    [
        pytest.param((slice(None, None, -1), slice(None)), id="correct"),
        pytest.param(
            (slice(None, None, -1), slice(None, None, -1)),
            id="bounds_swapped",
        ),
        pytest.param(
            (slice(None), slice(None, None, -1)),
            id="levels_reversed_and_bounds_swapped",
        ),
    ],
)
def test_cl_fix_file_bounds_order(
    tmp_path: Path,
    test_data_path: Path,
    reorder: tuple[slice, slice],
) -> None:
    """Test ``fix_file`` for ``cl`` with bounds in a different order."""
    nc_path = tmp_path / "cesm2_cl.nc"
    shutil.copy(test_data_path / "cesm2_cl.nc", nc_path)
    with netCDF4.Dataset(nc_path, "a") as dataset:
        for var_name in ("a_bnds", "b_bnds"):
            dataset[var_name][:] = dataset[var_name][reorder]

    vardef = get_var_info("CMIP6", "Amon", "cl")
    assert isinstance(vardef, VariableInfo)
    fixed_cubes = Cl(vardef).fix_file(nc_path, tmp_path)
    assert isinstance(fixed_cubes, Sequence)
    fixed_air_pressure_coord = fixed_cubes[0].coord("air_pressure")
    np.testing.assert_allclose(
        fixed_air_pressure_coord.points,
        AIR_PRESSURE_POINTS,
    )
    np.testing.assert_allclose(
        fixed_air_pressure_coord.bounds,
        AIR_PRESSURE_BOUNDS,
    )


def test_get_cli_fix():
    """Test getting of fix."""
    fix = Fix.get_fixes("CMIP6", "CESM2", "Amon", "cli")
    assert fix == [Cli(None), GenericFix(None)]


def test_cli_fix():
    """Test fix for ``cli``."""
    assert Cli is Cl


def test_get_clw_fix():
    """Test getting of fix."""
    fix = Fix.get_fixes("CMIP6", "CESM2", "Amon", "clw")
    assert fix == [Clw(None), GenericFix(None)]


def test_clw_fix():
    """Test fix for ``clw``."""
    assert Clw is Cl


@pytest.fixture
def tas_cubes():
    """Cubes to test fixes for ``tas``."""
    time_coord = iris.coords.DimCoord(
        [0.0, 1.0, 2.0],
        var_name="time",
        standard_name="time",
        units="days since 1850-01-01 00:00:00",
    )
    lat_coord = iris.coords.DimCoord(
        [0.0, 1.0],
        var_name="lat",
        standard_name="latitude",
        units="degrees",
    )
    lon_coord = iris.coords.DimCoord(
        [0.0, 1.0],
        var_name="lon",
        standard_name="longitude",
        units="degrees",
    )
    coord_specs = [
        (time_coord, 0),
        (lat_coord, 1),
        (lon_coord, 2),
    ]
    ta_cube = iris.cube.Cube(
        np.ones((3, 2, 2)),
        var_name="ta",
        dim_coords_and_dims=coord_specs,
    )
    tas_cube = iris.cube.Cube(
        np.ones((3, 2, 2)),
        var_name="tas",
        dim_coords_and_dims=coord_specs,
    )

    return iris.cube.CubeList([ta_cube, tas_cube])


@pytest.fixture
def tos_cubes():
    """Cubes to test fixes for ``tos``."""
    time_coord = iris.coords.DimCoord(
        [0.0004, 1.09776],
        var_name="time",
        standard_name="time",
        units="days since 1850-01-01 00:00:00",
    )
    lat_coord = iris.coords.DimCoord(
        [0.0, 1.0],
        var_name="lat",
        standard_name="latitude",
        units="degrees",
    )
    lon_coord = iris.coords.DimCoord(
        [0.0, 1.0],
        var_name="lon",
        standard_name="longitude",
        units="degrees",
    )
    coord_specs = [
        (time_coord, 0),
        (lat_coord, 1),
        (lon_coord, 2),
    ]
    tos_cube = iris.cube.Cube(
        np.ones((2, 2, 2)),
        var_name="tos",
        dim_coords_and_dims=coord_specs,
    )
    tos_cube.attributes = {}
    tos_cube.attributes["mipTable"] = "Omon"

    return iris.cube.CubeList([tos_cube])


@pytest.fixture
def thetao_cubes():
    """Cubes to test fixes for ``thetao``."""
    time_coord = iris.coords.DimCoord(
        [0.0004, 1.09776],
        var_name="time",
        standard_name="time",
        units="days since 1850-01-01 00:00:00",
    )
    lat_coord = iris.coords.DimCoord(
        [0.0, 1.0],
        var_name="lat",
        standard_name="latitude",
        units="degrees",
    )
    lon_coord = iris.coords.DimCoord(
        [0.0, 1.0],
        var_name="lon",
        standard_name="longitude",
        units="degrees",
    )
    lev_coord = iris.coords.DimCoord(
        [500.0, 1000.0],
        bounds=[[2.5, 7.5], [7.5, 12.5]],
        var_name="lev",
        standard_name=None,
        units="cm",
        attributes={"positive": "up"},
    )
    coord_specs = [
        (time_coord, 0),
        (lev_coord, 1),
        (lat_coord, 2),
        (lon_coord, 3),
    ]
    thetao_cube = iris.cube.Cube(
        np.ones((2, 2, 2, 2)),
        var_name="thetao",
        dim_coords_and_dims=coord_specs,
    )
    return iris.cube.CubeList([thetao_cube])


def test_get_tas_fix():
    """Test getting of fix."""
    fix = Fix.get_fixes("CMIP6", "CESM2", "Amon", "tas")
    assert fix == [Tas(None), GenericFix(None)]


def test_get_tos_fix():
    """Test getting of fix."""
    fix = Fix.get_fixes("CMIP6", "CESM2", "Omon", "tos")
    assert fix == [Tos(None), Omon(None), GenericFix(None)]


def test_get_thetao_fix():
    """Test getting of fix."""
    fix = Fix.get_fixes("CMIP6", "CESM2", "Omon", "thetao")
    assert fix == [Omon(None), GenericFix(None)]


def test_get_fgco2_fix():
    """Test getting of fix."""
    fix = Fix.get_fixes("CMIP6", "CESM2", "Omon", "fgco2")
    assert fix == [Fgco2(None), Omon(None), GenericFix(None)]


def test_get_siconc_fix():
    """Test getting of fix."""
    fix = Fix.get_fixes("CMIP6", "CESM2", "SImon", "siconc")
    assert fix == [Siconc(None), GenericFix(None)]


def test_tas_fix_metadata(tas_cubes):
    """Test ``fix_metadata`` for ``tas``."""
    for cube in tas_cubes:
        with pytest.raises(iris.exceptions.CoordinateNotFoundError):
            cube.coord("height")
    height_coord = iris.coords.AuxCoord(
        [2.0],
        var_name="height",
        standard_name="height",
        long_name="height",
        units=Unit("m"),
        attributes={"positive": "up"},
    )

    vardef = get_var_info("CMIP6", "Amon", "tas")
    fix = Tas(vardef)
    out_cubes = fix.fix_metadata(tas_cubes)
    assert out_cubes[0] is tas_cubes[0]
    assert out_cubes[1] is tas_cubes[1]
    for cube in out_cubes:
        assert cube.coord("longitude").has_bounds()
        assert cube.coord("latitude").has_bounds()
        if cube.var_name == "tas":
            coord = cube.coord("height")
            assert coord == height_coord
        else:
            with pytest.raises(iris.exceptions.CoordinateNotFoundError):
                cube.coord("height")

    # de-monotonize time points
    for cube in tas_cubes:
        time = cube.coord("time")
        points = np.array(time.points)
        points[-1] = points[0]
        dims = cube.coord_dims(time)
        cube.remove_coord(time)
        time = iris.coords.AuxCoord.from_coord(time)
        cube.add_aux_coord(time.copy(points), dims)

    out_cubes = fix.fix_metadata(tas_cubes)
    for cube in out_cubes:
        assert cube.coord("time").is_monotonic()


def test_tos_fix_metadata(tos_cubes):
    """Test ``fix_metadata`` for ``tos``."""
    vardef = get_var_info("CMIP6", "Omon", "tos")
    fix = Tos(vardef)
    out_cubes = fix.fix_metadata(tos_cubes)
    assert out_cubes is tos_cubes
    for cube in out_cubes:
        np.testing.assert_equal(cube.coord("time").points, [0.0, 1.1])


def test_thetao_fix_metadata(thetao_cubes):
    """Test ``fix_metadata`` for ``thetao``."""
    vardef = get_var_info("CMIP6", "Omon", "thetao")
    fix = Omon(vardef)
    out_cubes = fix.fix_metadata(thetao_cubes)
    assert out_cubes is thetao_cubes
    assert len(out_cubes) == 1
    out_cube = out_cubes[0]

    # Check metadata of depth coordinate
    depth_coord = out_cube.coord("depth")
    assert depth_coord.standard_name == "depth"
    assert depth_coord.var_name == "lev"
    assert depth_coord.long_name == "ocean depth coordinate"
    assert depth_coord.units == "m"
    assert depth_coord.attributes == {"positive": "down"}

    # Check values of depth coordinate
    np.testing.assert_allclose(depth_coord.points, [5.0, 10.0])
    np.testing.assert_allclose(depth_coord.bounds, [[2.5, 7.5], [7.5, 12.5]])


def test_fgco2_fix_metadata():
    """Test ``fix_metadata`` for ``fgco2``."""
    vardef = get_var_info("CMIP6", "Omon", "fgco2")
    cubes = iris.cube.CubeList(
        [
            iris.cube.Cube(0.0, var_name="fgco2"),
        ],
    )
    fix = Fgco2(vardef)
    out_cubes = fix.fix_metadata(cubes)
    assert out_cubes is cubes
    assert len(out_cubes) == 1
    out_cube = out_cubes[0]

    # Check depth coordinate
    depth_coord = out_cube.coord("depth")
    assert depth_coord.standard_name == "depth"
    assert depth_coord.var_name == "depth"
    assert depth_coord.long_name == "depth"
    assert depth_coord.units == "m"
    assert depth_coord.attributes == {"positive": "down"}

    # Check values of depth coordinate
    np.testing.assert_allclose(depth_coord.points, 0.0)
    assert depth_coord.bounds is None


def test_siconc_fix():
    """Test fix for ``siconc``."""
    assert Siconc is SiconcFixScalarCoord


@pytest.fixture
def pr_cubes():
    correct_time_coord = iris.coords.DimCoord(
        points=[1.0, 2.0, 3.0, 4.0, 5.0],
        var_name="time",
        standard_name="time",
        units="days since 1850-01-01",
    )

    lat_coord = iris.coords.DimCoord(
        [0.0],
        var_name="lat",
        standard_name="latitude",
    )

    lon_coord = iris.coords.DimCoord(
        [0.0],
        var_name="lon",
        standard_name="longitude",
    )

    correct_coord_specs = [
        (correct_time_coord, 0),
        (lat_coord, 1),
        (lon_coord, 2),
    ]

    correct_pr_cube = iris.cube.Cube(
        np.ones((5, 1, 1)),
        var_name="pr",
        units="kg m-2 s-1",
        dim_coords_and_dims=correct_coord_specs,
    )

    scalar_cube = iris.cube.Cube(0.0, var_name="ps")

    return iris.cube.CubeList([correct_pr_cube, scalar_cube])


def test_get_pr_fix():
    """Test pr fix."""
    fix = Fix.get_fixes("CMIP6", "CESM2", "day", "pr")
    assert fix == [Pr(None), GenericFix(None)]


def test_pr_fix_metadata(pr_cubes):
    """Test metadata fix."""
    vardef = get_var_info("CMIP6", "day", "pr")
    fix = Pr(vardef)

    out_cubes = fix.fix_metadata(pr_cubes)
    assert out_cubes[0].var_name == "pr"
    coord = out_cubes[0].coord("time")
    assert pd.Series(coord.points).is_monotonic_increasing

    # de-monotonize time points
    for cube in pr_cubes:
        if cube.var_name == "pr":
            time = cube.coord("time")
            points = np.array(time.points)
            points[-1] = points[0]
            dims = cube.coord_dims(time)
            cube.remove_coord(time)
            time = iris.coords.AuxCoord.from_coord(time)
            cube.add_aux_coord(time.copy(points), dims)

    out_cubes = fix.fix_metadata(pr_cubes)
    for cube in out_cubes:
        if cube.var_name == "pr":
            assert cube.coord("time").is_monotonic()


@pytest.fixture
def tasmin_cubes():
    correct_lat_coord = iris.coords.DimCoord(
        [0.0],
        var_name="lat",
        standard_name="latitude",
    )
    wrong_lat_coord = iris.coords.DimCoord(
        [0.0],
        var_name="latitudeCoord",
        standard_name="latitude",
    )
    correct_lon_coord = iris.coords.DimCoord(
        [0.0],
        var_name="lon",
        standard_name="longitude",
    )
    wrong_lon_coord = iris.coords.DimCoord(
        [0.0],
        var_name="longitudeCoord",
        standard_name="longitude",
    )
    correct_cube = iris.cube.Cube(
        [[2.0]],
        var_name="tasmin",
        dim_coords_and_dims=[(correct_lat_coord, 0), (correct_lon_coord, 1)],
    )
    wrong_cube = iris.cube.Cube(
        [[2.0]],
        var_name="ta",
        dim_coords_and_dims=[(wrong_lat_coord, 0), (wrong_lon_coord, 1)],
    )
    scalar_cube = iris.cube.Cube(0.0, var_name="ps")
    return iris.cube.CubeList([correct_cube, wrong_cube, scalar_cube])


@pytest.fixture
def tasmax_cubes():
    correct_lat_coord = iris.coords.DimCoord(
        [0.0],
        var_name="lat",
        standard_name="latitude",
    )
    wrong_lat_coord = iris.coords.DimCoord(
        [0.0],
        var_name="latitudeCoord",
        standard_name="latitude",
    )
    correct_lon_coord = iris.coords.DimCoord(
        [0.0],
        var_name="lon",
        standard_name="longitude",
    )
    wrong_lon_coord = iris.coords.DimCoord(
        [0.0],
        var_name="longitudeCoord",
        standard_name="longitude",
    )
    correct_cube = iris.cube.Cube(
        [[2.0]],
        var_name="tasmax",
        dim_coords_and_dims=[(correct_lat_coord, 0), (correct_lon_coord, 1)],
    )
    wrong_cube = iris.cube.Cube(
        [[2.0]],
        var_name="ta",
        dim_coords_and_dims=[(wrong_lat_coord, 0), (wrong_lon_coord, 1)],
    )
    scalar_cube = iris.cube.Cube(0.0, var_name="ps")
    return iris.cube.CubeList([correct_cube, wrong_cube, scalar_cube])


def test_get_tasmin_fix():
    fix = Fix.get_fixes("CMIP6", "CESM2", "day", "tasmin")
    assert fix == [Tasmin(None), GenericFix(None)]


def test_tasmin_fix_metadata(tasmin_cubes):
    for cube in tasmin_cubes:
        with pytest.raises(iris.exceptions.CoordinateNotFoundError):
            cube.coord("height")
    height_coord = iris.coords.AuxCoord(
        2.0,
        var_name="height",
        standard_name="height",
        long_name="height",
        units=Unit("m"),
        attributes={"positive": "up"},
    )
    vardef = get_var_info("CMIP6", "day", "tasmin")
    fix = Tasmin(vardef)

    out_cubes = fix.fix_metadata(tasmin_cubes)
    assert out_cubes[0].var_name == "tasmin"
    coord = out_cubes[0].coord("height")
    assert coord == height_coord


def test_get_tasmax_fix():
    fix = Fix.get_fixes("CMIP6", "CESM2", "day", "tasmax")
    assert fix == [Tasmax(None), GenericFix(None)]


def test_tasmax_fix_metadata(tasmax_cubes):
    for cube in tasmax_cubes:
        with pytest.raises(iris.exceptions.CoordinateNotFoundError):
            cube.coord("height")
    height_coord = iris.coords.AuxCoord(
        2.0,
        var_name="height",
        standard_name="height",
        long_name="height",
        units=Unit("m"),
        attributes={"positive": "up"},
    )
    vardef = get_var_info("CMIP6", "day", "tasmax")
    fix = Tasmax(vardef)

    out_cubes = fix.fix_metadata(tasmax_cubes)
    assert out_cubes[0].var_name == "tasmax"
    coord = out_cubes[0].coord("height")
    assert coord == height_coord


def test_msftmz_fix():
    fix = Fix.get_fixes("CMIP6", "CESM2", "Omon", "msftmz")
    assert fix == [Msftmz(None), Omon(None), GenericFix(None)]


def test_msftmz_tranform_region_coord():
    dim_coord = iris.coords.DimCoord(
        points=[0, 1, 2],
        standard_name="region",
        var_name="basin",
        long_name="ocean_basin",
        attributes={
            "requested": "atlantic_arctic_ocean=0, indian_pacific_ocean=1, global_ocean=2",
        },
    )
    aux_coord = iris.coords.AuxCoord(
        points=[
            "atlantic_arctic_ocean",
            "indian_pacific_ocean",
            "global_ocean",
        ],
        standard_name="region",
        var_name="basin",
        long_name="ocean basin",
        units="no unit",
    )
    assert Msftmz.transform_region_coord(dim_coord) == aux_coord


@pytest.fixture
def msftmz_cubes():
    """``msftmz`` cube."""
    region_coord = iris.coords.DimCoord(
        points=[0, 1, 2],
        standard_name="region",
        var_name="basin",
        long_name="ocean_basin",
        attributes={
            "requested": "atlantic_arctic_ocean=0, indian_pacific_ocean=1, global_ocean=2",
        },
    )
    cube = iris.cube.Cube(
        np.array([0, 0, 0]),
        var_name="msftmz",
        standard_name="ocean_meridional_overturning_mass_streamfunction",
        units="kg s-1",
        dim_coords_and_dims=[(region_coord, 0)],
    )
    return iris.cube.CubeList([cube])


def test_msftmz_fix_metadata(msftmz_cubes):
    cubes = Msftmz(
        get_var_info("CMIP6", "Omon", "msftmz"),
    ).fix_metadata(msftmz_cubes)

    aux_coord = iris.coords.AuxCoord(
        points=[
            "atlantic_arctic_ocean",
            "indian_pacific_ocean",
            "global_ocean",
        ],
        standard_name="region",
        var_name="basin",
        long_name="ocean basin",
        units="no unit",
    )

    assert cubes[0].coord("region") == aux_coord


@pytest.fixture
def cubes_regular_grid():
    """Cube with regular grid."""
    time_coord = iris.coords.DimCoord(
        [0],
        var_name="time",
        standard_name="time",
        units="days since 1850-01-01",
    )
    lat_coord = iris.coords.DimCoord(
        [0.0, 1.0],
        var_name="clat",
        standard_name="latitude",
        long_name="latitude",
        units="degrees_north",
    )
    lon_coord = iris.coords.DimCoord(
        [-1.0, 1.0],
        var_name="clon",
        standard_name="longitude",
        long_name="longitude",
        units="degrees_east",
    )
    cube = iris.cube.Cube(
        [[[0.0, 1.0], [2.0, 3.0]]],
        var_name="t_2m",
        units="K",
        dim_coords_and_dims=[(time_coord, 0), (lat_coord, 1), (lon_coord, 2)],
    )
    return iris.cube.CubeList([cube])


def check_lfrac_auxcoord(cube, long_name):
    assert cube.coords("area_type")
    typelfrac = cube.coord("area_type")
    assert typelfrac.standard_name == "area_type"
    assert typelfrac.long_name == long_name


def test_get_sftlf_fix():
    """Test getting of fix."""
    fix = Fix.get_fixes("CMIP6", "CESM2", "fx", "sftlf")
    assert fix == [Sftlf(None), GenericFix(None)]


def test_sftlf_fix(cubes_regular_grid):
    """Test fix."""
    cubes = cubes_regular_grid
    cubes[0].var_name = "sftlf"
    vardef = get_var_info("CMIP6", "fx", "sftlf")
    fix = Sftlf(vardef)
    fixed_cubes = fix.fix_metadata(cubes)
    fixed_cube = fixed_cubes[0]
    assert fixed_cube.var_name == "sftlf"
    check_lfrac_auxcoord(fixed_cube, "Land area type")


def test_get_sftof_fix():
    """Test getting of fix."""
    fix = Fix.get_fixes("CMIP6", "CESM2", "fx", "sftof")
    assert fix == [Sftof(None), GenericFix(None)]


def test_sftof_fix(cubes_regular_grid):
    """Test fix."""
    cubes = cubes_regular_grid
    cubes[0].var_name = "sftof"
    vardef = get_var_info("CMIP6", "Ofx", "sftof")
    fix = Sftof(vardef)
    fixed_cubes = fix.fix_metadata(cubes)
    fixed_cube = fixed_cubes[0]
    assert fixed_cube.var_name == "sftof"
    check_lfrac_auxcoord(fixed_cube, "Ocean area type")
