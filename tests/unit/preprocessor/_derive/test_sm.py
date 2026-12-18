from __future__ import annotations

from typing import TYPE_CHECKING

import dask.array as da
import iris.coords
import iris.cube
import numpy as np
import pytest

from esmvalcore.preprocessor._derive.sm import DerivedVariable
from tests import assert_array_equal

if TYPE_CHECKING:
    from esmvalcore.typing import Facets


@pytest.mark.parametrize(
    ("project", "out"),
    [
        ("OBS", [{"short_name": "mrsos"}]),
        ("CMIP5", [{"short_name": "mrsos"}]),
        ("CMIP6", [{"short_name": "mrsos"}]),
        (
            "CMIP7",
            [
                {
                    "short_name": "mrsol",
                    "branding_suffix": "tavg-sl-hxy-lnd",
                    "mip": "land",
                },
            ],
        ),
    ],
)
def test_required(project: str, out: list[Facets]) -> None:
    """Test function ``required``."""
    derived_var = DerivedVariable()
    output = derived_var.required({"project": project})
    assert output == out


@pytest.mark.parametrize("var_name", ["mrsos", "mrsol"])
def test_calculate(var_name: str) -> None:
    points = da.arange(0, 4, 2).astype(np.float32)
    bounds = da.asarray([[-1.0, 1.0], [1.0, 3]])

    depth = iris.coords.AuxCoord(
        points,
        bounds=bounds,
        standard_name="depth",
    )
    cube = iris.cube.Cube(
        da.asarray([0, 998.2]),
        var_name=var_name,
        aux_coords_and_dims=[
            (depth, 0),
        ],
    )

    result = DerivedVariable.calculate(iris.cube.CubeList([cube]))
    assert result.has_lazy_data()
    assert result.coord("depth").has_lazy_points()
    assert result.coord("depth").has_lazy_bounds()
    assert_array_equal(result.data, np.array([0, 0.5]))


def test_calculate_fail() -> None:
    cube = iris.cube.Cube(0.0, var_name="invalid")
    msg = r"Derivation of variable 'sm' failed"
    with pytest.raises(ValueError, match=msg):
        DerivedVariable.calculate(iris.cube.CubeList([cube]))
