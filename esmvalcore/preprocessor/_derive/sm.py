"""Derivation of variable `sm`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cf_units
import numpy as np
from iris import NameConstraint
from iris.exceptions import ConstraintMismatchError

from ._baseclass import DerivedVariableBase

if TYPE_CHECKING:
    from esmvalcore.typing import Facets


class DerivedVariable(DerivedVariableBase):
    """Derivation of variable `sm`."""

    @staticmethod
    def required(facets: Facets) -> list[Facets]:
        """Declare the variables needed for derivation."""
        if facets["project"] == "CMIP7":
            return [
                {
                    "short_name": "mrsol",
                    "branding_suffix": "tavg-sl-hxy-lnd",
                    "mip": "land",
                },
            ]
        return [{"short_name": "mrsos"}]

    @staticmethod
    def calculate(cubes):
        """Compute soil moisture.

        Note
        ----
        Convert moisture content of soil layer (kg/m2) into volumetric soil
        moisture (m3/m3), assuming density of water 998.2 kg/m2 (at temperature
        20 deg C).

        """
        try:  # CMIP5, CMIP6
            mrsos_cube = cubes.extract_cube(
                NameConstraint(var_name="mrsos"),
            )
        except ConstraintMismatchError:
            try:  # CMIP7
                mrsos_cube = cubes.extract_cube(
                    NameConstraint(var_name="mrsol"),
                )
            except ConstraintMismatchError as exc:
                msg = (
                    "Derivation of variable sm failed due to missing "
                    "soil moisture (mrsos (CMIP5/CMIP6) or mrsol (CMIP7))."
                )
                raise ValueError(msg) from exc

        depth = mrsos_cube.coord("depth").core_bounds().astype(np.float64)
        layer_thickness = depth[..., 1] - depth[..., 0]

        sm_cube = mrsos_cube / layer_thickness / 998.2
        sm_cube.units = cf_units.Unit("m3 m^-3")

        return sm_cube
