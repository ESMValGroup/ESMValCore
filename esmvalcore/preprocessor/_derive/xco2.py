"""Derivation of variable ``xco2``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from iris import Constraint

from ._baseclass import DerivedVariableBase
from ._shared import column_average

if TYPE_CHECKING:
    from esmvalcore.typing import Facets


class DerivedVariable(DerivedVariableBase):
    """Derivation of variable ``xco2``."""

    @staticmethod
    def required(facets: Facets) -> list[Facets]:
        """Declare the variables needed for derivation."""
        if facets["project"] == "CMIP7":
            # For CMIP7, there are only three valid options for the
            # branding_suffix of the 3-dim variables: tavg-p19-hxy-air,
            # tavg-p19-hxy-u and tavg-al-hxy-u. These might differ among the
            # required 3-dim variables :(
            # If branding_suffix was set in recipe and is one of the valid
            # options, use that. If not, use "tavg-p19-hxy-air".
            default_branding_suffix = "tavg-p19-hxy-air"
            branding_suffix = facets.get(
                "branding_suffix",
                default_branding_suffix,
            )
            valid_branding_suffixes = (
                "tavg-p19-hxy-air",
                "tavg-p19-hxy-u",
                "tavg-al-hxy-u",
            )
            if branding_suffix not in valid_branding_suffixes:
                branding_suffix = default_branding_suffix

            # Last element of 19-level suffix "tavg-p19-hxy-xxx" differs for
            # hus and co2/zg
            air_suffix = branding_suffix
            u_suffix = branding_suffix
            if "p19" in branding_suffix:
                air_suffix = "tavg-p19-hxy-air"
                u_suffix = "tavg-p19-hxy-u"

            return [
                {
                    "short_name": "co2",
                    "branding_suffix": air_suffix,
                    "mip": "atmos",
                },
                {
                    "short_name": "hus",
                    "branding_suffix": u_suffix,
                    "mip": "atmos",
                },
                {
                    "short_name": "zg",
                    "branding_suffix": air_suffix,
                    "mip": "atmos",
                },
                {
                    "short_name": "ps",
                    "branding_suffix": "tavg-u-hxy-u",
                    "mip": "atmos",
                },
            ]
        return [
            {"short_name": "co2"},
            {"short_name": "hus"},
            {"short_name": "zg"},
            {"short_name": "ps"},
        ]

    @staticmethod
    def calculate(cubes):
        """Calculate the column-averaged atmospheric CO2 [1e-6]."""
        co2_cube = cubes.extract_cube(
            Constraint(name="mole_fraction_of_carbon_dioxide_in_air"),
        )
        hus_cube = cubes.extract_cube(Constraint(name="specific_humidity"))
        zg_cube = cubes.extract_cube(Constraint(name="geopotential_height"))
        ps_cube = cubes.extract_cube(Constraint(name="surface_air_pressure"))

        # Column-averaged CO2
        xco2_cube = column_average(co2_cube, hus_cube, zg_cube, ps_cube)
        xco2_cube.convert_units("1")

        return xco2_cube
