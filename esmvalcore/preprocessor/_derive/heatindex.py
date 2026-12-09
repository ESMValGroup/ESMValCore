"""Shared implementation for heatindex days."""

import logging

import dask.array as da
import iris
from iris import NameConstraint

from ._baseclass import DerivedVariableBase

logger = logging.getLogger(__name__)


class DerivedVariable(DerivedVariableBase):
    """Derivation of variable 'heatindex'."""

    @staticmethod
    def required(project):
        """Declare the variables needed for derivation."""
        if project == "CMIP7":
            return [
                {
                    "short_name": "tas",
                    "branding_suffix": "tavg-h2m-hxy-u",
                    "mip": "atmos",
                    "frequency": "day",
                },
                {
                    "short_name": "tdps",
                    "branding_suffix": "tavg-h2m-hxy-u",
                    "mip": "atmos",
                    "frequency": "day",
                },
            ]

        return [
            {"short_name": "tas", "mip": "day"},
            {"short_name": "tdps", "mip": "Eday"},
        ]

    @staticmethod
    def calculate(cubes):
        """Compute heatindex days."""
        tas_c = cubes.extract_cube(
            NameConstraint(var_name="tas"),
        )
        tdps_c = cubes.extract_cube(
            NameConstraint(var_name="tdps"),
        )

        tas_c.convert_units("degC")
        tdps_c.convert_units("degC")

        # Relative humidity (rh) is calculated from the average temperature
        # and average dew point temperature to be consistent among all datasets
        # (models and reanalyses).

        # The formula for rh is taken from Buck, A.L., New Equations for
        # Computing Vapor Pressure and Enhancement Factor, J. Appl. Meteor. Climatol.,
        # 20, 1527-1532, doi: 10.1175/1520-0450(1981)020<1527:NEFCVP>2.0.CO;2, 1981.

        # tas and tdps in degC (not in K!)

        c1a = 17.052
        c2a = 240.97

        rh_c = tdps_c
        rh_c.data = (
            da.exp(c1a * tdps_c.core_data() / (c2a + tdps_c.core_data()))
            / da.exp(c1a * tas_c.core_data() / (c2a + tas_c.core_data()))
            * 100.0
        )

        # convert temperature to degrees Fahrenheit
        tas_c.convert_units("degF")

        heatindex_c = tas_c

        c0 = -42.379
        c1 = 2.04901523
        c2 = 10.14333127
        c3 = -0.22475541
        c4 = -6.83783e-3
        c5 = -5.481717e-2
        c6 = 1.22874e-3
        c7 = 8.5282e-4
        c8 = -1.99e-6

        heatindex_c.data = (
            c0
            + c1 * tas_c.core_data()
            + c2 * rh_c.core_data()
            + c3 * tas_c.core_data() * rh_c.core_data()
            + c4 * tas_c.core_data() * tas_c.core_data()
            + c5 * rh_c.core_data() * rh_c.core_data()
            + c6 * tas_c.core_data() * tas_c.core_data() * rh_c.core_data()
            + c7 * tas_c.core_data() * rh_c.core_data() * rh_c.core_data()
            + c8
            * tas_c.core_data()
            * tas_c.core_data()
            * rh_c.core_data()
            * rh_c.core_data()
        )

        # heatindex is only defined for T > 80 degF and RH > 40%
        heatindex_c.data = da.where(
            (tas_c.core_data() > 80.0) & (rh_c.core_data() > 40.0),
            heatindex_c.data,
            0.0,
        )

        iris.save(
            [rh_c, tas_c, heatindex_c],
            "/work/bd0854/b380103/esmvaltool_output/debug.nc",
        )

        # convert back to degC
        heatindex_c.convert_units("degC")

        # aggregate daily values into monthly sums
        iris.coord_categorisation.add_year(
            heatindex_c,
            "time",
            name="year",
        )
        iris.coord_categorisation.add_month(
            heatindex_c,
            "time",
            name="month",
        )
        monthly_hi = heatindex_c.aggregated_by(
            ["year", "month"],
            iris.analysis.SUM,
        )

        # Clean up
        monthly_hi.remove_coord("month")
        monthly_hi.remove_coord("year")
        monthly_hi.units = "degC day"
        monthly_hi.standard_name = None
        monthly_hi.long_name = "monthly heatindex Days "

        return monthly_hi
