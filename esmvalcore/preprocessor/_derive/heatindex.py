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

        tas_cube = cubes.extract_cube(
            NameConstraint(var_name="tas")
        )
        tdps_cube = cubes.extract_cube(
            NameConstraint(var_name="tdps")
        )

        # Relative humidity (rh) is calcualted from the average temperature
        # and average dew point temperature to be consistent among all datasets
        # (models and reanalyses).

        # The formula for rh is taken from Buck. (s.d.), New Equations for
        # Computing Vapor Pressure and Enhancement Factor.

        # tas and tdps in K

        c1 = 17.052
        c2 = 240.97
        
        
        t_temp = tas_cube.coord('time')
        t_dew = tdps_cube.coord('time')

        print("Temp time:", t_temp)
        print("Dew time: ", t_dew)
        print("Equal?:", t_temp == t_dew)
        
        rh_cube = iris.analysis.maths.exp(c1 * tdps_cube / (c2 + tdps_cube)) / iris.analysis.maths.exp(c1 * tas_cube / (c2 + tas_cube)) * 100.0

        print(rh_cube.points)
        exit()

        # convert temperature to degrees Fahrenheit
        tas_cube.convert_units("degF")

        # Calculate daily CDD: max(0, tas - BASE_TEMPERATURE)
        tas_cube.data = da.where(
            tas_cube.core_data() > base_temperature,
            tas_cube.core_data() - base_temperature,
            0.0,
        )

        # Aggregate daily values into monthly sums
        iris.coord_categorisation.add_year(
            tas_cube, "time", name="year"
        )
        iris.coord_categorisation.add_month(
            tas_cube, "time", name="month"
        )
        monthly_cdd = tas_cube.aggregated_by(
            ["year", "month"], iris.analysis.SUM
        )

        # Clean up
        monthly_cdd.remove_coord("month")
        monthly_cdd.remove_coord("year")
        monthly_cdd.units = "degC day"
        monthly_cdd.standard_name = None
        monthly_cdd.long_name = (
            f"monthly Cooling Degree Days "
            f"(base {base_temperature} degC)"
        )

        return monthly_cdd
