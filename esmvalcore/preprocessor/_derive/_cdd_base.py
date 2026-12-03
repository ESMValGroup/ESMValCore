"""Shared implementation for cooling degree days."""

import logging

import dask.array as da
import iris
from iris import NameConstraint

from ._baseclass import DerivedVariableBase

logger = logging.getLogger(__name__)


class DerivedVariableBaseCDD(DerivedVariableBase):
    """Base class for cooling degree days."""

    BASE_TEMPERATURE = None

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
            ]

        return [
            {"short_name": "tas", "mip": "day"},
        ]

    @classmethod
    def calculate(cls, cubes):
        """Compute cooling degree days."""

        base_temperature = cls.BASE_TEMPERATURE

        if base_temperature is None:
            raise ValueError("BASE_TEMPERATURE must be defined.")

        tas_cube = cubes.extract_cube(
            NameConstraint(var_name="tas")
        )
        tas_cube.convert_units("degC")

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
