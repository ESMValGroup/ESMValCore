"""Derivation of variable `cdd24`."""

from ._cdd_base import DerivedVariableBaseCDD


class DerivedVariable(DerivedVariableBaseCDD):
    """Derivation of cooling degree days with a base of 24 degC."""

    BASE_TEMPERATURE = 24.0
