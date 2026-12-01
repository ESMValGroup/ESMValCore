"""Derivation of variable `cdd26`."""

from ._cdd_base import DerivedVariableBaseCDD


class DerivedVariable(DerivedVariableBaseCDD):
    """Derivation of cooling degree days with a base of 26 degC."""

    BASE_TEMPERATURE = 26.0
