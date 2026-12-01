"""Derivation of variable `cdd22`."""

from ._cdd_base import DerivedVariableBaseCDD


class DerivedVariable(DerivedVariableBaseCDD):
    """Derivation of cooling degree days with a base of 22 degC."""

    BASE_TEMPERATURE = 22.0
