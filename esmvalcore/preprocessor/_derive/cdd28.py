"""Derivation of variable `cdd28`."""

from ._cdd_base import DerivedVariableBaseCDD


class DerivedVariable(DerivedVariableBaseCDD):
    """Derivation of cooling degree days with a base of 28 degC."""

    BASE_TEMPERATURE = 28.0
