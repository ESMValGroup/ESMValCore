"""Derivation of variable `cdd30`."""

from ._cdd_base import DerivedVariableBaseCDD


class DerivedVariable(DerivedVariableBaseCDD):
    """Derivation of cooling degree days with a base of 30 degC."""

    BASE_TEMPERATURE = 30.0
