"""Test derivation of `chlora`."""

import pytest

from esmvalcore.preprocessor._derive import chlora
from esmvalcore.typing import Facets


@pytest.mark.parametrize(
    ("project", "out"),
    [
        (
            "OBS",
            [
                {"short_name": "chldiatos"},
                {"short_name": "chlmiscos"},
            ],
        ),
        (
            "CMIP5",
            [
                {"short_name": "chldiatos"},
                {"short_name": "chlmiscos"},
            ],
        ),
        (
            "CMIP6",
            [
                {"short_name": "chldiatos"},
                {"short_name": "chlmiscos"},
            ],
        ),
        (
            "CMIP7",
            [
                {
                    "short_name": "chldiat",
                    "branding_suffix": "tavg-ols-hxy-seamsftm",
                    "mip": "ocnBgchem",
                },
                {
                    "short_name": "chlmisc",
                    "branding_suffix": "tavg-ols-hxy-sea",
                    "mip": "ocnBgchem",
                },
            ],
        ),
    ],
)
def test_required(project: str, out: list[Facets]) -> None:
    """Test function ``required``."""
    derived_var = chlora.DerivedVariable()
    output = derived_var.required({"project": project})
    assert output == out
