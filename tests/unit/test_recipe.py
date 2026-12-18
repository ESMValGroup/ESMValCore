"""Tests for :mod:`esmvalcore.recipe`."""

import doctest

import esmvalcore.recipe


def test_example() -> None:
    """Test the example in the module docstring."""
    results = doctest.testmod(esmvalcore.recipe)
    assert results.attempted > 0
    assert results.failed == 0
