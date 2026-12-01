"""Example recipes for the tests of recipe validation."""

from pathlib import Path


def get_test_recipe(name: str) -> str:
    """Get the text of the example recipe ``recipe_<name>.yml``."""
    path = Path(__file__).parent / f"recipe_{name}.yml"
    return path.read_text(encoding="utf-8")
