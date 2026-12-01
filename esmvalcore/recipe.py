"""Work with recipes.

Validation
----------
Recipes are checked against a `JSON Schema <https://json-schema.org>`__ that
describes their structure.
The same schema can be used by editors to check recipes while writing them.

For example, to find the problems in a recipe, with their line numbers:

>>> from esmvalcore.recipe import validate_recipe
>>> text = '''
... documentation:
...   title: Near-surface air temperature
...   description: Plot near-surface air temperature on a 1x1 degree grid.
...   authors: [andela_bouwe]
... preprocessors:
...   regrid_to_1x1:
...     regrid:
...       target_grid: 1x1
...       scheme: linear
... diagnostics:
...   air_temperature:
...     variables:
...       tas:
...         preprocessor: regird_to_1x1
...     scripts: null
... '''
>>> for issue in validate_recipe(text):
...     print(issue)
line 15: diagnostics > air_temperature > variables > tas > preprocessor: unknown value 'regird_to_1x1'. Not defined in the `preprocessors` section. Did you mean 'regrid_to_1x1'?
"""

from esmvalcore._recipe.json_schema import generate_recipe_schema
from esmvalcore._recipe.validate import RecipeIssue, validate_recipe

__all__ = [
    "RecipeIssue",
    "generate_recipe_schema",
    "validate_recipe",
]
