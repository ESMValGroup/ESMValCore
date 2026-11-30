"""Work with recipes.

Validation
----------
Recipes are checked against a `JSON Schema <https://json-schema.org>`__ that
describes their structure.
The same schema can be used by editors to check recipes while writing them.

For example, to find the problems in a recipe:

>>> from esmvalcore.recipe import validate_recipe
>>> text = '''
... documentation:
...   title: Example
...   description: Example recipe.
...   authors: [andela_bouwe]
... diagnostics:
...   example:
...     variables:
...       tas:
...         preprocessor: pp
...     scripts: null
... preprocessors:
...   p: {}
... '''
>>> for issue in validate_recipe(text):
...     print(issue)
diagnostics > example > variables > tas > preprocessor: unknown value 'pp'. Not defined in the `preprocessors` section. Did you mean 'p'?
"""

from esmvalcore._recipe.json_schema import generate_recipe_schema
from esmvalcore._recipe.validate import RecipeIssue, validate_recipe

__all__ = [
    "RecipeIssue",
    "generate_recipe_schema",
    "validate_recipe",
]
