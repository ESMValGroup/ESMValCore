"""Recipe metadata."""

from __future__ import annotations

import pprint
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from loguru import logger

from esmvalcore._recipe.recipe import Recipe as RecipeEngine
from esmvalcore._recipe.writer import to_yaml
from esmvalcore.config import CFG
from esmvalcore.config._logging import configure_logging
from esmvalcore.experimental.recipe_info import RecipeInfo
from esmvalcore.experimental.recipe_output import RecipeOutput

if TYPE_CHECKING:
    import os

    from esmvalcore.config import Session


class Recipe:
    """API wrapper for the esmvalcore Recipe object.

    This class can be used to inspect and run the recipe.

    Parameters
    ----------
    path : pathlike
        Path to the recipe.
    """

    def __init__(self, path: os.PathLike) -> None:
        self.path = Path(path)
        if not self.path.exists():
            msg = f"Cannot find recipe: `{path}`."
            raise FileNotFoundError(msg)

        self._engine: RecipeEngine | None = None
        self._data: dict | None = None
        self.last_session: Session | None = None
        self.info = RecipeInfo(self.data, filename=self.path.name)

    def __repr__(self) -> str:
        """Return canonical string representation."""
        return f"{self.__class__.__name__}({self.name!r})"

    def __str__(self) -> str:
        """Return string representation."""
        return str(self.info)

    def _repr_html_(self) -> str:
        """Return html representation."""
        return self.render()

    def to_yaml(self, file: os.PathLike | None = None) -> str:
        """Write recipe to a YAML file.

        Parameters
        ----------
        file:
            If provided, the recipe will be written to this file too.

        Returns
        -------
        :
            The YAML representation of the recipe as a string.

        """
        return to_yaml(self.data, file=file)

    def render(self, template=None):
        """Render output as html.

        template : :obj:`Template`
            An instance of :py:class:`jinja2.Template` can be passed to
            customize the output.
        """
        return self.info.render(template=template)

    @property
    def name(self):
        """Return the name of the recipe."""
        return self.info.name

    @property
    def data(self) -> dict:
        """Return dictionary representation of the recipe."""
        if self._data is None:
            with open(self.path, encoding="utf-8") as yaml_file:
                self._data = yaml.safe_load(yaml_file)
        return self._data

    def _load(self, session: Session) -> RecipeEngine:
        """Load the recipe.

        This method loads the recipe into the internal ESMValCore Recipe
        format.

        Parameters
        ----------
        session : :obj:`Session`
            Defines the config parameters and location where the recipe
            output will be stored. If ``None``, a new session will be
            started automatically.

        Returns
        -------
        recipe : :obj:`esmvalcore._recipe.Recipe`
            Return an instance of the Recipe
        """
        logger.info(pprint.pformat(session))

        return RecipeEngine(
            raw_recipe=self.data,
            session=session,
            recipe_file=self.path,
        )

    def run(
        self,
        task: str | None = None,
        session: Session | None = None,
        *,
        enable_logging: bool = True,
    ) -> RecipeOutput:
        """Run the recipe.

        This function loads the recipe into the ESMValCore recipe format
        and runs it.

        Parameters
        ----------
        task
            Specify the name of the diagnostic or preprocessor to run a
            single task.
        session
            Defines the config parameters and location where the recipe
            output will be stored. If ``None``, a new session will be
            started automatically.
        enable_logging
            If ``True``, configure logging for the whole process, so log
            messages are shown in the console and written to the log files
            in the ``run`` directory of the session. After the run, messages
            are still shown in the console. Set this to ``False`` to
            configure logging yourself. No log files are written then.

        Returns
        -------
        :
            Returns output of the recipe as instances of :obj:`OutputItem`
            grouped by diagnostic task.
        """
        if session is None:
            session = CFG.start_session(self.path.stem)

        self.last_session = session

        if task:
            session["diagnostics"] = task

        if enable_logging:
            configure_logging(session.run_dir, session["log_level"])
        try:
            self._engine = self._load(session=session)
            self._engine.run()
        finally:
            if enable_logging:
                # Close the log files, but keep showing messages.
                configure_logging(console_log_level=session["log_level"])

        shutil.copy2(self.path, session.run_dir)

        output = self.get_output()
        output.write_html()

        return output

    def get_output(self) -> RecipeOutput:
        """Get output from recipe.

        Returns
        -------
        output
            Returns output of the recipe as instances of :obj:`OutputFile`
            grouped by diagnostic task.
        """
        if self._engine is None:
            msg = "Run the recipe first using `.run()`."
            raise AttributeError(msg)

        output = self._engine.get_output()
        task_output = output["task_output"]

        return RecipeOutput(
            task_output=task_output,
            session=self.last_session,  # type: ignore[arg-type]
            info=self.info,
        )
