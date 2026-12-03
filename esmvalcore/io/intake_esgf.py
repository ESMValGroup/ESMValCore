"""Access data using `intake-esgf <https://intake-esgf.readthedocs.io>`_.

.. note::

    It is highly recommended that you take a moment to
    :doc:`configure intake-esgf <intake_esgf:configure>` before using it
    with ESMValCore. Make sure to set ``local_cache`` to a path where
    it can store downloaded files and if (some) ESGF data is already
    available on your system, point ``esg_dataroot`` to it. If you are
    missing certain search results, you may want to choose a different
    index node for searching the ESGF.

Run the command ``esmvaltool config copy data-intake-esgf.yml`` to update
your :ref:`configuration <config-data-sources>` to use this module. This will
create a file with the following content in your configuration directory:

.. literalinclude:: ../configurations/data-intake-esgf.yml
   :language: yaml
   :caption: Contents of ``data-intake-esgf.yml``

"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import intake_esgf
import intake_esgf.exceptions
import isodate

from esmvalcore.dataset import _isglob, _ismatch
from esmvalcore.io.local import (
    _dates_to_timerange,
    _get_start_end_date_from_filename,
    _parse_period,
)
from esmvalcore.io.protocol import DataElement, DataSource
from esmvalcore.iris_helpers import dataset_to_iris

if TYPE_CHECKING:
    import iris.cube
    import pandas as pd

    from esmvalcore.typing import Facets, FacetValue


__all__ = [
    "IntakeESGFDataSource",
    "IntakeESGFDataset",
]

logger = logging.getLogger(__name__)


@dataclass
class IntakeESGFDataset(DataElement):
    """A dataset that can be used to load data found using intake-esgf_."""

    name: str
    """A unique name identifying the data."""

    facets: Facets = field(repr=False)
    """Facets are key-value pairs that were used to find this data."""

    catalog: intake_esgf.ESGFCatalog = field(repr=False)
    """The intake-esgf catalog describing this data."""

    _attributes: dict[str, Any] | None = field(
        init=False,
        repr=False,
        default=None,
    )

    def __hash__(self) -> int:
        """Return a number uniquely representing the data element."""
        return hash((self.name, self.facets.get("version")))

    def prepare(self) -> None:
        """Prepare the data for access."""
        try:
            self.catalog.to_path_dict(minimal_keys=False, quiet=True)
        except intake_esgf.exceptions.DatasetLoadError:
            logger.error(
                "Failed to download dataset '%s' from the ESGF. Error messages:\n%s",
                self.name,
                self.catalog.session_log(),
            )
            raise

    @property
    def attributes(self) -> dict[str, Any]:
        """Attributes are key-value pairs describing the data."""
        if self._attributes is None:
            msg = (
                "Attributes have not been read yet. Call the `to_iris` method "
                "first to read the attributes from the file."
            )
            raise ValueError(msg)
        return self._attributes

    @attributes.setter
    def attributes(self, value: dict[str, Any]) -> None:
        self._attributes = value

    def to_iris(self) -> iris.cube.CubeList:
        """Load the data as Iris cubes.

        Cubes that iris loads for the reference surface of a derived
        coordinate (e.g., surface air pressure for hybrid pressure
        coordinates) are not returned, because they duplicate the auxiliary
        coordinate of the cube that uses them.

        Returns
        -------
        :
            The loaded data.
        """
        files = self.catalog.to_path_dict(
            minimal_keys=False,
            quiet=True,
        )[self.name]
        dataset = self.catalog.to_dataset_dict(
            minimal_keys=False,
            add_measures=False,
            quiet=True,
        )[self.name]
        # Store the local paths in the attributes for easier debugging.
        dataset.attrs["source_file"] = ", ".join(str(f) for f in files)
        # Cache the attributes.
        self.attributes = copy.deepcopy(dataset.attrs)
        return dataset_to_iris(dataset)


@dataclass
class IntakeESGFDataSource(DataSource):
    """Data source that can be used to find data using intake-esgf."""

    name: str
    """A name identifying the data source."""

    project: str
    """The project that the data source provides data for."""

    priority: int
    """The priority of the data source. Lower values have priority."""

    facets: dict[str, str]
    """Mapping between the ESMValCore and ESGF facet names."""

    values: dict[str, dict[str, str]] = field(default_factory=dict)
    """Mapping between the ESMValCore and ESGF facet values."""

    debug_info: str = field(init=False, repr=False, default="")
    """A string containing debug information when no data is found."""

    catalog: intake_esgf.ESGFCatalog = field(
        init=False,
        repr=False,
        default_factory=intake_esgf.ESGFCatalog,
    )
    """The intake-esgf catalog used to find data."""

    def __post_init__(self):
        self.catalog.project = intake_esgf.projects.projects[
            self.project.lower()
        ]

    @property
    def searchable_facets(self) -> frozenset[str]:
        """Facets that can be used to search for data.

        These are the facets in :attr:`facets`.
        """
        return frozenset(self.facets)

    def find_data(self, **facets: FacetValue) -> list[IntakeESGFDataset]:
        """Find data.

        Parameters
        ----------
        **facets :
            Find data matching these facets.

        Returns
        -------
        :
            A list of data elements that have been found.
        """
        # Select searchable facets and normalize so all values are `list[str]`.
        normalized_facets = {
            facet: [str(values)]
            if isinstance(values, str | int | float)
            else values
            for facet, values in facets.items()
            if facet in self.facets
        }
        # Filter out glob patterns as these are not supported by intake-esgf.
        non_glob_facets = {
            facet: values
            for facet, values in normalized_facets.items()
            if not any(_isglob(v) for v in values)
        }
        # Translate "our" facets to ESGF facets and "our" values to ESGF values.
        query = {
            their_facet: [
                self.values.get(our_facet, {}).get(v, v)
                for v in non_glob_facets[our_facet]
            ]
            for our_facet, their_facet in self.facets.items()
            if our_facet in non_glob_facets
        }
        if (
            "timerange" in facets and not _isglob(facets["timerange"])  # type: ignore[operator]
        ):
            start, end = _parse_period(facets["timerange"])
            query["file_start"] = isodate.date_isoformat(
                isodate.parse_date(start.split("T")[0]),
            )
            query["file_end"] = isodate.date_isoformat(
                isodate.parse_date(end.split("T")[0]),
            )
        # Search ESGF. The catalog keeps the time range of the previous search
        # if it is not given, so remove it first.
        self.catalog.file_start = self.catalog.file_end = None
        if "project" in query and not isinstance(query["project"], str):
            # Needed because of https://github.com/esgf2-us/intake-esgf/pull/188
            query["project"] = query["project"][0]  # type: ignore[assignment]
        try:
            self.catalog.search(**query, quiet=True)
        except intake_esgf.exceptions.NoSearchResults:
            self.debug_info = (
                "`intake_esgf.ESGFCatalog().search("
                + ", ".join(
                    [
                        f"{k}={v}" if isinstance(v, list) else f"{k}='{v}'"
                        for k, v in query.items()
                    ],
                )
                + ")` did not return any results."
            )
            return []

        # Return a list of datasets, with one IntakeESGFDataset per dataset_id.
        result: list[IntakeESGFDataset] = []

        # These are the keys in the dict[str, xarray.Dataset] returned by
        # `intake_esgf.ESGFCatalog.to_dataset_dict`. Taken from:
        # https://github.com/esgf2-us/intake-esgf/blob/c34124e54078e70ef271709a6d158edb22bcdb96/intake_esgf/catalog.py#L523-L528
        self.catalog.df["key"] = self.catalog.df.apply(
            lambda row: ".".join(
                [row[f] for f in self.catalog.project.master_id_facets()],
            ),
            axis=1,
        )
        timeranges = self._timeranges()
        inverse_values = {
            our_facet: {
                their_value: our_value
                for our_value, their_value in self.values[our_facet].items()
            }
            for our_facet in self.values
        }
        for _, row in self.catalog.df.iterrows():
            dataset_id = row["key"]
            # Subset the catalog to a single dataset. The indices are shared
            # with the catalog of the data source instead of copied, because
            # they remember the search results of all previous searches.
            cat = copy.copy(self.catalog)
            cat.df = self.catalog.df[self.catalog.df.key == dataset_id]
            cat.last_search = copy.deepcopy(self.catalog.last_search)
            # Ensure only the requested variable is included in the dataset.
            # https://github.com/esgf2-us/intake-esgf/blob/18437bff5ee75acaaceef63093101223b4692259/intake_esgf/catalog.py#L544-L552
            if "short_name" in normalized_facets:
                cat.last_search[self.facets["short_name"]] = [
                    self.values.get("short_name", {}).get(v, v)
                    for v in normalized_facets["short_name"]
                ]
            dataset_facets = self._dataset_facets(row, inverse_values)
            if dataset_id in timeranges:
                dataset_facets["timerange"] = [timeranges[dataset_id]]
            # Only return datasets that match the glob patterns.
            if all(
                any(
                    _ismatch(v, p)
                    for v in dataset_facets[f]
                    for p in normalized_facets[f]
                )
                for f in dataset_facets
                if f in normalized_facets
            ):
                dataset = IntakeESGFDataset(
                    name=dataset_id,
                    facets={
                        k: v[0] if len(v) == 1 else v
                        for k, v in dataset_facets.items()
                    },  # type: ignore[arg-type]
                    catalog=cat,
                )
                result.append(dataset)
        return result

    def _dataset_facets(
        self,
        row: pd.Series,
        inverse_values: dict[str, dict[str, str]],
    ) -> dict[str, list[str]]:
        """Retrieve "our" facets associated with a dataset in the catalog."""
        dataset_facets = (
            {"version": [f"v{row['version']}"]} if "version" in row else {}
        )
        for our_facet, esgf_facet in self.facets.items():
            if esgf_facet in row:
                esgf_values = row[esgf_facet]
                if isinstance(esgf_values, str):
                    esgf_values = [esgf_values]
                dataset_facets[our_facet] = [
                    inverse_values.get(our_facet, {}).get(v, v)
                    for v in esgf_values
                ]
        return dataset_facets

    def _timeranges(self) -> dict[str, str]:
        """Get the time range of the files of each dataset in the catalog.

        The time range is read from the file names, like for local files.
        Datasets with files without a time range in the name, e.g. fixed
        fields, have no time range.
        """
        dates: dict[str, list[tuple[str | None, str | None]]] = {}
        # There is no public method that gets the file information without
        # downloading the files.
        for info in self.catalog._get_file_info(quiet=True):  # noqa: SLF001
            try:
                found = _get_start_end_date_from_filename(info["path"])
            except ValueError:
                found = (None, None)
            dates.setdefault(info["key"], []).append(found)
        return {
            key: _dates_to_timerange(
                min(str(start) for start, _ in found),
                max(str(end) for _, end in found),
            )
            for key, found in dates.items()
            if all(start and end for start, end in found)
        }
