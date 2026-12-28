"""Recipe parser."""

from __future__ import annotations

import fnmatch
import operator
import os
import warnings
from collections import defaultdict
from copy import deepcopy
from functools import partial
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from loguru import logger

import esmvalcore.io.esgf
from esmvalcore import __version__
from esmvalcore._provenance import get_recipe_provenance
from esmvalcore._recipe import check
from esmvalcore._recipe.from_datasets import datasets_to_recipe
from esmvalcore._recipe.to_datasets import (
    _derive_needed,
    _get_input_datasets,
    _representative_datasets,
)
from esmvalcore._recipe.writer import to_yaml
from esmvalcore._task import DiagnosticTask, ResumeTask, TaskSet
from esmvalcore.config._dask import validate_dask_config
from esmvalcore.config._diagnostics import TAGS
from esmvalcore.config._tasksep import TASKSEP
from esmvalcore.dataset import Dataset
from esmvalcore.exceptions import InputFilesNotFound, RecipeError
from esmvalcore.io.local import (
    GRIB_FORMATS,
    _dates_to_timerange,
    _get_multiproduct_filename,
    _parse_period,
    _truncate_dates,
)
from esmvalcore.preprocessor import (
    DEFAULT_ORDER,
    FINAL_STEPS,
    INITIAL_STEPS,
    MULTI_MODEL_FUNCTIONS,
    PreprocessingTask,
    PreprocessorFile,
    _get_preprocessor_filename,
)
from esmvalcore.preprocessor._area import _update_shapefile_path
from esmvalcore.preprocessor._multimodel import _get_stat_identifier
from esmvalcore.preprocessor._regrid import (
    _spec_to_latlonvals,
    get_cmor_levels,
    get_reference_levels,
    is_cordex_domain,
    parse_cell_spec,
)
from esmvalcore.preprocessor._shared import _group_products

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from prov.model import ProvEntity

    from esmvalcore._task import BaseTask
    from esmvalcore.config import Session
    from esmvalcore.io.protocol import DataElement
    from esmvalcore.typing import Facets


Diagnostic = dict[str, Any]

PreprocessorSettings = dict[str, Any]

PreprocessorProfile = dict[str, dict[str, Any]]


DOWNLOAD_FILES: set[DataElement] = set()
"""Use a global variable to keep track of files that need to be downloaded."""

USED_DATASETS: list[Dataset] = []
"""Use a global variable to keep track of datasets that are actually used."""


def read_recipe_file(filename: Path, session: Session) -> Recipe:
    """Read a recipe from file."""
    recipe_text = filename.read_text(encoding="utf-8")
    try:
        # Use CSafeLoader for speed, but fall back to SafeLoader for better
        # error messages if parsing fails or if CSafeLoader is not available.
        raw_recipe = yaml.load(recipe_text, Loader=yaml.CSafeLoader)
    except (yaml.YAMLError, AttributeError):
        raw_recipe = yaml.safe_load(recipe_text)
    check.recipe_with_schema(raw_recipe, path=filename)

    return Recipe(raw_recipe, session, recipe_file=filename)


def _special_name_to_dataset(facets: Facets, special_name: str) -> str:
    """Convert special names to dataset names."""
    if special_name in ("reference_dataset", "alternative_dataset"):
        if special_name not in facets:
            msg = (
                "Preprocessor '{preproc}' uses '{name}', but '{name}' is not "
                "defined for variable '{variable_group}' of diagnostic "
                "'{diagnostic}'.".format(
                    preproc=facets["preprocessor"],
                    name=special_name,
                    variable_group=facets["variable_group"],
                    diagnostic=facets["diagnostic"],
                )
            )
            raise RecipeError(msg)

        if not isinstance(facets[special_name], str):
            msg = (
                f"Preprocessor '{facets['preprocessor']}' uses "
                f"'{special_name}', but '{special_name}' is not a `str` for "
                f"variable '{facets['variable_group']}' of diagnostic "
                f"'{facets['diagnostic']}', got '{facets[special_name]}' "
                f"({type(facets[special_name])})"
            )
            raise RecipeError(msg)
        special_name = str(facets[special_name])

    return special_name


def _update_target_levels(
    dataset: Dataset,
    datasets: Sequence[Dataset],
    settings: PreprocessorSettings,
) -> None:
    """Replace the target levels dataset name with a filename if needed."""
    levels = settings.get("extract_levels", {}).get("levels")
    if not levels:
        return

    levels = _special_name_to_dataset(dataset.facets, levels)

    # If levels is a dataset name, replace it by a dict with a 'dataset' entry
    if any(levels == d.facets["dataset"] for d in datasets):
        settings["extract_levels"]["levels"] = {"dataset": levels}
        levels = settings["extract_levels"]["levels"]

    if not isinstance(levels, dict):
        return

    if "cmor_table" in levels and "coordinate" in levels:
        settings["extract_levels"]["levels"] = get_cmor_levels(
            levels["cmor_table"],
            levels["coordinate"],
        )
    elif "dataset" in levels:
        dataset_name = levels["dataset"]
        if dataset.facets["dataset"] == dataset_name:
            del settings["extract_levels"]
        else:
            target_ds = _select_dataset(dataset_name, datasets)
            representative_ds = _representative_datasets(target_ds)[0]
            check.data_availability(representative_ds)
            settings["extract_levels"]["levels"] = get_reference_levels(
                representative_ds,
            )


def _update_target_grid(
    dataset: Dataset,
    datasets: Sequence[Dataset],
    settings: PreprocessorSettings,
) -> None:
    """Replace the target grid dataset name with a filename if needed."""
    grid = settings.get("regrid", {}).get("target_grid")
    if not grid:
        return

    grid = _special_name_to_dataset(dataset.facets, grid)

    if dataset.facets["dataset"] == grid:
        del settings["regrid"]
    elif any(grid == d.facets["dataset"] for d in datasets):
        representative_ds = _representative_datasets(
            _select_dataset(grid, datasets),
        )[0]
        check.data_availability(representative_ds)
        settings["regrid"]["target_grid"] = representative_ds
    elif is_cordex_domain(grid):
        pass
    elif isinstance(grid, str):
        # Absolute paths are kept, relative paths are relative to the
        # auxiliary_data_dir.
        path = dataset.session["auxiliary_data_dir"] / Path(grid).expanduser()
        if path.is_file():
            settings["regrid"]["target_grid"] = path
        else:
            # Check that MxN grid spec is correct
            try:
                parse_cell_spec(grid)
            except ValueError as exc:
                msg = (
                    f"{exc} If 'target_grid: {grid}' is meant to be a file, "
                    f"note that no file was found at {path}."
                )
                raise RecipeError(msg) from exc
    elif isinstance(grid, dict):
        # Check that cdo spec is correct
        try:
            _spec_to_latlonvals(**grid)
        except ValueError as exc:
            msg = (
                f"Invalid regional grid specification in 'target_grid': {exc}"
            )
            raise RecipeError(msg) from exc


def _update_regrid_time(dataset: Dataset, settings: dict) -> None:
    """Input data frequency automatically for regrid_time preprocessor."""
    if "regrid_time" not in settings:
        return
    if "frequency" not in settings["regrid_time"]:
        settings["regrid_time"]["frequency"] = dataset.facets["frequency"]


def _update_count(settings: dict) -> None:
    """Call threshold exceedance function for count.

    Call a function checking the exceedances of a threshold for statistics
    preprocessor functions used with count operator.
    """
    for step, step_settings in settings.items():
        if (
            "_statistics" in step
            and ("operator", "count") in step_settings.items()
        ):
            if "above_threshold" in step_settings:
                threshold = step_settings.pop("above_threshold")
                settings[step]["function"] = partial(operator.lt, threshold)
            if "below_threshold" in step_settings:
                threshold = step_settings.pop("below_threshold")
                settings[step]["function"] = partial(operator.gt, threshold)


def _select_dataset(dataset_name: str, datasets: Sequence[Dataset]) -> Dataset:
    for dataset in datasets:
        if dataset.facets["dataset"] == dataset_name:
            return dataset
    diagnostic = datasets[0].facets["diagnostic"]
    variable_group = datasets[0].facets["variable_group"]
    msg = (
        f"Unable to find dataset '{dataset_name}' in the list of datasets"
        f"for variable '{variable_group}' of diagnostic '{diagnostic}'."
    )
    raise RecipeError(msg)


def _limit_datasets(
    datasets: Sequence[Dataset],
    profile: PreprocessorProfile,
) -> list[Dataset]:
    """Try to limit the number of datasets to max_datasets."""
    max_datasets = datasets[0].session["max_datasets"]
    if not max_datasets:
        return list(datasets)

    logger.info("Limiting the number of datasets to {}", max_datasets)

    required_datasets = [
        (profile.get("extract_levels") or {}).get("levels"),
        (profile.get("regrid") or {}).get("target_grid"),
        datasets[0].facets.get("reference_dataset"),
        datasets[0].facets.get("alternative_dataset"),
    ]

    limited = [d for d in datasets if d.facets["dataset"] in required_datasets]
    for dataset in datasets:
        if len(limited) >= max_datasets:
            break
        if dataset not in limited:
            limited.append(dataset)

    logger.info(
        "Only considering {}",
        ", ".join(d.facets["alias"] for d in limited),  # type: ignore
    )

    return limited


def _get_default_settings(dataset: Dataset) -> PreprocessorSettings:
    """Get default preprocessor settings."""
    session = dataset.session
    facets = dataset.facets

    settings = {}

    if _derive_needed(dataset):
        settings["derive"] = {
            "short_name": facets["short_name"],
            "standard_name": facets["standard_name"],
            "long_name": facets["long_name"],
            "units": facets["units"],
        }

    # Strip supplementary variables before saving
    settings["remove_supplementary_variables"] = {}

    # Configure saving cubes to file
    settings["save"] = {
        "compress": session["compress_netcdf"],
        "compute": False,
    }
    if facets["short_name"] != facets["original_short_name"]:
        settings["save"]["alias"] = facets["short_name"]

    return settings


def _add_dataset_specific_settings(
    dataset: Dataset,
    settings: PreprocessorSettings,
) -> None:
    """Add dataset-specific settings."""
    project = dataset.facets["project"]
    dataset_name = dataset.facets["dataset"]
    file_suffixes = [Path(file.name).suffix for file in dataset.files]

    # Automatic regridding for native ERA5 data in GRIB format if regridding
    # step is not already present (can be disabled with facet
    # automatic_regrid=False)
    if all(
        [
            project == "native6",
            dataset_name == "ERA5",
            any(grib_format in file_suffixes for grib_format in GRIB_FORMATS),
            "regrid" not in settings,
            dataset.facets.get("automatic_regrid", True),
        ],
    ):
        # Settings recommended by ECMWF
        # (https://confluence.ecmwf.int/display/CKB/ERA5%3A+What+is+the+spatial+reference#heading-Interpolation)
        settings["regrid"] = {"target_grid": "0.25x0.25", "scheme": "linear"}
        logger.debug(
            "Automatically regrid native6 ERA5 data in GRIB format with the "
            "settings {}",
            settings["regrid"],
        )


def _exclude_dataset(
    settings: PreprocessorSettings,
    facets: Facets,
    step: str,
) -> None:
    """Exclude dataset from specific preprocessor step if requested."""
    exclude = {
        _special_name_to_dataset(facets, dataset)
        for dataset in settings[step].pop("exclude", [])
    }
    if facets["dataset"] in exclude:
        settings.pop(step)
        logger.debug(
            "Excluded dataset '{}' from preprocessor step '{}'",
            facets["dataset"],
            step,
        )


def _update_weighting_settings(
    settings: PreprocessorSettings,
    facets: Facets,
) -> None:
    """Update settings for the weighting preprocessors."""
    if "weighting_landsea_fraction" not in settings:
        return
    _exclude_dataset(settings, facets, "weighting_landsea_fraction")


def _schedule_for_download(datasets: Iterable[Dataset]) -> None:
    """Schedule files for download."""
    for dataset in datasets:
        DOWNLOAD_FILES.update(dataset.files)
        for supplementary_ds in dataset.supplementaries:
            DOWNLOAD_FILES.update(supplementary_ds.files)


def _log_input_files(datasets: Iterable[Dataset]) -> None:
    """Show list of files in log (including supplementaries)."""
    for dataset in datasets:
        # Only log supplementary variables if present
        supplementary_files_str = ""
        if dataset.supplementaries:
            for sup_ds in dataset.supplementaries:
                supplementary_files_str += (
                    f"\nwith files for supplementary variable "
                    f"{sup_ds['short_name']}:\n{_get_files_str(sup_ds)}"
                )

        logger.debug(
            "Using input files for variable {} of dataset {}:\n{}{}",
            dataset.facets["short_name"],
            dataset.facets["alias"].replace("_", " "),  # type: ignore
            _get_files_str(dataset),
            supplementary_files_str,
        )


def _get_files_str(dataset: Dataset) -> str:
    """Get nice string representation of all files of a dataset."""
    return "\n".join(f"  {f}" for f in dataset.files)


def _check_input_files(input_datasets: Iterable[Dataset]) -> set[str]:
    """Check that the required input files are available."""
    missing = set()

    for input_dataset in input_datasets:
        for dataset in [input_dataset, *input_dataset.supplementaries]:
            try:
                check.data_availability(dataset)
            except RecipeError as exc:
                missing.add(exc.message)

    return missing


def _apply_preprocessor_profile(
    settings: PreprocessorSettings,
    profile_settings: PreprocessorProfile,
) -> None:
    """Apply settings from preprocessor profile."""
    profile_settings = deepcopy(profile_settings)
    for step, args in profile_settings.items():
        # Remove disabled preprocessor functions
        if args is False:
            settings.pop(step, None)
            continue
        # Enable/update functions without keywords
        if step not in settings:
            settings[step] = {}
        if isinstance(args, dict):
            settings[step].update(args)


def _get_common_attributes(
    products: set[PreprocessorFile],
    settings: PreprocessorSettings,
) -> dict[str, Any]:
    """Get common attributes for the output products."""
    attributes: dict[str, Any] = {}
    some_product = next(iter(products))
    for key, value in some_product.attributes.items():
        if all(p.attributes.get(key, object()) == value for p in products):
            attributes[key] = value

    # Ensure that attribute timerange is always available if at least one of
    # the input datasets defines it. This depends on the "span" setting: if
    # "span=overlap", the intersection of all periods is used; if "span=full",
    # the union is used. The default value for "span" is "overlap".
    span = settings.get("span", "overlap")
    for product in products:
        if "timerange" not in product.attributes:
            continue
        timerange = product.attributes["timerange"]
        start, end = _parse_period(timerange)
        if "timerange" not in attributes:
            attributes["timerange"] = _dates_to_timerange(start, end)
        else:
            start_date, end_date = _parse_period(attributes["timerange"])
            start_date_int, start_int = _truncate_dates(start_date, start)
            end_date_int, end_int = _truncate_dates(end_date, end)

            # If "span=overlap", always use the latest start_date and the
            # earliest end_date
            if span == "overlap":
                start_date_int = max([start_int, start_date_int])
                end_date_int = min([end_int, end_date_int])

            # If "span=full", always use the earliest start_date and the latest
            # end_date. Note: span can only take the values "overlap" or "full"
            # (this is checked earlier).
            else:
                start_date_int = min([start_int, start_date_int])
                end_date_int = max([end_int, end_date_int])

            attributes["timerange"] = _dates_to_timerange(
                start_date_int,
                end_date_int,
            )

    # Ensure that attributes start_year and end_year are always available if at
    # least one of the input datasets defines it
    _set_start_end_year(attributes)

    return attributes


def _get_downstream_settings(
    step: str,
    order: tuple[str, ...],
    products: set[PreprocessorFile],
) -> PreprocessorSettings:
    """Get downstream preprocessor settings shared between products."""
    settings = {}
    remaining_steps = order[order.index(step) + 1 :]
    some_product = next(iter(products))
    for key, value in some_product.settings.items():
        if key in remaining_steps:
            if all(p.settings.get(key, object()) == value for p in products):
                settings[key] = value
    # Set the compute argument to the save step.
    settings["save"] = {"compute": some_product.settings["save"]["compute"]}
    return settings


def _update_multi_dataset_settings(
    facets: Facets,
    settings: PreprocessorSettings,
) -> None:
    """Configure multi dataset statistics."""
    for step in MULTI_MODEL_FUNCTIONS:
        if not settings.get(step):
            continue
        # Exclude dataset if requested
        _exclude_dataset(settings, facets, step)


def _get_tag(step: str, identifier: str, statistic: str) -> str:
    # Avoid . in filename for percentiles
    statistic = statistic.replace(".", "-")

    if step == "ensemble_statistics":
        tag = "Ensemble" + statistic.title()
    elif identifier == "":
        tag = "MultiModel" + statistic.title()
    else:
        tag = identifier + statistic.title()

    return tag


def _update_multiproduct(
    input_products: set[PreprocessorFile],
    order: tuple[str, ...],
    preproc_dir: Path,
    step: str,
) -> tuple[set[PreprocessorFile], PreprocessorSettings]:
    """Return new products that are aggregated over multiple datasets.

    These new products will replace the original products at runtime.
    Therefore, they need to have all the settings for the remaining steps.

    The functions in _multimodel.py take output_products as function arguments.
    These are the output_products created here. But since those functions are
    called from the input products, the products that are created here need to
    be added to their ancestors products' settings ().
    """
    multiproducts = {p for p in input_products if step in p.settings}
    if not multiproducts:
        return input_products, {}

    settings = next(iter(multiproducts)).settings[step]

    if step == "ensemble_statistics":
        check.ensemble_statistics_preproc(settings)
        grouping: tuple[str, ...] | None = (
            "project",
            "dataset",
            "exp",
            "sub_experiment",
        )
    else:
        check.multimodel_statistics_preproc(settings)
        grouping = settings.get("groupby", None)

    downstream_settings = _get_downstream_settings(step, order, multiproducts)

    relevant_settings: PreprocessorSettings = {
        "output_products": defaultdict(dict),
    }  # pass to ancestors

    output_products = set()
    for identifier, products in _group_products(
        multiproducts,
        by_key=grouping,
    ):
        common_attributes = _get_common_attributes(products, settings)

        statistics = settings.get("statistics", [])
        for statistic in statistics:
            statistic_attributes = dict(common_attributes)
            stat_id = _get_stat_identifier(statistic)
            statistic_attributes[step] = _get_tag(step, identifier, stat_id)
            statistic_attributes.setdefault(
                "alias",
                statistic_attributes[step],
            )
            statistic_attributes.setdefault(
                "dataset",
                statistic_attributes[step],
            )
            filename = _get_multiproduct_filename(
                statistic_attributes,
                preproc_dir,
            )
            statistic_product = PreprocessorFile(
                filename=filename,
                attributes=statistic_attributes,
                settings=downstream_settings,
            )  # Note that ancestors is set when running the preprocessor func.
            output_products.add(statistic_product)
            relevant_settings["output_products"][identifier][stat_id] = (
                statistic_product
            )

    return output_products, relevant_settings


def update_ancestors(
    ancestors: set[PreprocessorFile],
    step: str,
    downstream_settings: PreprocessorSettings,
) -> None:
    """Retroactively add settings to ancestor products."""
    for product in ancestors:
        if step in product.settings:
            settings = product.settings[step]
            for key, value in downstream_settings.items():
                settings[key] = value


def _update_align_metadata(
    settings: PreprocessorSettings,
    dataset: Dataset,
) -> None:
    """Update settings for ``align_metadata``."""
    if "align_metadata" in settings:
        settings["align_metadata"].setdefault(
            "target_mip",
            dataset.facets["mip"],
        )
        settings["align_metadata"].setdefault(
            "target_short_name",
            dataset.facets["short_name"],
        )
        check.align_metadata(settings["align_metadata"])


def _update_extract_shape(
    settings: PreprocessorSettings,
    session: Session,
) -> None:
    """Update settings for ``extract_shape``."""
    if "extract_shape" in settings:
        shapefile = settings["extract_shape"].get("shapefile")
        if shapefile:
            shapefile = _update_shapefile_path(shapefile, session=session)
            settings["extract_shape"]["shapefile"] = shapefile
        check.extract_shape(settings["extract_shape"])


def _allow_skipping(dataset: Dataset) -> bool:
    """Allow skipping of datasets."""
    return all(
        [
            dataset.session["skip_nonexistent"],
            dataset.facets["dataset"]
            != dataset.facets.get("reference_dataset"),
        ],
    )


def _set_version(dataset: Dataset, input_datasets: list[Dataset]) -> None:
    """Set the 'version' facet based on derivation input datasets."""
    versions = set()
    for in_dataset in input_datasets:
        in_dataset.set_version()
        if version := in_dataset.facets.get("version"):
            if isinstance(version, list):
                versions.update(version)
            else:
                versions.add(version)
    if versions:
        version = versions.pop() if len(versions) == 1 else sorted(versions)
        dataset.set_facet("version", version)
    for supplementary_ds in dataset.supplementaries:
        supplementary_ds.set_version()


def _get_preprocessor_products(
    datasets: list[Dataset],
    profile: PreprocessorProfile,
    order: tuple[str, ...],
    name: str,
) -> set[PreprocessorFile]:
    """Get preprocessor product definitions for a set of datasets.

    It updates recipe settings as needed by various preprocessors and
    sets the correct ancestry.
    """
    products = set()

    datasets = _limit_datasets(datasets, profile)

    missing_vars: set[str] = set()
    for dataset in datasets:
        dataset.augment_facets()

    for dataset in datasets:
        settings = _get_default_settings(dataset)
        _apply_preprocessor_profile(settings, profile)
        _update_multi_dataset_settings(dataset.facets, settings)
        _update_preproc_functions(settings, dataset, datasets, missing_vars)
        _add_dataset_specific_settings(dataset, settings)
        check.preprocessor_supplementaries(dataset, settings)
        input_datasets = _get_input_datasets(dataset)
        missing = _check_input_files(input_datasets)
        if missing:
            if _allow_skipping(dataset):
                logger.info("Skipping: {}", missing)
            else:
                missing_vars.update(missing)
            continue
        _set_version(dataset, input_datasets)
        USED_DATASETS.append(dataset)
        _schedule_for_download(input_datasets)
        _log_input_files(input_datasets)
        logger.info("Found input files for {}", dataset.summary(shorten=True))
        filename = _get_preprocessor_filename(dataset)
        product = PreprocessorFile(
            filename=filename,
            attributes=dataset.facets,
            settings=settings,
            datasets=input_datasets,
        )

        products.add(product)

    if missing_vars:
        separator = "\n- "
        msg = (
            f"Missing data for preprocessor {name}:{separator}"
            f"{separator.join(sorted(missing_vars))}"
        )
        raise InputFilesNotFound(msg)

    check.reference_for_bias_preproc(products)
    check.reference_for_distance_metric_preproc(products)
    check.reference_for_t_test_preproc(products)

    _configure_multi_product_preprocessor(
        products=products,
        preproc_dir=datasets[0].session.preproc_dir,
        profile=profile,
        order=order,
    )

    for product in products:
        _set_start_end_year(product.attributes)
        product.check()

    return products


def _configure_multi_product_preprocessor(
    products: set[PreprocessorFile],
    preproc_dir: Path,
    profile: PreprocessorSettings,
    order: tuple[str, ...],
) -> None:
    """Configure preprocessing of ensemble and multimodel statistics."""
    ensemble_step = "ensemble_statistics"
    multi_model_step = "multi_model_statistics"
    if ensemble_step in profile:
        ensemble_products, ensemble_settings = _update_multiproduct(
            products,
            order,
            preproc_dir,
            ensemble_step,
        )

        # check for ensemble_settings to bypass tests
        update_ancestors(
            ancestors=products,
            step=ensemble_step,
            downstream_settings=ensemble_settings,
        )
    else:
        ensemble_products = products

    if multi_model_step in profile:
        multimodel_products, multimodel_settings = _update_multiproduct(
            ensemble_products,
            order,
            preproc_dir,
            multi_model_step,
        )

        # check for multi_model_settings to bypass tests
        update_ancestors(
            ancestors=products,
            step=multi_model_step,
            downstream_settings=multimodel_settings,
        )

        if ensemble_step in profile:
            # Update multi-product settings (workaround for lack of better
            # ancestry tracking)
            update_ancestors(
                ancestors=ensemble_products,
                step=multi_model_step,
                downstream_settings=multimodel_settings,
            )
    else:
        multimodel_products = set()

    for product in multimodel_products | ensemble_products:
        product.check()
        _set_start_end_year(product.attributes)


def _set_start_end_year(attributes: dict[str, Any]) -> None:
    """Set the attributes `start_year` and `end_year`.

    These attributes are used by many diagnostic scripts in ESMValTool.
    """
    if "timerange" in attributes:
        start_year, end_year = _parse_period(attributes["timerange"])
        attributes["start_year"] = int(str(start_year[0:4]))
        attributes["end_year"] = int(str(end_year[0:4]))


def _update_preproc_functions(
    settings: PreprocessorSettings,
    dataset: Dataset,
    datasets: list[Dataset],
    missing_vars: set[str],
) -> None:
    session = dataset.session
    _update_align_metadata(settings, dataset)
    _update_extract_shape(settings, session)
    _update_weighting_settings(settings, dataset.facets)
    _update_count(settings)
    try:
        _update_target_levels(
            dataset=dataset,
            datasets=datasets,
            settings=settings,
        )
    except RecipeError as exc:
        missing_vars.add(exc.message)
    try:
        _update_target_grid(
            dataset=dataset,
            datasets=datasets,
            settings=settings,
        )
    except RecipeError as ex:
        missing_vars.add(ex.message)
    _update_regrid_time(dataset, settings)
    if dataset.facets.get("frequency") == "fx":
        check.check_for_temporal_preprocs(settings)
    check.statistics_preprocessors(settings)
    check.regridding_schemes(settings)
    check.bias_type(settings)
    check.metric_type(settings)
    check.resample_hours(settings)


def _get_preprocessor_task(
    datasets: list[Dataset],
    profiles: PreprocessorProfile,
    task_name: str,
) -> PreprocessingTask:
    """Create preprocessor task(s) for a set of datasets."""
    # First set up the preprocessor profile
    facets = datasets[0].facets
    session = datasets[0].session
    preprocessor = str(facets.get("preprocessor", "default"))
    if preprocessor not in profiles:
        msg = (
            f"Unknown preprocessor '{preprocessor}' in variable "
            f"{facets['variable_group']} of diagnostic {facets['diagnostic']}"
        )
        raise RecipeError(msg)
    logger.info(
        "Creating preprocessor '{}' task for variable '{}'",
        preprocessor,
        facets["variable_group"],
    )
    profile = deepcopy(profiles[preprocessor])
    order = _extract_preprocessor_order(profile)

    # Create preprocessor task
    products = _get_preprocessor_products(
        datasets=datasets,
        profile=profile,
        order=order,
        name=task_name,
    )

    if not products:
        msg = f"Did not find any input data for task {task_name}"
        raise RecipeError(msg)

    task = PreprocessingTask(
        products=products,
        name=task_name,
        order=order,
        debug=session["save_intermediary_cubes"],
        write_ncl_interface=session["write_ncl_interface"],
    )

    logger.opt(colors=True).info(
        "PreprocessingTask <cyan>{}</cyan> created.",
        task.name,
    )
    logger.debug(
        "PreprocessingTask {} will create the files:\n{}",
        task.name,
        "\n".join(str(p.filename) for p in task.products),
    )

    return task


def _extract_preprocessor_order(
    profile: PreprocessorProfile,
) -> tuple[str, ...]:
    """Extract the order of the preprocessing steps from the profile."""
    custom_order = profile.pop("custom_order", False)
    if not custom_order:
        return DEFAULT_ORDER
    if "derive" not in profile:
        initial_steps = (*INITIAL_STEPS, "derive")
    else:
        initial_steps = INITIAL_STEPS
    order = tuple(p for p in profile if p not in initial_steps + FINAL_STEPS)
    return initial_steps + order + FINAL_STEPS


class Recipe:
    """Recipe object."""

    def __init__(
        self,
        raw_recipe: dict[str, Any],
        session: Session,
        recipe_file: Path,
    ) -> None:
        """Parse a recipe file into an object."""
        validate_dask_config(session["dask"])

        # Clear the global variable containing the set of files to download
        DOWNLOAD_FILES.clear()
        USED_DATASETS.clear()
        self._download_files: set[DataElement] = set()
        self.session = session
        self.session["write_ncl_interface"] = self._need_ncl(
            raw_recipe["diagnostics"],
        )
        self._raw_recipe = raw_recipe
        self._filename = Path(recipe_file.name)
        self._preprocessors = raw_recipe.get("preprocessors", {})
        if "default" not in self._preprocessors:
            self._preprocessors["default"] = {}
        self.datasets = Dataset.from_recipe(recipe_file, session)
        self.diagnostics = self._initialize_diagnostics(
            raw_recipe["diagnostics"],
        )
        self.entity = self._initialize_provenance(
            raw_recipe.get("documentation", {}),
        )
        try:
            self.tasks = self.initialize_tasks()
        except RecipeError as exc:
            self._log_recipe_errors(exc)
            raise

    def _log_recipe_errors(self, exc: RecipeError) -> None:
        """Log a message with recipe errors."""
        logger.error(exc.message)
        for task in exc.failed_tasks:
            logger.error(task.message)

        if any(
            isinstance(err, InputFilesNotFound) for err in exc.failed_tasks
        ):
            logger.error(
                "Not all input files required to run the recipe could be "
                "found.",
            )
            logger.error(
                "If the files are available, please check the debug log and "
                "the configuration of your data sources.",
            )
            logger.error(
                "To see your current configuration, run the command "
                '`esmvaltool config show` and check the "data" entries.',
            )
            logger.error(
                "To see the available example configurations, run the "
                "command: `esmvaltool config list`.",
            )

    @staticmethod
    def _need_ncl(raw_diagnostics: dict[str, Diagnostic]) -> bool:
        if not raw_diagnostics:
            return False
        for diagnostic in raw_diagnostics.values():
            if not diagnostic.get("scripts"):
                continue
            for script in diagnostic["scripts"].values():
                if script.get("script", "").lower().endswith(".ncl"):
                    logger.info("NCL script detected, checking NCL version")
                    check.ncl_version()
                    return True
        return False

    def _initialize_provenance(
        self,
        raw_documentation: dict[str, Any],
    ) -> ProvEntity:
        """Initialize the recipe provenance."""
        doc = deepcopy(raw_documentation)

        TAGS.replace_tags_in_dict(doc, exclude=("authors", "projects"))

        return get_recipe_provenance(doc, self._filename)

    def _initialize_diagnostics(
        self,
        raw_diagnostics: dict[str, Diagnostic],
    ) -> dict[str, Diagnostic]:
        """Define diagnostics in recipe."""
        logger.debug("Retrieving diagnostics from recipe")
        check.diagnostics(raw_diagnostics)

        diagnostics = {}

        for name, raw_diagnostic in raw_diagnostics.items():
            diagnostic: Diagnostic = {}
            diagnostic["name"] = name
            diagnostic["datasets"] = [
                ds for ds in self.datasets if ds.facets["diagnostic"] == name
            ]
            variable_names = tuple(raw_diagnostic.get("variables", {}))
            diagnostic["scripts"] = self._initialize_scripts(
                name,
                raw_diagnostic.get("scripts", {}),
                variable_names,
            )
            for key in ("themes", "realms"):
                if key in raw_diagnostic:
                    for script in diagnostic["scripts"].values():
                        script["settings"][key] = raw_diagnostic[key]
            diagnostics[name] = diagnostic

        return diagnostics

    def _initialize_scripts(
        self,
        diagnostic_name: str,
        raw_scripts: dict[str, dict[str, Any]],
        variable_names: Sequence[str],
    ) -> dict[str, Any]:
        """Define script in diagnostic."""
        if not raw_scripts:
            return {}

        logger.debug("Setting script for diagnostic {}", diagnostic_name)

        scripts = {}

        for script_name, raw_settings in raw_scripts.items():
            settings = deepcopy(raw_settings)
            script = settings.pop("script")
            ancestors = []
            for id_glob in settings.pop("ancestors", variable_names):
                if TASKSEP not in id_glob:
                    id_glob = diagnostic_name + TASKSEP + id_glob  # noqa: PLW2901
                ancestors.append(id_glob)
            settings["recipe"] = self._filename
            settings["version"] = __version__
            settings["script"] = script_name
            # Add output dirs to settings
            for dir_name in ("run_dir", "plot_dir", "work_dir"):
                settings[dir_name] = os.path.join(
                    getattr(self.session, dir_name),
                    diagnostic_name,
                    script_name,
                )
            # Copy other settings
            if self.session["write_ncl_interface"]:
                settings["exit_on_ncl_warning"] = self.session[
                    "exit_on_warning"
                ]
            for key in (
                "output_file_type",
                "log_level",
                "profile_diagnostic",
                "auxiliary_data_dir",
            ):
                settings[key] = self.session[key]

            scripts[script_name] = {
                "script": script,
                "output_dir": settings["work_dir"],
                "settings": settings,
                "ancestors": ancestors,
            }

        return scripts

    def _resolve_diagnostic_ancestors(
        self,
        tasks: Iterable[BaseTask],
    ) -> None:
        """Resolve diagnostic ancestors."""
        tasks = {t.name: t for t in tasks}
        for diagnostic_name, diagnostic in self.diagnostics.items():
            for script_name, script_cfg in diagnostic["scripts"].items():
                task_id = diagnostic_name + TASKSEP + script_name
                if task_id in tasks and isinstance(
                    tasks[task_id],
                    DiagnosticTask,
                ):
                    logger.debug(
                        "Linking tasks for diagnostic {} script {}",
                        diagnostic_name,
                        script_name,
                    )
                    ancestors: list[BaseTask] = []
                    for id_glob in script_cfg["ancestors"]:
                        ancestor_ids = fnmatch.filter(tasks, id_glob)
                        if not ancestor_ids:
                            msg = (
                                "Could not find any ancestors matching "
                                f"'{id_glob}'."
                            )
                            raise RecipeError(msg)
                        logger.debug(
                            "Pattern {} matches {}",
                            id_glob,
                            ancestor_ids,
                        )
                        ancestors.extend(tasks[a] for a in ancestor_ids)
                    tasks[task_id].ancestors = ancestors

    def _get_tasks_to_run(self) -> set[str]:
        """Get tasks filtered and add ancestors if needed."""
        tasknames_to_run = self.session["diagnostics"]
        if tasknames_to_run:
            tasknames_to_run = set(tasknames_to_run)
            while self._update_with_ancestors(tasknames_to_run):
                pass
        return tasknames_to_run

    def _update_with_ancestors(self, tasknames_to_run: set[str]) -> bool:
        """Add ancestors for all selected tasks."""
        num_filters = len(tasknames_to_run)

        # Iterate over all tasks and add all ancestors to tasknames_to_run of
        # those tasks that match one of the patterns given by tasknames_to_run
        # to
        for diagnostic_name, diagnostic in self.diagnostics.items():
            for script_name, script_cfg in diagnostic["scripts"].items():
                task_name = diagnostic_name + TASKSEP + script_name
                for pattern in tasknames_to_run:
                    if fnmatch.fnmatch(task_name, pattern):
                        ancestors = script_cfg.get("ancestors", [])
                        if isinstance(ancestors, str):
                            ancestors = ancestors.split()
                        for ancestor in ancestors:
                            tasknames_to_run.add(ancestor)
                        break

        # If new ancestors have been added (num_filters !=
        # len(tasknames_to_run)) -> return True. This causes another call of
        # this function in the while() loop of _get_tasks_to_run to ensure that
        # nested ancestors are found.

        # If no new ancestors have been found (num_filters ==
        # len(tasknames_to_run)) -> return False. This terminates the search
        # for ancestors.

        return num_filters != len(tasknames_to_run)

    def _create_diagnostic_tasks(
        self,
        diagnostic_name: str,
        diagnostic: Diagnostic,
        tasknames_to_run: set[str],
    ) -> list[BaseTask]:
        """Create diagnostic tasks."""
        tasks: list[BaseTask] = []

        if self.session["run_diagnostic"]:
            for script_name, script_cfg in diagnostic["scripts"].items():
                task_name = diagnostic_name + TASKSEP + script_name

                # Skip diagnostic tasks if desired by the user
                if tasknames_to_run:
                    for pattern in tasknames_to_run:
                        if fnmatch.fnmatch(task_name, pattern):
                            break
                    else:
                        logger.info(
                            "Skipping task {} due to filter",
                            task_name,
                        )
                        continue

                logger.opt(colors=True).info(
                    "Creating diagnostic task <cyan>{}</cyan>",
                    task_name,
                )
                task = DiagnosticTask(
                    script=script_cfg["script"],
                    output_dir=script_cfg["output_dir"],
                    settings=script_cfg["settings"],
                    name=task_name,
                )
                tasks.append(task)

        return tasks

    def _create_preprocessor_tasks(
        self,
        diagnostic_name: str,
        diagnostic: Diagnostic,
        tasknames_to_run: set[str],
        any_diag_script_is_run: bool,
    ) -> tuple[list[BaseTask], list[RecipeError]]:
        """Create preprocessor tasks."""
        tasks: list[BaseTask] = []
        failed_tasks: list[RecipeError] = []
        for variable_group, datasets in groupby(
            diagnostic["datasets"],
            key=lambda ds: ds.facets["variable_group"],
        ):
            task_name = diagnostic_name + TASKSEP + variable_group

            # Skip preprocessor if not a single diagnostic script is run and
            # the preprocessing task is not explicitly requested by the user
            if tasknames_to_run:
                if not any_diag_script_is_run:
                    for pattern in tasknames_to_run:
                        if fnmatch.fnmatch(task_name, pattern):
                            break
                    else:
                        logger.info(
                            "Skipping task {} due to filter",
                            task_name,
                        )
                        continue

            # Resume previous runs if requested, else create a new task
            for resume_dir in self.session["resume_from"]:
                prev_preproc_dir = Path(
                    resume_dir,
                    "preproc",
                    diagnostic_name,
                    variable_group,
                )
                if prev_preproc_dir.exists():
                    logger.info(
                        "Reusing preprocessed files from {} for {}",
                        prev_preproc_dir,
                        task_name,
                    )
                    preproc_dir = Path(
                        self.session.preproc_dir,
                        diagnostic_name,
                        variable_group,
                    )
                    task: BaseTask = ResumeTask(
                        prev_preproc_dir,
                        preproc_dir,
                        task_name,
                    )
                    tasks.append(task)
                    break
            else:
                logger.opt(colors=True).info(
                    "Creating preprocessor task <cyan>{}</cyan>",
                    task_name,
                )
                try:
                    task = _get_preprocessor_task(
                        datasets=list(datasets),
                        profiles=self._preprocessors,
                        task_name=task_name,
                    )
                except RecipeError as exc:
                    failed_tasks.append(exc)
                else:
                    tasks.append(task)

        return tasks, failed_tasks

    def _create_tasks(self) -> TaskSet:
        """Create tasks from the recipe."""
        logger.info("Creating tasks from recipe")
        tasks = TaskSet()

        tasknames_to_run = self._get_tasks_to_run()

        priority = 0
        failed_tasks = []

        for diagnostic_name, diagnostic in self.diagnostics.items():
            logger.info("Creating tasks for diagnostic {}", diagnostic_name)

            # Create diagnostic tasks
            new_tasks = self._create_diagnostic_tasks(
                diagnostic_name,
                diagnostic,
                tasknames_to_run,
            )
            any_diag_script_is_run = bool(new_tasks)
            for task in new_tasks:
                task.priority = priority
                tasks.add(task)
                priority += 1

            # Create preprocessor tasks
            new_tasks, failed = self._create_preprocessor_tasks(
                diagnostic_name,
                diagnostic,
                tasknames_to_run,
                any_diag_script_is_run,
            )
            failed_tasks.extend(failed)
            for task in new_tasks:
                for task0 in task.flatten():
                    task0.priority = priority
                tasks.add(task)
                priority += 1

        if failed_tasks:
            recipe_error = RecipeError("Could not create all tasks")
            recipe_error.failed_tasks.extend(failed_tasks)
            raise recipe_error

        check.tasks_valid(tasks)

        # Resolve diagnostic ancestors
        if self.session["run_diagnostic"]:
            self._resolve_diagnostic_ancestors(tasks)

        return tasks

    def initialize_tasks(self) -> TaskSet:
        """Define tasks in recipe."""
        tasks = self._create_tasks()
        tasks = tasks.flatten()
        logger.info(
            "These tasks will be executed: {}",
            ", ".join(t.name for t in tasks),
        )

        # Initialize task provenance
        for task in tasks:
            task.initialize_provenance(self.entity)

        # Store the set of files to download before running
        self._download_files = set(DOWNLOAD_FILES)

        # Return smallest possible set of tasks
        return tasks.get_independent()

    def __str__(self) -> str:
        """Get human readable summary."""
        return "\n\n".join(str(task) for task in self.tasks)

    def run(self) -> None:
        """Run all tasks in the recipe."""
        if not self.tasks:
            msg = "No tasks to run!"
            raise RecipeError(msg)
        filled_recipe = self.write_filled_recipe()

        # Download required data
        # Add a special case for ESGF files to enable parallel downloads
        logger.info(
            "Downloading missing data (this may take a while...). Details can be "
            "found in the debug log at {}",
            self.session.main_log_debug,
        )
        esmvalcore.io.esgf.download(self._download_files)
        for file in self._download_files:
            file.prepare()
        logger.info("Successfully downloaded missing data")

        self.tasks.run(self.session)
        logger.info(
            "Wrote recipe with version numbers and wildcards to:\nfile://{}",
            filled_recipe,
        )
        self.write_html_summary()

    def get_output(self) -> dict[str, Any]:
        """Return the paths to the output plots and data.

        Returns
        -------
        dict
            Lists of products/attributes grouped by task.
        """
        output: dict[str, Any] = {}

        output["session"] = self.session
        output["recipe_filename"] = self._filename
        output["recipe_data"] = self._raw_recipe
        output["task_output"] = {}

        for task in sorted(self.tasks.flatten(), key=lambda t: t.priority):
            if self.session["remove_preproc_dir"] and isinstance(
                task,
                PreprocessingTask,
            ):
                # Skip preprocessing tasks that are deleted afterwards
                continue
            output["task_output"][task.name] = task.get_product_attributes()

        return output

    def write_filled_recipe(self) -> Path:
        """Write copy of recipe with filled wildcards."""
        recipe = datasets_to_recipe(USED_DATASETS, self._raw_recipe)
        filename = self.session.run_dir / f"{self._filename.stem}_filled.yml"
        to_yaml(recipe, filename)
        # This is logged at the info level at the end of the run.
        logger.debug(
            "Wrote recipe with version numbers and wildcards to:\nfile://{}",
            filename,
        )
        return filename

    def write_html_summary(self) -> None:
        """Write summary html file to the output dir."""
        with warnings.catch_warnings():
            # ignore import warnings
            warnings.simplefilter("ignore")
            # keep RecipeOutput here to avoid circular import
            from esmvalcore.experimental.recipe_output import (  # noqa: PLC0415
                RecipeOutput,
            )

            try:
                output = RecipeOutput.from_core_recipe_output(
                    self.get_output(),
                )
            except LookupError as error:
                # See https://github.com/ESMValGroup/ESMValCore/issues/28
                logger.warning("Could not write HTML report: {}", error)
            else:
                output.write_html()
