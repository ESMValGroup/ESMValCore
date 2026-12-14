"""Preprocessor functions for comparisons of data with reference datasets."""

from __future__ import annotations

import string
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import dask
import dask.array as da
import dask.array.stats
import iris.analysis
import iris.analysis.stats
import numpy as np
from iris.common.metadata import CubeMetadata
from iris.coords import AncillaryVariable, CellMethod
from iris.cube import Cube, CubeList
from scipy.stats import ttest_ind, wasserstein_distance

from esmvalcore.iris_helpers import (
    ignore_iris_vague_metadata_warnings,
    rechunk_cube,
)
from esmvalcore.preprocessor._concatenate import concatenate
from esmvalcore.preprocessor._other import histogram
from esmvalcore.preprocessor._shared import (
    get_all_coord_dims,
    get_all_coords,
    get_array_module,
    get_weights,
    preserve_float_dtype,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from iris.coords import Coord

    from esmvalcore.preprocessor import PreprocessorFile


BiasType = Literal["absolute", "relative"]


def bias(
    products: set[PreprocessorFile] | Iterable[Cube],
    reference: Cube | None = None,
    bias_type: BiasType = "absolute",
    denominator_mask_threshold: float = 1e-3,
    keep_reference_dataset: bool = False,
) -> set[PreprocessorFile] | CubeList:
    """Calculate biases relative to a reference dataset.

    The reference dataset needs to be broadcastable to all input `products`.
    This supports `iris' rich broadcasting abilities
    <https://scitools-iris.readthedocs.io/en/stable/userguide/cube_maths.
    html#calculating-a-cube-anomaly>`__. To ensure this, the preprocessors
    :func:`esmvalcore.preprocessor.regrid` and/or
    :func:`esmvalcore.preprocessor.regrid_time` might be helpful.

    Notes
    -----
    The reference dataset can be specified with the `reference` argument. If
    `reference` is ``None``, exactly one input dataset in the `products` set
    needs to have the facet ``reference_for_bias: true`` defined in the recipe.
    Please do **not** specify the option `reference` when using this
    preprocessor function in a recipe.

    Parameters
    ----------
    products:
        Input datasets/cubes for which the bias is calculated relative to a
        reference dataset/cube.
    reference:
        Cube which is used as reference for the bias calculation. If ``None``,
        `products` needs to be a :obj:`set` of
        `~esmvalcore.preprocessor.PreprocessorFile` objects and exactly one
        dataset in `products` needs the facet ``reference_for_bias: true``. Do
        not specify this argument in a recipe.
    bias_type:
        Bias type that is calculated. Must be one of ``'absolute'`` (dataset -
        ref) or ``'relative'`` ((dataset - ref) / ref).
    denominator_mask_threshold:
        Threshold to mask values close to zero in the denominator (i.e., the
        reference dataset) during the calculation of relative biases. All
        values in the reference dataset with absolute value less than the given
        threshold are masked out. This setting is ignored when ``bias_type`` is
        set to ``'absolute'``. Please note that for some variables with very
        small absolute values (e.g., carbon cycle fluxes, which are usually
        :math:`< 10^{-6}` kg m :math:`^{-2}` s :math:`^{-1}`) it is absolutely
        essential to change the default value in order to get reasonable
        results.
    keep_reference_dataset:
        If ``True``, keep the reference dataset in the output. If ``False``,
        drop the reference dataset. Ignored if `reference` is given.

    Returns
    -------
    set[PreprocessorFile] | CubeList
        Output datasets/cubes. Will be a :obj:`set` of
        :class:`~esmvalcore.preprocessor.PreprocessorFile` objects if
        `products` is also one, a :class:`~iris.cube.CubeList` otherwise.

    Raises
    ------
    ValueError
        Not exactly one input datasets contains the facet ``reference_for_bias:
        true`` if ``reference=None``; ``reference=None`` and the input products
        are given as iterable of :class:`~iris.cube.Cube` objects;
        ``bias_type`` is not one of ``'absolute'`` or ``'relative'``.

    """
    ref_product = None
    all_cubes_given = all(isinstance(p, Cube) for p in products)

    # Get reference cube if not explicitly given
    if reference is None:
        if all_cubes_given:
            msg = (
                "A list of Cubes is given to this preprocessor; please "
                "specify a `reference`"
            )
            raise ValueError(msg)
        (reference, ref_product) = _get_ref(products, "reference_for_bias")
    else:
        ref_product = None

    # Mask reference cube appropriately for relative biases
    if bias_type == "relative":
        reference = reference.copy()
        npx = get_array_module(reference.core_data())
        reference.data = npx.ma.masked_inside(
            reference.core_data(),
            -denominator_mask_threshold,
            denominator_mask_threshold,
        )

    # If input is an Iterable of Cube objects, calculate bias for each element
    if all_cubes_given:
        cubes = [_calculate_bias(c, reference, bias_type) for c in products]
        return CubeList(cubes)

    # Otherwise, iterate over all input products, calculate bias and adapt
    # metadata and provenance information accordingly
    output_products = set()
    for product in products:
        if product == ref_product:
            continue
        cube = concatenate(product.cubes)

        # Calculate bias
        cube = _calculate_bias(cube, reference, bias_type)

        # Adapt metadata and provenance information
        product.attributes["units"] = str(cube.units)
        if ref_product is not None:
            product.wasderivedfrom(ref_product)

        product.cubes = CubeList([cube])
        output_products.add(product)

    # Add reference dataset to output if desired
    if keep_reference_dataset and ref_product is not None:
        output_products.add(ref_product)

    return output_products


def _get_ref(
    products: Iterable[PreprocessorFile],
    ref_tag: str,
) -> tuple[Cube, PreprocessorFile]:
    """Get reference cube and product."""
    ref_products = []
    for product in products:
        if product.attributes.get(ref_tag, False):
            ref_products.append(product)
    if len(ref_products) != 1:
        msg = (
            f"Expected exactly 1 dataset with '{ref_tag}: true', found "
            f"{len(ref_products):d}"
        )
        raise ValueError(msg)
    ref_product = ref_products[0]

    # Extract reference cube
    # Note: For technical reasons, product objects contain the member
    # ``cubes``, which is a list of cubes. However, this is expected to be a
    # list with exactly one element due to the call of concatenate earlier in
    # the preprocessing chain of ESMValTool. To make sure that this
    # preprocessor can also be used outside the ESMValTool preprocessing chain,
    # an additional concatenate call is added here.
    reference = concatenate(ref_product.cubes)

    return (reference, ref_product)


def _calculate_bias(cube: Cube, reference: Cube, bias_type: BiasType) -> Cube:
    """Calculate bias for a single cube relative to a reference cube."""
    cube_metadata = cube.metadata

    # Save ancillary variables and cell measures as they get removed in the
    # bias calculation
    ancillary_variables_and_dims = [
        (a, cube.ancillary_variable_dims(a))
        for a in cube.ancillary_variables()
    ]
    cell_measures_and_dims = [
        (c, cube.cell_measure_dims(c)) for c in cube.cell_measures()
    ]

    if bias_type == "absolute":
        cube = cube - reference
        new_units = cube.units
    elif bias_type == "relative":
        cube = (cube - reference) / reference
        new_units = "1"
    else:
        msg = (
            f"Expected one of ['absolute', 'relative'] for bias_type, got "
            f"'{bias_type}'"
        )
        raise ValueError(msg)

    cube.metadata = cube_metadata
    cube.units = new_units

    # Reattach ancillary variables and cell measures
    for ancillary_variable, dims in ancillary_variables_and_dims:
        cube.add_ancillary_variable(ancillary_variable, dims)
    for cell_measure, dims in cell_measures_and_dims:
        cube.add_cell_measure(cell_measure, dims)

    return cube


MetricType = Literal[
    "rmse",
    "weighted_rmse",
    "pearsonr",
    "weighted_pearsonr",
    "emd",
    "weighted_emd",
]


def distance_metric(
    products: set[PreprocessorFile] | Iterable[Cube],
    metric: MetricType,
    reference: Cube | None = None,
    coords: Iterable[Coord] | Iterable[str] | None = None,
    keep_reference_dataset: bool = True,
    **kwargs: Any,
) -> set[PreprocessorFile] | CubeList:
    r"""Calculate distance metrics.

    All input datasets need to have identical dimensional coordinates. This can
    for example be ensured with the preprocessors
    :func:`esmvalcore.preprocessor.regrid` and/or
    :func:`esmvalcore.preprocessor.regrid_time`.

    Notes
    -----
    This preprocessor requires a reference dataset, which can be specified with
    the `reference` argument. If `reference` is ``None``, exactly one input
    dataset in the `products` set needs to have the facet
    ``reference_for_metric: true`` defined in the recipe. Please do **not**
    specify the option `reference` when using this preprocessor function in a
    recipe.

    Parameters
    ----------
    products:
        Input datasets/cubes for which the distance metric is calculated
        relative to a reference dataset/cube.
    metric:
        Distance metric that is calculated. Must be one of

        * ``'rmse'``: Unweighted root mean square error
        * ``'weighted_rmse'``: Weighted root mean square error
        * ``'pearsonr'``: Unweighted Pearson correlation coefficient
        * ``'weighted_pearsonr'``: Weighted Pearson correlation coefficient
        * ``'emd'``: Unweighted Earth mover's distance
        * ``'weighted_emd'``: Weighted Earth mover's distance

        The Earth mover's distance is also known as first Wasserstein metric
        `W`\ :sub:`1`.

        A detailed description of these metrics can be found :ref:`here
        <list_of_distance_metrics>`.

        .. note::
            Metrics starting with `weighted_` will calculate weighted distance
            metrics if possible. Currently, the following `coords` (or any
            combinations that include them) will trigger weighting: `time`
            (will use lengths of time intervals as weights) and `latitude`
            (will use cell area weights). Time weights are always calculated
            from the input data. Area weights can be given as supplementary
            variables to the recipe (`areacella` or `areacello`, see
            :ref:`supplementary_variables`) or calculated from the input data
            (this only works for regular grids). By default, **NO**
            supplementary variables will be used; they need to be explicitly
            requested in the recipe.
    reference:
        Cube which is used as reference for the distance metric calculation. If
        ``None``, `products` needs to be a :obj:`set` of
        :class:`~esmvalcore.preprocessor.PreprocessorFile` objects and exactly
        one dataset in `products` needs the facet ``reference_for_metric:
        true``. Do not specify this argument in a recipe.
    coords:
        Coordinates over which the distance metric is calculated. If ``None``,
        calculate the metric over all coordinates, which results in a scalar
        cube.
    keep_reference_dataset:
        If ``True``, also calculate the distance of the reference dataset with
        itself. If ``False``, drop the reference dataset.
    **kwargs:
        Additional options for the metric calculation. The following keyword
        arguments are supported:

        * `rmse` and `weighted_rmse`: none.
        * `pearsonr` and `weighted_pearsonr`: ``mdtol``, ``common_mask`` (all
          keyword arguments are passed to :func:`iris.analysis.stats.pearsonr`,
          see that link for more details on these arguments). Note: in contrast
          to :func:`~iris.analysis.stats.pearsonr`, ``common_mask=True`` by
          default.
        * `emd` and `weighted_emd`: ``n_bins`` = number of bins used to create
          discrete probability distribition of data before calculating the EMD
          (:obj:`int`, default: 100).

    Returns
    -------
    set of esmvalcore.preprocessor.PreprocessorFile or iris.cube.CubeList
        Output datasets/cubes. Will be a :obj:`set` of
        :class:`~esmvalcore.preprocessor.PreprocessorFile` objects if
        `products` is also one, a :class:`~iris.cube.CubeList` otherwise.

    Raises
    ------
    ValueError
        Shape and coordinates of products and reference data does not match;
        not exactly one input datasets contains the facet
        ``reference_for_metric: true`` if ``reference=None`; ``reference=None``
        and the input products are given as iterable of
        :class:`~iris.cube.Cube` objects; an invalid ``metric`` has been given.
    iris.exceptions.CoordinateNotFoundError
        `longitude` is not found in cube if a weighted metric shall be
        calculated, `latitude` is in `coords`, and no `cell_area` is given
        as :ref:`supplementary_variables`.

    """
    reference_product = None
    all_cubes_given = all(isinstance(p, Cube) for p in products)

    # Get reference cube if not explicitly given
    if reference is None:
        if all_cubes_given:
            msg = (
                "A list of Cubes is given to this preprocessor; please "
                "specify a `reference`"
            )
            raise ValueError(msg)
        reference, reference_product = _get_ref(
            products,
            "reference_for_metric",
        )

    # If input is an Iterable of Cube objects, calculate distance metric for
    # each element
    if all_cubes_given:
        cubes = [
            _calculate_metric(c, reference, metric, coords, **kwargs)
            for c in products
        ]
        return CubeList(cubes)

    # Otherwise, iterate over all input products, calculate metric and adapt
    # metadata and provenance information accordingly
    output_products = set()
    for product in products:
        if not keep_reference_dataset and product == reference_product:
            continue
        cube = concatenate(product.cubes)

        # Calculate distance metric
        cube = _calculate_metric(cube, reference, metric, coords, **kwargs)

        # Adapt metadata and provenance information
        product.attributes["standard_name"] = cube.standard_name
        product.attributes["long_name"] = cube.long_name
        product.attributes["short_name"] = cube.var_name
        product.attributes["units"] = str(cube.units)
        if product != reference_product:
            product.wasderivedfrom(reference_product)  # type: ignore[arg-type]

        product.cubes = CubeList([cube])
        output_products.add(product)

    return output_products


@preserve_float_dtype
def _calculate_metric(
    cube: Cube,
    reference: Cube,
    metric: MetricType,
    coords: Iterable[Coord] | Iterable[str] | None,
    **kwargs: Any,
) -> Cube:
    """Calculate metric for a single cube relative to a reference cube."""
    # Make sure that dimensional metadata of data and ref data is compatible
    if cube.shape != reference.shape:
        msg = (
            f"Expected identical shapes of cube and reference cube for "
            f"distance metric calculation, got {cube.shape} and "
            f"{reference.shape}, respectively"
        )
        raise ValueError(msg)
    try:
        cube + reference  # dummy operation to check if cubes are compatible
    except Exception as exc:
        msg = (
            "Cannot calculate distance metric between cube and reference cube "
        )
        raise ValueError(msg) from exc

    # Perform the actual calculation of the distance metric
    # Note: we work on arrays here instead of cube to stay as flexible as
    # possible since some operations (e.g., sqrt()) are not available for cubes
    coords = get_all_coords(cube, coords)
    metrics_funcs = {
        "rmse": partial(_calculate_rmse, weighted=False, **kwargs),
        "weighted_rmse": partial(_calculate_rmse, weighted=True, **kwargs),
        "pearsonr": partial(_calculate_pearsonr, weighted=False, **kwargs),
        "weighted_pearsonr": partial(
            _calculate_pearsonr,
            weighted=True,
            **kwargs,
        ),
        "emd": partial(_calculate_emd, weighted=False, **kwargs),
        "weighted_emd": partial(_calculate_emd, weighted=True, **kwargs),
    }
    if metric not in metrics_funcs:
        msg = (
            f"Expected one of {list(metrics_funcs)} for metric, got '{metric}'"
        )
        raise ValueError(msg)
    (res_data, res_metadata) = metrics_funcs[metric](cube, reference, coords)

    # Get result cube with correct dimensional metadata by using dummy operation (max)
    with ignore_iris_vague_metadata_warnings():
        res_cube = cube.collapsed(coords, iris.analysis.MAX)
    res_cube.data = res_data
    res_cube.metadata = res_metadata
    res_cube.cell_methods = [*cube.cell_methods, CellMethod(metric, coords)]

    return res_cube


def _calculate_rmse(
    cube: Cube,
    reference: Cube,
    coords: Iterable[Coord] | Iterable[str],
    *,
    weighted: bool,
) -> tuple[np.ndarray | da.Array, CubeMetadata]:
    """Calculate root mean square error."""
    # Data
    axis = get_all_coord_dims(cube, coords)
    weights = get_weights(cube, coords) if weighted else None
    squared_error = (cube.core_data() - reference.core_data()) ** 2
    npx = get_array_module(squared_error)
    mse = npx.ma.average(squared_error, axis=axis, weights=weights)
    if isinstance(mse, da.Array):
        rmse = da.reductions.safe_sqrt(mse)
    else:
        rmse = np.ma.sqrt(mse)

    # Metadata
    metadata = CubeMetadata(
        None,
        "RMSE" if cube.long_name is None else f"RMSE of {cube.long_name}",
        "rmse" if cube.var_name is None else f"rmse_{cube.var_name}",
        cube.units,
        cube.attributes,
        cube.cell_methods,
    )

    return (rmse, metadata)


def _calculate_pearsonr(
    cube: Cube,
    reference: Cube,
    coords: Iterable[Coord] | Iterable[str],
    *,
    weighted: bool,
    **kwargs: Any,
) -> tuple[np.ndarray | da.Array, CubeMetadata]:
    """Calculate Pearson correlation coefficient."""
    # Here, we want to use common_mask=True in iris.analysis.stats.pearsonr
    # (iris' default is common_mask=False)
    kwargs.setdefault("common_mask", True)

    # Data
    weights = get_weights(cube, coords) if weighted else None
    res_cube = iris.analysis.stats.pearsonr(
        cube,
        reference,
        corr_coords=coords,
        weights=weights,
        **kwargs,
    )

    # Metadata
    metadata = CubeMetadata(
        None,
        (
            "Pearson's r"
            if cube.long_name is None
            else f"Pearson's r of {cube.long_name}"
        ),
        "pearsonr" if cube.var_name is None else f"pearsonr_{cube.var_name}",
        "1",
        cube.attributes,
        cube.cell_methods,
    )

    return (res_cube.core_data(), metadata)


def _calculate_emd(
    cube: Cube,
    reference: Cube,
    coords: Iterable[Coord] | Iterable[str],
    *,
    n_bins: int = 100,
    weighted: bool,
) -> tuple[np.ndarray | da.Array, CubeMetadata]:
    """Calculate Earth mover's distance."""
    weights = get_weights(cube, coords) if weighted else None

    # Get probability mass functions (using histogram preprocessor)
    all_data = da.stack([cube.core_data(), reference.core_data()])
    bin_range = dask.compute(all_data.min(), all_data.max())
    pmf = histogram(
        cube,
        coords=coords,
        bins=n_bins,
        bin_range=bin_range,
        weights=weights,
        normalization="sum",
    )
    pmf_ref = histogram(
        reference,
        coords=coords,
        bins=n_bins,
        bin_range=bin_range,
        weights=weights,
        normalization="sum",
    )
    bin_centers = pmf.coord(cube.name()).points

    # Make sure that data is not chunked along `coords`
    pmf = rechunk_cube(pmf, [cube.name()])
    pmf_ref = rechunk_cube(pmf_ref, [reference.name()])

    # Data
    if cube.has_lazy_data() and reference.has_lazy_data():
        # da.apply_gufunc internally casts all input arrays to Dask, which
        # might produce misaligned chunks. To avoid this, make sure
        # `bin_centers` is also a Dask array which is similarly chunked as
        # `pmf.lazy_data()` and `pmf_ref.lazy_data()` along the shared
        # dimension `i`. Since `pmf.lazy_data()` and `pmf_ref.lazy_data()` are
        # not chunked along the shared dimension `i` (see `rechunk_cube()`
        # function above) and `bin_centers` has shape (i,), `bin_centers` must
        # not be chunked at all.
        bin_centers = da.from_array(bin_centers, chunks=bin_centers.shape)
        emd = da.apply_gufunc(
            _get_emd,
            "(i),(i),(i)->()",
            pmf.lazy_data(),
            pmf_ref.lazy_data(),
            bin_centers,
            axes=[(-1,), (-1,), (-1,), ()],
            output_dtypes=pmf.dtype,
            vectorize=True,
        )
    else:
        v_get_emd = np.vectorize(_get_emd, signature="(n),(n),(n)->()")
        emd = v_get_emd(pmf.data, pmf_ref.data, bin_centers)

    # Metadata
    metadata = CubeMetadata(
        None,
        "EMD" if cube.long_name is None else f"EMD of {cube.long_name}",
        "emd" if cube.var_name is None else f"emd_{cube.var_name}",
        cube.units,
        cube.attributes,
        cube.cell_methods,
    )

    return (emd, metadata)


def _get_emd(
    arr: np.ndarray,
    ref_arr: np.ndarray,
    bin_centers: np.ndarray,
) -> float | np.ma.core.MaskedConstant:
    """Calculate Earth mover's distance (non-lazy)."""
    if np.ma.is_masked(arr) or np.ma.is_masked(ref_arr):
        return np.ma.masked  # this is safe because PMFs will be masked arrays
    return wasserstein_distance(bin_centers, bin_centers, arr, ref_arr)


def t_test(
    products: set[PreprocessorFile] | Iterable[Cube],
    reference: Cube | None = None,
    coords: Iterable[Coord] | Iterable[str] | None = None,
    **kwargs: Any,
) -> set[PreprocessorFile] | CubeList:
    """Perform t-test between dataset and reference dataset.

    This is a test for the null hypothesis that 2 independent samples (dataset
    and reference dataset) have identical average (expected) values. By
    default, a `Welch's t-test
    <https://en.wikipedia.org/wiki/Welch%27s_t-test>`__ is performed, which
    does not assume equal variances between the samples. This can be changed by
    specifying the argument ``equal_var: True``.

    All input datasets need to have the same shape. To ensure this, the
    preprocessors :func:`esmvalcore.preprocessor.regrid` might be helpful.

    Handles lazy data and masked data.

    Notes
    -----
    The reference dataset can be specified with the ``reference`` argument. If
    ``reference`` is ``None``, exactly one input dataset in the ``products``
    set needs to have the facet ``reference_for_t_test: true`` defined in the
    recipe. Please do **not** specify the option ``reference`` when using this
    preprocessor function in a recipe.

    Aggregate the data to the desired temporal resolution by the preprocessor
    before applying the t-test. For example, to test interannual variability,
    compute annual means first. If the data is left at monthly resolution, the
    seasonal cycle inflates the variance, which can mask statistically
    significant differences. Use ``custom_order: true`` in the recipe to ensure
    the correct order of preprocessor functions.

    Parameters
    ----------
    products:
        Input datasets/cubes for which the t-test is performed relative to a
        reference dataset/cube.
    reference:
        Cube which is used as reference for the t-test calculation. If
        ``None``, `products` needs to be a :obj:`set` of
        :class:`~esmvalcore.preprocessor.PreprocessorFile` objects and exactly
        one dataset in ``products`` needs the facet ``reference_for_t_test:
        true``. Do not specify this argument in a recipe.
    coords:
        Coordinates over which the t-test is calculated. If ``None``, calculate
        the t-test over all coordinates, which results in a scalar cube as
        the p-value.
    **kwargs:
        Additional keyword arguments passed to :func:`scipy.stats.ttest_ind`.
        Unlike :func:`scipy.stats.ttest_ind`, ``equal_var=False`` is used by
        default, which will result in a Welch's t-test. Explicitly set
        ``equal_var=True`` to get the default behavior of
        :func:`scipy.stats.ttest_ind`.

    Returns
    -------
    :
        Output datasets/cubes. Will be a :obj:`set` of
        :class:`~esmvalcore.preprocessor.PreprocessorFile` objects if
        ``products`` is also one, a :class:`~iris.cube.CubeList` otherwise. The
        cubes contain an attached :class:`~iris.coords.AncillaryVariable` which
        is the p-value w.r.t. the chosen t-test. It can be accessed with
        ``cube.ancillary_variable("p-value")``.

    Raises
    ------
    ValueError
        Not exactly one input datasets contains the facet
        ``reference_for_t_test: true`` if ``reference=None``;
        ``reference=None`` and the input products are given as iterable of
        :class:`~iris.cube.Cube` objects.

    """
    ref_product = None
    all_cubes_given = all(isinstance(p, Cube) for p in products)

    # Get reference cube if not explicitly given
    if reference is None:
        if all_cubes_given:
            msg = (
                "A list of Cubes is given to this preprocessor; please "
                "specify a `reference`"
            )
            raise ValueError(msg)
        (reference, ref_product) = _get_ref(products, "reference_for_t_test")
    else:
        ref_product = None

    # If input is an Iterable of Cube objects, calculate t-test for each element
    if all_cubes_given:
        cubes = [
            _calculate_t_test(c, reference, coords=coords, **kwargs)
            for c in products
        ]
        return CubeList(cubes)

    # Otherwise, iterate over all input products, calculate t-test and adapt
    # metadata and provenance information accordingly
    output_products = set()
    for product in products:
        if product == ref_product:
            continue
        cube = concatenate(product.cubes)

        # Calculate t-test
        cube = _calculate_t_test(cube, reference, coords=coords, **kwargs)

        # Adapt metadata and provenance information
        if ref_product is not None:
            product.wasderivedfrom(ref_product)

        product.cubes = CubeList([cube])
        output_products.add(product)

    # Add reference dataset to output
    if ref_product is not None:
        output_products.add(ref_product)

    return output_products


def _calculate_t_test(
    cube: Cube,
    reference: Cube,
    *,
    coords: Iterable[Coord] | Iterable[str] | None = None,
    **kwargs: Any,
) -> Cube:
    """Calculate the t-test and attach the p-value as ancillary variable to cube."""
    cube = cube.copy()  # do not modify input cube

    # Unlike scipy.stats.ttest_ind, we want to run a Welch's t-test by default,
    # which does not assume equal variances between the samples.
    kwargs = dict(kwargs)
    kwargs.setdefault("equal_var", False)

    # Data must not chunked along desired coords
    coords = get_all_coords(cube, coords)
    cube = rechunk_cube(cube, coords)
    reference = rechunk_cube(reference, coords)

    axes = get_all_coord_dims(cube, coords)
    n_axes = len(axes)

    if cube.has_lazy_data() and reference.has_lazy_data():
        # da.apply_gufunc transposes the input array so that the axes given by
        # the `axes` argument to da.apply_gufunc are the rightmost dimensions.
        # Thus, we need to use `along_axes=(ndim-n_axes, ..., ndim-2, ndim-1)`
        # for _get_pvalue_from_ttest_ind here.
        axes_in_chunk = tuple(range(cube.ndim - n_axes, cube.ndim))

        # The call signature depends also on the number of axes in `axes`, and
        # will be (a,b,...)->(nbins) where a,b,... are the data dimensions that
        # are collapsed, and nbins the number of bin centers
        in_signature = f"({','.join(list(string.ascii_lowercase)[:n_axes])})"
        p_value_arr = da.apply_gufunc(
            _get_pvalue_from_ttest_ind,
            f"{in_signature},{in_signature}->()",
            cube.lazy_data(),
            reference.lazy_data(),
            axes=[axes, axes, ()],
            output_dtypes=cube.dtype,
            along_axes=axes_in_chunk,
            **kwargs,
        )
    else:
        cube_data = (
            cube.lazy_data().compute() if cube.has_lazy_data() else cube.data
        )  # avoid unnecessarily realizing data
        ref_data = (
            reference.lazy_data().compute()
            if reference.has_lazy_data()
            else reference.data
        )
        p_value_arr = _get_pvalue_from_ttest_ind(
            cube_data,
            ref_data,
            along_axes=axes,
            **kwargs,
        )

    remaining_axes = tuple(sorted(set(range(cube.ndim)) - set(axes)))
    cube.add_ancillary_variable(
        AncillaryVariable(
            p_value_arr,
            long_name="p-value",
            var_name="pvalue",
            units="1",
        ),
        remaining_axes,
    )

    return cube


@preserve_float_dtype
def _get_pvalue_from_ttest_ind(
    arr: np.ndarray,
    ref_arr: np.ndarray,
    *,
    along_axes: int | Iterable[int] | None,
    **kwargs: Any,
) -> np.ndarray:
    """Calculate :func:`scipy.stats.ttest_ind` and return p-value."""
    # To support masked arrays, first convert masked values to NaNs;
    # afterwards, convert NaNs back to masked values
    arr = np.ma.filled(arr, np.nan)
    ref_arr = np.ma.filled(ref_arr, np.nan)

    t_test_result = ttest_ind(arr, ref_arr, axis=along_axes, **kwargs)  # type: ignore[call-overload]

    return np.ma.masked_invalid(t_test_result.pvalue)
