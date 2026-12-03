#!/usr/bin/env python

# Copyright 2026 Earth Sciences Department, BSC-CNS
#
# This file is part of HERMESv3.
#
# HERMESv3 is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# HERMESv3 is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with HERMESv3. If not, see <http://www.gnu.org/licenses/>.

"""
Auxiliary file consistency checks.

This module provides small, side-effect-free checks for already opened NES
objects. It does not open, delete or regenerate auxiliary files; callers decide
what to do when a check returns False.
"""


def check_grid(grid_nessy, expected_shape):
    """
    Check the global horizontal shape of an already opened NES grid.

    Parameters
    ----------
    grid_nessy : Nes
        Grid object exposing ``get_full_shape``.
    expected_shape : tuple of int or None
        Expected global ``(ny, nx)`` shape. None skips this check.

    Returns
    -------
    bool
        True if the global shape matches or checking is skipped, False otherwise.

    Notes
    -----
    The NES getter can be collective; all ranks must participate consistently.
    Geographical configuration validation is owned by the NES canonical API, not
    by this legacy shape-only helper. No file is opened or modified here.
    """
    return expected_shape is None or tuple(grid_nessy.get_full_shape()) == tuple(expected_shape)


def check_grid_geostructure(grid_gdf, expected_shape, expected_geostructure=None, raise_on_error=False,
                            check_geometries=False):
    """
    Check a cached grid geostructure against the accepted global grid.

    Parameters
    ----------
    grid_gdf : geopandas.GeoDataFrame
        Cached GeoJSON table with nonempty geometries and FID information.
    expected_shape : tuple of int or None
        Expected global ``(ny, nx)`` dimensions. None skips cell-count checking.
    expected_geostructure : geopandas.GeoDataFrame, optional
        Reference generated from the accepted NetCDF. Enables FID, CRS and bounds
        comparisons; omission retains only nonempty/cell-count checks.
    raise_on_error : bool, optional
        Raise the detailed ValueError instead of returning False on incompatibility.
    check_geometries : bool, optional
        Also compare each FID's geometry when a reference is supplied. Defaults to
        False because exhaustive geometry comparison has a per-cell cost.

    Returns
    -------
    bool
        True if requested checks pass, otherwise False when exceptions are disabled.

    Raises
    ------
    ValueError
        If a requested consistency check fails and ``raise_on_error`` is True.

    Notes
    -----
    This helper is noncollective and performs no I/O or mutation. The caller reads
    files and shares the verdict between ranks. Bounds and optional per-cell checks
    use an absolute tolerance of 1e-6 in the CRS coordinate units.
    """
    try:
        _check_grid_geostructure_not_empty(grid_gdf)
        _check_grid_geostructure_cell_count(grid_gdf, expected_shape)
        if expected_geostructure is not None:
            _check_grid_geostructure_fids(grid_gdf, expected_geostructure)
            _check_grid_geostructure_crs(grid_gdf, expected_geostructure)
            _check_grid_geostructure_bounds(grid_gdf, expected_geostructure)
            if check_geometries:
                _check_grid_geostructure_geometries(grid_gdf, expected_geostructure)
    except ValueError:
        if raise_on_error:
            raise
        return False

    return True


def get_expected_grid_shape(options):
    """
    Get the expected global 2D grid shape from HERMES grid configuration.

    The returned tuple follows NES' convention for ``get_full_shape()``:
    ``(n_y, n_x)``. The formulas mirror the arguments passed to
    ``nes.create_nes`` in ``hermes_d.modules.grid.select_grid``.

    Parameters
    ----------
    options : Namespace
        HERMES configuration options containing ``domain_type`` and the grid
        parameters required by that domain type.

    Returns
    -------
    tuple
        Expected NES full horizontal shape as ``(n_y, n_x)``.

    Raises
    ------
    NotImplementedError
        If ``options.domain_type`` is not supported.
    """
    if options.domain_type == "global_monarch":
        lat_cells_each_side = round(90 / options.inc_lat)
        lon_cells_each_side = round(180 / options.inc_lon)
        return int((lat_cells_each_side * 2) + 1), int((lon_cells_each_side * 2) + 1)
    if options.domain_type == "global":
        return int(180 // options.inc_lat), int(360 // options.inc_lon)
    if options.domain_type == "regular":
        return options.n_lat, options.n_lon
    if options.domain_type == "rotated":
        n_lat = int((abs(options.south_boundary) / options.inc_rlat) * 2 + 1)
        n_lon = int((abs(options.west_boundary) / options.inc_rlon) * 2 + 1)
        return n_lat, n_lon
    if options.domain_type == "rotated_nested":
        return options.n_rlat, options.n_rlon
    if options.domain_type in ["lcc", "mercator"]:
        return options.ny, options.nx

    raise NotImplementedError(
        f"The grid type {options.domain_type} is not implemented. "
        "Use 'global_monarch', 'global', 'regular', 'rotated', 'rotated_nested', 'lcc' or 'mercator'."
    )


def check_aux_file(
        aux_nessy_to_validate,
        nes_object_to_compare=None,
        var_list=None,
        variable_attributes=None,
        global_attributes=None):
    """
    Check a NES NetCDF auxiliary object.

    The first argument is always the auxiliary NES object to validate. All checks
    are opt-in: only the optional arguments provided by the caller are evaluated.

    When ``nes_object_to_compare`` is provided, the check validates that both NES
    objects use the same domain decomposition in the current MPI rank. This is
    stricter than comparing only the global grid shape: it also checks
    ``write_axis_limits`` and local coordinate array shapes. That matters for
    parallel runs, where two files can describe the same full domain but still be
    decomposed differently across ranks.

    ``var_list``, ``variable_attributes`` and ``global_attributes`` check
    existence only. They intentionally do not compare attribute values or data
    values.

    Parameters
    ----------
    aux_nessy_to_validate : Nes
        NES object loaded from the auxiliary NetCDF file to validate.
    nes_object_to_compare : Nes, optional
        Base NES object used to check that both objects share the same domain decomposition.
    var_list : list, optional
        Variable names that must exist in the auxiliary file.
    variable_attributes : list or dict, optional
        Attribute names that must exist in variables.

        If a list/tuple/set is provided, those attributes are required for every
        variable in ``var_list``. If ``var_list`` is None, they are required for
        all variables found in the auxiliary object.

        If a dict is provided, it must map variable names to the expected
        attribute names for each variable.
    global_attributes : list, optional
        Global attribute names that must exist in the auxiliary file.

    Returns
    -------
    bool
        True when all requested checks pass.

    Notes
    -----
    Validation is read-only. A missing variable, attribute or decomposition
    match causes the function to return False. Attribute and data values are not
    compared.

    Examples
    --------
    Validate only domain decomposition against a previously accepted grid:

    >>> check_aux_file(aux_nessy, nes_object_to_compare=grid_nessy)
    True

    Validate variable and attribute existence:

    >>> check_aux_file(
    ...     aux_nessy,
    ...     var_list=["NOx", "CO"],
    ...     variable_attributes=["units", "long_name"],
    ...     global_attributes=["Conventions"],
    ... )
    True

    Validate variable-specific attributes:

    >>> check_aux_file(
    ...     aux_nessy,
    ...     variable_attributes={"NOx": ["units"], "CO": ["units"]},
    ... )
    True
    """
    try:
        if nes_object_to_compare is not None:
            _check_same_domain_decomposition(nes_object_to_compare, aux_nessy_to_validate)
        if var_list is not None:
            _check_variables(aux_nessy_to_validate, var_list)
        if variable_attributes is not None:
            _check_variable_attributes(aux_nessy_to_validate, variable_attributes, var_list=var_list)
        if global_attributes is not None:
            _check_global_attributes(aux_nessy_to_validate, global_attributes)
    except ValueError:
        return False

    return True


def _check_same_domain_decomposition(base_nessy, aux_nessy_to_validate, data_names=None):
    """
    Check that two NES objects have the same domain decomposition in this rank.

    The full shape only proves that both objects describe the same global grid.
    For parallel runs, the local data shape and write axis limits must also match
    so both objects use the same domain decomposition in each rank.

    Parameters
    ----------
    base_nessy : Nes
        Accepted grid used as the reference.
    aux_nessy_to_validate : Nes
        Auxiliary grid being checked.
    data_names : iterable of str, optional
        Local arrays whose shapes must match. When omitted, common coordinate
        and bounds arrays are compared.

    Returns
    -------
    bool
        True when global shape, write limits and selected local shapes match.

    Raises
    ------
    ValueError
        If the grid shapes, write limits or selected local shapes differ.
    """
    _check_same_grid_shape(base_nessy, aux_nessy_to_validate)
    _check_same_write_axis_limits(base_nessy, aux_nessy_to_validate)
    _check_same_local_shapes(base_nessy, aux_nessy_to_validate, data_names=data_names)

    return True


def _check_same_grid_shape(base_nessy, aux_nessy_to_validate):
    """
    Check that two NES objects have the same full 2D grid shape.

    Parameters
    ----------
    base_nessy : Nes
        Accepted grid used as the reference.
    aux_nessy_to_validate : Nes
        Auxiliary grid being checked.

    Returns
    -------
    bool
        True when both full grid shapes match.

    Raises
    ------
    ValueError
        If the full grid shapes differ.
    """
    base_shape = base_nessy.get_full_shape()
    auxiliary_shape = aux_nessy_to_validate.get_full_shape()
    if base_shape != auxiliary_shape:
        raise ValueError(
            f"Auxiliary NetCDF full grid shape mismatch. Base has {base_shape}, "
            f"auxiliary has {auxiliary_shape}."
        )

    return True


def _check_same_write_axis_limits(base_nessy, aux_nessy_to_validate):
    """
    Check that two NES objects have the same write axis limits in this rank.

    Parameters
    ----------
    base_nessy : Nes
        Accepted grid used as the reference.
    aux_nessy_to_validate : Nes
        Auxiliary grid being checked.

    Returns
    -------
    bool
        True when both objects have the same write limits.

    Raises
    ------
    ValueError
        If the write axis limits differ.
    """
    base_limits = getattr(base_nessy, "write_axis_limits", None)
    auxiliary_limits = getattr(aux_nessy_to_validate, "write_axis_limits", None)
    if base_limits != auxiliary_limits:
        raise ValueError(
            f"Auxiliary NetCDF write axis limits mismatch. Base has {base_limits}, "
            f"auxiliary has {auxiliary_limits}."
        )

    return True


def _check_same_local_shapes(base_nessy, aux_nessy_to_validate, data_names=None):
    """
    Check that selected local data arrays have the same shape in two NES objects.

    By default this checks local coordinate arrays common to both objects:
    ``lat``, ``lon``, ``lat_bnds`` and ``lon_bnds``. These arrays are already
    sliced by NES according to the current rank's read/write limits, so matching
    shapes are a practical proxy for matching domain decomposition.

    Parameters
    ----------
    base_nessy : Nes
        Accepted grid used as the reference.
    aux_nessy_to_validate : Nes
        Auxiliary grid being checked.
    data_names : iterable of str, optional
        Local coordinate or variable names to compare. When omitted, common
        coordinate and bounds arrays are selected automatically.

    Returns
    -------
    bool
        True when all selected local array shapes match.

    Raises
    ------
    ValueError
        If a selected array has a different local shape.
    """
    if data_names is None:
        data_names = _get_common_local_data_names(base_nessy, aux_nessy_to_validate)

    for data_name in data_names:
        base_shape = _get_local_data_shape(base_nessy, data_name)
        auxiliary_shape = _get_local_data_shape(aux_nessy_to_validate, data_name)
        if base_shape != auxiliary_shape:
            raise ValueError(
                f"Auxiliary NetCDF local data shape mismatch for '{data_name}'. "
                f"Base has {base_shape}, auxiliary has {auxiliary_shape}."
            )

    return True


def _check_variables(nessy, expected_variables):
    """
    Check that expected variables exist in a NES object.

    Parameters
    ----------
    nessy : Nes
        Auxiliary object containing the variables.
    expected_variables : iterable of str or None
        Variable names that must be present. None skips this check.

    Returns
    -------
    bool
        True when all requested variables exist.

    Raises
    ------
    ValueError
        If any requested variable is missing.
    """
    if expected_variables is None:
        return True

    variables = _get_variables(nessy)
    for var_name in expected_variables:
        if var_name not in variables:
            raise ValueError(f"Auxiliary NetCDF missing variable '{var_name}'.")

    return True


def _check_grid_geostructure_not_empty(grid_gdf):
    """
    Check that a grid geostructure has a geometry column with valid cells.

    Parameters
    ----------
    grid_gdf : geopandas.GeoDataFrame
        Geostructure to validate.

    Returns
    -------
    bool
        True when the table and all its geometries are nonempty.

    Raises
    ------
    ValueError
        If the table, geometry column or any cell geometry is empty or missing.
    """
    if grid_gdf is None or len(grid_gdf) == 0:
        raise ValueError("Auxiliary grid geostructure is empty.")
    if getattr(grid_gdf, "geometry", None) is None:
        raise ValueError("Auxiliary grid geostructure has no geometry column.")
    if grid_gdf.geometry.isna().any() or grid_gdf.geometry.is_empty.any():
        raise ValueError("Auxiliary grid geostructure has empty geometries.")

    return True


def _check_grid_geostructure_cell_count(grid_gdf, expected_shape):
    """
    Check the number of grid cells against the expected horizontal shape.

    Parameters
    ----------
    grid_gdf : geopandas.GeoDataFrame
        Geostructure whose rows represent grid cells.
    expected_shape : tuple of int or None
        Expected ``(ny, nx)`` dimensions. None skips the check.

    Returns
    -------
    bool
        True when the cell count matches or checking is skipped.

    Raises
    ------
    ValueError
        If the number of cells differs from ``ny * nx``.
    """
    if expected_shape is None:
        return True

    n_y, n_x = tuple(expected_shape)
    expected_size = int(n_y) * int(n_x)
    if len(grid_gdf) != expected_size:
        raise ValueError(
            f"Auxiliary grid geostructure cell count mismatch. "
            f"Expected {expected_size}, found {len(grid_gdf)}."
        )

    return True


def _check_grid_geostructure_fids(grid_gdf, expected_geostructure):
    """
    Check that cached and accepted geostructures contain the same FIDs.

    Parameters
    ----------
    grid_gdf : geopandas.GeoDataFrame
        Cached geostructure being validated.
    expected_geostructure : geopandas.GeoDataFrame
        Reference geostructure generated from the accepted grid.

    Returns
    -------
    bool
        True when both FID sets match.

    Raises
    ------
    ValueError
        If either table lacks FIDs or their FID sets differ.
    """
    grid_fids = _get_geostructure_fids(grid_gdf)
    expected_fids = _get_geostructure_fids(expected_geostructure)
    if grid_fids is None or expected_fids is None:
        raise ValueError("Auxiliary grid geostructure is missing FID information.")
    if set(grid_fids) != set(expected_fids):
        raise ValueError("Auxiliary grid geostructure FIDs do not match the accepted grid.")

    return True


def _check_grid_geostructure_crs(grid_gdf, expected_geostructure):
    """
    Check that the cached geostructure has a compatible coordinate reference.

    Parameters
    ----------
    grid_gdf : geopandas.GeoDataFrame
        Cached geostructure being validated.
    expected_geostructure : geopandas.GeoDataFrame
        Reference geostructure generated from the accepted grid.

    Returns
    -------
    bool
        True when the CRS definitions match or use compatible geographic axes.

    Raises
    ------
    ValueError
        If the cached table has no CRS or its CRS is incompatible.
    """
    if grid_gdf.crs is None:
        raise ValueError("Auxiliary grid geostructure has no CRS.")
    if expected_geostructure.crs is not None and not _same_geostructure_crs(
            grid_gdf.crs, expected_geostructure.crs):
        raise ValueError(
            f"Auxiliary grid geostructure CRS mismatch. "
            f"Expected {expected_geostructure.crs}, found {grid_gdf.crs}."
        )

    return True


def _same_geostructure_crs(actual_crs, expected_crs):
    """
    Compare CRS definitions, accounting for GeoJSON's geographic CRS convention.

    Parameters
    ----------
    actual_crs : pyproj.CRS or user input accepted by pyproj.CRS
        CRS read from the cached GeoJSON.
    expected_crs : pyproj.CRS or user input accepted by pyproj.CRS
        CRS assigned to the reference NES geostructure.

    Returns
    -------
    bool
        True when the definitions match or both use geographic degree axes.

    Notes
    -----
    GeoJSON may be read as EPSG:4326 even when NES created its coordinates with a
    spherical geographic CRS. Such CRS definitions differ in datum metadata but
    use the same angular coordinate axes for these already-geographic polygons.
    """
    if actual_crs == expected_crs:
        return True

    # GeoJSON uses WGS 84 longitude/latitude coordinates when written without a
    # legacy ``crs`` member. Some NES grids use a spherical geographic CRS, which
    # Fiona/GDAL then reads back as EPSG:4326. Both describe the same coordinate
    # axes for these already-geographic cell polygons; their datum metadata differs.
    try:
        from pyproj import CRS

        actual = CRS.from_user_input(actual_crs)
        expected = CRS.from_user_input(expected_crs)
    except (ImportError, TypeError, ValueError):
        return False

    return (
        actual.is_geographic
        and expected.is_geographic
        and all(axis.unit_name.lower() in {"degree", "degrees"}
                for crs in (actual, expected) for axis in crs.axis_info)
    )


def _check_grid_geostructure_bounds(grid_gdf, expected_geostructure, tolerance=1e-6):
    """
    Check that cached and accepted geostructures have matching bounds.

    Parameters
    ----------
    grid_gdf : geopandas.GeoDataFrame
        Cached geostructure being validated.
    expected_geostructure : geopandas.GeoDataFrame
        Reference geostructure generated from the accepted grid.
    tolerance : float, optional
        Absolute tolerance in coordinate units. Defaults to 1e-6.

    Returns
    -------
    bool
        True when all four total bounds match within the tolerance.

    Raises
    ------
    ValueError
        If any total bound differs by more than the tolerance.
    """
    grid_bounds = tuple(grid_gdf.total_bounds)
    expected_bounds = tuple(expected_geostructure.total_bounds)
    for grid_value, expected_value in zip(grid_bounds, expected_bounds):
        if abs(grid_value - expected_value) > tolerance:
            raise ValueError(
                f"Auxiliary grid geostructure bounds mismatch. "
                f"Expected {expected_bounds}, found {grid_bounds}."
            )

    return True


def _check_grid_geostructure_geometries(grid_gdf, expected_geostructure, tolerance=1e-6):
    """
    Compare each cell geometry with the reference having the same FID.

    Parameters
    ----------
    grid_gdf : geopandas.GeoDataFrame
        Cached grid geometries under validation.
    expected_geostructure : geopandas.GeoDataFrame
        Reference geometries generated from the accepted NetCDF grid.
    tolerance : float, optional
        Absolute geometric tolerance in the CRS coordinate units; defaults to 1e-6.

    Returns
    -------
    bool
        True if every geometry matches exactly or within the geometric tolerance.

    Raises
    ------
    ValueError
        If a cell differs, reporting its FID and expected/found geometries.

    Notes
    -----
    Callers must validate FID sets and CRS first. Equivalent ring order is accepted;
    mutual tolerance-buffer coverage handles serialization rounding. This exhaustive
    comparison is intentionally opt-in because its cost grows with cell count.
    """
    expected = dict(zip(_get_geostructure_fids(expected_geostructure), expected_geostructure.geometry))
    for fid, geometry in zip(_get_geostructure_fids(grid_gdf), grid_gdf.geometry):
        reference = expected[fid]
        if geometry.equals(reference) or geometry.equals_exact(reference, tolerance):
            continue
        if not (geometry.buffer(tolerance).covers(reference) and reference.buffer(tolerance).covers(geometry)):
            wanted = getattr(reference, 'wkt', repr(reference))
            found = getattr(geometry, 'wkt', repr(geometry))
            raise ValueError(f"Auxiliary grid geostructure geometry mismatch for FID={fid!r}. "
                             f"Expected {wanted}, found {found}.")
    return True


def _get_geostructure_fids(grid_gdf):
    """
    Return geostructure FIDs from a column or a named index.

    Parameters
    ----------
    grid_gdf : geopandas.GeoDataFrame
        Geostructure whose cell identifiers are being retrieved.

    Returns
    -------
    list or None
        FID values, or None when neither a ``FID`` column nor index is present.
    """
    if "FID" in grid_gdf.columns:
        return list(grid_gdf["FID"])
    if grid_gdf.index.name == "FID":
        return list(grid_gdf.index)
    return None


def _check_global_attributes(nessy, expected_attributes):
    """
    Check that expected global attributes exist in a NES object.

    Parameters
    ----------
    nessy : Nes
        Auxiliary object containing global metadata.
    expected_attributes : iterable of str or None
        Attribute names that must be present. None skips this check.

    Returns
    -------
    bool
        True when all requested global attributes exist.

    Raises
    ------
    ValueError
        If a requested global attribute is missing.
    """
    if expected_attributes is None:
        return True

    global_attrs = getattr(nessy, "global_attrs", None)
    if global_attrs is None:
        global_attrs = getattr(nessy, "attrs", {})

    for attr_name in expected_attributes:
        if attr_name not in global_attrs:
            raise ValueError(f"Auxiliary NetCDF missing global attribute '{attr_name}'.")

    return True


def _check_variable_attributes(nessy, expected_variable_attributes, var_list=None):
    """
    Check that expected variable attributes exist.

    Attribute values are intentionally not checked here. This only validates that
    the metadata keys expected by the caller are present.

    Parameters
    ----------
    nessy : Nes
        Auxiliary object containing variables and their metadata.
    expected_variable_attributes : iterable of str, dict or None
        Required attributes for each variable, or a mapping from variable names
        to their required attributes. None skips this check.
    var_list : iterable of str, optional
        Variables to check when ``expected_variable_attributes`` is a sequence.
        When omitted, all variables in the auxiliary object are checked.

    Returns
    -------
    bool
        True when all requested variable attributes exist.

    Raises
    ------
    ValueError
        If a required variable or attribute is missing.
    """
    if expected_variable_attributes is None:
        return True

    variables = _get_variables(nessy)
    if isinstance(expected_variable_attributes, (list, tuple, set)):
        if var_list is None:
            var_list = variables.keys()
        expected_variable_attributes = {
            var_name: expected_variable_attributes for var_name in var_list
        }

    for var_name, expected_attributes in expected_variable_attributes.items():
        if var_name not in variables:
            raise ValueError(
                f"Auxiliary NetCDF missing variable '{var_name}' required for "
                "variable attribute checks."
            )

        var_attrs = _get_variable_attributes(variables[var_name])
        for attr_name in expected_attributes:
            if attr_name not in var_attrs:
                raise ValueError(
                    f"Auxiliary NetCDF variable '{var_name}' missing attribute '{attr_name}'."
                )

    return True


def _get_variables(nessy):
    """
    Return the variable mapping from a NES object.

    Parameters
    ----------
    nessy : Nes
        Object whose variables are retrieved.

    Returns
    -------
    mapping
        NES variable mapping, or an empty mapping when it is unavailable.
    """
    return getattr(nessy, "variables", {})


def _get_variable_attributes(variable_info):
    """
    Return attribute names from a NES variable representation.

    Parameters
    ----------
    variable_info : netCDF4.Variable or dict-like
        Variable whose attributes are retrieved.

    Returns
    -------
    iterable of str
        Attribute names exposed by the variable representation.
    """
    if hasattr(variable_info, "ncattrs"):
        return variable_info.ncattrs()
    if isinstance(variable_info, dict):
        return variable_info.keys()
    return getattr(variable_info, "attrs", {}).keys()


def _get_common_local_data_names(grid, auxiliary):
    """
    Return coordinate and bounds arrays available on both NES objects.

    Parameters
    ----------
    grid : Nes
        Accepted grid used as the reference.
    auxiliary : Nes
        Auxiliary grid being checked.

    Returns
    -------
    list of str
        Common local coordinate and bounds names with accessible shapes.
    """
    names = ["lat", "lon", "lat_bnds", "lon_bnds"]
    return [
        name for name in names
        if _get_local_data_shape(grid, name) is not None and _get_local_data_shape(auxiliary, name) is not None
    ]


def _get_local_data_shape(nessy, data_name):
    """
    Return the local shape of a NES coordinate or variable.

    Parameters
    ----------
    nessy : Nes
        Object containing the local data.
    data_name : str
        Coordinate or variable name to inspect.

    Returns
    -------
    tuple of int or None
        Local data shape, or None when the named data is unavailable.
    """
    data_info = getattr(nessy, data_name, None)
    if data_info is None:
        data_info = _get_variables(nessy).get(data_name)
    if isinstance(data_info, dict):
        data_info = data_info.get("data")
    if data_info is None:
        return None
    if hasattr(data_info, "shape"):
        return tuple(data_info.shape)
    return (len(data_info),)
