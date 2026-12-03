#!/usr/bin/env python
from os import path
from hermes_d.config import log_message, record_time, get_time_stamp
from datetime import timedelta, datetime
from datetime import timezone as dtz
from nes import Nes, create_nes, open_netcdf
from mpi4py.MPI import Comm
import hermes_d
from configargparse import Namespace
from pandas import DataFrame, to_datetime, concat
from geopandas import read_file
from typing import Union, List
from numpy import ndarray
from hermes_d.tools.auxiliary_consistency import (
    check_grid_geostructure,
)


BALANCED = True


def select_grid(comm: Comm, options: Namespace, times: list = None) -> Nes:
    """
    Load a compatible cached grid or create a missing destination grid.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm
        Communicator whose ranks participate in grid loading and validation.
    options : configargparse.Namespace
        Domain settings, auxiliary directory/name and vertical description.
    times : list of datetime, optional
        Time coordinates passed to normal grid creation; excluded from geographic
        configuration comparisons.

    Returns
    -------
    Nes
        Destination grid with configured levels, cell areas and geostructure.

    Raises
    ------
    ValueError
        If a cached grid or paired GeoJSON is incompatible, invalid or incomplete.
    RuntimeError
        If the installed NES lacks the canonical configuration validation API.
    NotImplementedError
        If the requested domain type is unsupported.

    Notes
    -----
    Collective on ``comm``. Master-side existence decisions and validation verdicts
    are shared. NES validates the global definition without constructing a reference
    grid. Incompatible auxiliaries are not replaced automatically; a missing paired
    GeoJSON for an existing NetCDF is rejected. If no NetCDF exists, normal creation
    writes the required auxiliaries. Full per-cell GeoJSON checking is DEBUG-only.
    """
    st_time = get_time_stamp()
    if options.domain_name is not None:
        grid_path = path.join(options.auxiliary_files_path, f"grid_{options.domain_name}.nc")
        grid_shp_path = path.join(options.auxiliary_files_path, f"grid_{options.domain_name}.geojson")
    else:
        grid_path = path.join(options.auxiliary_files_path, "grid.nc")
        grid_shp_path = path.join(options.auxiliary_files_path, "grid.geojson")
    log_message('Obtaining grid', level=1)

    cached_grid = comm.bcast(path.exists(grid_path) if comm.Get_rank() == 0 else None, root=0)
    if cached_grid:
        log_message(f'Reading existing grid: {grid_path}', level=2)
        grid = open_netcdf(grid_path, comm=comm, balanced=BALANCED)
        grid.load()
        _check_grid_configuration_auxiliary(grid, options, times, grid_path)
        missing_geometry = grid.comm.bcast(not path.exists(grid_shp_path) if grid.master else None, root=0)
        if missing_geometry:
            raise ValueError(f"Missing paired grid GeoJSON auxiliary: {grid_shp_path}. "
                             "Existing auxiliary files were not modified or regenerated.")
        write_grid = False
    else:
        log_message('Creating grid', level=2)
        write_grid = True
        grid = create_grid(comm, options, times)

    # Add vertical description
    grid.set_levels({"data": options.vertical_description, "units": "m", "positive": "up"})

    # Cell area
    if 'cell_area' not in grid.cell_measures.keys():
        write_grid = True
        grid.calculate_grid_area()
        log_message('Grid: cell area created', level=3)

    # Shapefile
    grid.create_shapefile()
    log_message('Grid: shapefile created', level=3)

    grid.global_attrs['aux_shapefile'] = grid_shp_path
    cached_geometry = grid.comm.bcast(path.exists(grid_shp_path) if grid.master else None, root=0)
    if cached_geometry:
        _check_grid_geostructure_auxiliary(grid, grid_shp_path, expected_shape=grid.get_full_shape())
    else:
        grid.write_shapefile(grid_shp_path)
        log_message(f"Grid: shapefile saved: {grid_shp_path}", level=3)

    # Write
    if write_grid:
        grid.to_netcdf(grid_path, serial=False)
        log_message(f'Grid: file created: {grid_path}', level=2)

    log_message('Destination grid done!', level=2)

    record_time('Init', 'Grid', get_time_stamp() - st_time)
    return grid


def _grid_configuration_arguments(options: Namespace):
    """
    Select geographical arguments shared by NES creation and validation.

    Parameters
    ----------
    options : configargparse.Namespace
        HERMES domain type and its geographical configuration fields.

    Returns
    -------
    projection : str
        NES projection name, with the rotated-nested spelling normalized.
    parameters : dict
        Geographical keywords forwarded unchanged to the NES API.

    Raises
    ------
    NotImplementedError
        If the HERMES domain type is unsupported.
    AttributeError
        If a required configuration field is absent.

    Notes
    -----
    This helper selects names only; it implements no projection formulas and
    excludes time, output paths and MPI/writer options.
    """
    fields = {
        'global': ['inc_lat', 'inc_lon'],
        'regular': ['lat_orig', 'lon_orig', 'inc_lat', 'inc_lon', 'n_lat', 'n_lon'],
        'rotated': ['centre_lat', 'centre_lon', 'west_boundary', 'south_boundary', 'inc_rlat', 'inc_rlon'],
        'rotated_nested': ['parent_grid_path', 'parent_ratio', 'i_parent_start', 'j_parent_start', 'n_rlat', 'n_rlon'],
        'lcc': ['lat_1', 'lat_2', 'lon_0', 'lat_0', 'nx', 'ny', 'inc_x', 'inc_y', 'x_0', 'y_0'],
        'mercator': ['lat_ts', 'lon_0', 'nx', 'ny', 'inc_x', 'inc_y', 'x_0', 'y_0'],
    }
    if options.domain_type not in fields:
        raise NotImplementedError(f'Unsupported domain type {options.domain_type!r}')
    return options.domain_type.replace('_', '-'), {
        name: getattr(options, name) for name in fields[options.domain_type]}


def _check_grid_configuration_auxiliary(grid: Nes, options: Namespace, times, grid_path: str) -> None:
    """
    Validate a cached grid through the collective canonical NES API.

    Parameters
    ----------
    grid : Nes
        Loaded auxiliary grid, using the current run's communicator.
    options : configargparse.Namespace
        Geographical configuration requested for this run.
    times : list of datetime or None
        Retained for call compatibility; time is excluded from grid validation.
    grid_path : str
        Auxiliary NetCDF path included in incompatibility diagnostics.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If the installed NES lacks the canonical validation API.
    ValueError
        If NES cannot validate the requested global grid configuration.
    NotImplementedError
        If the requested HERMES domain type is unsupported.

    Notes
    -----
    All ranks participate. NES owns normalization, global comparisons and shared
    errors; HERMES adds the cache path and remediation guidance. No reference grid
    is created and no auxiliary file is modified or regenerated.
    """
    projection, parameters = _grid_configuration_arguments(options)
    if not callable(getattr(grid, 'validate_grid_configuration', None)):
        raise RuntimeError('The installed NES lacks canonical grid validation; update NES from the bundled source. '
                           'Existing auxiliary files were not modified.')
    try:
        grid.validate_grid_configuration(projection=projection, **parameters)
    except (ValueError, NotImplementedError, AttributeError) as error:
        raise ValueError(
            f"Existing grid auxiliary does not match the requested configuration: {grid_path}. "
            f"{error}. Auxiliary files were not modified or regenerated. "
            "Use an auxiliary_files_path matching this domain or explicitly replace the paired grid/proxy files."
        ) from error


def _check_grid_geostructure_auxiliary(grid: Nes, grid_shp_path: str, expected_shape: tuple) -> None:
    """
    Validate the paired GeoJSON against the accepted global NetCDF grid.

    Parameters
    ----------
    grid : Nes
        Accepted grid with its generated in-memory geostructure and communicator.
    grid_shp_path : str
        Existing auxiliary GeoJSON path read by the master.
    expected_shape : tuple of int
        Expected global horizontal dimensions ``(ny, nx)``.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the GeoJSON is unreadable or its requested consistency checks fail.

    Notes
    -----
    Spatially partitioned geostructures are gathered before master-only comparison.
    The verdict is broadcast so all ranks fail consistently. Full per-cell geometry
    comparison is enabled only in DEBUG; normal checks cover count, FIDs, CRS and
    bounds. This function reads files but does not replace or regenerate them.
    """
    expected_geostructure = _get_full_grid_geostructure(grid)
    error_message = None

    if grid.master:
        try:
            grid_gdf = read_file(grid_shp_path)
            if not check_grid_geostructure(
                    grid_gdf,
                    expected_shape=expected_shape,
                    expected_geostructure=expected_geostructure,
                    raise_on_error=True, check_geometries=hermes_d.DEBUG):
                error_message = (
                    f"Existing grid GeoJSON auxiliary file is not consistent with the current grid: {grid_shp_path}. "
                    "Remove both paired grid auxiliary files or use an auxiliary_files_path matching the current "
                    "configuration."
                )
        except Exception as exc:
            error_message = (
                f"Existing grid GeoJSON auxiliary file is unreadable or invalid: {grid_shp_path}. "
                f"Original error: {exc}. Remove both paired grid auxiliary files or use an auxiliary_files_path "
                "matching the current configuration."
            )

    error_message = grid.comm.bcast(error_message, root=0)
    if error_message is not None:
        raise ValueError(error_message)

    return None


def _get_full_grid_geostructure(grid: Nes):
    """
    Collect the grid geostructure required for master-side global checks.

    Parameters
    ----------
    grid : Nes
        Grid with an initialized shapefile and communicator.

    Returns
    -------
    geopandas.GeoDataFrame or None
        Global geostructure on the master. For X/Y decomposition with multiple
        ranks, peers return None; otherwise the existing shapefile is returned.

    Notes
    -----
    Collective for spatial X/Y decomposition. Data are concatenated only on the
    master and no geometry or auxiliary file is generated.
    """
    if grid.parallel_method in ["X", "Y"] and grid.size > 1:
        geostructures = grid.comm.gather(grid.shapefile, root=0)
        if grid.master:
            return concat(geostructures)
        return None

    return grid.shapefile


def create_grid(comm: Comm, options: Namespace, times: list = None) -> Nes:
    """
    Create a destination NES grid from HERMES geographical settings.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm
        Communicator passed to NES creation.
    options : configargparse.Namespace
        Supported domain type and its origin, resolution, dimension and projection
        parameters. Nested domains additionally identify the parent grid.
    times : list of datetime, optional
        Requested time coordinates; None uses the NES default.

    Returns
    -------
    Nes
        Newly created grid object. Area, shapefile and auxiliary writing are handled
        by the surrounding selection workflow.

    Raises
    ------
    NotImplementedError
        If the HERMES domain type is unsupported.
    ValueError
        If NES rejects the geographical creation arguments.

    Notes
    -----
    Creation and cache validation share the same argument-selection helper, so
    HERMES does not duplicate NES projection formulas. This function is not called
    for cached-grid compatibility checks.
    """
    st_time = get_time_stamp()
    projection, parameters = _grid_configuration_arguments(options)
    log_message(f'Creating {projection} grid with: {parameters}', level=3)
    grid = create_nes(comm=comm, info=False, times=times, projection=projection, balanced=BALANCED, **parameters)
    record_time('Init', 'CreateGrid', get_time_stamp() - st_time)
    return grid


def add_local_dates(grid: Nes, date_time: List[datetime], pandas: bool = False) -> Union[DataFrame, ndarray]:
    """
    Add local dates to the grid shapefile based on the specified datetime and timezone information.

    Parameters
    ----------
    grid : Nes
        Grid NES object.
    date_time : list of datetime
        List of date times.
    pandas : bool, optional
        If True, returns a pandas DataFrame; otherwise, returns a NumPy array.

    Returns
    -------
    pd.DataFrame or np.ndarray
        Local date and time information.

    Notes
    -----
    This function parses timezones and adds local dates to the grid shapefile.
    """

    def parse_tz(timezone: str) -> str:
        """
        Parse the timezone (string format).

        It is needed because some libraries have more timezones than others, and it
        tries to simplify setting the strange ones into the nearest common one.

        Parameters
        ----------
        timezone : str
            Not parsed timezone.

        Returns
        -------
        str
            Parsed timezone
        """
        tz_dict = {
            'America/Punta_Arenas': 'America/Santiago',
            'Europe/Astrakhan': 'Europe/Moscow',
            'Asia/Atyrau': 'Asia/Aqtau',
            'Asia/Barnaul': 'Asia/Almaty',
            'Europe/Saratov': 'Europe/Moscow',
            'Europe/Ulyanovsk': 'Europe/Moscow',
            'Europe/Kirov': 'Europe/Moscow',
            'Asia/Tomsk': 'Asia/Novokuznetsk',
            'America/Fort_Nelson': 'America/Vancouver',
            'Asia/Famagusta': 'Asia/Nicosia',
            'America/Nuuk': dtz(timedelta(hours=-3)),
        }

        if timezone in tz_dict:
            timezone = tz_dict[timezone]

        return timezone

    grid.shapefile['local'] = to_datetime(date_time, utc=True)

    def convert_and_localize(group):
        tz = group.name  # This is the 'tzid' value for the current group
        localized = group['local'].dt.tz_convert(tz).dt.tz_localize(None)
        return localized

    def get_offset(group):
        tz = group.name  # This is the 'tzid' value for the current group
        offset = group['local'].dt.tz_localize('UTC').dt.tz_convert(tz).apply(
            lambda x: x.utcoffset().total_seconds() // 3600)
        return offset

    grid.shapefile['local'] = grid.shapefile.groupby('tzid', group_keys=False).apply(convert_and_localize)
    grid.shapefile['offset'] = grid.shapefile.groupby('tzid', group_keys=False).apply(get_offset)

    if pandas:
        time_stamp = grid.shapefile['local'].copy()
    else:
        time_stamp = grid.shapefile['local'].to_numpy().reshape((grid.lat['data'].shape[0], grid.lon['data'].shape[-1]))

    del grid.shapefile['local']
    return time_stamp

# def add_timezone_offset(grid: Nes, date_time: List[datetime], pandas: bool = False) ->Union[pd.DataFrame, np.ndarray]:
#
#     grid.shapefile['local'] = pd.to_datetime(date_time, utc=True)
#
#     grid.shapefile['local'] = grid.shapefile.groupby('tzid')['local'].apply(
#         lambda x: x.dt.tz_convert(x.name).dt.utcoffset()/3600)
