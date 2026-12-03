"""Real small-grid cache tests; also run with mpiexec -n 2 python -m unittest.

Requires the supported NES/MPI/geospatial environment. Missing dependencies are
reported as skips, never as evidence that the native acceptance criteria passed.
"""
import importlib.util
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from numpy import array


NATIVE_AVAILABLE = all(importlib.util.find_spec(name) is not None for name in
                       ['mpi4py', 'netCDF4', 'nes', 'geopandas', 'pyproj', 'shapely', 'configargparse'])


@unittest.skipUnless(NATIVE_AVAILABLE, 'Requires the supported native NES/MPI/geospatial environment')
class NativeGridAuxiliaryTests(unittest.TestCase):
    def setUp(self):
        """Prepare the isolated fixtures required by each regression."""
        from mpi4py import MPI
        from hermes_d.modules import grid
        self.comm = MPI.COMM_WORLD
        self.grid_module = grid
        directory = tempfile.mkdtemp(prefix='hermes-grid-test-') if self.comm.rank == 0 else None
        self.root = Path(self.comm.bcast(directory, root=0))
        self.grids = []
        self.patches = [patch.object(grid, 'log_message'), patch.object(grid, 'record_time')]
        for item in self.patches:
            item.start()

    def tearDown(self):
        """Close test handles and remove shared temporary fixture files."""
        for grid in self.grids:
            grid.close()
        for item in self.patches:
            item.stop()
        self.comm.Barrier()
        if self.comm.rank == 0:
            shutil.rmtree(self.root)
        self.comm.Barrier()

    def options(self, kind='regular', directory=None):
        """
        Build a small domain configuration for the regression.

        Parameters
        ----------
        kind : str, optional
            Projection/domain type used for the small native grid.
        directory : pathlib.Path or None, optional
            Temporary auxiliary directory; None uses the scenario root.

        Returns
        -------
        types.SimpleNamespace
            Small domain configuration for this test scenario.
        """
        values = dict(domain_type=kind, domain_name=None, auxiliary_files_path=str(directory or self.root),
                      vertical_description=array([100.]), lat_orig=40., lon_orig=0., inc_lat=.1, inc_lon=.1,
                      n_lat=4, n_lon=4, centre_lat=40., centre_lon=0., west_boundary=-2., south_boundary=-2.,
                      inc_rlat=1., inc_rlon=1., lat_1=30., lat_2=60., lat_0=40., lon_0=0.,
                      nx=4, ny=4, inc_x=1000., inc_y=1000., x_0=0., y_0=0., lat_ts=40.)
        if kind == 'global':
            values.update(inc_lat=45., inc_lon=60.)
        return SimpleNamespace(**values)

    def select(self, options):
        """
        Select a native grid and register it for cleanup.

        Parameters
        ----------
        options : object
            Small domain configuration passed to the real grid-selection workflow.

        Returns
        -------
        Nes
            Native selected grid, also tracked for teardown cleanup.
        """
        grid = self.grid_module.select_grid(self.comm, options)
        self.grids.append(grid)
        return grid

    def fingerprints(self, directory):
        """
        Fingerprint temporary auxiliary files on the master and share results.

        Parameters
        ----------
        directory : pathlib.Path or None
            Temporary auxiliary directory; None uses the scenario root.

        Returns
        -------
        dict
            Auxiliary filenames mapped to SHA-256 values shared across ranks.
        """
        import hashlib
        result = None
        if self.comm.rank == 0:
            result = {item.name: hashlib.sha256(item.read_bytes()).hexdigest() for item in Path(directory).iterdir()}
        return self.comm.bcast(result, root=0)

    def test_creation_and_reuse_for_supported_grid_types(self):
        """Verify creation and reuse for supported grid types."""
        for kind in ['global', 'regular', 'rotated', 'lcc', 'mercator']:
            with self.subTest(kind=kind):
                directory = self.root / kind
                if self.comm.rank == 0:
                    directory.mkdir()
                self.comm.Barrier()
                options = self.options(kind, directory)
                created = self.select(options)
                before = self.fingerprints(directory)
                with patch.object(self.grid_module, 'create_grid', side_effect=AssertionError('cache rebuilt')):
                    reused = self.select(options)
                self.assertEqual(created.get_full_shape(), reused.get_full_shape())
                self.assertEqual(created.get_grid_configuration(), reused.get_grid_configuration())
                self.assertIn('nes_grid_configuration', reused.global_attrs)
                self.assertEqual(before, self.fingerprints(directory))

    def test_rotated_nested_creation_and_reuse(self):
        """Verify rotated nested creation and reuse."""
        directory = self.root / 'nested'
        if self.comm.rank == 0:
            directory.mkdir()
        self.comm.Barrier()
        parent = self.select(self.options('rotated'))
        parent.close()
        options = self.options('rotated_nested', directory)
        options.parent_grid_path = str(self.root / 'grid.nc')
        options.parent_ratio = 2
        options.i_parent_start = 2
        options.j_parent_start = 2
        options.n_rlat = 4
        options.n_rlon = 4
        self.select(options)
        before = self.fingerprints(directory)
        self.select(options)
        self.assertEqual(before, self.fingerprints(directory))

    def assert_incompatible(self, change, message):
        """
        Check that a changed configuration fails without rewriting auxiliaries.

        Parameters
        ----------
        change : callable
            In-place configuration mutation expected to invalidate the cached grid.
        message : str
            Regular expression required in the incompatibility diagnostic.

        Returns
        -------
        None
        """
        options = self.options()
        self.select(options).close()
        before = self.fingerprints(self.root)
        change(options)
        with self.assertRaisesRegex(ValueError, message):
            self.select(options)
        self.assertEqual(before, self.fingerprints(self.root))

    def test_same_shape_different_origin(self):
        """Verify same shape different origin."""
        self.assert_incompatible(lambda options: setattr(options, 'lat_orig', 41.), r'axis lat\.first')

    def test_same_shape_different_resolution(self):
        """Verify same shape different resolution."""
        self.assert_incompatible(lambda options: setattr(options, 'inc_lon', .2), r'axis lon\.')

    def test_same_shape_different_projection(self):
        """Verify same shape different projection."""
        self.assert_incompatible(lambda options: setattr(options, 'domain_type', 'mercator'), 'projection')

    def test_geometries_with_same_global_bounds_are_rejected(self):
        """Verify geometries with same global bounds are rejected."""
        import geopandas as gpd
        from shapely.affinity import translate
        options = self.options()
        self.select(options).close()
        filename = self.root / 'grid.geojson'
        if self.comm.rank == 0:
            frame = gpd.read_file(filename)
            # An interior cell can move without changing the overall domain bounds.
            frame.loc[5, 'geometry'] = translate(frame.loc[5, 'geometry'], xoff=.01)
            frame.to_file(filename, driver='GeoJSON')
        self.comm.Barrier()
        before = self.fingerprints(self.root)
        with patch.object(self.grid_module.hermes_d, 'DEBUG', True):
            with self.assertRaisesRegex(ValueError, 'geometry mismatch'):
                self.select(options)
        self.assertEqual(before, self.fingerprints(self.root))

    def test_missing_paired_geometry_is_not_rebuilt(self):
        """Verify missing paired geometry is not rebuilt."""
        options = self.options()
        self.select(options).close()
        if self.comm.rank == 0:
            (self.root / 'grid.geojson').unlink()
        self.comm.Barrier()
        with self.assertRaisesRegex(ValueError, 'Missing paired grid GeoJSON'):
            self.select(options)
        self.assertFalse((self.root / 'grid.geojson').exists())


if __name__ == '__main__':
    unittest.main()
