"""HERMES delegates global grid compatibility to the canonical NES API."""
from os import path
from types import SimpleNamespace
from unittest.mock import Mock
import unittest

from hermes_d.tests.test_simulation_dates import load_definition
from hermes_d.tests.test_spatial_proxy_support import CollectiveGroup, RankComm


class GridComm(RankComm):
    def Get_rank(self):
        """
        Return the simulated communicator rank.

        Returns
        -------
        int
            Zero-based rank of the simulated communicator.
        """
        return self.rank

    def bcast(self, value, root=0):
        """
        Return the root payload after simulated collective participation.

        Parameters
        ----------
        value : object
            Payload contributed to the simulated collective.
        root : int, optional
            Rank supplying the broadcast payload.

        Returns
        -------
        object
            Payload contributed by the root rank.
        """
        return self.allgather(value)[root]


class GridConfigurationTests(unittest.TestCase):
    def options(self, kind='regular'):
        """
        Build a small domain configuration for the regression.

        Parameters
        ----------
        kind : str, optional
            Projection/domain type used for the small native grid.

        Returns
        -------
        types.SimpleNamespace
            Small domain configuration for this test scenario.
        """
        return SimpleNamespace(domain_type=kind, n_lat=2, n_lon=2, nx=2, ny=2,
                               lat_orig=0., lon_orig=0., inc_lat=1., inc_lon=1.,
                               x_0=0., y_0=0., inc_x=1000., inc_y=1000.,
                               lat_1=30., lat_2=60., lat_0=40., lon_0=0., lat_ts=40.,
                               centre_lat=40., centre_lon=0., south_boundary=-.5, west_boundary=-.5,
                               inc_rlat=1., inc_rlon=1., n_rlat=2, n_rlon=2, parent_ratio=2,
                               i_parent_start=2, j_parent_start=2, parent_grid_path='/unused/parent.nc',
                               domain_name=None, auxiliary_files_path='/unused', vertical_description=[100.])

    def namespace(self):
        """
        Prepare collaborators for the actual HERMES grid helpers.

        Returns
        -------
        dict
            Controlled globals used to load the real HERMES grid helpers.
        """
        namespace = dict(path=path, BALANCED=True, hermes_d=SimpleNamespace(DEBUG=False),
                         log_message=Mock(), get_time_stamp=lambda: 0, record_time=Mock(), create_nes=Mock())
        for name in ['_grid_configuration_arguments', '_check_grid_configuration_auxiliary', 'create_grid']:
            namespace[name] = load_definition('hermes_d/modules/grid.py', name, namespace)
        return namespace

    def test_creation_and_validation_forward_identical_nes_options(self):
        """Verify creation and validation forward identical NES options."""
        for kind in ['regular', 'global', 'rotated', 'rotated_nested', 'lcc', 'mercator']:
            with self.subTest(kind=kind):
                namespace = self.namespace()
                grid = Mock()
                options = self.options(kind)
                namespace['create_grid']('comm', options)
                creation = dict(namespace['create_nes'].call_args.kwargs)
                for key in ['comm', 'info', 'times', 'balanced']:
                    del creation[key]
                namespace['_check_grid_configuration_auxiliary'](grid, options, None, 'grid.nc')
                grid.validate_grid_configuration.assert_called_once_with(**creation)
                self.assertEqual(namespace['create_nes'].call_count, 1)  # only explicit creation above

    def test_validation_does_not_recreate_grid(self):
        """Verify validation does not recreate grid."""
        namespace = self.namespace()
        grid = Mock()
        namespace['_check_grid_configuration_auxiliary'](grid, self.options(), None, 'grid.nc')
        namespace['create_nes'].assert_not_called()

    def test_old_installed_nes_reports_missing_api_not_a_bad_cache(self):
        """Verify old installed NES reports missing api not a bad cache."""
        namespace = self.namespace()
        with self.assertRaisesRegex(RuntimeError, 'update NES from the bundled source'):
            namespace['_check_grid_configuration_auxiliary'](SimpleNamespace(), self.options(), None, 'grid.nc')
        namespace['create_nes'].assert_not_called()

    def test_nes_error_preserves_expected_found_diagnostic_and_file_policy(self):
        """Verify NES error preserves expected found diagnostic and file policy."""
        namespace = self.namespace()
        grid = Mock()
        grid.validate_grid_configuration.side_effect = ValueError('lat.first: expected 40.5, found 0.5')
        with self.assertRaisesRegex(ValueError, 'expected 40.5, found 0.5.*not modified or regenerated'):
            namespace['_check_grid_configuration_auxiliary'](grid, self.options(), None, 'grid.nc')
        namespace['create_nes'].assert_not_called()

    def test_missing_grid_uses_normal_creation_path(self):
        """Verify missing grid uses normal creation path."""
        namespace = self.namespace()
        grid = Mock()
        grid.cell_measures, grid.global_attrs = {'cell_area': {}}, {}
        grid.master, grid.comm = True, GridComm(CollectiveGroup(1), 0)
        namespace['create_nes'].return_value = grid
        namespace['path'] = SimpleNamespace(join=path.join, exists=lambda filename: False)
        select = load_definition('hermes_d/modules/grid.py', 'select_grid', namespace)
        self.assertIs(select(grid.comm, self.options()), grid)
        namespace['create_nes'].assert_called_once()
        grid.validate_grid_configuration.assert_not_called()
        grid.to_netcdf.assert_called_once_with('/unused/grid.nc', serial=False)

    def test_incompatible_cache_does_not_enter_creation_or_write_paths(self):
        """Verify incompatible cache does not enter creation or write paths."""
        namespace = self.namespace()
        grid = Mock()
        grid.validate_grid_configuration.side_effect = ValueError('wrong origin')
        namespace['open_netcdf'] = Mock(return_value=grid)
        namespace['path'] = SimpleNamespace(join=path.join, exists=lambda filename: True)
        select = load_definition('hermes_d/modules/grid.py', 'select_grid', namespace)
        with self.assertRaisesRegex(ValueError, 'wrong origin'):
            select(GridComm(CollectiveGroup(1), 0), self.options())
        namespace['create_nes'].assert_not_called()
        grid.to_netcdf.assert_not_called()
        grid.write_shapefile.assert_not_called()


if __name__ == '__main__':
    unittest.main()
