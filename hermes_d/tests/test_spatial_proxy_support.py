"""Required-proxy validation with real arrays and synchronized rank stand-ins."""
from concurrent.futures import ThreadPoolExecutor
from threading import Condition
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from hermes_d.tests.test_simulation_dates import load_definition


class CollectiveGroup:
    """Model blocking allgather participation; never return before every rank joins."""
    def __init__(self, size):
        """
        Initialize isolated collective state for the regression fixture.

        Parameters
        ----------
        size : int
            Number of simulated ranks sharing the collective state.

        Returns
        -------
        None
        """
        self.size = size
        self.condition = Condition()
        self.calls = {}

    def gather(self, rank, call, value):
        """
        Wait for and return every simulated rank contribution.

        Parameters
        ----------
        rank : int
            Zero-based simulated rank.
        call : int
            Collective-call index used to align participating ranks.
        value : object
            Payload contributed to the simulated collective.

        Returns
        -------
        list
            Payloads from every participating simulated rank, in rank order.
        """
        with self.condition:
            values = self.calls.setdefault(call, {})
            values[rank] = value
            self.condition.notify_all()
            if not self.condition.wait_for(lambda: len(values) == self.size, timeout=3):
                raise RuntimeError("Collective participation mismatch")
            return [values[index] for index in range(self.size)]


class RankComm:
    def __init__(self, group, rank):
        """
        Initialize isolated collective state for the regression fixture.

        Parameters
        ----------
        group : object
            Shared synchronization and payload state for the simulated communicator.
        rank : int
            Zero-based simulated rank.

        Returns
        -------
        None
        """
        self.group, self.rank, self.calls = group, rank, 0

    def allgather(self, value):
        """
        Contribute to the next synchronized allgather call.

        Parameters
        ----------
        value : object
            Payload contributed to the simulated collective.

        Returns
        -------
        list
            Payloads from every participating simulated rank, in rank order.
        """
        call = self.calls
        self.calls += 1
        return self.group.gather(self.rank, call, value)

    def Barrier(self):
        """Synchronize the simulated ranks without an application payload."""
        self.allgather(None)


class SpatialProxySupportTests(unittest.TestCase):
    def setUp(self):
        """Prepare the isolated fixtures required by each regression."""
        namespace = {name: getattr(np, name) for name in [
            'zeros', 'isfinite', 'nan_to_num', 'float64']}
        namespace.update(DataFrame=pd.DataFrame, Series=pd.Series)
        self.sector_type = load_definition('hermes_d/modules/sectors/sector_default.py', 'Sector', namespace)

    def emissions(self, amount=100., proxy='population', region='R'):
        """
        Build regional emissions for one required region/proxy pair.

        Parameters
        ----------
        amount : float, optional
            Regional pollutant amount used by the allocation fixture.
        proxy : str, optional
            Required spatial proxy name.
        region : str, optional
            Inventory NUTS2 identifier.

        Returns
        -------
        pandas.DataFrame
            Regional amounts indexed by region, proxy and level.
        """
        index = pd.MultiIndex.from_tuples([(region, proxy, 0)],
                                          names=['NUTS2_code', 'spatial_proxy', 'level'])
        return pd.DataFrame({'p': [amount]}, index=index)

    def sector(self, weights, comm=None, regions=None, variables=None):
        """
        Build a sector fixture using the actual source methods.

        Parameters
        ----------
        weights : array_like
            Local proxy weights for the controlled one-cell grid.
        comm : object or None, optional
            Simulated communicator; None creates a one-rank communicator.
        regions : list of str or None, optional
            Proxy region metadata; None supplies the default fixture region.
        variables : dict or None, optional
            Proxy variables; None creates the default local population proxy.

        Returns
        -------
        object
            Sector fixture with actual methods and controlled grid/proxy collaborators.
        """
        sector = self.sector_type.__new__(self.sector_type)
        sector.comm = comm or RankComm(CollectiveGroup(1), 0)
        sector.pollutants = ['p']
        sector.mass = True
        sector.point_sources = None
        sector.only_horizontal = False
        sector.grid = SimpleNamespace(lev={'data': np.array([10.])}, lat={'data': np.array([0.])},
                                      lon={'data': np.array([0.])})
        sector.proxies = SimpleNamespace(
            global_attrs={'nuts_2_list': ['R'] if regions is None else regions},
            variables={'population': {'data': np.array(weights).reshape(1, 1, 1, 1)}}
            if variables is None else variables)
        return sector

    def test_positive_global_support_distributes_emissions(self):
        """Verify positive global support distributes emissions."""
        sector = self.sector([1.])
        result = sector.distribute_horizontally(self.emissions(), None)
        self.assertEqual(result['p']['data'].sum(), 100.)
        self.assertEqual(sector.proxy_totals[('R', 'population')], 1.)

    def test_zero_emissions_do_not_require_proxy_or_region(self):
        """Verify zero emissions do not require proxy or region."""
        for amount in [0., None]:
            with self.subTest(amount=amount):
                sector = self.sector([0.], regions=[], variables={})
                emissions = self.emissions(0.) if amount is not None else None
                result = sector.distribute_horizontally(emissions, None)
                self.assertEqual(result['p']['data'].sum(), 0.)
                self.assertEqual(sector.proxy_totals, {})

    def test_unused_zero_or_missing_support_is_allowed(self):
        """Verify unused zero or missing support is allowed."""
        sector = self.sector([1.])
        inventory = pd.concat([self.emissions(), self.emissions(0., proxy='missing', region='unused')])
        result = sector.distribute_horizontally(inventory, None)
        self.assertEqual(result['p']['data'].sum(), 100.)
        self.assertEqual(set(sector.proxy_totals), {('R', 'population')})

    def test_zero_total_missing_variable_and_missing_region_raise(self):
        """Verify zero total missing variable and missing region raise."""
        cases = [self.sector([0.]), self.sector([1.], variables={}), self.sector([1.], regions=['other'])]
        for sector in cases:
            with self.subTest(sector=sector):
                with self.assertRaisesRegex(ValueError, "NUTS2='R', proxy='population'"):
                    sector.distribute_horizontally(self.emissions(), None)
                self.assertEqual(sector.comm.calls, 2)  # fail before the allocation barrier

    def test_invalid_weights_and_shapes_raise(self):
        """Verify invalid weights and shapes raise."""
        for weights in [np.nan, np.inf, -1.]:
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, 'finite and nonnegative'):
                    self.sector([weights]).validate_spatial_proxy_support(self.emissions())
        sector = self.sector([1.], variables={'population': {'data': np.ones((1, 1, 2, 2))}})
        with self.assertRaisesRegex(ValueError, 'invalid proxy shape'):
            sector.validate_spatial_proxy_support(self.emissions())

    def run_ranks(self, sectors, inventories):
        """
        Execute synchronized rank fixtures concurrently and collect their results.

        Parameters
        ----------
        sectors : list of object
            Rank-local sector fixtures to execute concurrently.
        inventories : list of pandas.DataFrame
            Regional inputs aligned with the sector/rank fixtures.

        Returns
        -------
        list
            Allocation outputs or captured ValueError messages in rank order.
        """
        def execute(sector, inventory):
            """
            Run the actual horizontal allocation and capture rank-local errors.

            Parameters
            ----------
            sector : object
                Sector fixture executing the actual allocation method.
            inventory : pandas.DataFrame
                Regional emissions passed to the fixture allocation.

            Returns
            -------
            dict or str
                Allocation result or captured error text for this rank.
            """
            try:
                return sector.distribute_horizontally(inventory, None)
            except ValueError as error:
                return str(error)
        with ThreadPoolExecutor(max_workers=len(sectors)) as executor:
            futures = [executor.submit(execute, sector, inventory) for sector, inventory in zip(sectors, inventories)]
            return [future.result(timeout=5) for future in futures]

    def test_zero_local_support_with_positive_remote_support_is_valid(self):
        """Verify zero local support with positive remote support is valid."""
        group = CollectiveGroup(2)
        sectors = [self.sector([weight], RankComm(group, rank)) for rank, weight in enumerate([0., 1.])]
        results = self.run_ranks(sectors, [self.emissions(), self.emissions()])
        self.assertEqual([result['p']['data'].sum() for result in results], [0., 100.])
        for sector in sectors:
            self.assertEqual(sector.proxy_totals[('R', 'population')], 1.)

    def test_zero_global_support_fails_on_every_rank(self):
        """Verify zero global support fails on every rank."""
        group = CollectiveGroup(2)
        sectors = [self.sector([0.], RankComm(group, rank)) for rank in range(2)]
        # Rank 1 has no local requirement, but must still receive the shared error.
        results = self.run_ranks(sectors, [self.emissions(), self.emissions(0.)])
        self.assertEqual(results[0], results[1])
        self.assertIn('global proxy_total=0.0', results[0])
        self.assertEqual([sector.comm.calls for sector in sectors], [2, 2])

    def test_missing_proxy_on_one_rank_fails_on_every_rank(self):
        """Verify missing proxy on one rank fails on every rank."""
        group = CollectiveGroup(2)
        sectors = [self.sector([1.], RankComm(group, 0)),
                   self.sector([1.], RankComm(group, 1), variables={})]
        results = self.run_ranks(sectors, [self.emissions(), self.emissions()])
        self.assertEqual(results[0], results[1])
        self.assertIn('required spatial proxy unavailable', results[0])
        self.assertEqual([sector.comm.calls for sector in sectors], [2, 2])

    def test_annual_inventory_validation_precedes_temporal_scaling(self):
        """Verify annual inventory validation precedes temporal scaling."""
        sector = self.sector([0.])
        inventory = self.emissions().reset_index()
        inventory['SNAP_activity'] = 'A'
        inventory['proxy_code'] = ''
        inventory['P_temp'] = 'T_0001'
        sector.sector_info = inventory.set_index(['SNAP_activity', 'NUTS2_code'])
        with self.assertRaisesRegex(ValueError, 'global proxy_total=0.0'):
            sector.update_sector_info()
        self.assertFalse(getattr(sector, '_spatial_proxies_validated', False))

    def test_prepared_inventory_reuses_validation_for_each_timestep(self):
        """Verify prepared inventory reuses validation for each timestep."""
        sector = self.sector([1.])
        inventory = self.emissions().reset_index()
        inventory['SNAP_activity'] = 'A'
        inventory['proxy_code'] = ''
        inventory['P_temp'] = 'T_0001'
        sector.sector_info = inventory.set_index(['SNAP_activity', 'NUTS2_code'])
        sector.update_sector_info()
        self.assertTrue(sector._spatial_proxies_validated)
        self.assertEqual(sector.comm.calls, 2)
        result = sector.distribute_horizontally(self.emissions(0.), None)
        self.assertEqual(result['p']['data'].sum(), 0.)
        self.assertEqual(sector.comm.calls, 3)  # only the existing allocation barrier


if __name__ == '__main__':
    unittest.main()
