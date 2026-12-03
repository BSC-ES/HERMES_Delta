"""Verify SEIE selection through reconciliation and final small-grid allocation."""
from gc import collect
from types import SimpleNamespace
from unittest.mock import Mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.affinity import translate
from shapely.geometry import box

from hermes_d.tests.test_simulation_dates import load_definition


@pytest.fixture
def run_eligibility_case(tmp_path):
    """
    Prepare real sector methods with tiny CSVs and a two-cell in-memory grid.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary location for synthetic inventory CSVs.

    Returns
    -------
    callable
        Runner returning selected/reconciled inventories and final cell contributions.
    """
    namespace = {name: getattr(np, name) for name in ['any', 'isnan', 'isfinite', 'zeros', 'nan_to_num', 'float64']}
    namespace.update(DataFrame=pd.DataFrame, Series=pd.Series, read_csv=pd.read_csv, precision=np.float64,
                     GeoDataFrame=gpd.GeoDataFrame, sjoin=gpd.sjoin, translate=translate,
                     collect=collect, log_message=Mock())
    sector_type = load_definition('hermes_d/modules/sectors/sector_default.py', 'Sector', namespace)

    def run(
        enabled,
        available,
        mixed=False,
        multiple_sources=False,
        missing_pair=False,
        source_code=None,
        legacy_flag=None,
    ):
        """
        Execute production inventory selection, reconciliation and horizontal allocation.

        Parameters
        ----------
        enabled : bool
            Enable the target SEIE activity in ES51; otherwise disable it in ES42.
        available : bool
            Supply an LPS file containing sources for the target activity.
        mixed : bool, optional
            Include the disabled ES42 pair alongside the enabled ES51 pair.
        multiple_sources : bool, optional
            Split the eligible point amounts between two distinct sources.
        missing_pair : bool, optional
            Supply an LPS file with no eligible source for the enabled target pair.

        Returns
        -------
        tuple
            Selected SEIE, selected LPS, reconciled SEIE, allocated point amounts and
            final pollutant arrays, in the synthetic inventories' annual units.
        """
        sector = sector_type.__new__(sector_type)
        sector.master = True
        sector.pollutants = ['nox', 'co2']
        sector.nuts2_list = ['ES42', 'ES51']
        sector.only_horizontal = True
        sector.mass = True
        sector.comm = Mock()
        sector.comm.bcast.side_effect = lambda value, root=0: value
        sector.comm.allgather.side_effect = lambda value: [value]
        sector.data_paths = {'SEIE': str(tmp_path / 'seie.csv')}
        common = {
            'CONS': True,
            'spatial_proxy': 'population',
            'proxy_code': '',
            'P_day': 'D',
            'P_month': None,
            'P_week': None,
            'P_hour': 'H',
            'P_spec': 'S',
            'P_vert': 'V',
        }
        # A distinct enabled activity keeps the sector nonempty in disabled-only cases.
        rows = [dict(common, SNAP_activity='040101', NUTS2_code='ES51', nox=2., co2=200.)]
        rows.append(dict(common, SNAP_activity='030310', NUTS2_code='ES51' if enabled else 'ES42',
                         CONS=enabled, nox=1., co2=100.))
        if mixed:
            rows.append(dict(common, SNAP_activity='030310', NUTS2_code='ES42', CONS=False, nox=1., co2=100.))
        if legacy_flag is not None:
            for row in rows:
                row['is_point_source'] = legacy_flag
        pd.DataFrame(rows).to_csv(sector.data_paths['SEIE'], index=False)
        if available:
            sector.data_paths['Point_Sources'] = str(tmp_path / 'lps.csv')
            point_common = {'CONS': True, 'SNAP_activity': '030310', 'Latitude': .5, 'height': 10.,
                            'plume_rise_factor': 1., 'P_day': 'D', 'P_month': None, 'P_week': None,
                            'P_hour': 'H', 'P_spec': 'S'}
            points = [dict(point_common, Code='PRTR-07314', NUTS2_code='ES42', Longitude=.5,
                           nox=.125, co2=30.26)] if not enabled or mixed or missing_pair else []
            if enabled and not missing_pair:
                points.append(dict(point_common, Code='LPS-enabled-source', NUTS2_code='ES51', Longitude=2.5,
                                   nox=.25, co2=60.))
                if multiple_sources:
                    points[-1].update(nox=.1, co2=20.)
                    points.append(
                        dict(
                            point_common,
                            Code='PRTR-second-enabled-source',
                            NUTS2_code='ES51',
                            Longitude=2.5,
                            nox=.15,
                            co2=40.,
                        )
                    )
            if source_code is not None:
                points[0]['Code'] = source_code
            pd.DataFrame(points).to_csv(sector.data_paths['Point_Sources'], index=False)
        sector.grid = SimpleNamespace(
            lev={'data': np.array([100.])}, lat={'data': np.array([.5])}, lon={'data': np.array([.5, 2.5])},
            shapefile=gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1), box(2, 0, 3, 1)], crs='EPSG:4326')
            .rename_axis('FID'))
        sector.proxies = SimpleNamespace(global_attrs={'nuts_2_list': ['ES42', 'ES51']},
                                         variables={'population': {'data': np.array([[[[1., 0.]], [[0., 1.]]]])}})
        sector.sector_info = sector.get_sector_info()
        selected_seie = sector.sector_info.copy(deep=True)
        sector.point_sources = sector.get_point_sources()
        selected_points = None if sector.point_sources is None else sector.point_sources.copy(deep=True)
        if sector.point_sources is not None:
            sector.point_sources_corrections(consistency=True)
        reconciled = sector.sector_info.copy(deep=True)
        # Surface/only-horizontal preparation uses the same keys as HermesDelta.
        sector.sector_info['level'] = 0
        sector.sector_info = sector.sector_info.drop(columns='P_vert')
        if sector.point_sources is not None:
            sector.point_sources['level'] = 0
            sector.point_sources = sector.point_sources.drop(columns=['height', 'plume_rise_factor'])
        sector.update_sector_info()
        point_amounts = None
        if sector.point_sources is not None:
            point_amounts = sector.allocate_point_sources().copy(deep=True)
        regional = sector.distribute_temporally(sector.sector_info, 0)
        points = sector.distribute_temporally(sector.point_sources, 0)
        output = sector.distribute_horizontally(regional, points)
        return selected_seie, selected_points, reconciled, point_amounts, output

    run.log_message = namespace['log_message']
    return run


@pytest.mark.parametrize('enabled,available,mixed', [
    pytest.param(False, True, False, id='LPS-001-disabled-with-LPS'),
    pytest.param(True, True, True, id='LPS-002-same-SNAP-mixed-regions'),
    pytest.param(True, True, False, id='LPS-003-enabled-with-LPS'),
    pytest.param(True, False, False, id='LPS-004-enabled-without-LPS-file'),
    pytest.param(False, False, False, id='LPS-005-disabled-without-LPS'),
])
def test_seie_activity_region_eligibility(run_eligibility_case, enabled, available, mixed):
    """
    Protect eligibility and quantitative emission budgets across the five scenarios.

    Parameters
    ----------
    run_eligibility_case : callable
        Real inventory-to-grid workflow using small synthetic inputs.
    enabled : bool
        Target activity is enabled in SEIE.
    available : bool
        LPS file is available for the target activity.
    mixed : bool
        Same SNAP is enabled in ES51 but disabled in ES42.
    """
    selected, selected_points, reconciled, point_amounts, output = run_eligibility_case(enabled, available, mixed)
    assert ('030310', 'ES42') not in selected.index
    if enabled:
        assert ('030310', 'ES51') in selected.index
    if enabled and available:
        assert reconciled.loc[('030310', 'ES51'), ['nox', 'co2']].tolist() == pytest.approx([.75, 40.])
        assert point_amounts.xs(1, level='FID')[['nox', 'co2']].sum().tolist() == pytest.approx([.25, 60.])
    else:
        assert selected_points is None or selected_points.empty
    # Enabled budgets remain unchanged in the right-hand cell, including the control activity.
    assert output['nox']['data'][0, 0, 0, 1] == pytest.approx(3. if enabled else 2.)
    assert output['co2']['data'][0, 0, 0, 1] == pytest.approx(300. if enabled else 200.)
    # Disabled activity-region pairs must contribute zero in the final output.
    assert output['nox']['data'][0, 0, 0, 0] == 0.
    assert output['co2']['data'][0, 0, 0, 0] == 0.


def test_multiple_sources_in_eligible_pair_are_preserved(run_eligibility_case):
    """
    Retain both eligible plants and their summed budget while excluding disabled pairs.

    Parameters
    ----------
    run_eligibility_case : callable
        Real inventory-to-grid workflow using small synthetic inputs.
    """
    _, selected, reconciled, points, output = run_eligibility_case(
        enabled=True, available=True, mixed=True, multiple_sources=True)
    assert selected['Code'].tolist() == ['LPS-enabled-source', 'PRTR-second-enabled-source']
    assert selected[['nox', 'co2']].sum().tolist() == pytest.approx([.25, 60.])
    assert reconciled.loc[('030310', 'ES51'), ['nox', 'co2']].tolist() == pytest.approx([.75, 40.])
    assert points.xs(1, level='FID')[['nox', 'co2']].sum().tolist() == pytest.approx([.25, 60.])
    assert output['nox']['data'].ravel().tolist() == pytest.approx([0., 3.])
    assert output['co2']['data'].ravel().tolist() == pytest.approx([0., 300.])


@pytest.mark.parametrize('consistency', [True, False])
@pytest.mark.parametrize('seie,lps,prtr,expected_prtr,residual', [
    (100., 60., 80., 40., 0.),
    (100., 60., 40., 40., 0.),
    (120., 60., 40., 40., 20.),
    (0., 0., 40., 0., 0.),
    (50., 60., 40., 0., 0.),
    (50., 60., 0., 0., 0.),
])
def test_prtr_only_reconciliation(consistency, seie, lps, prtr, expected_prtr, residual):
    """Preserve LPS and scale multiple PRTR records per pollutant only when requested."""
    namespace = {'collect': collect, 'log_message': Mock()}
    sector_type = load_definition('hermes_d/modules/sectors/sector_default.py', 'Sector', namespace)
    sector = sector_type.__new__(sector_type)
    sector.master = True
    sector.pollutants = ['nox', 'co2']
    sector.comm = Mock()
    sector.comm.bcast.side_effect = lambda value, root=0: value
    index = pd.MultiIndex.from_tuples(
        [('01', 'ES51'), ('02', 'ES51')],
        names=['SNAP_activity', 'NUTS2_code'],
    )
    sector.sector_info = pd.DataFrame({'nox': [seie, 77.], 'co2': [200., 88.]}, index=index)
    sector.point_sources = pd.DataFrame(
        {'Code': ['LPS-1', 'PRTR-1', 'PRTR-2'], 'nox': [lps, prtr / 4, prtr * 3 / 4],
         'co2': [20., 10., 10.]}, index=index.take([0, 0, 0]))
    sector.point_sources_corrections(consistency)
    assert sector.point_sources['nox'].tolist() == pytest.approx(
        [lps, (expected_prtr if consistency else prtr) / 4,
         (expected_prtr if consistency else prtr) * 3 / 4])
    assert sector.sector_info['nox'].tolist() == pytest.approx([residual, 77.])
    assert sector.point_sources['co2'].tolist() == [20., 10., 10.]
    assert sector.sector_info['co2'].tolist() == [160., 88.]


@pytest.mark.parametrize('code', ['plant-1', 'LPS-', 'PRTR-', 'LSP-1', 'PRTR-a b', ''])
def test_invalid_point_source_codes_rejected(run_eligibility_case, code):
    """Reject unknown origins and empty or whitespace-containing IDs at file read."""
    with pytest.raises(ValueError, match='Invalid point-source Code.*row 2'):
        run_eligibility_case(True, True, source_code=code)


@pytest.mark.parametrize('code', ['LPS-123', 'PRTR-123'])
def test_valid_point_source_codes_accepted(run_eligibility_case, code):
    """Accept both explicit origins independently of legacy SEIE flags."""
    _, points, _, _, _ = run_eligibility_case(True, True, source_code=code, legacy_flag=False)
    assert points['Code'].tolist() == [code]
