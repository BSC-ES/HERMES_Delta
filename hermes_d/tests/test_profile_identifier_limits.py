"""Boundary checks only where temporal merging relies on four-digit text order."""
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from hermes_d.tests.test_simulation_dates import load_definition


@pytest.fixture
def temporal():
    """
    Load the real temporal class without native imports or file I/O.

    Returns
    -------
    object
        Temporal fixture with a controlled timezone lookup.
    """
    cls = load_definition('hermes_d/modules/temporal/temporal.py', 'TemporalDelta',
                          dict(DataFrame=pd.DataFrame, MultiIndex=pd.MultiIndex, concat=pd.concat,
                               dict_to_ordered_str=str))
    obj = cls.__new__(cls)
    obj.holidays = False
    obj.profiles_paths = {'nuts2_info': 'unused'}
    obj.__add_tzid_column__ = Mock(side_effect=lambda filename, frame: frame.assign(tzid='UTC'))
    return obj


def inventory(count):
    """
    Build distinct regional daily combinations using only compact strings.

    Parameters
    ----------
    count : int
        Number of unique daily profile combinations.

    Returns
    -------
    pandas.DataFrame
        Regional inventory with no scientific calculations required.
    """
    return pd.DataFrame(dict(P_day=[f'D{i}' for i in range(count)], P_month=None,
                             P_week=None, P_hour='H', SNAP_activity='A', NUTS2_code='R')).set_index(
                                 ['SNAP_activity', 'NUTS2_code'])


@pytest.mark.parametrize('family', ['day', 'month_week'])
@pytest.mark.parametrize('count', [9998, 9999, 10000])
def test_regional_boundary_before_lps_merge(temporal, count, family):
    """
    Accept the supported regional range and reject the first excessive combination.

    Parameters
    ----------
    temporal : object
        Temporal fixture using production grouping and identifier generation.
    count : int
        Distinct regional combinations around the 9999 supported boundary.
    family : str
        Daily or monthly/weekly temporal family.
    """
    frame = inventory(count)
    if family == 'month_week':
        frame['P_month'] = frame['P_day']
        frame['P_day'] = None
        frame['P_week'] = 'W'
    if count > 9999:
        with pytest.raises(ValueError, match='SEIE temporal.*requested 10000.*maximum supported is 9999'):
            temporal.__get_final_temp_profile__(frame, family, merging_point_sources=True)
    else:
        _, mapping = temporal.__get_final_temp_profile__(frame, family, merging_point_sources=True)
        assert len(mapping) == count
        assert mapping.index[0] == 'T_0001'
        assert mapping.index[-1] == f'T_{count:04d}'


def test_merge_offset_boundary_and_direct_overflow(temporal):
    """
    Protect direct merge calls and preserve keyed point IDs beyond the regional limit.

    Parameters
    ----------
    temporal : object
        Temporal fixture using the unchanged offset formula.
    """
    regional = pd.DataFrame(index=[f'T_{i:04d}' for i in range(1, 10001)]).sort_index()
    points = pd.DataFrame({'P_day': ['point']}, index=['T_0001'])
    source = pd.DataFrame({'P_temp': ['T_0001']})
    with pytest.raises(ValueError, match='requested 10000'):
        temporal.__unify_seie_lps_mapping__(regional, points, source)
    assert source.P_temp.tolist() == ['T_0001']
    combined, sources = temporal.__unify_seie_lps_mapping__(
        regional.drop(index='T_10000'), points, source)
    assert sources.P_temp.tolist() == ['T_10000']
    assert combined.index.is_unique
    assert combined.loc['T_10000', 'P_day'] == 'point'


def test_unmerged_temporal_ids_have_no_artificial_limit(temporal):
    """
    Preserve larger mappings when the text-tail LPS offset is not used.

    Parameters
    ----------
    temporal : object
        Temporal fixture using production grouping and identifier generation.
    """
    emissions, mapping = temporal.__get_final_temp_profile__(inventory(10000), 'day')
    assert len(mapping) == 10000
    assert 'T_10000' in mapping.index
    assert emissions.P_temp.nunique() == 10000
    unchanged, _ = temporal.__unify_seie_lps_mapping__(
        mapping, mapping.iloc[:0], pd.DataFrame({'P_temp': pd.Series(dtype=str)}))
    assert len(unchanged) == 10000
    assert unchanged.index.is_unique


def test_speciation_and_vertical_keys_above_9999_remain_valid():
    """Retain exact chemical and vertical key associations across the width boundary."""
    namespace = dict(DataFrame=pd.DataFrame, concat=pd.concat, **{
        key: getattr(np, key) for key in ['nonzero', 'where', 'isin']})
    speciate = load_definition('hermes_d/modules/speciation/speciation.py', 'speciate', namespace)
    emissions = pd.DataFrame({'P_spec': ['E_9999', 'E_10000'], 'original': [10., 20.]})
    result = speciate(emissions, {'E_10000': {'S': {'original': 3.}},
                                  'E_9999': {'S': {'original': 2.}}}, ['S'], ['original'])
    assert result.loc[0, 'S'] == 20.
    assert result.loc[1, 'S'] == 60.
    distribute = load_definition('hermes_d/modules/vertical/vertical.py', 'distribute_seie_vertically', namespace)
    emissions = pd.DataFrame({'P_vert': ['V_9999', 'V_10000'], 'p': [10., 20.], 'record': ['a', 'b'],
                              'SNAP_activity': ['a', 'b'], 'NUTS2_code': ['R', 'R']}).set_index(
                                  ['SNAP_activity', 'NUTS2_code'])
    result = distribute({'V_10000': [1.], 'V_9999': [1.]}, emissions, [100.], ['p'])
    assert result.set_index('record').p.to_dict() == {'a': 10., 'b': 20.}


@pytest.mark.parametrize('frequency,column,prefix', [
    ('hourly', 'P_hour', 'H'), ('daily', 'P_day', 'D'), ('weekly', 'P_week', 'W'), ('monthly', 'P_month', 'M')])
def test_basic_temporal_keys_are_not_capped(temporal, frequency, column, prefix):
    """
    Preserve exact basic-profile mapping beyond the four-digit display width.

    Parameters
    ----------
    temporal : object
        Temporal fixture using the production input-key mapping method.
    frequency : str
        Basic temporal frequency category under review.
    column : str
        Associated input profile column.
    prefix : str
        Identifier prefix used for the selected frequency.
    """
    frame = pd.DataFrame({column: ['input'], 'SNAP_activity': ['A'], 'NUTS2_code': ['R']}).set_index(
        ['SNAP_activity', 'NUTS2_code'])
    result = temporal.__map_emission_p_temp__(frame, {'input': f'{prefix}_10000'}, frequency)
    value = result.iloc[0][column]
    assert value == ({'default': 'H_10000'} if frequency == 'hourly' else f'{prefix}_10000')


def test_initialize_enforces_limit_before_calculation(temporal):
    """
    Exercise the initialization hook without calculating factors or loading profiles.

    Parameters
    ----------
    temporal : object
        Temporal fixture using the real initialization and grouping methods.
    """
    temporal.seie = inventory(10000)
    temporal.point_sources = inventory(1)
    temporal._split_data_by_profile = Mock(return_value=(temporal.seie, temporal.point_sources))
    temporal._obtain_profiles = Mock(side_effect=lambda kinds, seie, points: (seie, points, {}))
    temporal.__calculate_yr_to_hr_profiles__ = Mock(side_effect=AssertionError('factor calculation reached'))
    with pytest.raises(ValueError, match='requested 10000'):
        temporal.initialize()
    temporal.__calculate_yr_to_hr_profiles__.assert_not_called()
