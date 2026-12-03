"""Validate temporal family coverage without native imports or scientific work."""
from unittest.mock import Mock

import pandas as pd
import pytest

from hermes_d.tests.test_simulation_dates import load_definition


@pytest.fixture
def temporal_type():
    """
    Load the real temporal class with only its pandas dependencies.

    Returns
    -------
    type
        TemporalDelta source class without native model initialization.
    """
    return load_definition('hermes_d/modules/temporal/temporal.py', 'TemporalDelta',
                           dict(DataFrame=pd.DataFrame, MultiIndex=pd.MultiIndex))


@pytest.mark.parametrize('profiles', [
    {'P_day': 'D'}, {'P_month': 'M', 'P_week': 'W'}, {'P_month': 'M'}, {'P_week': 'W'}])
def test_supported_family_coverage(temporal_type, profiles):
    """
    Accept daily or monthly/weekly coverage without relaxing compatibility checks.

    Parameters
    ----------
    temporal_type : type
        Temporal class loaded from source.
    profiles : dict
        Nonempty keys sufficient to identify a temporal family.
    """
    frame = pd.DataFrame([profiles]).assign(P_hour='H')
    original = frame.copy(deep=True)
    temporal = temporal_type.__new__(temporal_type)
    temporal.seie = frame
    temporal.point_sources = frame.copy(deep=True)
    assert temporal._validate_profile_families() is None
    pd.testing.assert_frame_equal(frame, original)
    # Family coverage alone must not remove the existing monthly/weekly pairing rule.
    if len(profiles) == 1 and 'P_day' not in profiles:
        complete = frame.reindex(columns=['P_day', 'P_month', 'P_week', 'P_hour'])
        with pytest.raises(ValueError, match="must have both 'P_month' and 'P_week'"):
            temporal.__find_temp_prof_type__(complete)


@pytest.mark.parametrize('hour', ['H', None])
@pytest.mark.parametrize('absent', [None, float('nan'), pd.NA, '', ' \t '])
def test_unsupported_profiles_rejected_before_filtering(temporal_type, hour, absent):
    """
    Reject hourly-only and profile-free rows before any family can discard them.

    Parameters
    ----------
    temporal_type : type
        Temporal class loaded from source.
    hour : str or None
        Hourly-only key or absence of all temporal profiles.
    absent : object
        Missing or blank representation used for all family keys.
    """
    frame = pd.DataFrame([dict(P_day=absent, P_month=absent, P_week=absent, P_hour=hour)])
    temporal = temporal_type.__new__(temporal_type)
    temporal.seie = frame
    temporal.point_sources = None
    temporal._split_data_by_profile = Mock(side_effect=AssertionError('filtering reached'))
    with pytest.raises(ValueError, match='Found 1 invalid emission records'):
        temporal.initialize()
    temporal._split_data_by_profile.assert_not_called()


def test_all_invalid_records_reported_across_inventories(temporal_type):
    """
    Aggregate both inventories with available identifiers and unnamed-index fallback.

    Parameters
    ----------
    temporal_type : type
        Temporal class loaded from source.
    """
    temporal = temporal_type.__new__(temporal_type)
    temporal.seie = pd.DataFrame([
        dict(SNAP_activity='030310', NUTS2_code='ES51', P_hour='H'),
        dict(SNAP_activity='040101', NUTS2_code='ES42', P_hour=None),
        dict(SNAP_activity='010101', NUTS2_code='ES11', P_day='D', P_hour='H'),
    ]).set_index(['SNAP_activity', 'NUTS2_code'])
    temporal.point_sources = pd.DataFrame([dict(Code='PRTR-07314', SNAP_activity='030310', P_hour='H')])
    temporal._split_data_by_profile = Mock()
    with pytest.raises(ValueError) as error:
        temporal.initialize()
    message = str(error.value)
    for fragment in ['Found 3 invalid emission records', 'SEIE:', 'Point sources:',
                     'SNAP_activity: 030310', 'SNAP_activity: 040101', 'NUTS2_code: ES51',
                     'NUTS2_code: ES42', 'Code: PRTR-07314', 'Row 1, index 0', 'P_day', 'P_month', 'P_week']:
        assert fragment in message
    assert message.count('  - Row') == 3
    assert '010101' not in message
    temporal._split_data_by_profile.assert_not_called()
