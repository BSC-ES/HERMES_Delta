"""Collect numeric speciation issues before calculations or NaN-skipping sums."""
from unittest.mock import Mock

import pandas as pd
import pytest

from hermes_d.modules.speciation import SpeciationDelta


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    """
    Write minimal profile and mechanism CSVs without initializing the model.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated pytest temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Disable model logging and debug output.

    Returns
    -------
    tuple
        Profile path, mechanism path and processor using the synthetic inputs.
    """
    profiles = tmp_path / 'profiles.csv'
    mechanism = tmp_path / 'mechanism.csv'
    profiles.write_text('P_spec,CAS,Species_name,Weight_percentual,MWt,Specie_ori\n'
                        'P,a,component a,50,10,original\nP,b,component b,50,20,original\n')
    mechanism.write_text('CAS,Species_name,S1,S2,S3\nunits,,mol,mol,mol\n'
                         'short_description,,one,two,three\na,component a,1,0,0\nb,component b,0,1,0\n')
    monkeypatch.setattr('hermes_d.DEBUG', False)
    monkeypatch.setattr('hermes_d.modules.speciation.speciation.log_message', Mock())
    return profiles, mechanism, SpeciationDelta(str(profiles), str(mechanism), None, None)


def test_valid_coefficients_and_explicit_zero(inputs):
    """
    Accept finite inputs and retain unchanged factors, including zero contributions.

    Parameters
    ----------
    inputs : tuple
        Synthetic profile/mechanism paths and processor.
    """
    _, _, processor = inputs
    factors, ids, species = processor.get_speciation_mapping(['original'])
    assert species == ['S1', 'S2', 'S3']
    assert factors[ids['P']] == {'S1': {'original': 50.}, 'S2': {'original': 25.}}


@pytest.mark.parametrize('value,reason', [
    ('', 'Missing numeric value'), ('NaN', 'Missing numeric value'),
    ('inf', 'finite numeric'), ('-inf', 'finite numeric'), ('invalid', 'Non-numeric')])
def test_invalid_coefficient_context(inputs, value, reason):
    """
    Reject invalid coefficients with source position and chemical context.

    Parameters
    ----------
    inputs : tuple
        Synthetic input paths and processor.
    value : str
        Missing, non-finite or non-numeric coefficient text.
    reason : str
        Expected diagnostic explanation.
    """
    _, mechanism, processor = inputs
    mechanism.write_text(mechanism.read_text().replace('a,component a,1,0,0', f'a,component a,{value},0,0'))
    processor.__create_profiles__ = Mock(side_effect=AssertionError('calculation started'))
    with pytest.raises(ValueError) as error:
        processor.get_speciation_mapping(['original'])
    message = str(error.value)
    for fragment in [str(mechanism), 'Row 4', 'Column: S1', 'Species: S1', 'Component: a', reason]:
        assert fragment in message
    if value in ('', 'NaN'):
        assert 'explicit zero' in message
    processor.__create_profiles__.assert_not_called()


@pytest.mark.parametrize('value', ['0', '-1', 'inf', '-inf', 'invalid'])
def test_invalid_molecular_weight_divisor(inputs, value):
    """
    Reject every nonpositive, non-finite or non-numeric convertible divisor.

    Parameters
    ----------
    inputs : tuple
        Synthetic input paths and processor.
    value : str
        Invalid molecular-weight text in a convertible component.
    """
    profiles, _, processor = inputs
    profiles.write_text(profiles.read_text().replace('50,10,original', f'50,{value},original'))
    with pytest.raises(ValueError) as error:
        processor.get_speciation_mapping(['original'])
    assert 'Column: MWt' in str(error.value)
    assert 'Row 2' in str(error.value)
    assert str(profiles) in str(error.value)


def test_all_missing_coefficients_are_collected(inputs):
    """
    Report all missing cells rather than stopping at the first blank.

    Parameters
    ----------
    inputs : tuple
        Synthetic profile/mechanism paths and processor.
    """
    _, mechanism, processor = inputs
    mechanism.write_text(mechanism.read_text().replace('a,component a,1,0,0', 'a,component a,,,')
                         .replace('b,component b,0,1,0', 'b,component b,,,'))
    with pytest.raises(ValueError) as error:
        processor.get_speciation_mapping(['original'])
    assert 'Total validation errors: 6' in str(error.value)
    assert str(error.value).count('Invalid value:') == 6


def test_mixed_errors_across_both_files_are_collected(inputs):
    """
    Collect six coefficient errors and two divisor errors in one deterministic report.

    Parameters
    ----------
    inputs : tuple
        Synthetic profile/mechanism paths and processor.
    """
    profiles, mechanism, processor = inputs
    profiles.write_text(profiles.read_text().replace('50,10,original', '50,0,original')
                        .replace('50,20,original', '50,-1,original'))
    mechanism.write_text(mechanism.read_text().replace('a,component a,1,0,0', 'a,component a,,,')
                         .replace('b,component b,0,1,0', 'b,component b,inf,-inf,invalid'))
    processor.__create_profiles__ = Mock()
    with pytest.raises(ValueError) as error:
        processor.get_speciation_mapping(['original'])
    message = str(error.value)
    assert 'Total validation errors: 8' in message
    assert message.count('Invalid value:') == 8
    assert message.count(f'File: {profiles}') == 1
    assert message.count(f'File: {mechanism}') == 1
    assert 'Row 5 | Column: S3' in message
    processor.__create_profiles__.assert_not_called()


def test_nonfinite_component_factors_are_collected_before_sum(inputs):
    """
    Reject all overflowing factors before pandas can aggregate them.

    Parameters
    ----------
    inputs : tuple
        Synthetic profile/mechanism paths and processor.
    """
    _, mechanism, processor = inputs
    mechanism.write_text(mechanism.read_text().replace('a,component a,1,0,0', 'a,component a,1e308,0,0')
                         .replace('b,component b,0,1,0', 'b,component b,0,1e308,0'))
    processor.__remove_duplicates__ = Mock()
    with pytest.raises(ValueError) as error:
        processor.get_speciation_mapping(['original'])
    message = str(error.value)
    assert 'Total validation errors: 2' in message
    assert 'Row 2 | Column: calculated factor | Species: S1' in message
    assert 'Row 3 | Column: calculated factor | Species: S2' in message
    processor.__remove_duplicates__.assert_not_called()


def test_aggregation_overflow_is_rejected(inputs):
    """
    Reject a non-finite sum even when every individual factor is finite.

    Parameters
    ----------
    inputs : tuple
        Synthetic profile/mechanism paths and processor.
    """
    profiles, mechanism, processor = inputs
    profiles.write_text(profiles.read_text().replace('50,10,original', '100,1,original')
                        .replace('50,20,original', '100,1,original'))
    mechanism.write_text(mechanism.read_text().replace('a,component a,1,0,0', 'a,component a,1e305,0,0')
                         .replace('b,component b,0,1,0', 'b,component b,1e305,0,0'))
    with pytest.raises(ValueError, match='aggregated factor'):
        processor.get_speciation_mapping(['original'])
