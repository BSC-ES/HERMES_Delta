"""Boolean parsing accepts documented scalar forms and rejects invalid inputs."""
import argparse
import csv
from pathlib import Path

import pytest

from hermes_d.tests.test_simulation_dates import load_definition

parse_bool = load_definition('hermes_d/utilities/parsing.py', 'parse_bool', {})


@pytest.mark.parametrize('value, expected', [
    ('True', True), ('False', False), ('true', True), ('false', False),
    ('TRUE', True), ('FALSE', False), ('Yes', True), ('No', False),
    ('YES', True), ('NO', False), ('On', True), ('Off', False),
    ('ON', True), ('OFF', False), ('1', True), ('0', False),
    ('T', True), ('t', True), ('F', False), ('f', False),
    ('Y', True), ('y', True), ('N', False), ('n', False),
    (True, True), (False, False), (1, True), (0, False), (1., True), (0., False),
    (None, False), ('None', False), ('none', False), ('NONE', False),
    (' TrUe ', True), ('\tFaLsE\n', False), (' yEs\n', True), (' nO ', False),
    (' oN ', True), ('\tOfF ', False), (' 1 ', True), (' 0 ', False), (' None ', False),
])
def test_supported_boolean_values(value, expected):
    """
    Preserve legacy values and normalize common boolean spellings.

    Parameters
    ----------
    value : object
        Scalar configuration value to parse.
    expected : bool
        Independently specified result.
    """
    assert parse_bool(value) is expected


@pytest.mark.parametrize('value', ['maybe', 'enabled', '', 'unknown', '  ', 2, -1, 0.5, [], {}])
def test_invalid_boolean_values(value, capsys):
    """
    Reject unsupported values explicitly instead of warning and returning False.

    Parameters
    ----------
    value : object
        Unsupported configuration input.
    capsys : pytest.CaptureFixture
        Capture output to ensure error reporting uses the raised exception.
    """
    with pytest.raises(ValueError) as error:
        parse_bool(value)
    message = str(error.value)
    assert repr(value) in message
    for token in ['true', 'false', 'yes', 'no', 'on', 'off', '1', '0', 'none']:
        assert token in message
    assert capsys.readouterr().out == ''


def test_configured_boolean_arguments():
    """Verify every CSV-declared boolean option uses the parser's validation."""
    description = Path(__file__).resolve().parents[1] / 'config' / 'arguments_description.csv'
    with description.open() as stream:
        options = [row['Parameter'] for row in csv.DictReader(stream)
                   if row['Data Type'] == 'parse_bool']
    assert set(options) == {'write_time_log', 'first_time', 'erase_auxiliary_files',
                            'serial_write', 'only_horizontal', 'holidays', 'consistency_SEI', 'daily_consistency'}
    parser = argparse.ArgumentParser()
    for option in options:
        parser.add_argument('--' + option, type=parse_bool)
    args = parser.parse_args([item for option in options for item in ('--' + option, ' On ')])
    assert all(vars(args).values())
    with pytest.raises(SystemExit) as error:
        parser.parse_args(['--only_horizontal', 'unknown'])
    assert error.value.code == 2
