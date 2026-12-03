"""Reject unimplemented output resolutions before configuration side effects."""
from unittest.mock import Mock

import pytest

from hermes_d.config import ConfigDelta
from hermes_d.tests.test_parallel_io import config_path  # noqa: F401


def test_hourly_output_is_accepted(config_path, monkeypatch):
    """
    Preserve configuration behavior for the supported hourly resolution.

    Parameters
    ----------
    config_path : pathlib.Path
        Minimal valid configuration using hourly output.
    monkeypatch : pytest.MonkeyPatch
        Supply isolated command-line arguments.
    """
    monkeypatch.setattr('sys.argv', ['hermes_delta'])
    comm = Mock()
    comm.Get_rank.return_value = 0
    options = ConfigDelta(comm=comm, config_path=str(config_path)).options
    assert options.output_timestep_type == 'hourly'


@pytest.mark.parametrize('resolution', ['daily', 'monthly', 'yearly', 'unsupported'])
def test_unsupported_output_fails_early(config_path, monkeypatch, resolution):
    """
    Reject every non-hourly value with its name before creating directories.

    Parameters
    ----------
    config_path : pathlib.Path
        Minimal valid configuration whose resolution is overridden on the CLI.
    monkeypatch : pytest.MonkeyPatch
        Replace CLI arguments and intercept configuration side effects.
    resolution : str
        Planned or unknown unsupported output resolution.
    """
    monkeypatch.setattr('sys.argv', ['hermes_delta', '--output_timestep_type', resolution])
    create_dir = Mock(side_effect=AssertionError('directory creation reached'))
    parse_yaml = Mock(side_effect=AssertionError('sector loading reached'))
    monkeypatch.setattr(ConfigDelta, 'create_dir', create_dir)
    monkeypatch.setattr(ConfigDelta, 'parse_yaml', parse_yaml)
    with pytest.raises(NotImplementedError) as error:
        ConfigDelta(comm=Mock(), config_path=str(config_path))
    assert resolution in str(error.value)
    assert "only supports 'hourly'" in str(error.value)
    create_dir.assert_not_called()
    parse_yaml.assert_not_called()
