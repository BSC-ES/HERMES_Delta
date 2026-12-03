"""Fatal startup diagnostics must never prevent an MPI abort attempt."""
import io
import logging
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_d.tests.test_simulation_dates import load_definition


@pytest.mark.parametrize('mode', ['unconfigured', 'configured', 'broken_logger', 'broken_stderr'])
def test_fatal_startup_reporting(mode):
    """
    Preserve the original traceback and abort despite diagnostic failures.

    Parameters
    ----------
    mode : str
        Unconfigured, working or broken logger, or simultaneous output failure.
    """
    output = io.StringIO()
    stream = Mock()
    stream.write.side_effect = OSError('stderr unavailable')
    stream.flush.side_effect = OSError('stderr unavailable')
    diagnostic_sys = SimpleNamespace(exc_info=sys.exc_info, stderr=stream if mode == 'broken_stderr' else output)
    logger = logging.Logger('startup-regression')
    captured = io.StringIO()
    logger.addHandler(logging.StreamHandler(captured))
    if mode in ('broken_logger', 'broken_stderr'):
        logger.critical = Mock(side_effect=RuntimeError('logger unavailable'))
    log_message = load_definition('hermes_d/config/logger_config.py', 'log_message', dict(
        logging=logging, logger=None if mode == 'unconfigured' else logger,
        sys=diagnostic_sys, CUSTOM_LOG_LEVELS={9: logging.CRITICAL}))
    comm = Mock()
    original = ValueError('original startup failure')
    config = Mock(side_effect=original)
    model = Mock()
    run = load_definition('hermes_d/hermes.py', 'run', dict(
        sys=diagnostic_sys, traceback=traceback, log_message=log_message,
        MPI=SimpleNamespace(COMM_WORLD=comm), ConfigDelta=config,
        HermesDelta=model, hermes_d=SimpleNamespace(DEBUG=False)))
    assert run() is None
    comm.Abort.assert_called_once_with(1)
    model.assert_not_called()
    if mode == 'broken_stderr':
        stream.write.assert_called()
    else:
        diagnostic = output.getvalue()
        assert 'Traceback (most recent call last)' in diagnostic
        assert 'ValueError: original startup failure' in diagnostic
        assert 'config = ConfigDelta()' in diagnostic
        assert diagnostic.count('ValueError: original startup failure') == 1
        assert 'logger unavailable' not in diagnostic
        if mode == 'configured':
            assert 'ValueError: original startup failure' in captured.getvalue()
        else:
            assert not captured.getvalue()


def test_successful_date_loop_does_not_abort():
    """Preserve successful execution and reinitialization without fatal diagnostics."""
    config = Mock()
    model = Mock()
    model.return_value.main.side_effect = ['next-date', None]
    comm = Mock()
    log_message = Mock()
    run = load_definition('hermes_d/hermes.py', 'run', dict(
        sys=sys, traceback=traceback, log_message=log_message,
        MPI=SimpleNamespace(COMM_WORLD=comm), ConfigDelta=config,
        HermesDelta=model, hermes_d=SimpleNamespace(DEBUG=False)))
    assert run() is None
    assert model.call_count == 2
    model.assert_called_with(config.return_value, new_date='next-date')
    comm.Abort.assert_not_called()
    log_message.assert_not_called()
