"""Simulation-local diagnostics without importing or executing MPI."""
import io
import logging
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest


@pytest.fixture
def diagnostics(monkeypatch):
    """
    Load real diagnostic code with a synthetic single-rank communicator.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Isolate native imports and named logging instances.

    Yields
    ------
    types.ModuleType
        Fresh module using real file handlers and CSV writers.
    """
    comm = Mock()
    comm.Get_rank.return_value = 0
    comm.gather.side_effect = lambda records, root: [records.copy()]
    model = types.ModuleType('hermes_d')
    model.DEBUG = True
    model.WRITE_TIME_LOG = True
    monkeypatch.setitem(sys.modules, 'hermes_d', model)
    monkeypatch.setitem(sys.modules, 'mpi4py', types.SimpleNamespace(MPI=types.SimpleNamespace(COMM_WORLD=comm)))
    module = types.ModuleType('isolated_diagnostics')
    source = Path(__file__).resolve().parents[1] / 'config' / 'logger_config.py'
    process_logger = logging.Logger('process_0')
    get_logger = logging.getLogger
    monkeypatch.setattr(logging, 'getLogger',
                        lambda name=None: process_logger if str(name).startswith('process_') else get_logger(name))
    exec(compile(source.read_text(), str(source), 'exec'), module.__dict__)
    yield module
    for handler in tuple(process_logger.handlers):
        process_logger.removeHandler(handler)
        handler.close()


def test_dates_use_independent_logs(diagnostics, tmp_path):
    """
    Write each simulation's messages only to its selected file.

    Parameters
    ----------
    diagnostics : types.ModuleType
        Isolated diagnostic implementation.
    tmp_path : pathlib.Path
        Temporary simulation outputs.
    """
    first = tmp_path / '20260101_<rank>.log'
    second = tmp_path / '20260102_<rank>.log'
    diagnostics.configure_logger(str(first))
    diagnostics.log_message('first-date-marker')
    diagnostics.configure_logger(str(second))
    diagnostics.log_message('second-date-marker')
    first_text = (tmp_path / '20260101_000.log').read_text()
    second_text = (tmp_path / '20260102_000.log').read_text()
    assert 'first-date-marker' in first_text
    assert 'second-date-marker' not in first_text
    assert 'second-date-marker' in second_text
    assert 'first-date-marker' not in second_text


def test_reconfiguration_closes_handlers_without_duplicates(diagnostics, tmp_path):
    """
    Replace handlers even when the same output path is requested repeatedly.

    Parameters
    ----------
    diagnostics : types.ModuleType
        Isolated diagnostic implementation.
    tmp_path : pathlib.Path
        Temporary log directory.
    """
    target = tmp_path / 'repeat.log'
    diagnostics.configure_logger(str(target))
    old = tuple(diagnostics.logger.handlers)
    old_file = next(h for h in old if isinstance(h, logging.FileHandler))
    diagnostics.configure_logger(str(target))
    assert old_file.stream is None
    assert not any(h in diagnostics.logger.handlers for h in old)
    assert len(diagnostics.logger.handlers) == 2
    diagnostics.log_message('unique-marker')
    assert target.read_text().count('unique-marker') == 1


def test_timing_and_memory_cycles_are_independent(diagnostics, tmp_path):
    """
    Preserve finalized CSVs and reset both accumulators before the next cycle.

    Parameters
    ----------
    diagnostics : types.ModuleType
        Isolated diagnostic implementation with deterministic gather.
    tmp_path : pathlib.Path
        Temporary log and CSV outputs.
    """
    diagnostics.configure_logger(str(tmp_path / 'first.log'))
    diagnostics.record_time('Shared', 'TOTAL', 2.)
    diagnostics.record_time('Shared', 'TOTAL', 3.)
    diagnostics.record_time('First', 'only', 7.)
    diagnostics.record_memory('First', 'only', 9.)
    diagnostics.finalize_time_log(str(tmp_path / 'first.csv'))
    diagnostics.finalize_mem_log(str(tmp_path / 'first_memory.csv'))
    first_bytes = (tmp_path / 'first.csv').read_bytes()
    diagnostics.configure_logger(str(tmp_path / 'second.log'))
    assert diagnostics.time_records.empty
    assert diagnostics.memory_records.empty
    assert diagnostics.time_records.index.names == ['section', 'subsection']
    assert diagnostics.time_records.name == 0
    diagnostics.record_time('Shared', 'TOTAL', 11.)
    diagnostics.record_memory('Second', 'only', 4.)
    diagnostics.finalize_time_log(str(tmp_path / 'second.csv'))
    diagnostics.finalize_mem_log(str(tmp_path / 'second_memory.csv'))
    first = pd.read_csv(tmp_path / 'first.csv', index_col=[0, 1])
    second = pd.read_csv(tmp_path / 'second.csv', index_col=[0, 1])
    assert first.loc[('Shared', 'TOTAL'), ['min', 'mean', 'max']].tolist() == [5., 5., 5.]
    assert second.index.tolist() == [('Shared', 'TOTAL')]
    assert second.loc[('Shared', 'TOTAL'), ['min', 'mean', 'max']].tolist() == [11., 11., 11.]
    memory = pd.read_csv(tmp_path / 'second_memory.csv', index_col=[0, 1])
    assert memory.index.tolist() == [('Second', 'only')]
    assert memory.loc[('Second', 'only'), 'max'] == 4.
    assert (tmp_path / 'first.csv').read_bytes() == first_bytes


@pytest.mark.parametrize('rank', [0, 1])
def test_single_date_levels_and_rank_behavior(diagnostics, tmp_path, rank):
    """
    Preserve custom levels, indentation and rank-zero stdout behavior.

    Parameters
    ----------
    diagnostics : types.ModuleType
        Isolated diagnostic implementation.
    tmp_path : pathlib.Path
        Temporary file destination.
    rank : int
        Synthetic MPI rank, without MPI execution.
    """
    diagnostics.MPI.COMM_WORLD.Get_rank.return_value = rank
    output = io.StringIO()
    diagnostics.sys = types.SimpleNamespace(stdout=output)
    diagnostics.configure_logger(str(tmp_path / '<rank>.log'), log_detail=5)
    diagnostics.log_message('nested-marker', level=2)
    diagnostics.log_message('debug-marker', level=5)
    text = (tmp_path / f'{rank:03d}.log').read_text()
    assert ' - INFO - \tnested-marker' in text
    assert ' - DEBUG - debug-marker' in text
    assert ('nested-marker' in output.getvalue()) is (rank == 0)
    assert len(diagnostics.logger.handlers) == (2 if rank == 0 else 1)


@pytest.mark.parametrize('failure', ['open', 'format'])
def test_failed_initialization_can_be_retried(diagnostics, tmp_path, monkeypatch, failure):
    """
    A failed replacement leaves no stale file handler or configured module logger.

    Parameters
    ----------
    diagnostics : types.ModuleType
        Isolated diagnostic implementation.
    tmp_path : pathlib.Path
        Temporary file destination.
    monkeypatch : pytest.MonkeyPatch
        Inject setup failures without permission-dependent behavior.
    failure : str
        Fail file opening or formatting after the new handler has been opened.
    """
    diagnostics.configure_logger(str(tmp_path / 'old.log'))
    old_file = next(h for h in diagnostics.logger.handlers if isinstance(h, logging.FileHandler))
    real_handler = logging.FileHandler
    opened = []

    def create_handler(*args, **kwargs):
        """
        Capture real file handlers for cleanup verification.

        Parameters
        ----------
        *args : tuple
            File-handler positional arguments.
        **kwargs : dict
            File-handler keyword arguments.

        Returns
        -------
        logging.FileHandler
            Newly opened handler.
        """
        handler = real_handler(*args, **kwargs)
        opened.append(handler)
        return handler

    with monkeypatch.context() as patch:
        if failure == 'open':
            patch.setattr(logging, 'FileHandler', Mock(side_effect=OSError('setup failed')))
        else:
            patch.setattr(logging, 'FileHandler', create_handler)
            patch.setattr(logging, 'Formatter', Mock(side_effect=OSError('setup failed')))
        with pytest.raises(OSError, match='setup failed'):
            diagnostics.configure_logger(str(tmp_path / 'new.log'))
    assert all(handler.stream is None for handler in opened)
    assert diagnostics.logger is None
    assert old_file.stream is None
    diagnostics.configure_logger(str(tmp_path / 'retry.log'))
    diagnostics.log_message('retry-marker')
    assert 'retry-marker' in (tmp_path / 'retry.log').read_text()
    assert len(diagnostics.logger.handlers) == 2
