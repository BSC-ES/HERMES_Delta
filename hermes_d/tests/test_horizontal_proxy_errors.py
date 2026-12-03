"""Required proxy lookup errors propagate; local zero weights remain valid."""
from functools import partial
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_d.tests import test_spatial_proxy_support as fixtures
from hermes_d.tests.test_simulation_dates import load_definition


@pytest.fixture
def prepared_sector():
    """
    Reuse the small sector fixture after normal annual support validation.

    Returns
    -------
    tuple
        Sector with real allocation methods and one synthetic emission record.

    Notes
    -----
    The prepared flag selects the normal timestep path. These tests exercise lookup
    propagation, not additional support validation; zero local weights may coexist
    with positive support elsewhere in the domain.
    """
    helper = fixtures.SpatialProxySupportTests()
    helper.setUp()
    sector = helper.sector([1.], comm=Mock())
    sector._spatial_proxies_validated = True
    sector.validate_spatial_proxy_support = Mock(side_effect=AssertionError('unexpected revalidation'))
    return sector, helper.emissions()


@pytest.mark.parametrize('weight', [1., 0.])
def test_valid_proxy_allocation_including_zeros(prepared_sector, weight):
    """
    Preserve allocation for valid positive and zero-valued local proxies.

    Parameters
    ----------
    prepared_sector : tuple
        Prepared sector and synthetic regional emissions.
    weight : float
        Local proxy weight; zero is a valid local/subdomain contribution.
    """
    sector, emissions = prepared_sector
    sector.proxies.variables['population']['data'][:] = weight
    result = sector.distribute_horizontally(emissions, None)
    assert result['p']['data'].shape == (1, 1, 1, 1)
    assert result['p']['data'].item() == 100. * weight
    sector.comm.Barrier.assert_called_once_with()
    sector.validate_spatial_proxy_support.assert_not_called()


@pytest.mark.parametrize('missing,error_type', [('region', ValueError), ('proxy', KeyError)])
def test_proxy_lookup_errors_reach_global_handler(prepared_sector, missing, error_type, capsys):
    """
    Propagate native lookup failures and let the existing run handler attempt abort.

    Parameters
    ----------
    prepared_sector : tuple
        Prepared sector and synthetic regional emissions.
    missing : str
        Remove either the required NUTS2 identifier or required proxy variable.
    error_type : type
        Native lookup exception expected from allocation.
    capsys : pytest.CaptureFixture
        Capture output to detect the removed diagnostic print.
    """
    sector, emissions = prepared_sector
    if missing == 'region':
        sector.proxies.global_attrs['nuts_2_list'] = []
    else:
        sector.proxies.variables.clear()
    with pytest.raises(error_type):
        sector.distribute_horizontally(emissions, None)
    sector.comm.Barrier.assert_not_called()
    assert capsys.readouterr().out == ''

    # Execute the real run handler with allocation as the only model operation.
    model = Mock()
    model.return_value.main.side_effect = partial(sector.distribute_horizontally, emissions, None)
    comm = Mock()
    logger = Mock()
    run = load_definition('hermes_d/hermes.py', 'run', dict(
        ConfigDelta=Mock(), HermesDelta=model, hermes_d=SimpleNamespace(DEBUG=False),
        MPI=SimpleNamespace(COMM_WORLD=comm), sys=sys, traceback=traceback, log_message=logger))
    assert run() is None
    comm.Abort.assert_called_once_with(1)
    diagnostic = logger.call_args.args[0]
    assert error_type.__name__ in diagnostic
    assert 'distribute_horizontally' in diagnostic
    sector.validate_spatial_proxy_support.assert_not_called()
