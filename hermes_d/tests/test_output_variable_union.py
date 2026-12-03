"""Output definitions and emission sums must include every sector's variables."""
from copy import deepcopy
from datetime import datetime
from unittest.mock import Mock
from types import SimpleNamespace

import numpy as np
import pytest

import hermes_d

from hermes_d.tests.test_simulation_dates import load_definition


def variable(data=None, **metadata):
    """
    Build a small NES variable definition with optional metadata overrides.

    Parameters
    ----------
    data : numpy.ndarray or None, optional
        Lazy marker or small data buffer owned by the test sector.
    **metadata : dict
        Overrides for units, dimensions or other NES attributes.

    Returns
    -------
    dict
        Complete synthetic NES variable definition.
    """
    result = dict(data=data, units='kg/s', long_name='pollutant', dtype=np.float64)
    result.update(metadata)
    return result


@pytest.fixture
def make_app():
    """
    Load real output methods with mocked sectors and a lazy NES grid.

    Returns
    -------
    callable
        Factory returning the model fixture and output definitions owned by sectors.
    """
    cls = load_definition('hermes_d/hermes.py', 'HermesDelta', dict(
        deepcopy=deepcopy, hermes_d=hermes_d, np=np, precision=np.float64, record_time=Mock(),
        get_time_stamp=lambda: 0.))

    def make(definitions, contributions=None):
        """
        Assemble sectors exposing the selected definitions and small emission buffers.

        Parameters
        ----------
        definitions : list of dict
            Sector-owned output variable definitions.
        contributions : list of dict or None, optional
            Pollutant-to-scalar values for each mocked sector.

        Returns
        -------
        object
            Model fixture executing unchanged production output/aggregation methods.
        """
        app = cls.__new__(cls)
        app.sector_list = []
        for i, definition in enumerate(definitions):
            sector = Mock()
            sector.name = f'SNAP{i + 1:02d}'
            sector.prepare_lazy_output_emissions.return_value = definition
            values = {} if contributions is None else contributions[i]
            sector.get_4d_emissions.return_value = {
                name: {'data': np.full((1, 1, 1, 1), value, dtype=float)} for name, value in values.items()}
            app.sector_list.append(sector)
        app.grid = Mock()
        app.grid.cell_measures = {}
        app.only_horizontal = False
        app.options = SimpleNamespace(vertical_description=[100.], output_attributes=None)
        app.time_step_list = [datetime(2023, 1, 1)]
        app.comm = Mock()
        app.out_format = 'DEFAULT'
        return app

    return make


@pytest.mark.parametrize('reverse', [False, True])
def test_all_sector_variables_reach_output(make_app, reverse):
    """
    Create the union at the actual output initialization call in either sector order.

    Parameters
    ----------
    make_app : callable
        Model fixture factory.
    reverse : bool
        Reverse the sector ordering before output initialization.
    """
    definitions = [{name: variable() for name in names} for names in
                   [('NOx', 'SO2'), ('NOx', 'CO'), ('PM10', 'CO')]]
    app = make_app(definitions[::-1] if reverse else definitions)
    result = app.prepare_output()
    assert set(result.variables) == {'NOx', 'SO2', 'CO', 'PM10'}
    assert len(result.variables) == 4
    assert all(item['data'] is None for item in result.variables.values())
    assert all(item['data'] is None for sector in definitions for item in sector.values())


def test_identical_species_preserve_metadata_and_zero_contributions(make_app):
    """
    Preserve a common chemical-species set, metadata and zero-valued species.

    Parameters
    ----------
    make_app : callable
        Model fixture factory.
    """
    definitions = [{name: variable() for name in ['SPEC', 'ZERO']} for _ in range(2)]
    app = make_app(definitions, [{'SPEC': 10., 'ZERO': 0.}, {'SPEC': 5., 'ZERO': 0.}])
    prepared = app.prepare_output_variables()
    assert set(prepared) == {'SPEC', 'ZERO'}
    assert prepared['SPEC']['units'] == 'kg/s'
    assert prepared['SPEC']['dtype'] == np.float64
    assert prepared['SPEC']['data'] is None
    result = app.get_time_step_emissions(datetime(2023, 1, 1), 0)
    assert result['SPEC']['data'].item() == 15.
    assert result['ZERO']['data'].item() == 0.


@pytest.mark.parametrize('values,expected', [
    ([{'NOx': 10.}, {'CO': 5.}], {'NOx': 10., 'CO': 5.}),
    ([{'NOx': 10.}, {'NOx': 5., 'CO': 3.}], {'NOx': 15., 'CO': 3.}),
])
def test_accumulate_partial_and_shared_pollutants(make_app, values, expected):
    """
    Sum shared keys and retain sector-exclusive pollutants without mutating inputs.

    Parameters
    ----------
    make_app : callable
        Model fixture factory.
    values : list of dict
        Sector emission contributions.
    expected : dict
        Independently expected pollutant totals.
    """
    for contributions in [values, values[::-1]]:
        app = make_app([{name: variable() for name in sector} for sector in contributions], contributions)
        result = app.get_time_step_emissions(datetime(2023, 1, 1), 0)
        assert {name: info['data'].item() for name, info in result.items()} == expected
        for sector, original in zip(app.sector_list, contributions):
            unchanged = {name: info['data'].item() for name, info in sector.get_4d_emissions.return_value.items()}
            assert unchanged == original


def test_preparation_owns_zero_buffers_and_mutable_metadata(make_app):
    """
    Copy mutable definitions and zero supplied buffers without changing sector data.

    Parameters
    ----------
    make_app : callable
        Model fixture factory.
    """
    owned = variable(np.full((1, 1, 1, 1), 7.), coordinates=np.array([1., 2.]))
    result = make_app([{'NOx': owned}]).prepare_output_variables()['NOx']
    assert np.count_nonzero(result['data']) == 0
    result['coordinates'][0] = 9.
    assert owned['coordinates'].tolist() == [1., 2.]
    assert owned['data'].item() == 7.
    assert not np.shares_memory(result['data'], owned['data'])


@pytest.mark.parametrize('field,second', [
    ('units', 'mol/s'), ('dimensions', ('time', 'lat', 'lon')), ('dtype', np.float32),
    ('data', np.zeros((1, 1, 2, 1)))])
def test_incompatible_metadata_is_rejected(make_app, field, second):
    """
    Reject incompatible definitions of a shared output variable explicitly.

    Parameters
    ----------
    make_app : callable
        Model fixture factory.
    field : str
        Shared-variable metadata field with conflicting values.
    second : object
        Incompatible metadata supplied by the second sector.
    """
    first = variable(np.zeros((1, 1, 1, 1))) if field == 'data' else variable()
    if field == 'dimensions':
        first[field] = ('time', 'lev', 'lat', 'lon')
    other = deepcopy(first)
    other[field] = second
    app = make_app([{'NOx': first}, {'NOx': other}])
    with pytest.raises(ValueError, match=f"NOx.*SNAP02.*{field}"):
        app.prepare_output_variables()
