"""Annual metadata labels preserve other unit components and emission buffers."""
import re
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from hermes_d.tests.test_simulation_dates import load_definition


@pytest.mark.parametrize('original, expected', [
    ('kg/s', 'kg/year'), ('mol/s', 'mol/year'),
    ('molecules/cm2/s', 'molecules/cm2/year'),
    ('kg.s-1', 'kg.year-1'), ('mol.s-1', 'mol.year-1'),
    ('molecules.cm-2.s-1', 'molecules.cm-2.year-1'),
    ('kg s-1', 'kg year-1'), ('kg/year', 'kg/year'),
    ('molecules/cm2', 'molecules/cm2'),
    ('kg.s-1.m-2', 'kg.year-1.m-2'), ('mol.h-1.km-2', 'mol.year-1.km-2'),
    ('kg/h', 'kg/year'), ('kg h-1', 'kg year-1'),
    ('fish', 'fish'), ('kg/ms', 'kg/ms'), ('kg/something', 'kg/something'),
    ('kg.s-10', 'kg.s-10'), ('kg s^-1', 'kg s^-1'),
])
@pytest.mark.parametrize('horizontal', [False, True])
def test_output_metadata_units(original, expected, horizontal):
    """
    Exercise output metadata creation without modifying numerical buffers.

    Parameters
    ----------
    original : str
        Input mechanism unit string.
    expected : str
        Expected annual label for supported notation.
    horizontal : bool
        Whether annual horizontal-only metadata is requested.
    """
    reader = Mock(return_value=pd.DataFrame([
        ['CAS', 'Species_name', 'SPEC'], ['', '', original],
    ]))
    cls = load_definition('hermes_d/modules/sectors/sector_default.py', 'Sector', dict(
        read_csv=reader, re=re, get_time_stamp=lambda: 0, precision=np.float64))
    sector = cls.__new__(cls)
    sector.only_horizontal = horizontal
    sector.mass = False
    sector.profiles_paths = {'individual_speciation_file': 'mechanism.csv'}
    sector.sector_info = pd.DataFrame({'SPEC': [1.25, 0., 3.]})
    before = sector.sector_info.copy(deep=True)
    output = sector.prepare_lazy_output_emissions()
    assert output['SPEC']['units'] == (expected if horizontal else original)
    assert output['SPEC']['data'] is None
    pd.testing.assert_frame_equal(sector.sector_info, before)


@pytest.mark.parametrize('mass, expected', [(True, 'T.year-1'), (False, 'T.m-2.year-1')])
def test_default_annual_units(mass, expected):
    """
    Preserve annual labels generated without a chemical mechanism file.

    Parameters
    ----------
    mass : bool
        Whether output represents mass rather than flux.
    expected : str
        Existing annual label expected for the selected output mode.
    """
    cls = load_definition('hermes_d/modules/sectors/sector_default.py', 'Sector', {'re': re})
    sector = cls.__new__(cls)
    sector.only_horizontal = True
    sector.mass = mass
    sector.pollutants = ['NO2']
    assert sector.get_pollutant_units_mapping(None) == {'NO2': expected}
