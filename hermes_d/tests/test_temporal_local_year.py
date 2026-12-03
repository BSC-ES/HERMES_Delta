"""Validate daily normalization across local years without native I/O imports.

Exercise the real temporal calculation and emission scaling with controlled
profile inputs and timezone metadata.
"""
import ast
import unittest
from calendar import isleap
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
from pytz import timezone

from hermes_d.tests import test_simulation_dates as scheduling_tests
from hermes_d.tests.test_simulation_dates import load_definition


class LocalYearNormalizationTests(unittest.TestCase):
    def calculate(self, profile_days, start):
        # Use the real driver constructor and date generator, with the same inert
        # grid/logger/sector collaborators as the simulation-date regression.
        """
        Trace a controlled daily profile through local-time emission scaling.

        Parameters
        ----------
        profile_days : int
            Number of columns in the daily input profile, 365 or 366.
        start : datetime.datetime
            UTC simulation start used by the real schedule calculation.

        Returns
        -------
        tuple
            Local dates, expected/actual daily factors and expected/actual scaled emissions.
        """
        scheduling = scheduling_tests.SimulationDateTests()
        scheduling.setUp()
        config = scheduling.config()
        config.options.start_date = start
        model = scheduling.model_type(config)
        self.assertEqual(len(model.time_step_list), 24)
        namespace = dict(DataFrame=pd.DataFrame, Series=pd.Series, MultiIndex=pd.MultiIndex,
                         concat=pd.concat, to_datetime=pd.to_datetime, timezone=timezone,
                         isleap=isleap, allclose=np.allclose, isclose=np.isclose,
                         log_message=lambda *args, **kwargs: None,
                         dict_to_ordered_str=lambda value: str(dict(sorted(value.items()))),
                         str_to_dict=ast.literal_eval)
        temporal_type = load_definition("hermes_d/modules/temporal/temporal.py", "TemporalDelta", namespace)
        sector_type = load_definition("hermes_d/modules/sectors/sector_default.py", "Sector", namespace)
        inventory = pd.DataFrame({
            "SNAP_activity": ["A"], "NUTS2_code": ["R"], "P_day": ["D"],
            "P_month": pd.Series([np.nan], dtype=object),
            "P_week": pd.Series([np.nan], dtype=object), "P_hour": ["H"], "amount": [100.],
        }).set_index(["SNAP_activity", "NUTS2_code"])
        temporal = temporal_type(inventory, None, {"nuts2_info": "unused"}, model.time_step_list,
                                 holidays=False, daily_consistency=False)

        def read_profiles(frequency):
            """
            Supply normalized-profile validation with deterministic input tables.

            Parameters
            ----------
            frequency : str
                Temporal resolution requested by the profile-loading collaborator.

            Returns
            -------
            tuple
                Controlled profile DataFrame and original-to-loaded profile-ID mapping.
            """
            count, key = (profile_days, "D") if frequency == "daily" else (24, "H")
            profiles = pd.DataFrame([[1.] * count], index=[key],
                                    columns=[str(i) for i in range(1, count + 1)])
            mapping = {key: key}
            # Run the actual validation/policy logic before using the loaded data.
            temporal._check_temporal_mapping(profiles, mapping, frequency)
            return profiles, mapping

        temporal.__get_temporal_mapping__ = read_profiles
        temporal.__add_tzid_column__ = lambda path, frame: frame.assign(tzid="Atlantic/Azores")
        emissions, _, factors = temporal.initialize()
        local_dates = [timezone("UTC").localize(date).astimezone(timezone("Atlantic/Azores"))
                       for date in model.time_step_list]
        daily_expected = np.array([1 / (366 if isleap(date.year) else 365) for date in local_dates])
        hourly_expected = daily_expected / 24 / 3600
        sector = SimpleNamespace(only_horizontal=False, temporal_factors=factors)
        prepared = emissions.reset_index().set_index(["SNAP_activity", "NUTS2_code", "P_temp"])[["amount"]]
        actual_emissions = np.array([
            sector_type.distribute_temporally(sector, prepared, step).amount.iloc[0] for step in range(24)
        ])
        actual_daily = factors.iloc[0].to_numpy(dtype=float) * 24 * 3600
        return local_dates, daily_expected, actual_daily, hourly_expected * 100, actual_emissions

    def assert_correct(self, profile_days, start):
        """
        Check independently expected daily factors and scaled emissions.

        Parameters
        ----------
        profile_days : int
            Number of columns in the daily input profile, 365 or 366.
        start : datetime.datetime
            UTC simulation start used by the real schedule calculation.

        Returns
        -------
        list of datetime.datetime
            Local dates after checking expected factors and emissions.
        """
        local_dates, expected_daily, actual_daily, expected_emissions, actual_emissions = self.calculate(
            profile_days, start)
        # Verify the production consumer as well as the final factors.
        np.testing.assert_allclose(actual_emissions, expected_emissions, rtol=1e-12, atol=0)
        np.testing.assert_allclose(actual_daily, expected_daily, rtol=1e-12, atol=0)
        return local_dates

    def test_366_day_profile_across_local_year_boundary(self):
        """Verify 366 day profile across local year boundary."""
        dates, expected, actual, expected_emissions, actual_emissions = self.calculate(366, datetime(2025, 1, 1))
        self.assertEqual([date.year for date in dates], [2024] + [2025] * 23)
        print("366-day input: local years = 2024 then 2025; daily observed =", actual[[0, 1]].tolist(),
              "expected =", expected[[0, 1]].tolist(),
              "; emitted observed =", actual_emissions[[0, 1]].tolist(),
              "expected =", expected_emissions[[0, 1]].tolist())
        np.testing.assert_allclose(actual_emissions, expected_emissions, rtol=1e-12, atol=0)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)

    def test_365_day_profile_across_local_year_boundary(self):
        """Verify 365 day profile across local year boundary."""
        dates = self.assert_correct(365, datetime(2025, 1, 1))
        self.assertEqual({date.year for date in dates}, {2024, 2025})

    def test_transition_into_leap_year(self):
        """Verify transition into leap year."""
        for profile_days in [365, 366]:
            with self.subTest(profile_days=profile_days):
                dates = self.assert_correct(profile_days, datetime(2024, 1, 1))
                self.assertEqual([date.year for date in dates], [2023] + [2024] * 23)

    def test_single_local_year_controls(self):
        """Verify single local year controls."""
        for profile_days in [365, 366]:
            with self.subTest(profile_days=profile_days):
                dates = self.assert_correct(profile_days, datetime(2025, 1, 2))
                self.assertEqual({date.year for date in dates}, {2025})


if __name__ == "__main__":
    unittest.main()
