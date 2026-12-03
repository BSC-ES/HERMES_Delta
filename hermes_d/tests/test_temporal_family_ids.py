"""Regression checks for cross-family temporal IDs, without native I/O imports."""
import unittest
from datetime import datetime
from types import SimpleNamespace

import pandas as pd

from hermes_d.tests.test_simulation_dates import load_definition


class TemporalFamilyIdTests(unittest.TestCase):
    def setUp(self):
        """Prepare the isolated fixtures required by each regression."""
        namespace = dict(DataFrame=pd.DataFrame, MultiIndex=pd.MultiIndex, concat=pd.concat,
                         log_message=lambda *args, **kwargs: None,
                         dict_to_ordered_str=lambda value: str(value))
        self.temporal_type = load_definition(
            "hermes_d/modules/temporal/temporal.py", "TemporalDelta", namespace)
        self.sector_type = load_definition(
            "hermes_d/modules/sectors/sector_default.py", "Sector", namespace)

    def inventory(self, families, points=False):
        """
        Build a small emissions inventory with independent expected values.

        Parameters
        ----------
        families : list of str
            Temporal families included in the regional fixture.
        points : bool, optional
            Build point-source rows rather than regional rows.

        Returns
        -------
        pandas.DataFrame
            Small regional or point-source inventory with known expected values.
        """
        rows = []
        for family in families:
            # Repeated regional combinations must keep the same association.
            for number in range(1 if points else 2):
                profile = ("DP" if points else "D") if family == "day" else ("MP" if points else "M")
                rows.append(dict(SNAP_activity=f"{family}{number}", NUTS2_code="R",
                                 P_day=profile if family == "day" else float("nan"),
                                 P_month=profile if family == "month_week" else float("nan"),
                                 P_week="W" if family == "month_week" else float("nan"), P_hour="H",
                                 amount=100.0, expected={"D": 2., "DP": 3., "M": 5., "MP": 7.}[profile]))
        return pd.DataFrame(rows).astype({key: object for key in ["P_day", "P_month", "P_week"]}).set_index(
            ["SNAP_activity", "NUTS2_code"])

    def run_case(self, families, with_points, point_families=None):
        """
        Check factor identity and resulting values for the selected temporal families.

        Parameters
        ----------
        families : list of str
            Temporal families included in the regional fixture.
        with_points : bool
            Whether the scenario includes a point-source inventory.
        point_families : list of str or None, optional
            Point-source families; None reuses the regional families.

        Returns
        -------
        None
        """
        regional = self.inventory(families)
        selected_point_families = families if point_families is None else point_families
        points = self.inventory(selected_point_families, points=True) if with_points else None
        temporal = self.temporal_type(regional, points, {"nuts2_info": "unused"}, [datetime(2024, 1, 1)])

        # Replace file loading and scientific factor calculation only; execute real
        # family splitting, profile IDs, regional/point unification and initialization.
        temporal.__get_temporal_mapping__ = lambda frequency: (
            pd.DataFrame(), {key: key for key in ["D", "DP", "M", "MP", "W", "H"]})
        temporal.__add_tzid_column__ = lambda path, frame: frame.assign(tzid="UTC")
        values = {"D": 2., "DP": 3., "M": 5., "MP": 7.}

        def factors(profiles, mapping, daily=False):
            """
            Produce distinct synthetic factors for each temporal combination.

            Parameters
            ----------
            profiles : dict
                Controlled temporal profile tables supplied by the fixture.
            mapping : pandas.DataFrame
                Profile-ID mapping used to produce deterministic synthetic factors.
            daily : bool, optional
                Select the daily family rather than monthly/weekly factors.

            Returns
            -------
            pandas.DataFrame
                Deterministic factors aligned with the supplied profile mapping.
            """
            column = "P_day" if daily else "P_month"
            # Non-positional lookup must work regardless of factor row order.
            return pd.DataFrame({0: mapping[column].map(values)}).iloc[::-1]

        temporal.__calculate_yr_to_hr_profiles__ = factors
        seie, ps, factor_table = temporal.initialize()
        self.assertTrue(factor_table.index.is_unique)
        expected_profiles = len(families) + (len(selected_point_families) if with_points else 0)
        self.assertEqual(len(factor_table), expected_profiles)
        for frame, original in [(seie, regional)] + ([(ps, points)] if with_points else []):
            self.assertEqual(len(frame), len(original))
            self.assertFalse(frame.P_temp.isna().any())
            self.assertTrue(frame.P_temp.isin(factor_table.index).all())
            # Verify the actual downstream scaling, not just ID uniqueness.
            sector = SimpleNamespace(only_horizontal=False, temporal_factors=factor_table)
            inputs = frame.reset_index().set_index(["SNAP_activity", "NUTS2_code", "P_temp"])[["amount"]]
            actual = self.sector_type.distribute_temporally(sector, inputs, 0)
            expected = (original.amount * original.expected).rename("amount")
            pd.testing.assert_series_equal(actual.amount.sort_index(), expected.sort_index())
        # Equal regional combinations within each family remain shared.
        self.assertEqual(seie.P_temp.nunique(), len(families))

    def test_mixed_families_with_regional_and_point_sources(self):
        """Verify mixed families with regional and point sources."""
        self.run_case(["day", "month_week"], with_points=True)

    def test_mixed_families_without_points(self):
        """Verify mixed families without points."""
        self.run_case(["day", "month_week"], with_points=False)

    def test_point_only_family_is_retained(self):
        """Verify point only family is retained."""
        for regional_family, point_family in [("day", "month_week"), ("month_week", "day")]:
            with self.subTest(regional_family=regional_family):
                self.run_case([regional_family], with_points=True, point_families=[point_family])

    def test_mixed_points_with_one_regional_family(self):
        """Verify mixed points with one regional family."""
        for regional_family in ["day", "month_week"]:
            with self.subTest(regional_family=regional_family):
                self.run_case([regional_family], with_points=True, point_families=["day", "month_week"])

    def test_single_family_controls(self):
        """Verify single family controls."""
        for family in ["day", "month_week"]:
            for points in [False, True]:
                with self.subTest(family=family, points=points):
                    self.run_case([family], with_points=points)


if __name__ == "__main__":
    unittest.main()
