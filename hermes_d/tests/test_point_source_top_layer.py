"""Point-source top-boundary regressions without native geometry/MPI imports."""
import unittest
from unittest.mock import Mock

import pandas as pd

from hermes_d.tests.test_simulation_dates import load_definition


class PointSourceTopLayerTests(unittest.TestCase):
    def setUp(self):
        """Prepare the isolated fixtures required by each regression."""
        self.log = Mock()
        self.allocate = load_definition(
            "hermes_d/modules/vertical/vertical.py", "distribute_point_sources_vertically", {"log_message": self.log})

    def inventory(self, heights, plume_factors=None):
        """
        Build a small emissions inventory with independent expected values.

        Parameters
        ----------
        heights : array_like
            Point-source heights in the fixture vertical units.
        plume_factors : array_like or None, optional
            Per-source height multipliers; None uses unit factors.

        Returns
        -------
        pandas.DataFrame
            Small regional or point-source inventory with known expected values.
        """
        return pd.DataFrame({
            "Code": [f"plant{i}" for i in range(len(heights))],
            "height": heights,
            "plume_rise_factor": plume_factors if plume_factors is not None else [1.] * len(heights),
            "amount": [12.] * len(heights),
        })

    def test_top_boundary_is_excluded(self):
        """Verify top boundary is excluded."""
        for layers in [[100., 200.], [200.]]:
            with self.subTest(layers=layers):
                inputs = self.inventory([200.])
                result = self.allocate(inputs, layers)
                self.assertTrue(result.empty)
                self.assertIn("level", result.columns)
                self.assertNotIn("height", result.columns)
                self.assertNotIn("plume_rise_factor", result.columns)
                self.assertIn("height", inputs.columns)
                self.assertNotIn("level", inputs.columns)

    def test_plume_rise_at_or_above_top_is_excluded(self):
        """Verify plume rise at or above top is excluded."""
        result = self.allocate(self.inventory([20., 50., 80.], [2., 2., 2.]), [10., 50., 100.])
        self.assertEqual(result.Code.tolist(), ["plant0"])
        self.assertEqual(result.level.tolist(), [1])
        self.assertEqual(result.groupby("level").amount.sum().sum(), 12.)

    def test_existing_interior_boundary_convention_is_preserved(self):
        """Verify existing interior boundary convention is preserved."""
        result = self.allocate(self.inventory([0., 99., 100., 199.]), [100., 200.])
        self.assertEqual(result.level.tolist(), [0, 0, 1, 1])
        self.assertEqual(result.groupby("level").amount.sum().sum(), 48.)

    def test_surface_domain_keeps_only_in_domain_emissions(self):
        """Verify surface domain keeps only in domain emissions."""
        inputs = self.inventory([0., 5., 10., 20., -1., float("nan"), float("inf")])
        original = inputs.copy(deep=True)
        result = self.allocate(inputs, [10.])
        self.assertEqual(result.index.tolist(), [0, 1])
        self.assertEqual(result.level.tolist(), [0, 0])
        self.assertEqual(result.amount.sum(), 24.)
        pd.testing.assert_frame_equal(inputs, original)

    def test_all_sources_above_top_return_empty_without_error(self):
        """Verify all sources above top return empty without error."""
        result = self.allocate(self.inventory([201., 500.]), [100., 200.])
        self.assertTrue(result.empty)
        self.assertEqual(result.groupby("level").amount.sum().sum(), 0.)

    def test_empty_input_retains_output_schema(self):
        """Verify empty input retains output schema."""
        result = self.allocate(self.inventory([]), [10.])
        self.assertTrue(result.empty)
        self.assertEqual(set(result.columns), {"Code", "amount", "level"})

    def test_warning_identifies_each_excluded_source_and_height(self):
        """Verify warning identifies each excluded source and height."""
        result = self.allocate(self.inventory([5., 10., 20.]), [10.])
        self.assertEqual(result.Code.tolist(), ["plant0"])
        self.log.assert_called_once()
        message = self.log.call_args.args[0]
        self.assertEqual(self.log.call_args.kwargs, {"level": 7})
        for text in ["vertical domain [0, 10.0)", "Code='plant1', effective height=10.0",
                     "Code='plant2', effective height=20.0", "omitted", "not redistributed"]:
            self.assertIn(text, message)
        self.assertNotIn("plant0", message)

    def test_no_warning_when_all_sources_are_inside(self):
        """Verify no warning when all sources are inside."""
        self.allocate(self.inventory([0., 5.]), [10.])
        self.log.assert_not_called()

    def test_warning_falls_back_to_index_when_code_is_absent(self):
        """Verify warning falls back to index when code is absent."""
        inputs = self.inventory([20.]).drop(columns="Code")
        inputs.index = ["source-row"]
        self.allocate(inputs, [10.])
        self.assertIn("source-row", self.log.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
