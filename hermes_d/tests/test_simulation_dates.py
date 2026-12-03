"""Constructor scheduling regressions without native MPI/geospatial initialization.

Load unchanged source definitions so these checks can run without importing the
application's native stack or configuring filesystem-backed logging.
"""
import ast
import os
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from dateutil.relativedelta import relativedelta


SOURCE = Path(__file__).resolve().parents[2]


def load_definition(relative_path, name, namespace):
    """
    Load an unchanged source definition with explicit test collaborators.

    Parameters
    ----------
    relative_path : str
        Repository-relative path containing the source definition.
    name : str
        Name of the class or function to load.
    namespace : dict
        Execution globals supplied to the unchanged source definition; updated in place.

    Returns
    -------
    object
        Loaded source class or function, with module-level imports bypassed.
    """
    tree = ast.parse((SOURCE / relative_path).read_text())
    definition = next(node for node in tree.body if getattr(node, "name", None) == name)
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        definition,
    ], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(SOURCE / relative_path), "exec"), namespace)
    return namespace[name]


class SimulationDateTests(unittest.TestCase):
    def setUp(self):
        """Prepare the isolated fixtures required by each regression."""
        communicator = SimpleNamespace(Get_rank=lambda: 0, Get_size=lambda: 1)
        namespace = dict(
            os=os, datetime=datetime, timedelta=timedelta, relativedelta=relativedelta,
            MPI=SimpleNamespace(COMM_WORLD=communicator),
            configure_logger=lambda **kwargs: None,
            log_message=lambda *args, **kwargs: None,
            record_time=lambda *args: None,
            get_time_stamp=lambda: 0,
            select_grid=lambda *args: SimpleNamespace(set_levels=lambda levels: None),
            select_clip=lambda *args: None,
            np=SimpleNamespace(array=lambda values: values),
        )
        namespace["calculate_date_array"] = load_definition(
            "hermes_d/modules/temporal/temporal.py", "calculate_date_array", namespace)
        self.model_type = load_definition("hermes_d/hermes.py", "HermesDelta", namespace)
        self.model_type.make_sector_list = lambda self: []

    def config(self, timestep_type="hourly", horizontal=False):
        """
        Build a controlled simulation configuration.

        Parameters
        ----------
        timestep_type : str, optional
            Configured interval type for the simulation fixture.
        horizontal : bool, optional
            Whether the fixture uses horizontal-only execution.

        Returns
        -------
        types.SimpleNamespace
            Configuration with controlled simulation dates and intervals.
        """
        options = SimpleNamespace(
            start_date=datetime(2024, 12, 31), only_horizontal=horizontal,
            output_dir="unused", log_level=1, first_time=False,
            output_model="DEFAULT", domain_type="regular", clipping=None,
            output_timestep_type=timestep_type, output_timestep_num=24,
            output_timestep_freq=1,
        )
        return SimpleNamespace(options=options, get_output_name=lambda date: date.strftime("%Y%m%d.nc"))

    def test_reinitialization_advances_all_hourly_steps_without_mutating_config(self):
        """Verify reinitialization advances all hourly steps without mutating config."""
        config = self.config()
        first = self.model_type(config)
        second = self.model_type(config, new_date=datetime(2025, 1, 1))
        self.assertEqual(first.time_step_list, [datetime(2024, 12, 31) + timedelta(hours=i) for i in range(24)])
        self.assertEqual(second.time_step_list, [datetime(2025, 1, 1) + timedelta(hours=i) for i in range(24)])
        self.assertEqual(config.options.start_date, datetime(2024, 12, 31))
        self.assertTrue(set(first.time_step_list).isdisjoint(second.time_step_list))

    def test_reinitialization_uses_active_date_for_all_supported_intervals(self):
        """Verify reinitialization uses active date for all supported intervals."""
        for kind, delta in [("daily", timedelta(days=1)), ("monthly", relativedelta(months=1)),
                            ("yearly", relativedelta(years=1))]:
            with self.subTest(kind=kind):
                config = self.config(kind)
                config.options.output_timestep_num = 2
                active = datetime(2025, 1, 1)
                model = self.model_type(config, new_date=active)
                self.assertEqual(model.time_step_list, [active, active + delta])

    def test_horizontal_reinitialization_keeps_single_active_timestamp(self):
        """Verify horizontal reinitialization keeps single active timestamp."""
        model = self.model_type(self.config(horizontal=True), new_date=datetime(2025, 1, 1))
        self.assertEqual(model.time_step_list, [datetime(2025, 1, 1)])


if __name__ == "__main__":
    unittest.main()
