"""Exercise the real controller with fake feedback, clock and bus; no hardware imports."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
LIFT = ROOT / "src/lerobot/robots/alohamini/lift_axis.py"


def controller():
    tree = ast.parse(LIFT.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.ImportFrom) and (n.module or "").startswith("lerobot"))]
    ns = {"__name__": __name__}
    exec(compile(tree, str(LIFT), "exec"), ns)
    clock = SimpleNamespace(now=0.0)
    ns["time"] = SimpleNamespace(monotonic=lambda: clock.now)
    bus = Mock()
    lift = ns["LiftAxis"](ns["LiftAxisConfig"](), bus, None)
    lift.get_height_mm = Mock(return_value=20.0)
    return lift, bus, clock


class LiftTargetTests(unittest.TestCase):
    def host_tick(self, lift, now):
        path = ROOT / "src/lerobot/robots/alohamini/lekiwi_host.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        loop = next(n for n in ast.walk(tree) if isinstance(n, ast.While))
        start = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.If)
                     and "host.watchdog_timeout_ms" in ast.unparse(n.test))
        end = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign)
                   and ast.unparse(n.targets[0]) == "last_observation")
        helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                      and n.name == "_stop_base_and_lift")
        robot = SimpleNamespace(lift=lift, stop_base=Mock(), get_observation=Mock(return_value={}))
        ns = dict(robot=robot, now=now, last_cmd_time=0, watchdog_active=False,
                  host=SimpleNamespace(watchdog_timeout_ms=1500), logging=Mock())
        exec(compile(ast.Module(body=[helper] + loop.body[start:end+1], type_ignores=[]), str(path), "exec"), ns)
        return robot, ns

    def test_host_advances_target_before_observation(self):
        lift, bus, _ = controller()
        lift.apply_action({"lift_axis.height_mm": 50})
        lift.get_height_mm.return_value = 50
        robot, _ = self.host_tick(lift, 0.5)
        self.assertEqual(bus.write.call_args.args[2], 0)
        robot.get_observation.assert_called_once_with()

    def test_host_watchdog_cancels_before_update(self):
        lift, bus, _ = controller()
        lift.apply_action({"lift_axis.height_mm": 50})
        bus.reset_mock()
        robot, ns = self.host_tick(lift, 2.0)
        self.assertTrue(ns["watchdog_active"])
        bus.write.assert_called_once_with("Goal_Velocity", "lift_axis", 0)
        robot.stop_base.assert_called_once_with()

    def test_host_handles_update_failure_after_zero_request(self):
        lift, bus, _ = controller()
        lift.apply_action({"lift_axis.height_mm": 50})
        lift.get_height_mm.side_effect = OSError("read failed")
        robot, ns = self.host_tick(lift, 0.5)
        self.assertEqual(bus.write.call_args.args[2], 0)
        ns["logging"].exception.assert_called_once()
        robot.get_observation.assert_called_once_with()

    def test_single_target_stops_on_later_feedback(self):
        lift, bus, _ = controller()
        lift.apply_action({"lift_axis.height_mm": 50})
        self.assertNotEqual(bus.write.call_args.args[2], 0)
        lift.get_height_mm.return_value = 50.0
        lift.update()
        self.assertEqual(bus.write.call_args.args, ("Goal_Velocity", "lift_axis", 0))
        bus.reset_mock()
        lift.get_height_mm.return_value = 20.0
        lift.update()
        bus.write.assert_not_called()

    def test_deadline_not_extended_by_unrelated_actions(self):
        lift, bus, clock = controller()
        lift.apply_action({"lift_axis.height_mm": 50})
        clock.now = lift.cfg.target_timeout_s
        lift.apply_action({"arm.pos": 10})
        lift.update()
        self.assertEqual(bus.write.call_args.args[2], 0)
        bus.reset_mock(); lift.update(); bus.write.assert_not_called()

    def test_stop_cancels_without_feedback(self):
        lift, bus, _ = controller()
        lift.apply_action({"lift_axis.height_mm": 50})
        lift.get_height_mm.side_effect = OSError("read failed")
        lift.apply_action({"lift_axis.vel": 0})
        self.assertEqual(bus.write.call_args.args[2], 0)
        bus.reset_mock(); lift.update(); bus.write.assert_not_called()

    def test_velocity_replaces_height_target(self):
        lift, bus, _ = controller()
        lift.apply_action({"lift_axis.height_mm": 50})
        lift.apply_action({"lift_axis.vel": 100})
        bus.reset_mock(); lift.update(); bus.write.assert_not_called()

    def test_invalid_target_cancels_previous_target(self):
        for value in [float("nan"), float("inf"), -1, 601, "bad"]:
            with self.subTest(value=value):
                lift, bus, _ = controller()
                lift.apply_action({"lift_axis.height_mm": 50})
                with self.assertRaises(ValueError):
                    lift.apply_action({"lift_axis.height_mm": value})
                self.assertEqual(bus.write.call_args.args[2], 0)
                bus.reset_mock(); lift.update(); bus.write.assert_not_called()

    def test_conflicting_keys_stop_and_reject(self):
        lift, bus, _ = controller()
        with self.assertRaises(ValueError):
            lift.apply_action({"lift_axis.height_mm": 50, "lift_axis.vel": 100})
        self.assertEqual(bus.write.call_args.args[2], 0)

    def test_feedback_failure_stops_and_invalidates(self):
        for value in [OSError("read failed"), float("nan"), float("inf")]:
            with self.subTest(value=value):
                lift, bus, _ = controller()
                lift.apply_action({"lift_axis.height_mm": 50})
                if isinstance(value, Exception):
                    lift.get_height_mm.side_effect = value
                else:
                    lift.get_height_mm.return_value = value
                with self.assertRaises((OSError, ValueError)):
                    lift.update()
                self.assertEqual(bus.write.call_args.args[2], 0)
                bus.reset_mock(); lift.update(); bus.write.assert_not_called()

    def test_failed_stop_retries_without_reviving_target(self):
        lift, bus, _ = controller()
        lift.apply_action({"lift_axis.height_mm": 50})
        bus.write.side_effect = OSError("write failed")
        with self.assertRaises(OSError):
            lift.stop()
        bus.write.side_effect = None
        bus.reset_mock(); lift.update()
        bus.write.assert_called_once_with("Goal_Velocity", "lift_axis", 0)
        bus.reset_mock(); lift.update(); bus.write.assert_not_called()

    def test_failed_velocity_read_does_not_send_motion(self):
        lift, bus, _ = controller()
        lift.get_height_mm.side_effect = OSError("read failed")
        with self.assertRaises(OSError):
            lift.apply_action({"lift_axis.vel": 100})
        bus.write.assert_called_once_with("Goal_Velocity", "lift_axis", 0)

    def test_boundaries_cancel_target(self):
        lift, bus, _ = controller()
        lift.get_height_mm.return_value = 5.0
        lift.apply_action({"lift_axis.height_mm": 0})
        self.assertEqual(bus.write.call_args.args[2], 0)
        lift.get_height_mm.return_value = 30.0
        bus.reset_mock(); lift.update(); bus.write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
