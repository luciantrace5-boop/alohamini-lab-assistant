"""Run the actual watchdog branch and lift stop with fake devices only."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "src/lerobot/robots/alohamini/lekiwi_host.py"
LIFT = ROOT / "src/lerobot/robots/alohamini/lift_axis.py"


def watchdog(robot, active=False, now=2.0):
    tree = ast.parse(HOST.read_text(encoding="utf-8"))
    branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                  and "host.watchdog_timeout_ms" in ast.unparse(n.test))
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == "_stop_base_and_lift"]
    ns = dict(robot=robot, now=now, last_cmd_time=0, watchdog_active=active,
              host=SimpleNamespace(watchdog_timeout_ms=1000), logging=Mock())
    exec(compile(ast.Module(body=helpers+[branch], type_ignores=[]), str(HOST), "exec"), ns)
    return ns["watchdog_active"]


def fake_robot():
    return SimpleNamespace(stop_base=Mock(), lift=SimpleNamespace(stop=Mock()))


class WatchdogTests(unittest.TestCase):
    def test_timeout_stops_base_and_lift(self):
        r = fake_robot()
        self.assertTrue(watchdog(r))
        r.stop_base.assert_called_once_with()
        r.lift.stop.assert_called_once_with()

    def test_base_failure_still_stops_lift_and_allows_retry(self):
        r = fake_robot(); r.stop_base.side_effect = OSError("base unavailable")
        self.assertFalse(watchdog(r))
        r.lift.stop.assert_called_once_with()
        r.stop_base.side_effect = None
        self.assertTrue(watchdog(r))

    def test_lift_failure_still_stops_base_and_allows_retry(self):
        r = fake_robot(); r.lift.stop.side_effect = OSError("lift unavailable")
        self.assertFalse(watchdog(r))
        r.stop_base.assert_called_once_with()
        r.lift.stop.side_effect = None
        self.assertTrue(watchdog(r))

    def test_before_deadline_does_not_stop(self):
        r = fake_robot(); self.assertFalse(watchdog(r, now=0.5))
        r.stop_base.assert_not_called(); r.lift.stop.assert_not_called()

    def test_successful_watchdog_is_not_repeated(self):
        r = fake_robot(); self.assertTrue(watchdog(r, active=True))
        r.stop_base.assert_not_called(); r.lift.stop.assert_not_called()

    def test_lift_stop_needs_no_position_read_or_torque_change(self):
        tree = ast.parse(LIFT.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LiftAxis")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "stop")
        ns = {}; exec(compile(ast.Module(body=[method], type_ignores=[]), str(LIFT), "exec"), ns)
        bus = Mock(); obj = SimpleNamespace(enabled=True, _bus=bus, cfg=SimpleNamespace(name="lift_axis"))
        ns["stop"](obj)
        bus.write.assert_called_once_with("Goal_Velocity", "lift_axis", 0)
        bus.read.assert_not_called()
        bus.reset_mock(); obj.enabled=False; ns["stop"](obj); bus.write.assert_not_called()

if __name__ == "__main__": unittest.main()
