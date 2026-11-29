"""Exercise real nudge control flow with fake bus/time only; no hardware imports."""
from pathlib import Path
import importlib.util
import sys
import types
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "lab/lift_axis_nudge.py"
spec = importlib.util.spec_from_file_location("lift_nudge_under_test", SOURCE)
lift = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lift)


class FakeBus:
    def __init__(self, positions=(0, 0, 0), current=0, interrupt=False):
        self.positions = iter(positions)
        self.current = current
        self.interrupt = interrupt
        self.writes = []
        self.disconnected = False
        self.position_reads = 0

    def connect(self): pass

    def read(self, item, name, normalize=False):
        if item == "Present_Position":
            self.position_reads += 1
            if self.interrupt and self.position_reads > 1:
                raise KeyboardInterrupt()
            return next(self.positions)
        if item == "Present_Current": return self.current
        raise AssertionError(item)

    def write(self, item, name, value): self.writes.append((item, value))
    def disconnect(self, disable_torque):
        self.disconnected = True
        assert disable_torque is False


class NudgeResultTests(unittest.TestCase):
    def run_fake(self, bus, elapsed=100):
        motors = types.ModuleType("lerobot.motors")
        motors.Motor = lambda *args: object()
        motors.MotorNormMode = types.SimpleNamespace(DEGREES=1)
        feetech = types.ModuleType("lerobot.motors.feetech")
        feetech.FeetechMotorsBus = lambda **kwargs: bus
        feetech.OperatingMode = types.SimpleNamespace(VELOCITY=types.SimpleNamespace(value=1))
        modules = {"lerobot": types.ModuleType("lerobot"), "lerobot.motors": motors,
                   "lerobot.motors.feetech": feetech}
        with patch.dict(sys.modules, modules), patch.object(lift.time, "sleep"), \
             patch.object(lift.time, "monotonic", side_effect=[0, elapsed]), \
             patch.object(lift, "LEAD_MM_PER_REV", 84), patch.object(lift, "DIR_SIGN", -1), \
             patch.object(lift, "V_CMD", 900), patch.object(lift, "MAX_CURRENT_MA", 450), \
             patch.dict("os.environ", {"LIFT_MOTION_ENABLE": "1"}):
            return lift.nudge_lift_mm(5, dry_run=False, port="FAKE_ONLY")

    def assert_stopped(self, bus):
        self.assertEqual(bus.writes[-1], ("Goal_Velocity", 0))
        self.assertTrue(bus.disconnected)

    def test_stationary_timeout_is_failure(self):
        bus = FakeBus()
        result = self.run_fake(bus)
        self.assertTrue(result["timed_out"])
        self.assertFalse(result["ok"])
        self.assertIn("超时", result["error"])
        self.assertEqual(result["moved_mm_est"], 0)
        self.assert_stopped(bus)

    def test_reached_target_stays_successful(self):
        bus = FakeBus(positions=(100, 3900, 3900))
        result = self.run_fake(bus, elapsed=0.1)
        self.assertTrue(result["ok"])
        self.assertFalse(result["timed_out"])
        self.assertNotIn("error", result)
        self.assert_stopped(bus)

    def test_overcurrent_stays_failure(self):
        bus = FakeBus(current=100)
        result = self.run_fake(bus)
        self.assertFalse(result["ok"])
        self.assertIn("电流", result["error"])
        self.assert_stopped(bus)

    def test_interrupt_attempts_stop_and_disconnect(self):
        bus = FakeBus(interrupt=True)
        with self.assertRaises(KeyboardInterrupt): self.run_fake(bus)
        self.assert_stopped(bus)

if __name__ == "__main__": unittest.main()
