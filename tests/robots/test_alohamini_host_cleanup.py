from types import SimpleNamespace

import pytest

from lerobot.robots.alohamini import lekiwi_host


def test_shutdown_requests_lift_and_base_stop_before_disconnect():
    events = []
    robot = SimpleNamespace(
        lift=SimpleNamespace(stop=lambda: events.append("lift.stop")),
        stop_base=lambda: events.append("base.stop"),
        disconnect=lambda: events.append("robot.disconnect"),
    )
    host = SimpleNamespace(disconnect=lambda: events.append("host.disconnect"))

    lekiwi_host._shutdown_robot_and_host(robot, host)

    assert events == [
        "lift.stop",
        "base.stop",
        "robot.disconnect",
        "host.disconnect",
    ]


def test_shutdown_continues_after_lift_stop_failure(caplog):
    events = []

    def fail_lift_stop():
        events.append("lift.stop")
        raise OSError("fake lift bus failure")

    robot = SimpleNamespace(
        lift=SimpleNamespace(stop=fail_lift_stop),
        stop_base=lambda: events.append("base.stop"),
        disconnect=lambda: events.append("robot.disconnect"),
    )
    host = SimpleNamespace(disconnect=lambda: events.append("host.disconnect"))

    lekiwi_host._shutdown_robot_and_host(robot, host)

    assert events == ["lift.stop", "base.stop", "robot.disconnect", "host.disconnect"]
    assert "Failed to request lift stop" in caplog.text


def test_connect_failure_still_enters_shutdown(monkeypatch):
    events = []

    class FakeRobot:
        lift = SimpleNamespace(stop=lambda: events.append("lift.stop"))

        def connect(self):
            events.append("robot.connect")
            raise RuntimeError("fake connect failure")

        def stop_base(self):
            events.append("base.stop")

        def disconnect(self):
            events.append("robot.disconnect")

    robot = FakeRobot()
    monkeypatch.setattr(lekiwi_host.sys, "argv", ["lekiwi_host.py"])
    monkeypatch.setattr(lekiwi_host, "LeKiwiConfig", SimpleNamespace)
    monkeypatch.setattr(lekiwi_host, "LeKiwi", lambda config: robot)

    with pytest.raises(RuntimeError, match="fake connect failure"):
        lekiwi_host.main()

    assert events == ["robot.connect", "lift.stop", "base.stop", "robot.disconnect"]
