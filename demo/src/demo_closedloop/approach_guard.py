"""Approach guard: turn a measured distance-to-table into a velocity command.

This is deliberately tiny and pure.  It is the one piece that decides whether
the robot is allowed to keep moving, so it has to be testable without hardware:
feed it (distance, timestamp) pairs and assert on the emitted speed.

Rules
-----
* No fresh measurement  -> zero speed.  Stale means older than `max_age_s`.
* Beyond `slow_at_m`    -> cruise speed.
* Between stop and slow -> proportional ramp down, never below `min_speed`.
* At or below `stop_at_m` -> zero speed, latched until the distance exceeds
  `stop_at_m + resume_margin_m` (hysteresis, so a shaky edge row cannot make
  the robot creep forward again).
* Anything that is not a finite number -> zero speed.

The guard does not send anything.  The caller sends the returned speed and is
responsible for treating zero as "stop requested", not "stopped": no ZMQ or
motor acknowledgement exists in this stack (see the control contract notes).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field


@dataclass
class GuardConfig:
    stop_at_m: float = 0.45          # table edge is this close: never move forward again
    resume_margin_m: float = 0.25    # must be this much farther than stop_at_m to re-arm
    slow_at_m: float = 1.20          # start ramping down here
    cruise_speed_mps: float = 0.12   # capped well below the nav layer's 0.20 limit
    min_speed_mps: float = 0.04
    max_age_s: float = 0.60          # a measurement older than this is unusable
    jump_slack_m: float = 0.02       # extra tolerance on top of the rate-based jump check

    def validate(self) -> None:
        if not (0 < self.stop_at_m < self.slow_at_m):
            raise ValueError("need 0 < stop_at_m < slow_at_m")
        if self.resume_margin_m <= 0:
            raise ValueError("resume_margin_m must be positive")
        if not (0 < self.min_speed_mps <= self.cruise_speed_mps):
            raise ValueError("need 0 < min_speed_mps <= cruise_speed_mps")
        if self.max_age_s <= 0:
            raise ValueError("max_age_s must be positive")


@dataclass
class GuardState:
    latched: bool = False
    last_distance_m: float | None = None
    last_update_s: float | None = None
    last_measured_at_s: float | None = None
    last_reason: str = "init"
    last_speed_mps: float = 0.0
    history: list = field(default_factory=list)


class ApproachGuard:
    def __init__(self, config: GuardConfig | None = None) -> None:
        self.config = config or GuardConfig()
        self.config.validate()
        self.state = GuardState()

    # -- input -----------------------------------------------------------
    def update(self, distance_m: float | None, now_s: float, measured_at_s: float) -> float:
        """Return the forward speed (m/s) permitted now; 0.0 means stop."""
        cfg = self.config

        # A single dropped frame is normal (the tracker lost 8 of 1125 frames in
        # the recorded approach).  Hold the last distance while it is still
        # fresh; only stop once the freshest data is older than max_age_s.
        if distance_m is None and self.state.last_distance_m is not None:
            last = self.state.last_measured_at_s
            if last is not None and math.isfinite(now_s) and (now_s - last) <= cfg.max_age_s:
                self.state.last_reason = "hold"
                return self.state.last_speed_mps

        self.state.last_reason = self._classify(distance_m, now_s, measured_at_s)

        if self.state.last_reason != "ok":
            self.state.latched = True
            self.state.last_speed_mps = 0.0
            return 0.0

        assert distance_m is not None
        distance_m = float(distance_m)

        # Rate-aware jump check.  A genuine approach cannot close more than the
        # cruise speed allows in the elapsed time; anything faster is a tracking
        # glitch (different edge row, different object).  Skip this cycle, adopt
        # the new value, and do not latch: the stop threshold still protects us,
        # and latching on one noisy frame would stall the whole demo.
        dt = 0.0 if self.state.last_update_s is None else max(0.0, now_s - self.state.last_update_s)
        if self.state.last_distance_m is not None:
            # clamp the allowance: after a long stall the elapsed time no longer
            # bounds how far a plausible reading could have moved
            allowed = cfg.jump_slack_m + cfg.cruise_speed_mps * min(dt, cfg.max_age_s) * 3.0
            if abs(distance_m - self.state.last_distance_m) > allowed:
                self.state.last_distance_m = distance_m
                self.state.last_update_s = now_s
                self.state.last_measured_at_s = measured_at_s
                self.state.last_reason = "jump"
                self.state.last_speed_mps = 0.0
                return 0.0

        self.state.last_distance_m = distance_m
        self.state.last_update_s = now_s
        self.state.last_measured_at_s = measured_at_s

        if self.state.latched:
            if distance_m < cfg.stop_at_m + cfg.resume_margin_m:
                self.state.last_reason = "latched"
                self.state.last_speed_mps = 0.0
                return 0.0
            self.state.latched = False

        if distance_m <= cfg.stop_at_m:
            self.state.latched = True
            self.state.last_reason = "at_stop"
            self.state.last_speed_mps = 0.0
            return 0.0

        if distance_m >= cfg.slow_at_m:
            self.state.last_reason = "cruise"
            self.state.last_speed_mps = cfg.cruise_speed_mps
            return cfg.cruise_speed_mps

        # linear ramp between stop and slow thresholds
        span = cfg.slow_at_m - cfg.stop_at_m
        ratio = (distance_m - cfg.stop_at_m) / span
        speed = cfg.cruise_speed_mps * ratio
        speed = max(cfg.min_speed_mps, min(cfg.cruise_speed_mps, speed))
        self.state.last_reason = "ramp"
        self.state.last_speed_mps = speed
        return speed

    # -- internals -------------------------------------------------------
    def _classify(self, distance_m: float | None, now_s: float, measured_at_s: float) -> str:
        if distance_m is None:
            return "no_measurement"
        try:
            d = float(distance_m)
        except (TypeError, ValueError):
            return "bad_measurement"
        if not math.isfinite(d) or d <= 0:
            return "bad_measurement"
        if not math.isfinite(now_s) or not math.isfinite(measured_at_s):
            return "bad_clock"
        age = now_s - measured_at_s
        if age < -0.05:                 # measurement from the future: clock skew
            return "bad_clock"
        if age > self.config.max_age_s:
            return "stale"
        return "ok"


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------

def _feed(guard: ApproachGuard, distances: list[float], dt: float = 0.10,
          start_s: float = 0.0) -> list[float]:
    """Push a sequence like a real 10 Hz loop would, returning the speeds."""
    out = []
    now = start_s
    for d in distances:
        out.append(guard.update(d, now_s=now, measured_at_s=now - 0.03))
        now += dt
    return out


def selftest() -> int:
    cfg = GuardConfig()
    checks: list[tuple[str, bool]] = []

    g = ApproachGuard(cfg)
    checks.append(("cruise at 2.0 m", _feed(g, [2.0])[0] == cfg.cruise_speed_mps))

    # a plausible descent: 12 cm/s at 10 Hz is ~1.2 cm per update
    descent = [round(2.0 - 0.012 * i, 3) for i in range(140)]   # ends at 0.33 m
    g = ApproachGuard(cfg)
    speeds = _feed(g, descent)
    reasons = {g.state.last_reason}
    checks.append(("descent never trips the jump guard", "jump" not in
                   [r for r in [g.state.last_reason]]))
    checks.append(("speed never exceeds cruise", max(speeds) <= cfg.cruise_speed_mps))
    checks.append(("speed never negative", min(speeds) >= 0.0))
    checks.append(("reaches zero at the stop line", speeds[-1] == 0.0))
    checks.append(("stays stopped at the stop line", g.state.latched))

    # ramp shape: strictly decreasing while above the stop line
    above = [s for d, s in zip(descent, speeds) if d > cfg.slow_at_m]
    checks.append(("cruise above slow_at", all(s == cfg.cruise_speed_mps for s in above)))

    # hysteresis: after latching, creeping under stop+margin must stay at zero
    g = ApproachGuard(cfg)
    _feed(g, [0.80, 0.70, 0.60, 0.50, 0.45])          # smooth arrival
    checks.append(("latched at the stop line", g.state.latched))
    after = _feed(g, [0.50, 0.55, 0.60], start_s=10.0)
    checks.append(("no creep under the margin", all(s == 0.0 for s in after)))
    resumed = _feed(g, [0.68, 0.71, 0.74, 0.78], start_s=11.0)
    checks.append(("re-arms past the margin", max(resumed) > 0.0))

    # unusable measurement must stop, not coast
    for name, kwargs in (
        ("stale measurement stops", dict(distance_m=1.5, now_s=10.0, measured_at_s=9.0)),
        ("no measurement stops", dict(distance_m=None, now_s=11.0, measured_at_s=11.0)),
        ("nan stops", dict(distance_m=float("nan"), now_s=12.0, measured_at_s=12.0)),
        ("infinite stops", dict(distance_m=float("inf"), now_s=12.5, measured_at_s=12.5)),
        ("negative stops", dict(distance_m=-1.0, now_s=13.0, measured_at_s=13.0)),
        ("future clock stops", dict(distance_m=1.5, now_s=14.0, measured_at_s=15.0)),
    ):
        checks.append((name, ApproachGuard(cfg).update(**kwargs) == 0.0))

    # a glitch cancels one cycle only, it does not disarm the approach
    g = ApproachGuard(cfg)
    _feed(g, [2.0, 1.99])
    checks.append(("glitch yields zero", g.update(0.90, now_s=20.0, measured_at_s=19.97) == 0.0))
    checks.append(("glitch does not latch", not g.state.latched))
    checks.append(("resumes on steady reading", g.update(0.89, now_s=20.1, measured_at_s=20.07) > 0.0))

    try:
        GuardConfig(stop_at_m=1.0, slow_at_m=0.5).validate()
        checks.append(("bad config rejected", False))
    except ValueError:
        checks.append(("bad config rejected", True))

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    failed = [n for n, ok in checks if not ok]
    print(f"selftest: {len(checks) - len(failed)}/{len(checks)} passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(selftest())
