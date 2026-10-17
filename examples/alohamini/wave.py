from dataclasses import dataclass
from typing import Dict


def _step_toward(current: float, target: float, max_delta: float = 100.0) -> float:
    delta = target - current
    if abs(delta) <= max_delta:
        return target
    return current + (max_delta if delta > 0 else -max_delta)


@dataclass
class WaveController:
    step: int = 0
    tick: int = 0
    active: bool = False
    swing_index: int = 0
    step_interval: int = 2
    swings: int = 3
    amplitude: float = 300.0
    tolerance: float = 100.0
    origin: Dict[str, float] | None = None

    def start(self, origin_states: Dict[str, float]) -> None:
        self.origin = dict(origin_states or {})
        self.step = 0
        self.tick = 0
        self.swing_index = 0
        self.active = True

    def stop(self) -> None:
        self.active = False

    def update(self, state: Dict[str, float]) -> Dict[str, float]:
        """Call every control loop. Returns a dict of joint targets when active."""
        if not self.active:
            return {}

        targets: Dict[str, float] = {}

        if self.step == 0:
            name = "arm_left_shoulder_lift.pos"
            cur = state.get(name, self.origin.get(name, 0.0) if self.origin else 0.0)
            target = 3000.0
            if abs(cur - target) > self.tolerance:
                targets[name] = _step_toward(cur, target)
            else:
                targets[name] = target

        elif self.step == 1:
            name = "arm_left_elbow_flex.pos"
            cur = state.get(name, self.origin.get(name, 0.0) if self.origin else 0.0)
            target = 3000.0
            if abs(cur - target) > self.tolerance:
                targets[name] = _step_toward(cur, target)
            else:
                targets[name] = target

        elif self.step == 2:
            name = "arm_left_wrist_yaw.pos"
            center = self.origin.get(name, state.get(name, 0.0) if self.origin else 0.0)
            amp = self.amplitude if (self.swing_index % 2 == 0) else -self.amplitude
            targets[name] = center + amp

        self.tick += 1
        if self.tick >= self.step_interval:
            self.tick = 0
            if self.step < 2:
                self.step += 1
            else:
                self.swing_index += 1
                if self.swing_index >= self.swings * 2:
                    self.active = False

        return targets
