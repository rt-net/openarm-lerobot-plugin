import time


class VelocityLimiter:
    """Limit the rate of change of position commands.

    Each command is clamped so that it moves at most ``max_velocity * dt`` away from
    the previous command, where ``dt`` is the measured time between calls.
    When commands start (or resume after more than ``timeout`` seconds without one),
    the limit ramps up linearly from 0 over ``soft_start_duration`` seconds.
    Keys without a velocity limit or a reference position are passed through as-is.
    """

    def __init__(
        self,
        max_velocity: dict[str, float],
        soft_start_duration: float = 0.0,
        timeout: float = 0.5,
    ) -> None:
        self.max_velocity = max_velocity
        self.soft_start_duration = soft_start_duration
        self.timeout = timeout
        self.position: dict[str, float] | None = None
        self._last_time: float | None = None
        self._start_time = 0.0

    def reset(self, position: dict[str, float] | None = None) -> None:
        """Set the reference position and soft-start from the next command."""
        self.position = dict(position) if position is not None else None
        self._last_time = None

    def update(self, position: dict[str, float]) -> None:
        """Overwrite the reference position, e.g. with the command actually sent after clipping."""
        if self.position is None:
            self.position = {}
        self.position.update(position)

    def __call__(self, target: dict[str, float]) -> dict[str, float]:
        now = time.perf_counter()
        if self._last_time is None or now - self._last_time > self.timeout:
            self._start_time = now
            dt = 0.0
        else:
            dt = now - self._last_time
        self._last_time = now

        if self.soft_start_duration > 0:
            scale = min(1.0, (now - self._start_time) / self.soft_start_duration)
        else:
            scale = 1.0

        position = self.position or {}
        limited = dict(target)
        for key, value in target.items():
            if key not in self.max_velocity or key not in position:
                continue
            max_delta = self.max_velocity[key] * dt * scale
            delta = max(-max_delta, min(max_delta, value - position[key]))
            limited[key] = position[key] + delta
        self.update(limited)
        return limited
