"""Projected Lagrangian dual controller with strict bounds and checkpoint serialization."""
from dataclasses import dataclass
from math import isfinite
from statistics import mean


@dataclass
class DualController:
    budget: float
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    value: float = 0.0
    integral: float = 0.0
    previous_error: float = 0.0
    lambda_min: float = 0.0
    lambda_max: float = 2.5e-4

    def __post_init__(self):
        vals = (self.budget, self.kp, self.ki, self.kd, self.value, self.lambda_min, self.lambda_max)
        if not all(isfinite(x) and x >= 0 for x in vals) or not self.budget or self.lambda_max < self.lambda_min:
            raise ValueError("Positive token budget and valid nonnegative finite PID/bound settings required")
        if not (self.lambda_min <= self.value <= self.lambda_max):
            raise ValueError(f"Initial dual value {self.value} outside [{self.lambda_min}, {self.lambda_max}]")

    def update(self, lengths) -> float:
        if not lengths or not all(isfinite(length) and length >= 0 for length in lengths):
            raise ValueError("A nonempty batch of nonnegative lengths is required")
        # Identical to mean(L / B) - 1 (LEASH 2512.21540, LACONIC 2602.14468).
        error = (mean(lengths) - self.budget) / self.budget
        integral = self.integral + error
        proposed = self.value + self.kp * error + self.ki * integral + self.kd * (error - self.previous_error)
        clamped = min(self.lambda_max, max(self.lambda_min, proposed))
        if self.lambda_min <= proposed <= self.lambda_max:
            self.integral = integral
        self.previous_error = error
        self.value = clamped
        return self.value

    def state_dict(self) -> dict:
        return {
            "value": self.value,
            "integral": self.integral,
            "previous_error": self.previous_error,
        }

    def load_state_dict(self, state: dict) -> None:
        self.value = min(self.lambda_max, max(self.lambda_min, float(state["value"])))
        self.integral = float(state.get("integral", 0.0))
        self.previous_error = float(state.get("previous_error", 0.0))


@dataclass
class LaggedScaleTracker:
    """Predictable positive RMS scale updated strictly AFTER each batch's policy gradient.

    Because scale_t depends only on batches 1..t-1 (F_{t-1}-measurable), dividing batch t
    advantages by scale_t preserves the exact unbiased expected gradient direction.
    """
    momentum: float = 0.9
    value: float = 1.0
    initialized: bool = False
    min_scale: float = 1e-3

    def __post_init__(self):
        if not (0.0 <= self.momentum < 1.0) or not isfinite(self.value) or self.value <= 0:
            raise ValueError("momentum must be in [0, 1) and value must be positive finite")

    def observe(self, batch_rms: float) -> float:
        if not isfinite(batch_rms) or batch_rms <= 0:
            return self.value
        clamped = max(self.min_scale, float(batch_rms))
        if not self.initialized:
            self.value = clamped
            self.initialized = True
        else:
            self.value = self.momentum * self.value + (1.0 - self.momentum) * clamped
        return self.value
