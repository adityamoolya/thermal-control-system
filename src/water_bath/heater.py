"""Heater actuator model for the water bath thermal control system.

This module is intentionally kept separate from ``thermal_model.py`` so that
physical plant dynamics (water heat capacity and losses) remain decoupled from
actuator hardware characteristics (power rating, saturation, and switching).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class HeaterParameters:
    """Configurable parameters of the electric heating element actuator.

    Attributes:
        max_power: Maximum rated thermal/electrical power P_max [W]. Must be > 0.
        min_power: Minimum deliverable power P_min [W]. Default 0.0 W
            (a resistive heater cannot actively cool). Must satisfy 0 <= min_power <= max_power.
        min_control: Lower bound of the incoming controller command signal
            (e.g. 0.0 for normalized duty cycle, or 0.0 for 0-100%).
        max_control: Upper bound of the incoming controller command signal
            (e.g. 1.0 for normalized duty cycle, or 100.0 for percentage).
            Must satisfy max_control > min_control.
    """

    max_power: float = 500.0
    min_power: float = 0.0
    min_control: float = 0.0
    max_control: float = 1.0

    def __post_init__(self) -> None:
        """Validate actuator bounds to enforce physical realizability."""
        if self.max_power <= 0.0:
            raise ValueError(f"Maximum heater power must be strictly positive, got {self.max_power} W.")
        if self.min_power < 0.0:
            raise ValueError(
                f"Minimum heater power cannot be negative (heaters cannot cool), got {self.min_power} W."
            )
        if self.min_power > self.max_power:
            raise ValueError(
                f"Minimum power ({self.min_power} W) cannot exceed maximum power ({self.max_power} W)."
            )
        if self.max_control <= self.min_control:
            raise ValueError(
                f"max_control ({self.max_control}) must be strictly greater than "
                f"min_control ({self.min_control})."
            )


class Heater:
    """Reusable heater actuator converting controller commands into thermal power [W].

    Supports:
    - Continuous linear power mapping with saturation clamping.
    - Discrete relay ON/OFF switching.
    - Time-proportioned PWM switching for SSR / microcontroller hardware modelling.
    """

    def __init__(self, params: HeaterParameters | None = None) -> None:
        """Initialize the heater with configurable physical parameters."""
        self.params: HeaterParameters = params if params is not None else HeaterParameters()

    def saturate_control(self, control_signal: float) -> float:
        """Clamp controller command into [min_control, max_control]."""
        return max(self.params.min_control, min(self.params.max_control, float(control_signal)))

    def is_saturated(self, control_signal: float) -> bool:
        """Return True if the requested control signal exceeds actuator bounds."""
        return control_signal < self.params.min_control or control_signal > self.params.max_control

    def compute_power(self, control_signal: float) -> float:
        """Convert a controller output signal into actual saturated heater power [W].

        Maps ``control_signal`` linearly from ``[min_control, max_control]`` to
        ``[min_power, max_power]`` after clamping out-of-range commands.

        Args:
            control_signal: Commanded control effort from a controller.

        Returns:
            Actual thermal power delivered to the water bath [W].
        """
        clamped = self.saturate_control(control_signal)
        control_span = self.params.max_control - self.params.min_control
        normalized = (clamped - self.params.min_control) / control_span
        power_span = self.params.max_power - self.params.min_power
        return self.params.min_power + normalized * power_span

    def switch(self, is_on: bool) -> float:
        """Discrete ON/OFF actuator switching (e.g. mechanical relay or SSR).

        Args:
            is_on: True energizes the heater at max_power; False sets min_power.

        Returns:
            Delivered heater power [W].
        """
        return self.params.max_power if is_on else self.params.min_power

    def pwm_power(
        self,
        t: float,
        control_signal: float,
        period_seconds: float = 1.0,
    ) -> float:
        """Optional time-proportioned (PWM) switching behaviour for a given time t.

        Models a microcontroller + Solid-State Relay (SSR) turning the full heater
        ON for a fraction of ``period_seconds`` proportional to the clamped
        normalized control signal.

        Args:
            t: Current simulation time [s]. Must be >= 0.
            control_signal: Commanded control signal (clamped to [min_control, max_control]).
            period_seconds: PWM switching period [s]. Must be > 0.

        Returns:
            Instantaneous switched power: either ``max_power`` or ``min_power`` [W].
        """
        if period_seconds <= 0.0:
            raise ValueError(f"PWM period must be strictly positive, got {period_seconds} s.")
        if t < 0.0:
            raise ValueError(f"Time t must be non-negative, got {t} s.")

        clamped = self.saturate_control(control_signal)
        duty_cycle = (clamped - self.params.min_control) / (
            self.params.max_control - self.params.min_control
        )

        if duty_cycle <= 0.0:
            return self.params.min_power
        if duty_cycle >= 1.0:
            return self.params.max_power

        # Phase within the current PWM window [0.0, 1.0)
        phase = (t % period_seconds) / period_seconds
        return self.switch(phase < duty_cycle)
