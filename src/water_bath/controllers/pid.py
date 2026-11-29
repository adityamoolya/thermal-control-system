"""Discrete-time PID temperature controller with anti-windup and derivative filtering.

Designed for direct equivalence to embedded microcontroller firmware (Part B):
- Fixed sampling interval dt (T_s)
- Output clamping to actuator limits [output_min, output_max]
- Conditional integration anti-windup (prevents integral windup during saturation)
- Derivative-on-measurement with first-order low-pass filter (avoids setpoint
  derivative kick and attenuates high-frequency temperature sensor noise)
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PIDParameters:
    """Configuration parameters for the discrete-time PID controller.

    Attributes:
        kp: Proportional gain [control_unit / °C]. Must be >= 0.
        ki: Integral gain [control_unit / (°C·s)]. Must be >= 0.
        kd: Derivative gain [control_unit·s / °C]. Must be >= 0.
        setpoint: Target water temperature [°C].
        dt: Controller sampling interval T_s [s]. Must be > 0.
        output_min: Minimum controller output (default 0.0).
        output_max: Maximum controller output (default 1.0). Must be > output_min.
        derivative_filter_tau: First-order low-pass filter time constant tau_f [s]
            applied to the derivative term. Set to 0.0 to disable filtering. Must be >= 0.
    """

    kp: float = 0.08
    ki: float = 0.0004
    kd: float = 1.5
    setpoint: float = 60.0
    dt: float = 1.0
    output_min: float = 0.0
    output_max: float = 1.0
    derivative_filter_tau: float = 5.0

    def __post_init__(self) -> None:
        if self.kp < 0.0 or self.ki < 0.0 or self.kd < 0.0:
            raise ValueError(
                f"PID gains must be non-negative, got kp={self.kp}, ki={self.ki}, kd={self.kd}."
            )
        if self.dt <= 0.0:
            raise ValueError(f"Sampling interval dt must be strictly positive, got {self.dt} s.")
        if self.output_max <= self.output_min:
            raise ValueError(
                f"output_max ({self.output_max}) must be strictly greater than "
                f"output_min ({self.output_min})."
            )
        if self.derivative_filter_tau < 0.0:
            raise ValueError(
                f"Derivative filter time constant must be non-negative, got {self.derivative_filter_tau} s."
            )


class PIDController:
    """Discrete-time PID controller with conditional anti-windup and filtered derivative."""

    def __init__(
        self,
        params: PIDParameters | None = None,
        anti_windup: bool = True,
    ) -> None:
        """Initialize the PID controller.

        Args:
            params: Controller gains, sampling interval, and clamping bounds.
            anti_windup: Enable conditional integration clamping when saturated.
                Should be True in production; False is supported for educational comparison.
        """
        self.params: PIDParameters = params if params is not None else PIDParameters()
        self.anti_windup: bool = anti_windup

        self._integral: float = 0.0
        self._prev_measurement: float | None = None
        self._filtered_derivative: float = 0.0

        # Diagnostic terms for inspection and plotting
        self.p_term: float = 0.0
        self.i_term: float = 0.0
        self.d_term: float = 0.0
        self.last_output: float = 0.0

    def reset(self) -> None:
        """Reset internal integrator, derivative filter, and previous measurement state."""
        self._integral = 0.0
        self._prev_measurement = None
        self._filtered_derivative = 0.0
        self.p_term = 0.0
        self.i_term = 0.0
        self.d_term = 0.0
        self.last_output = 0.0

    def set_setpoint(self, new_setpoint: float) -> None:
        """Update target temperature setpoint without resetting controller state."""
        self.params = PIDParameters(
            kp=self.params.kp,
            ki=self.params.ki,
            kd=self.params.kd,
            setpoint=new_setpoint,
            dt=self.params.dt,
            output_min=self.params.output_min,
            output_max=self.params.output_max,
            derivative_filter_tau=self.params.derivative_filter_tau,
        )

    def _clamp(self, value: float) -> float:
        return max(self.params.output_min, min(self.params.output_max, value))

    def update(self, measured_temperature: float) -> float:
        """Compute saturated PID control output for the current sampling step.

        Uses:
        - Proportional on error: P = kp * (setpoint - T)
        - Integral with conditional clamping anti-windup
        - Derivative-on-measurement with low-pass filter:
            D_raw = -kd * (T_k - T_{k-1}) / dt
            D_k   = alpha * D_{k-1} + (1 - alpha) * D_raw,  alpha = tau_f / (tau_f + dt)
        """
        p = self.params
        error = p.setpoint - measured_temperature

        # 1. Proportional term
        p_term = p.kp * error

        # 2. Derivative-on-measurement with first-order low-pass filter
        if self._prev_measurement is None:
            d_raw = 0.0
        else:
            d_raw = -p.kd * (measured_temperature - self._prev_measurement) / p.dt

        if p.derivative_filter_tau > 0.0:
            alpha = p.derivative_filter_tau / (p.derivative_filter_tau + p.dt)
            d_term = alpha * self._filtered_derivative + (1.0 - alpha) * d_raw
        else:
            d_term = d_raw

        self._filtered_derivative = d_term
        self._prev_measurement = measured_temperature

        # 3. Integral term with conditional integration (anti-windup)
        candidate_integral = self._integral + p.ki * error * p.dt
        unsat_output = p_term + candidate_integral + d_term
        sat_output = self._clamp(unsat_output)

        if self.anti_windup:
            # Freeze integrator if saturated AND error would push further into saturation
            saturated_high = unsat_output > p.output_max and error > 0.0
            saturated_low = unsat_output < p.output_min and error < 0.0
            if not (saturated_high or saturated_low):
                self._integral = candidate_integral
        else:
            self._integral = candidate_integral

        final_unsat = p_term + self._integral + d_term
        final_output = self._clamp(final_unsat)

        self.p_term = p_term
        self.i_term = self._integral
        self.d_term = d_term
        self.last_output = final_output
        return final_output
