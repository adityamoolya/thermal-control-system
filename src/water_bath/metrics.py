"""Performance evaluation metrics for closed-loop temperature control."""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import trapezoid


@dataclass(frozen=True)
class PerformanceMetrics:
    """Quantitative step-response and error-integral performance metrics.

    Attributes:
        rise_time_s: Time to transition from 10% to 90% of the step change [s].
            NaN if the response never reaches 90% of the step.
        settling_time_s: Time after which |T(t) - T_sp| remains <= tolerance [s].
            NaN if the response is outside the tolerance band at the end of simulation.
        overshoot_c: Maximum temperature excursion past setpoint [°C] (>= 0).
        overshoot_pct: Percentage overshoot relative to step magnitude [%].
        steady_state_error_c: Signed mean error (T_sp - T) over the final window [°C].
        steady_state_abs_error_c: Mean absolute error |T_sp - T| over the final window [°C].
        iae: Integrated Absolute Error ∫|e(t)| dt [°C·s].
        ise: Integrated Squared Error ∫e(t)^2 dt [°C^2·s].
    """

    rise_time_s: float
    settling_time_s: float
    overshoot_c: float
    overshoot_pct: float
    steady_state_error_c: float
    steady_state_abs_error_c: float
    iae: float
    ise: float


def compute_performance_metrics(
    time: np.ndarray,
    temperature: np.ndarray,
    setpoint: np.ndarray | float,
    settling_tolerance_c: float = 0.5,
    steady_state_fraction: float = 0.1,
) -> PerformanceMetrics:
    """Compute transient and steady-state control metrics from a step response.

    Args:
        time: Monotonically increasing time vector [s].
        temperature: Measured bath temperature trajectory T(t) [°C].
        setpoint: Constant setpoint [°C] or array matching ``time``.
        settling_tolerance_c: Half-width of the settling band around setpoint [°C].
        steady_state_fraction: Fraction of final samples used for steady-state error.

    Returns:
        PerformanceMetrics instance.
    """
    t = np.asarray(time, dtype=float)
    temp = np.asarray(temperature, dtype=float)
    sp = np.full_like(temp, float(setpoint)) if np.ndim(setpoint) == 0 else np.asarray(setpoint, dtype=float)

    if len(t) < 2 or len(t) != len(temp) or len(sp) != len(temp):
        raise ValueError("time, temperature, and setpoint must have equal length >= 2.")
    if settling_tolerance_c <= 0.0:
        raise ValueError(f"settling_tolerance_c must be > 0, got {settling_tolerance_c}.")

    error = sp - temp
    target_sp = float(sp[-1])
    t0 = float(temp[0])
    step_delta = target_sp - t0

    # 1. Rise Time (10% to 90% of step)
    rise_time_s = float("nan")
    if abs(step_delta) > 1e-9:
        if step_delta > 0:
            t10_level = t0 + 0.1 * step_delta
            t90_level = t0 + 0.9 * step_delta
            idx10 = np.where(temp >= t10_level)[0]
            idx90 = np.where(temp >= t90_level)[0]
        else:
            t10_level = t0 + 0.1 * step_delta
            t90_level = t0 + 0.9 * step_delta
            idx10 = np.where(temp <= t10_level)[0]
            idx90 = np.where(temp <= t90_level)[0]

        if len(idx10) > 0 and len(idx90) > 0:
            rise_time_s = float(t[idx90[0]] - t[idx10[0]])

    # 2. Overshoot
    if step_delta > 1e-9:
        overshoot_c = float(max(0.0, np.max(temp) - target_sp))
        overshoot_pct = float(100.0 * overshoot_c / step_delta)
    elif step_delta < -1e-9:
        overshoot_c = float(max(0.0, target_sp - np.min(temp)))
        overshoot_pct = float(100.0 * overshoot_c / abs(step_delta))
    else:
        overshoot_c = 0.0
        overshoot_pct = 0.0

    # 3. Settling Time (last instant outside |T - T_sp| <= settling_tolerance_c)
    outside = np.where(np.abs(temp - target_sp) > settling_tolerance_c)[0]
    if len(outside) == 0:
        settling_time_s = float(t[0])
    elif outside[-1] == len(t) - 1:
        settling_time_s = float("nan")
    else:
        settling_time_s = float(t[outside[-1] + 1])

    # 4. Steady-State Error (final window)
    ss_count = max(1, int(np.ceil(len(t) * steady_state_fraction)))
    ss_error = float(np.mean(error[-ss_count:]))
    ss_abs_error = float(np.mean(np.abs(error[-ss_count:])))

    # 5. Error Integrals
    iae = float(trapezoid(np.abs(error), t))
    ise = float(trapezoid(error**2, t))

    return PerformanceMetrics(
        rise_time_s=rise_time_s,
        settling_time_s=settling_time_s,
        overshoot_c=overshoot_c,
        overshoot_pct=overshoot_pct,
        steady_state_error_c=ss_error,
        steady_state_abs_error_c=ss_abs_error,
        iae=iae,
        ise=ise,
    )
