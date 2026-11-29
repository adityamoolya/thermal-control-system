"""Systematic PID tuning methods for first-order thermal processes.

Models the water bath + heater as a First-Order Plus Dead-Time (FOPDT) plant:
    G(s) = K_plant * exp(-theta * s) / (tau * s + 1)

Where:
    K_plant = P_max / UA       [°C per unit normalized control u in [0, 1]]
    tau     = (m * c_p) / UA   [seconds]
    theta   = effective delay  [seconds] (sampling half-period + sensor/coil lag)

Provides:
- Internal Model Control (IMC / Lambda tuning) for PI and PID controllers.
- Classical Ziegler-Nichols open-loop step-response tuning (for comparison).
"""

from dataclasses import dataclass

from .config import ThermalParameters
from .controllers.pid import PIDParameters
from .heater import HeaterParameters


@dataclass(frozen=True)
class FOPDTModel:
    """First-Order Plus Dead-Time (FOPDT) process representation."""

    process_gain: float  # K_plant [°C / control_unit]
    time_constant: float  # tau [s]
    dead_time: float  # theta [s] (>= 0)

    def __post_init__(self) -> None:
        if self.process_gain <= 0.0:
            raise ValueError(f"process_gain must be > 0, got {self.process_gain}.")
        if self.time_constant <= 0.0:
            raise ValueError(f"time_constant must be > 0, got {self.time_constant}.")
        if self.dead_time < 0.0:
            raise ValueError(f"dead_time must be >= 0, got {self.dead_time}.")


def identify_fopdt_from_parameters(
    thermal_params: ThermalParameters,
    heater_params: HeaterParameters,
    dead_time: float = 0.5,
) -> FOPDTModel:
    """Derive exact FOPDT parameters analytically from physical plant and heater specs.

    Args:
        thermal_params: Water bath thermal parameters.
        heater_params: Heater actuator parameters.
        dead_time: Effective delay theta [s] (default 0.5 s = dt/2 for 1 Hz sampling).

    Returns:
        FOPDTModel characterizing the linearized plant from normalized u to T.
    """
    control_span = heater_params.max_control - heater_params.min_control
    power_span = heater_params.max_power - heater_params.min_power
    # Gain: steady-state temperature change per unit change in controller output
    process_gain = (power_span / control_span) / thermal_params.ua
    return FOPDTModel(
        process_gain=process_gain,
        time_constant=thermal_params.thermal_time_constant,
        dead_time=dead_time,
    )


def tune_imc_pi(
    model: FOPDTModel,
    closed_loop_tau: float,
    setpoint: float = 60.0,
    dt: float = 1.0,
    output_min: float = 0.0,
    output_max: float = 1.0,
    use_simc: bool = True,
) -> PIDParameters:
    """Internal Model Control (IMC / Skogestad SIMC) PI tuning for a thermal plant.

    Pure IMC cancels the dominant thermal time constant using T_i = tau.
    On lag-dominant thermal baths (tau >> theta) with actuator saturation,
    Skogestad's SIMC rule limits T_i = min(tau, 4 * (tau_c + theta)) to avoid
    sluggish integral tailing after warm-up saturation.

    Args:
        model: Identified FOPDT plant model.
        closed_loop_tau: Desired closed-loop response time constant lambda [s].
            Smaller values yield faster response; larger values yield gentler control.
        setpoint: Target setpoint [°C].
        dt: Controller sampling interval [s].
        output_min: Minimum control output.
        output_max: Maximum control output.
        use_simc: Apply Skogestad SIMC integral cap (recommended for thermal baths).
    """
    if closed_loop_tau <= 0.0:
        raise ValueError(f"closed_loop_tau must be > 0, got {closed_loop_tau}.")

    denom = model.process_gain * (closed_loop_tau + model.dead_time)
    kp = model.time_constant / denom
    ti = min(model.time_constant, 4.0 * (closed_loop_tau + model.dead_time)) if use_simc else model.time_constant
    ki = kp / ti
    return PIDParameters(
        kp=kp,
        ki=ki,
        kd=0.0,
        setpoint=setpoint,
        dt=dt,
        output_min=output_min,
        output_max=output_max,
        derivative_filter_tau=0.0,
    )


def tune_imc_pid(
    model: FOPDTModel,
    closed_loop_tau: float,
    setpoint: float = 60.0,
    dt: float = 1.0,
    output_min: float = 0.0,
    output_max: float = 1.0,
    derivative_filter_tau: float = 5.0,
    use_simc: bool = True,
) -> PIDParameters:
    """Internal Model Control (IMC / SIMC) PID tuning using Padé delay approximation.

    Formulas (Rivera, Morari & Skogestad):
        Ti_raw = tau + theta / 2
        Kp     = Ti_raw / (K_plant * (tau_c + theta / 2))
        Ti     = min(Ti_raw, 4 * (tau_c + theta / 2)) if use_simc else Ti_raw
        Ki     = Kp / Ti
        Td     = (tau * theta) / (2 * tau + theta)
        Kd     = Kp * Td
    """
    if closed_loop_tau <= 0.0:
        raise ValueError(f"closed_loop_tau must be > 0, got {closed_loop_tau}.")

    tau = model.time_constant
    theta = model.dead_time
    ti_raw = tau + 0.5 * theta
    kp = ti_raw / (model.process_gain * (closed_loop_tau + 0.5 * theta))
    ti = min(ti_raw, 4.0 * (closed_loop_tau + 0.5 * theta)) if use_simc else ti_raw
    ki = kp / ti
    td = (tau * theta) / (2.0 * tau + theta) if theta > 0.0 else 0.0
    kd = kp * td
    return PIDParameters(
        kp=kp,
        ki=ki,
        kd=kd,
        setpoint=setpoint,
        dt=dt,
        output_min=output_min,
        output_max=output_max,
        derivative_filter_tau=derivative_filter_tau,
    )


def tune_ziegler_nichols_fopdt(
    model: FOPDTModel,
    setpoint: float = 60.0,
    dt: float = 1.0,
    output_min: float = 0.0,
    output_max: float = 1.0,
    derivative_filter_tau: float = 5.0,
) -> PIDParameters:
    """Classical Ziegler-Nichols open-loop FOPDT tuning rule.

    Formulas:
        Kp = 1.2 * tau / (K_plant * theta)
        Ti = 2.0 * theta  => Ki = Kp / Ti
        Td = 0.5 * theta  => Kd = Kp * Td

    Requires strictly positive dead_time (theta > 0); on lag-dominant systems
    (theta << tau), ZN produces very aggressive gains and higher overshoot.
    """
    if model.dead_time <= 0.0:
        raise ValueError(
            "Ziegler-Nichols FOPDT tuning requires dead_time > 0 "
            "(diverges to infinite gain when theta == 0)."
        )

    tau = model.time_constant
    theta = model.dead_time
    kp = (1.2 * tau) / (model.process_gain * theta)
    ti = 2.0 * theta
    td = 0.5 * theta
    return PIDParameters(
        kp=kp,
        ki=kp / ti,
        kd=kp * td,
        setpoint=setpoint,
        dt=dt,
        output_min=output_min,
        output_max=output_max,
        derivative_filter_tau=derivative_filter_tau,
    )
