"""Closed-loop discrete-time simulation runner for the continuous thermal plant.

Models a physical microcontroller sampling loop:
At each sampling instant t_k, the controller reads T(t_k) and computes a command
held constant (Zero-Order Hold) over [t_k, t_k + dt] while the continuous water
bath ODE is integrated via `scipy.integrate.solve_ivp`.
"""

from dataclasses import dataclass
from typing import Callable, Protocol
import numpy as np
from scipy.integrate import solve_ivp

from .config import ThermalParameters
from .heater import Heater
from .thermal_model import thermal_rate_of_change


class Controller(Protocol):
    """Minimal protocol satisfied by ON/OFF and PID feedback controllers."""

    def update(self, measured_temperature: float) -> float:
        """Compute control command from current measured temperature [°C]."""
        ...


@dataclass(frozen=True)
class ClosedLoopResult:
    """Time-series outputs from a closed-loop thermal control simulation."""

    time: np.ndarray  # [s]
    temperature: np.ndarray  # [°C]
    setpoint: np.ndarray  # [°C]
    control_signal: np.ndarray  # Controller output u(t)
    heater_power: np.ndarray  # Actual delivered thermal power P(t) [W]
    ambient_temperature: np.ndarray  # [°C]


def simulate_closed_loop(
    thermal_params: ThermalParameters,
    heater: Heater,
    controller: Controller,
    setpoint: float | Callable[[float], float],
    initial_temperature: float,
    duration_seconds: float,
    dt: float = 1.0,
    ambient_func: Callable[[float], float] | None = None,
    disturbance_power_func: Callable[[float], float] | None = None,
) -> ClosedLoopResult:
    """Simulate a sampled closed-loop control system with zero-order hold actuator.

    Args:
        thermal_params: Baseline physical parameters of the water bath.
        heater: Decoupled heater actuator mapping control signals to Watts.
        controller: Feedback controller exposing `.update(T)` (and optional `.params.setpoint`).
        setpoint: Constant setpoint [°C] or time-varying function setpoint(t).
        initial_temperature: Starting bath temperature T(0) [°C].
        duration_seconds: Total simulation duration [s].
        dt: Controller sampling interval [s]. Must be > 0.
        ambient_func: Optional function T_ambient(t) [°C] for ambient variation tests.
        disturbance_power_func: Optional external thermal power disturbance [W]
            (negative values represent heat loss / cold water addition).

    Returns:
        ClosedLoopResult with complete sampled trajectories.
    """
    if dt <= 0.0:
        raise ValueError(f"Sampling interval dt must be strictly positive, got {dt} s.")
    if duration_seconds <= 0.0:
        raise ValueError(f"Duration must be strictly positive, got {duration_seconds} s.")

    num_steps = int(round(duration_seconds / dt))
    time_vec = np.arange(num_steps + 1, dtype=float) * dt
    temp_vec = np.zeros(num_steps + 1, dtype=float)
    sp_vec = np.zeros(num_steps + 1, dtype=float)
    ctrl_vec = np.zeros(num_steps + 1, dtype=float)
    power_vec = np.zeros(num_steps + 1, dtype=float)
    amb_vec = np.zeros(num_steps + 1, dtype=float)

    temp_vec[0] = float(initial_temperature)

    for k in range(num_steps):
        t_k = float(time_vec[k])
        t_next = float(time_vec[k + 1])

        current_sp = float(setpoint(t_k)) if callable(setpoint) else float(setpoint)
        current_amb = (
            float(ambient_func(t_k)) if ambient_func is not None else thermal_params.ambient_temperature
        )
        disturbance_w = float(disturbance_power_func(t_k)) if disturbance_power_func is not None else 0.0

        # Update controller setpoint if dynamic callable was supplied
        if callable(setpoint) and hasattr(controller, "set_setpoint"):
            controller.set_setpoint(current_sp)  # type: ignore[attr-defined]

        u_k = float(controller.update(temp_vec[k]))
        p_heater_k = heater.compute_power(u_k)
        net_input_power = p_heater_k + disturbance_w

        sp_vec[k] = current_sp
        amb_vec[k] = current_amb
        ctrl_vec[k] = u_k
        power_vec[k] = p_heater_k

        step_params = (
            thermal_params
            if current_amb == thermal_params.ambient_temperature
            else ThermalParameters(
                mass_water=thermal_params.mass_water,
                c_p=thermal_params.c_p,
                ua=thermal_params.ua,
                ambient_temperature=current_amb,
            )
        )

        sol = solve_ivp(
            fun=lambda t, y: [thermal_rate_of_change(t, float(y[0]), step_params, net_input_power)],
            t_span=(t_k, t_next),
            y0=[temp_vec[k]],
            method="RK45",
            rtol=1e-6,
            atol=1e-9,
        )
        if not sol.success:
            raise RuntimeError(f"Closed-loop step integration failed at t={t_k}s: {sol.message}")
        temp_vec[k + 1] = float(sol.y[0, -1])

    # Populate final sample diagnostics
    t_end = float(time_vec[-1])
    sp_vec[-1] = float(setpoint(t_end)) if callable(setpoint) else float(setpoint)
    amb_vec[-1] = (
        float(ambient_func(t_end)) if ambient_func is not None else thermal_params.ambient_temperature
    )
    if callable(setpoint) and hasattr(controller, "set_setpoint"):
        controller.set_setpoint(sp_vec[-1])  # type: ignore[attr-defined]
    ctrl_vec[-1] = float(controller.update(temp_vec[-1]))
    power_vec[-1] = heater.compute_power(ctrl_vec[-1])

    return ClosedLoopResult(
        time=time_vec,
        temperature=temp_vec,
        setpoint=sp_vec,
        control_signal=ctrl_vec,
        heater_power=power_vec,
        ambient_temperature=amb_vec,
    )
