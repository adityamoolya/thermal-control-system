"""Thermal model module implementing the lumped-capacitance ODE and analytical solutions.

First-order heat balance equation:
    m * c_p * (dT/dt) = P_heater(t) - UA * (T(t) - T_ambient)

Dividing by (m * c_p):
    dT/dt = (P_heater(t) - UA * (T(t) - T_ambient)) / (m * c_p)
          = (1 / tau) * [ (T_ambient + P_heater / UA) - T(t) ]

Where tau = (m * c_p) / UA is the system thermal time constant.
"""

from dataclasses import dataclass
from typing import Callable, Literal
import numpy as np
from scipy.integrate import solve_ivp

from .config import ThermalParameters


@dataclass(frozen=True)
class SimulationResult:
    """Structured container holding results of a continuous thermal simulation."""

    time: np.ndarray  # [s] Time vector
    temperature: np.ndarray  # [°C] Numerical solution T(t)
    temperature_analytical: np.ndarray  # [°C] Exact closed-form solution
    heater_power: np.ndarray  # [W] Heater power over time
    params: ThermalParameters  # Physical parameters used
    initial_temperature: float  # [°C] Initial temperature T(0)
    equilibrium_temperature: float  # [°C] Theoretical steady-state temperature

    @property
    def absolute_error(self) -> np.ndarray:
        """Point-wise absolute difference between numerical and analytical solutions [°C]."""
        return np.abs(self.temperature - self.temperature_analytical)

    @property
    def max_error(self) -> float:
        """Maximum absolute integration error [°C]."""
        return float(np.max(self.absolute_error))

    @property
    def mean_absolute_error(self) -> float:
        """Mean absolute error (MAE) across all time evaluation points [°C]."""
        return float(np.mean(self.absolute_error))


def thermal_rate_of_change(
    t: float,
    temperature: float,
    params: ThermalParameters,
    heater_power_func: Callable[[float], float] | float,
) -> float:
    """Evaluate the differential temperature derivative dT/dt at time t.

    Energy balance:
        Rate of energy accumulation = Rate of heat input - Rate of heat loss
        m * c_p * (dT/dt) = P_heater(t) - UA * (T(t) - T_ambient)

    Args:
        t: Current time [s].
        temperature: Current temperature T(t) [°C].
        params: Configured physical parameters (m, c_p, UA, T_amb).
        heater_power_func: Either a constant power [W] or a time-dependent callable P(t).

    Returns:
        Rate of temperature change dT/dt [°C/s] (equivalent to [K/s]).
    """
    if callable(heater_power_func):
        power = float(heater_power_func(t))
    else:
        power = float(heater_power_func)

    # Net thermal power delivered into the water
    heat_loss = params.ua * (temperature - params.ambient_temperature)
    net_power = power - heat_loss

    # Temperature derivative dT/dt
    return net_power / params.thermal_capacitance


def analytical_temperature(
    t: np.ndarray | float,
    initial_temperature: float,
    params: ThermalParameters,
    heater_power: float,
) -> np.ndarray | float:
    """Calculate the exact analytical closed-form solution for constant inputs.

    Given constant P_heater and constant T_ambient:
        dT/dt + (1/tau) * T(t) = (1/tau) * T_eq

    The general solution for initial condition T(0) = T_0:
        T(t) = T_eq + (T_0 - T_eq) * exp(-t / tau)

    Args:
        t: Time point or array of time points [s].
        initial_temperature: Initial temperature T_0 [°C].
        params: Thermal parameters.
        heater_power: Constant heater power [W].

    Returns:
        Exact analytical temperature value(s) [°C].
    """
    t_eq = params.equilibrium_temperature(heater_power)
    tau = params.thermal_time_constant
    return t_eq + (initial_temperature - t_eq) * np.exp(-np.asarray(t) / tau)


def simulate_open_loop(
    params: ThermalParameters,
    initial_temperature: float,
    heater_power: float,
    duration_seconds: float,
    num_points: int = 1000,
    method: Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"] = "RK45",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> SimulationResult:
    """Simulate the open-loop thermal response under constant heater power.

    Uses `scipy.integrate.solve_ivp` with adaptive step-size control.

    Args:
        params: Physical parameters of the water bath.
        initial_temperature: Starting temperature T_0 [°C].
        heater_power: Constant power applied to heater [W].
        duration_seconds: Total simulation time [s].
        num_points: Number of uniformly spaced points at which to evaluate the solution.
        method: ODE solver algorithm (default: 'RK45' - Dormand-Prince 4(5) pair).
        rtol: Relative error tolerance for the adaptive solver.
        atol: Absolute error tolerance for the adaptive solver.

    Returns:
        SimulationResult instance containing time series, numerical & analytical solutions.
    """
    t_span = (0.0, float(duration_seconds))
    t_eval = np.linspace(0.0, float(duration_seconds), num_points)

    def ode_system(t: float, y: np.ndarray) -> np.ndarray:
        # y is a 1D state vector [T]
        temp = float(y[0])
        dT_dt = thermal_rate_of_change(t, temp, params, heater_power)
        return np.array([dT_dt])

    # Solve initial value problem
    sol = solve_ivp(
        fun=ode_system,
        t_span=t_span,
        y0=np.array([initial_temperature]),
        t_eval=t_eval,
        method=method,
        rtol=rtol,
        atol=atol,
    )

    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    t_result = sol.t
    temp_num = sol.y[0]
    temp_exact = np.asarray(analytical_temperature(t_result, initial_temperature, params, heater_power))
    power_array = np.full_like(t_result, fill_value=heater_power)

    return SimulationResult(
        time=t_result,
        temperature=temp_num,
        temperature_analytical=temp_exact,
        heater_power=power_array,
        params=params,
        initial_temperature=initial_temperature,
        equilibrium_temperature=params.equilibrium_temperature(heater_power),
    )
