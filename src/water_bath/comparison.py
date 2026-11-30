"""Head-to-head controller comparison and disturbance benchmarking utilities.

Provides reusable scenario definitions, actuator effort metrics (energy
consumption and relay switching counts), and a side-by-side runner comparing
hysteresis ON/OFF control against systematically tuned discrete PID control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import trapezoid

from .config import ThermalParameters
from .controllers.on_off import OnOffController, OnOffParameters
from .controllers.pid import PIDController, PIDParameters
from .heater import Heater, HeaterParameters
from .metrics import PerformanceMetrics, compute_performance_metrics
from .simulation import ClosedLoopResult, simulate_closed_loop
from .tuning import FOPDTModel, identify_fopdt_from_parameters, tune_imc_pid


@dataclass(frozen=True)
class ComparisonScenario:
    """Definition of a single closed-loop benchmark or disturbance scenario."""

    name: str
    category: str
    thermal_params: ThermalParameters
    heater_params: HeaterParameters
    setpoint_c: float
    initial_temp_c: float
    duration_s: float = 1800.0
    dt: float = 1.0
    ambient_func: Callable[[float], float] | None = None
    disturbance_power_func: Callable[[float], float] | None = None


@dataclass(frozen=True)
class ControllerBenchmark:
    """Simulation trajectory and quantitative metrics for one controller."""

    controller_name: str
    result: ClosedLoopResult
    metrics: PerformanceMetrics
    relay_switches: int
    energy_kj: float


@dataclass(frozen=True)
class HeadToHeadResult:
    """Paired ON/OFF vs PID benchmark results for a single scenario."""

    scenario: ComparisonScenario
    on_off: ControllerBenchmark
    pid: ControllerBenchmark


def count_relay_switches(control_signal: np.ndarray, threshold: float = 0.5) -> int:
    """Count discrete ON/OFF transitions in a control signal trajectory."""
    states = np.asarray(control_signal, dtype=float) >= threshold
    if len(states) < 2:
        return 0
    return int(np.sum(states[1:] != states[:-1]))


def compute_energy_kj(time: np.ndarray, heater_power: np.ndarray) -> float:
    """Compute total electrical/thermal energy delivered by the heater [kJ]."""
    return float(trapezoid(heater_power, time) / 1000.0)


def build_nominal_imc_pid_params(
    nominal_thermal: ThermalParameters | None = None,
    nominal_heater: HeaterParameters | None = None,
    setpoint_c: float = 60.0,
    dt: float = 1.0,
    closed_loop_tau: float = 60.0,
    effective_dead_time: float = 5.0,
) -> PIDParameters:
    """Tune the baseline IMC-PID controller on nominal plant parameters."""
    thermal = nominal_thermal if nominal_thermal is not None else ThermalParameters()
    heater = nominal_heater if nominal_heater is not None else HeaterParameters()
    fopdt = identify_fopdt_from_parameters(thermal, heater, dead_time=effective_dead_time)
    model = FOPDTModel(
        process_gain=fopdt.process_gain,
        time_constant=fopdt.time_constant,
        dead_time=effective_dead_time,
    )
    return tune_imc_pid(
        model=model,
        closed_loop_tau=closed_loop_tau,
        setpoint=setpoint_c,
        dt=dt,
    )


def run_head_to_head(
    scenario: ComparisonScenario,
    hysteresis_c: float = 2.0,
    pid_params: PIDParameters | None = None,
) -> HeadToHeadResult:
    """Run ON/OFF and PID controllers under identical scenario conditions.

    Args:
        scenario: Physical plant, heater, setpoint, and disturbance setup.
        hysteresis_c: Deadband width [°C] for the ON/OFF controller.
        pid_params: Optional pre-tuned PIDParameters. If omitted, tunes IMC-PID
            on the nominal baseline plant (tests robustness under plant variations).
    """
    heater = Heater(scenario.heater_params)

    on_off_ctrl = OnOffController(
        OnOffParameters(setpoint=scenario.setpoint_c, hysteresis=hysteresis_c)
    )
    if pid_params is None:
        resolved_pid_params = build_nominal_imc_pid_params(
            setpoint_c=scenario.setpoint_c,
            dt=scenario.dt,
        )
    else:
        resolved_pid_params = PIDParameters(
            kp=pid_params.kp,
            ki=pid_params.ki,
            kd=pid_params.kd,
            setpoint=scenario.setpoint_c,
            dt=scenario.dt,
            output_min=pid_params.output_min,
            output_max=pid_params.output_max,
            derivative_filter_tau=pid_params.derivative_filter_tau,
        )
    pid_ctrl = PIDController(resolved_pid_params, anti_windup=True)

    on_off_res = simulate_closed_loop(
        thermal_params=scenario.thermal_params,
        heater=heater,
        controller=on_off_ctrl,
        setpoint=scenario.setpoint_c,
        initial_temperature=scenario.initial_temp_c,
        duration_seconds=scenario.duration_s,
        dt=scenario.dt,
        ambient_func=scenario.ambient_func,
        disturbance_power_func=scenario.disturbance_power_func,
    )
    pid_res = simulate_closed_loop(
        thermal_params=scenario.thermal_params,
        heater=heater,
        controller=pid_ctrl,
        setpoint=scenario.setpoint_c,
        initial_temperature=scenario.initial_temp_c,
        duration_seconds=scenario.duration_s,
        dt=scenario.dt,
        ambient_func=scenario.ambient_func,
        disturbance_power_func=scenario.disturbance_power_func,
    )

    on_off_metrics = compute_performance_metrics(
        time=on_off_res.time,
        temperature=on_off_res.temperature,
        setpoint=on_off_res.setpoint,
        settling_tolerance_c=0.5,
    )
    pid_metrics = compute_performance_metrics(
        time=pid_res.time,
        temperature=pid_res.temperature,
        setpoint=pid_res.setpoint,
        settling_tolerance_c=0.5,
    )

    return HeadToHeadResult(
        scenario=scenario,
        on_off=ControllerBenchmark(
            controller_name=f"ON/OFF (H={hysteresis_c:.1f}°C)",
            result=on_off_res,
            metrics=on_off_metrics,
            relay_switches=count_relay_switches(on_off_res.control_signal),
            energy_kj=compute_energy_kj(on_off_res.time, on_off_res.heater_power),
        ),
        pid=ControllerBenchmark(
            controller_name="IMC-PID (λ=60s)",
            result=pid_res,
            metrics=pid_metrics,
            relay_switches=0,
            energy_kj=compute_energy_kj(pid_res.time, pid_res.heater_power),
        ),
    )
