"""Water Bath Temperature Control System.

Part A: Mathematical modelling, simulation, and control.
"""

from .comparison import (
    ComparisonScenario,
    ControllerBenchmark,
    HeadToHeadResult,
    build_nominal_imc_pid_params,
    compute_energy_kj,
    count_relay_switches,
    run_head_to_head,
)
from .config import PhysicalConstants, ThermalParameters
from .controllers import OnOffController, OnOffParameters, PIDController, PIDParameters
from .heater import Heater, HeaterParameters
from .metrics import PerformanceMetrics, compute_performance_metrics
from .simulation import ClosedLoopResult, simulate_closed_loop
from .thermal_model import (
    SimulationResult,
    analytical_temperature,
    simulate_open_loop,
    thermal_rate_of_change,
)
from .tuning import (
    FOPDTModel,
    identify_fopdt_from_parameters,
    tune_imc_pi,
    tune_imc_pid,
    tune_ziegler_nichols_fopdt,
)

__all__ = [
    "PhysicalConstants",
    "ThermalParameters",
    "HeaterParameters",
    "Heater",
    "OnOffParameters",
    "OnOffController",
    "PIDParameters",
    "PIDController",
    "PerformanceMetrics",
    "compute_performance_metrics",
    "FOPDTModel",
    "identify_fopdt_from_parameters",
    "tune_imc_pi",
    "tune_imc_pid",
    "tune_ziegler_nichols_fopdt",
    "ClosedLoopResult",
    "simulate_closed_loop",
    "SimulationResult",
    "thermal_rate_of_change",
    "analytical_temperature",
    "simulate_open_loop",
    "ComparisonScenario",
    "ControllerBenchmark",
    "HeadToHeadResult",
    "build_nominal_imc_pid_params",
    "compute_energy_kj",
    "count_relay_switches",
    "run_head_to_head",
]
