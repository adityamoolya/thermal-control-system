"""Water Bath Temperature Control System.

Part A: Mathematical modelling, simulation, and control.
"""

from .config import PhysicalConstants, ThermalParameters
from .thermal_model import (
    SimulationResult,
    analytical_temperature,
    simulate_open_loop,
    thermal_rate_of_change,
)

__all__ = [
    "PhysicalConstants",
    "ThermalParameters",
    "SimulationResult",
    "thermal_rate_of_change",
    "analytical_temperature",
    "simulate_open_loop",
]
