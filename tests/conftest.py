"""Pytest configuration and shared fixtures for water bath test suite."""

import pytest
from water_bath.config import ThermalParameters


@pytest.fixture
def default_params() -> ThermalParameters:
    """Fixture providing baseline thermal parameters (1.0 kg, UA=5.0 W/K, Tamb=25.0°C)."""
    return ThermalParameters(
        mass_water=1.0,
        c_p=4184.0,
        ua=5.0,
        ambient_temperature=25.0,
    )


@pytest.fixture
def high_insulation_params() -> ThermalParameters:
    """Fixture providing well-insulated thermal parameters (1.5 kg, UA=1.5 W/K, Tamb=20.0°C)."""
    return ThermalParameters(
        mass_water=1.5,
        c_p=4184.0,
        ua=1.5,
        ambient_temperature=20.0,
    )
