"""Automated verification tests for the water bath thermal model.

Tests verify:
1. Physical parameter validation (rejection of non-physical values).
2. Fundamental thermal properties (C_th, R_th, tau, T_eq).
3. Zero-power cooling behaviour (monotonic cooling, lower bound at T_amb).
4. Constant-power heating behaviour (monotonic heating, asymptotic upper bound).
5. Equilibrium invariance (zero derivative when starting at steady state).
6. First-law energy balance conservation.
7. Numerical integration accuracy across multiple solver methods (RK45, Radau, BDF).
8. Parameter variation sensitivity (thermal inertia vs insulation).
"""

import numpy as np
import pytest
from scipy.integrate import trapezoid

from water_bath.config import ThermalParameters
from water_bath.thermal_model import (
    analytical_temperature,
    simulate_open_loop,
    thermal_rate_of_change,
)


class TestThermalParametersValidation:
    """Validate parameter boundaries to prevent non-physical configurations."""

    def test_valid_parameters(self) -> None:
        params = ThermalParameters(mass_water=2.0, c_p=4184.0, ua=4.0, ambient_temperature=22.0)
        assert params.mass_water == 2.0
        assert params.c_p == 4184.0
        assert params.ua == 4.0
        assert params.ambient_temperature == 22.0

    @pytest.mark.parametrize("invalid_mass", [0.0, -1.0, -100.0])
    def test_invalid_mass_raises_error(self, invalid_mass: float) -> None:
        with pytest.raises(ValueError, match="Water mass must be strictly positive"):
            ThermalParameters(mass_water=invalid_mass)

    @pytest.mark.parametrize("invalid_cp", [0.0, -4184.0])
    def test_invalid_cp_raises_error(self, invalid_cp: float) -> None:
        with pytest.raises(ValueError, match="Specific heat capacity must be strictly positive"):
            ThermalParameters(c_p=invalid_cp)

    @pytest.mark.parametrize("invalid_ua", [0.0, -5.0])
    def test_invalid_ua_raises_error(self, invalid_ua: float) -> None:
        with pytest.raises(ValueError, match="Heat loss coefficient UA must be strictly positive"):
            ThermalParameters(ua=invalid_ua)

    def test_derived_properties(self, default_params: ThermalParameters) -> None:
        # m = 1.0 kg, c_p = 4184 J/(kg·K), ua = 5.0 W/K, Tamb = 25.0 °C
        assert default_params.thermal_capacitance == pytest.approx(4184.0)
        assert default_params.thermal_resistance == pytest.approx(0.2)
        assert default_params.thermal_time_constant == pytest.approx(4184.0 / 5.0)

        # Equilibrium at 500 W: 25.0 + 500/5 = 125.0 °C
        assert default_params.equilibrium_temperature(500.0) == pytest.approx(125.0)
        # Equilibrium at 0 W: 25.0 °C
        assert default_params.equilibrium_temperature(0.0) == pytest.approx(25.0)


class TestZeroPowerCooling:
    """Verify system behaviour under zero heater power (natural cooling)."""

    def test_passive_cooling_is_monotonic(self, default_params: ThermalParameters) -> None:
        # Cool from 80°C down towards 25°C for 2500 s
        res = simulate_open_loop(
            params=default_params,
            initial_temperature=80.0,
            heater_power=0.0,
            duration_seconds=2500.0,
            num_points=500,
        )

        # Check monotonic decrease: T[k+1] < T[k]
        diffs = np.diff(res.temperature)
        assert np.all(diffs < 0.0), "Passive cooling trajectory must be strictly monotonically decreasing."

        # Never drops below ambient temperature (Second Law of Thermodynamics)
        assert np.all(res.temperature >= default_params.ambient_temperature)

        # Final temperature should be substantially closer to ambient
        assert res.temperature[-1] < 30.0

    def test_passive_cooling_from_ambient_stays_at_ambient(self, default_params: ThermalParameters) -> None:
        # Start at ambient temperature with 0 W
        res = simulate_open_loop(
            params=default_params,
            initial_temperature=default_params.ambient_temperature,
            heater_power=0.0,
            duration_seconds=1000.0,
            num_points=100,
        )
        assert np.all(np.isclose(res.temperature, default_params.ambient_temperature, atol=1e-6))


class TestConstantPowerHeating:
    """Verify system behaviour under constant positive heater power."""

    def test_heating_is_monotonic_towards_equilibrium(self, default_params: ThermalParameters) -> None:
        res = simulate_open_loop(
            params=default_params,
            initial_temperature=25.0,
            heater_power=500.0,
            duration_seconds=3000.0,
            num_points=600,
        )

        # Monotonically increasing towards T_eq = 125°C
        diffs = np.diff(res.temperature)
        assert np.all(diffs > 0.0), "Heating trajectory from below equilibrium must be strictly increasing."

        # Must not exceed theoretical equilibrium
        assert np.all(res.temperature <= res.equilibrium_temperature)

        # At ~3.6 time constants, should reach ~97% of temperature rise
        expected_rise = (125.0 - 25.0) * (1.0 - np.exp(-3000.0 / default_params.thermal_time_constant))
        actual_rise = res.temperature[-1] - 25.0
        assert actual_rise == pytest.approx(expected_rise, rel=1e-4)


class TestEquilibriumBehaviour:
    """Verify behaviour when starting at or perturbed around thermal equilibrium."""

    def test_equilibrium_invariance(self, default_params: ThermalParameters) -> None:
        # T_eq for 300 W is 25 + 300/5 = 85°C
        t_eq = default_params.equilibrium_temperature(300.0)

        # Derivative at equilibrium must be exactly 0
        rate = thermal_rate_of_change(0.0, t_eq, default_params, 300.0)
        assert rate == pytest.approx(0.0, abs=1e-12)

        # Simulation starting at equilibrium must stay at equilibrium
        res = simulate_open_loop(
            params=default_params,
            initial_temperature=t_eq,
            heater_power=300.0,
            duration_seconds=1500.0,
            num_points=200,
        )
        assert np.all(np.isclose(res.temperature, t_eq, atol=1e-6))

    def test_rate_of_change_sign_direction(self, default_params: ThermalParameters) -> None:
        t_eq = default_params.equilibrium_temperature(400.0)  # 25 + 400/5 = 105°C

        # Below equilibrium -> positive derivative (heats up)
        assert thermal_rate_of_change(0.0, t_eq - 10.0, default_params, 400.0) > 0.0

        # Above equilibrium -> negative derivative (cools down)
        assert thermal_rate_of_change(0.0, t_eq + 10.0, default_params, 400.0) < 0.0


class TestAnalyticalVsNumericalSolvers:
    """Verify numerical solvers against analytical closed-form truth."""

    @pytest.mark.parametrize("method", ["RK45", "Radau", "BDF"])
    def test_solver_accuracy_against_analytical(
        self, default_params: ThermalParameters, method: str
    ) -> None:
        res = simulate_open_loop(
            params=default_params,
            initial_temperature=30.0,
            heater_power=600.0,
            duration_seconds=2000.0,
            num_points=501,
            method=method,  # type: ignore[arg-type]
            rtol=1e-7,
            atol=1e-9,
        )
        # Residual error must be bounded within micro-Kelvin / mill-Kelvin range
        assert res.max_error < 1e-4, f"Solver {method} exceeded maximum error tolerance: {res.max_error}°C"
        assert res.mean_absolute_error < 5e-5


class TestEnergyConservation:
    """Verify First Law of Thermodynamics: Energy In - Energy Out = Energy Stored."""

    def test_first_law_energy_balance(self, default_params: ThermalParameters) -> None:
        heater_power = 400.0  # W
        t_end = 1800.0  # 30 minutes
        res = simulate_open_loop(
            params=default_params,
            initial_temperature=25.0,
            heater_power=heater_power,
            duration_seconds=t_end,
            num_points=2001,
        )

        # 1. Total energy supplied by heater: E_in = P * delta_t [Joules]
        energy_in = heater_power * t_end

        # 2. Total heat lost to ambient: integral of UA * (T(t) - T_amb) dt [Joules]
        heat_loss_rate = default_params.ua * (res.temperature - default_params.ambient_temperature)
        energy_lost = trapezoid(heat_loss_rate, res.time)

        # 3. Thermal energy stored in the water: delta_E = m * c_p * (T_final - T_initial)
        delta_temp = res.temperature[-1] - res.initial_temperature
        energy_stored = default_params.thermal_capacitance * delta_temp

        # Energy balance error: E_in - E_lost - delta_E_stored must equal 0
        imbalance = abs(energy_in - (energy_lost + energy_stored))
        relative_imbalance = imbalance / energy_in

        # Assert energy conservation within 0.05% relative error
        assert relative_imbalance < 0.0005, (
            f"Energy balance violation! In: {energy_in:.2f} J, Lost: {energy_lost:.2f} J, "
            f"Stored: {energy_stored:.2f} J, Imbalance: {imbalance:.2f} J ({relative_imbalance*100:.4f}%)"
        )


class TestParameterSensitivity:
    """Verify behavioural changes under physical parameter variations."""

    def test_doubling_mass_doubles_time_constant(self, default_params: ThermalParameters) -> None:
        double_mass_params = ThermalParameters(
            mass_water=default_params.mass_water * 2.0,
            c_p=default_params.c_p,
            ua=default_params.ua,
            ambient_temperature=default_params.ambient_temperature,
        )
        assert double_mass_params.thermal_time_constant == pytest.approx(
            default_params.thermal_time_constant * 2.0
        )
        # Equilibrium temperature is independent of mass!
        assert double_mass_params.equilibrium_temperature(500.0) == pytest.approx(
            default_params.equilibrium_temperature(500.0)
        )

    def test_doubling_ua_halves_time_constant_and_reduces_t_eq(
        self, default_params: ThermalParameters
    ) -> None:
        double_ua_params = ThermalParameters(
            mass_water=default_params.mass_water,
            c_p=default_params.c_p,
            ua=default_params.ua * 2.0,
            ambient_temperature=default_params.ambient_temperature,
        )
        assert double_ua_params.thermal_time_constant == pytest.approx(
            default_params.thermal_time_constant / 2.0
        )
        # Doubling heat loss halves the temperature rise above ambient
        rise_original = default_params.equilibrium_temperature(500.0) - default_params.ambient_temperature
        rise_double_ua = double_ua_params.equilibrium_temperature(500.0) - double_ua_params.ambient_temperature
        assert rise_double_ua == pytest.approx(rise_original / 2.0)
