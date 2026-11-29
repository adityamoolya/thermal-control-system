"""Automated tests for the heater actuator model (Stage 3).

Verifies:
1. HeaterParameters physical boundary validation.
2. Linear mapping between controller output and thermal power [W].
3. Saturation clamping at minimum and maximum limits.
4. Discrete ON/OFF switching behaviour.
5. Time-proportioned PWM switching behaviour and cycle-averaged power.
6. Decoupled integration with the thermal rate-of-change model.
"""

import numpy as np
import pytest

from water_bath.config import ThermalParameters
from water_bath.heater import Heater, HeaterParameters
from water_bath.thermal_model import thermal_rate_of_change


class TestHeaterParametersValidation:
    """Ensure non-physical actuator parameters are rejected."""

    def test_default_parameters(self) -> None:
        params = HeaterParameters()
        assert params.max_power == 500.0
        assert params.min_power == 0.0
        assert params.min_control == 0.0
        assert params.max_control == 1.0

    @pytest.mark.parametrize("invalid_max_power", [0.0, -250.0])
    def test_non_positive_max_power_raises(self, invalid_max_power: float) -> None:
        with pytest.raises(ValueError, match="Maximum heater power must be strictly positive"):
            HeaterParameters(max_power=invalid_max_power)

    def test_negative_min_power_raises(self) -> None:
        with pytest.raises(ValueError, match="Minimum heater power cannot be negative"):
            HeaterParameters(min_power=-10.0)

    def test_min_power_exceeding_max_power_raises(self) -> None:
        with pytest.raises(ValueError, match="cannot exceed maximum power"):
            HeaterParameters(min_power=600.0, max_power=500.0)

    @pytest.mark.parametrize("min_c,max_c", [(1.0, 1.0), (10.0, 5.0)])
    def test_invalid_control_range_raises(self, min_c: float, max_c: float) -> None:
        with pytest.raises(ValueError, match="must be strictly greater than min_control"):
            HeaterParameters(min_control=min_c, max_control=max_c)


class TestHeaterPowerConversionAndSaturation:
    """Verify control-to-power conversion and actuator saturation."""

    def test_normalized_linear_mapping(self) -> None:
        heater = Heater(HeaterParameters(max_power=800.0))
        assert heater.compute_power(0.0) == pytest.approx(0.0)
        assert heater.compute_power(0.25) == pytest.approx(200.0)
        assert heater.compute_power(0.5) == pytest.approx(400.0)
        assert heater.compute_power(1.0) == pytest.approx(800.0)

    def test_custom_control_scale_mapping(self) -> None:
        # e.g., microcontroller 8-bit PWM command (0 to 255) for a 1000 W heater
        heater = Heater(
            HeaterParameters(max_power=1000.0, min_power=0.0, min_control=0.0, max_control=255.0)
        )
        assert heater.compute_power(0.0) == pytest.approx(0.0)
        assert heater.compute_power(127.5) == pytest.approx(500.0)
        assert heater.compute_power(255.0) == pytest.approx(1000.0)

    def test_saturation_clamping(self) -> None:
        heater = Heater(HeaterParameters(max_power=500.0, min_power=0.0, min_control=0.0, max_control=1.0))

        # Below minimum control -> clamps to min_power (no negative cooling power)
        assert heater.compute_power(-0.5) == pytest.approx(0.0)
        assert heater.saturate_control(-0.5) == pytest.approx(0.0)
        assert heater.is_saturated(-0.5) is True

        # Above maximum control -> clamps to max_power
        assert heater.compute_power(2.5) == pytest.approx(500.0)
        assert heater.saturate_control(2.5) == pytest.approx(1.0)
        assert heater.is_saturated(2.5) is True

        # Within bounds -> not saturated
        assert heater.is_saturated(0.5) is False
        assert heater.is_saturated(0.0) is False
        assert heater.is_saturated(1.0) is False


class TestHeaterSwitchingAndPWM:
    """Verify discrete relay switching and time-proportioned PWM modes."""

    def test_discrete_switch(self) -> None:
        heater = Heater(HeaterParameters(max_power=600.0, min_power=0.0))
        assert heater.switch(True) == pytest.approx(600.0)
        assert heater.switch(False) == pytest.approx(0.0)

    def test_pwm_switching_cycle_average_power(self) -> None:
        heater = Heater(HeaterParameters(max_power=1000.0, min_power=0.0))
        period = 2.0  # 2-second SSR window
        duty = 0.35

        # Sample across one full period
        times = np.linspace(0.0, period, 1000, endpoint=False)
        powers = np.array([heater.pwm_power(t, duty, period_seconds=period) for t in times])

        # Instantaneous power must always be strictly min_power or max_power
        assert np.all(np.isin(powers, [0.0, 1000.0]))

        # Time-averaged power must match duty * max_power = 350 W
        assert np.mean(powers) == pytest.approx(350.0, abs=2.0)

    def test_pwm_boundary_duty_cycles(self) -> None:
        heater = Heater(HeaterParameters(max_power=500.0))
        assert heater.pwm_power(0.25, -0.2, period_seconds=1.0) == pytest.approx(0.0)
        assert heater.pwm_power(0.99, 1.5, period_seconds=1.0) == pytest.approx(500.0)

    def test_pwm_invalid_inputs_raise(self) -> None:
        heater = Heater()
        with pytest.raises(ValueError, match="PWM period must be strictly positive"):
            heater.pwm_power(0.5, 0.5, period_seconds=0.0)
        with pytest.raises(ValueError, match="Time t must be non-negative"):
            heater.pwm_power(-0.1, 0.5, period_seconds=1.0)


class TestHeaterThermalModelIntegration:
    """Confirm heater output composes cleanly with the separate thermal model."""

    def test_saturated_heater_drives_thermal_rate(self) -> None:
        thermal_params = ThermalParameters(mass_water=1.0, c_p=4184.0, ua=5.0, ambient_temperature=25.0)
        heater = Heater(HeaterParameters(max_power=500.0))

        # Requesting u=2.0 (200%) must still only deliver 500 W to the water bath
        delivered_power = heater.compute_power(2.0)
        dT_dt = thermal_rate_of_change(0.0, 25.0, thermal_params, delivered_power)
        assert dT_dt == pytest.approx(500.0 / 4184.0)
