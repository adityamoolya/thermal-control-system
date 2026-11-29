"""Automated tests for the hysteresis ON/OFF controller and closed-loop behaviour (Stage 4)."""

import numpy as np
import pytest

from water_bath.config import ThermalParameters
from water_bath.controllers.on_off import OnOffController, OnOffParameters
from water_bath.heater import Heater, HeaterParameters
from water_bath.simulation import simulate_closed_loop


class TestOnOffControllerLogic:
    """Unit tests for hysteresis thresholds and switching memory."""

    def test_negative_hysteresis_raises(self) -> None:
        with pytest.raises(ValueError, match="Hysteresis width must be non-negative"):
            OnOffParameters(setpoint=60.0, hysteresis=-1.0)

    def test_threshold_properties(self) -> None:
        params = OnOffParameters(setpoint=60.0, hysteresis=2.0)
        assert params.lower_threshold == pytest.approx(59.0)
        assert params.upper_threshold == pytest.approx(61.0)

    def test_hysteresis_deadband_memory(self) -> None:
        ctrl = OnOffController(OnOffParameters(setpoint=60.0, hysteresis=2.0), initial_state=False)

        # Below lower threshold (<= 59.0): turns ON
        assert ctrl.update(58.5) == 1.0
        assert ctrl.is_on is True

        # Inside deadband (59.0 < T < 61.0) while rising: stays ON
        assert ctrl.update(60.0) == 1.0
        assert ctrl.update(60.9) == 1.0

        # At or above upper threshold (>= 61.0): turns OFF
        assert ctrl.update(61.0) == 0.0
        assert ctrl.is_on is False

        # Inside deadband while cooling: stays OFF
        assert ctrl.update(60.0) == 0.0
        assert ctrl.update(59.1) == 0.0

        # Drops back to lower threshold (<= 59.0): turns ON again
        assert ctrl.update(59.0) == 1.0
        assert ctrl.is_on is True


class TestOnOffClosedLoopBehaviour:
    """Integration tests verifying setpoint tracking and hysteresis width trade-offs."""

    def test_setpoint_tracking_and_oscillation_bounds(self) -> None:
        params = ThermalParameters(mass_water=1.0, c_p=4184.0, ua=5.0, ambient_temperature=25.0)
        heater = Heater(HeaterParameters(max_power=500.0))
        controller = OnOffController(OnOffParameters(setpoint=60.0, hysteresis=2.0))

        res = simulate_closed_loop(
            thermal_params=params,
            heater=heater,
            controller=controller,
            setpoint=60.0,
            initial_temperature=25.0,
            duration_seconds=1500.0,
            dt=1.0,
        )

        # Reaches setpoint and oscillates around 60°C in steady state (t >= 900s)
        ss_temp = res.temperature[res.time >= 900.0]
        assert np.mean(ss_temp) == pytest.approx(60.0, abs=0.5)
        # Bound within hysteresis band plus one 1s sampling step overshoot (< 0.2°C)
        assert np.min(ss_temp) >= 58.8
        assert np.max(ss_temp) <= 61.2

        # Heater must actively switch between 0 W and 500 W
        ss_power = res.heater_power[res.time >= 900.0]
        assert np.any(ss_power == 500.0)
        assert np.any(ss_power == 0.0)

    def test_wider_hysteresis_increases_ripple_and_reduces_switching(self) -> None:
        params = ThermalParameters(mass_water=1.0, c_p=4184.0, ua=5.0, ambient_temperature=25.0)
        heater = Heater(HeaterParameters(max_power=500.0))

        res_narrow = simulate_closed_loop(
            thermal_params=params,
            heater=heater,
            controller=OnOffController(OnOffParameters(setpoint=60.0, hysteresis=0.5)),
            setpoint=60.0,
            initial_temperature=58.0,
            duration_seconds=900.0,
            dt=1.0,
        )
        res_wide = simulate_closed_loop(
            thermal_params=params,
            heater=heater,
            controller=OnOffController(OnOffParameters(setpoint=60.0, hysteresis=4.0)),
            setpoint=60.0,
            initial_temperature=58.0,
            duration_seconds=900.0,
            dt=1.0,
        )

        ss_mask = res_narrow.time >= 300.0
        ripple_narrow = np.max(res_narrow.temperature[ss_mask]) - np.min(res_narrow.temperature[ss_mask])
        ripple_wide = np.max(res_wide.temperature[ss_mask]) - np.min(res_wide.temperature[ss_mask])

        switches_narrow = int(np.sum(np.abs(np.diff(res_narrow.control_signal[ss_mask])) > 0.5))
        switches_wide = int(np.sum(np.abs(np.diff(res_wide.control_signal[ss_mask])) > 0.5))

        assert ripple_wide > ripple_narrow
        assert switches_wide < switches_narrow
