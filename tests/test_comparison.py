"""Automated tests for head-to-head controller comparison and disturbance rejection (Stage 7)."""

import numpy as np
import pytest

from water_bath.comparison import (
    ComparisonScenario,
    compute_energy_kj,
    count_relay_switches,
    run_head_to_head,
)
from water_bath.config import ThermalParameters
from water_bath.heater import HeaterParameters


class TestComparisonHelpers:
    """Unit tests for actuator effort metrics."""

    def test_count_relay_switches(self) -> None:
        sig = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
        assert count_relay_switches(sig) == 3

    def test_count_relay_switches_constant(self) -> None:
        sig = np.array([1.0, 1.0, 1.0])
        assert count_relay_switches(sig) == 0

    def test_compute_energy_kj(self) -> None:
        t = np.array([0.0, 10.0, 20.0])
        p = np.array([500.0, 500.0, 500.0])
        # 500 W * 20 s = 10,000 J = 10 kJ
        assert compute_energy_kj(t, p) == pytest.approx(10.0)


class TestHeadToHeadComparison:
    """Verify ON/OFF vs IMC-PID across nominal, disturbance, and plant-variation scenarios."""

    def test_baseline_pid_beats_on_off_in_precision_and_switching(self) -> None:
        sc = ComparisonScenario(
            name="Baseline 60C",
            category="baseline",
            thermal_params=ThermalParameters(),
            heater_params=HeaterParameters(),
            setpoint_c=60.0,
            initial_temp_c=25.0,
            duration_s=1800.0,
        )
        res = run_head_to_head(sc, hysteresis_c=2.0)

        assert res.pid.metrics.steady_state_abs_error_c < 0.05
        assert res.pid.metrics.steady_state_abs_error_c < res.on_off.metrics.steady_state_abs_error_c
        assert res.pid.metrics.overshoot_c < 0.25
        assert res.on_off.relay_switches > 0
        assert res.pid.relay_switches == 0

    @pytest.mark.parametrize("setpoint_c", [40.0, 60.0])
    def test_setpoint_sweep_tracking(self, setpoint_c: float) -> None:
        sc = ComparisonScenario(
            name=f"SP {setpoint_c}",
            category="setpoint_sweep",
            thermal_params=ThermalParameters(),
            heater_params=HeaterParameters(),
            setpoint_c=setpoint_c,
            initial_temp_c=25.0,
            duration_s=2400.0,
        )
        res = run_head_to_head(sc, hysteresis_c=2.0)

        assert res.pid.metrics.steady_state_abs_error_c < 0.05
        assert abs(res.on_off.result.temperature[-1] - setpoint_c) <= 1.5

    def test_unreachable_setpoint_saturates_with_250w_heater(self) -> None:
        sc = ComparisonScenario(
            name="SP 80.0",
            category="setpoint_sweep",
            thermal_params=ThermalParameters(),
            heater_params=HeaterParameters(),
            setpoint_c=80.0,
            initial_temp_c=25.0,
            duration_s=2400.0,
        )
        res = run_head_to_head(sc, hysteresis_c=2.0)

        # Max equilibrium at 250 W and UA=5 W/K is 75°C; both controllers saturate at 250 W
        assert res.pid.result.heater_power[-1] == pytest.approx(250.0)
        assert res.on_off.relay_switches == 0
        assert res.pid.result.temperature[-1] < 75.0
        assert res.pid.result.temperature[-1] > 70.0

    def test_ambient_drop_disturbance_rejection(self) -> None:
        sc = ComparisonScenario(
            name="Ambient Drop",
            category="disturbance",
            thermal_params=ThermalParameters(),
            heater_params=HeaterParameters(),
            setpoint_c=60.0,
            initial_temp_c=25.0,
            duration_s=2400.0,
            ambient_func=lambda t: 15.0 if t >= 900.0 else 25.0,
        )
        res = run_head_to_head(sc, hysteresis_c=2.0)

        # PID integral action eliminates offset after ambient drop
        assert res.pid.metrics.steady_state_abs_error_c < 0.1
        # Average heater power after drop must increase to compensate for larger (T - T_amb)
        assert np.mean(res.pid.result.heater_power[-300:]) > 200.0

    def test_thermal_load_disturbance_recovery(self) -> None:
        sc = ComparisonScenario(
            name="Cold Load",
            category="disturbance",
            thermal_params=ThermalParameters(),
            heater_params=HeaterParameters(),
            setpoint_c=60.0,
            initial_temp_c=25.0,
            duration_s=2400.0,
            disturbance_power_func=lambda t: -250.0 if 900.0 <= t < 1020.0 else 0.0,
        )
        res = run_head_to_head(sc, hysteresis_c=2.0)

        # Temperature dips during disturbance then recovers back to 60°C
        assert np.min(res.pid.result.temperature[900:1200]) < 59.5
        assert res.pid.metrics.steady_state_abs_error_c < 0.05

    @pytest.mark.parametrize(
        "p_max,ua",
        [
            (300.0, 5.0),
            (800.0, 5.0),
            (500.0, 2.0),
            (500.0, 10.0),
        ],
    )
    def test_nominal_pid_robustness_under_plant_variations(self, p_max: float, ua: float) -> None:
        sc = ComparisonScenario(
            name=f"P={p_max}, UA={ua}",
            category="sensitivity",
            thermal_params=ThermalParameters(ua=ua),
            heater_params=HeaterParameters(max_power=p_max),
            setpoint_c=60.0,
            initial_temp_c=25.0,
            duration_s=2400.0,
        )
        res = run_head_to_head(sc, hysteresis_c=2.0)

        assert res.pid.metrics.steady_state_abs_error_c < 0.2
        assert res.pid.metrics.overshoot_c < 1.5
