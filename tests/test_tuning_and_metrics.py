"""Automated tests for systematic PID tuning and performance metrics (Stage 6)."""

import numpy as np
import pytest

from water_bath.config import ThermalParameters
from water_bath.controllers.pid import PIDController
from water_bath.heater import Heater, HeaterParameters
from water_bath.metrics import compute_performance_metrics
from water_bath.simulation import simulate_closed_loop
from water_bath.tuning import (
    FOPDTModel,
    identify_fopdt_from_parameters,
    tune_imc_pi,
    tune_imc_pid,
    tune_ziegler_nichols_fopdt,
)


class TestPerformanceMetrics:
    """Verify step-response metrics against known synthetic signals."""

    def test_exact_synthetic_step_response_metrics(self) -> None:
        # Linear ramp from 20°C to 60°C over 100s, then flat at 60°C for another 100s
        t = np.arange(0.0, 201.0, 1.0)
        temp = np.minimum(60.0, 20.0 + 0.4 * t)  # 40°C step at 0.4°C/s -> reaches 60°C at t=100s

        m = compute_performance_metrics(t, temp, setpoint=60.0, settling_tolerance_c=0.5)

        # 10% level = 24°C (t=10s), 90% level = 56°C (t=90s) -> Rise Time = 80s
        assert m.rise_time_s == pytest.approx(80.0)
        # Settling band [59.5, 60.5]: enters at t=98.75s -> first integer sample >= 59.5 is t=99s
        assert m.settling_time_s == pytest.approx(99.0)
        assert m.overshoot_c == pytest.approx(0.0)
        assert m.overshoot_pct == pytest.approx(0.0)
        assert m.steady_state_error_c == pytest.approx(0.0)
        # IAE of triangle area: 0.5 * base(100) * height(40) = 2000 °C·s
        assert m.iae == pytest.approx(2000.0, rel=1e-3)
        # ISE of linear error (40 - 0.4t)^2 from 0 to 100: (40^2 * 100) / 3 = 53333.33
        assert m.ise == pytest.approx(53333.33, rel=1e-2)

    def test_overshoot_calculation(self) -> None:
        t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        temp = np.array([20.0, 50.0, 64.0, 60.0, 60.0])  # 40°C step, 4°C overshoot = 10%
        m = compute_performance_metrics(t, temp, setpoint=60.0, settling_tolerance_c=0.5)
        assert m.overshoot_c == pytest.approx(4.0)
        assert m.overshoot_pct == pytest.approx(10.0)


class TestSystematicTuning:
    """Verify FOPDT identification and IMC / ZN tuning equations."""

    def test_fopdt_identification(self) -> None:
        thermal = ThermalParameters(mass_water=1.0, c_p=4184.0, ua=5.0, ambient_temperature=25.0)
        heater = HeaterParameters(max_power=500.0)
        fopdt = identify_fopdt_from_parameters(thermal, heater, dead_time=0.5)

        assert fopdt.process_gain == pytest.approx(100.0)
        assert fopdt.time_constant == pytest.approx(836.8)
        assert fopdt.dead_time == pytest.approx(0.5)

    def test_imc_pi_scaling_with_lambda(self) -> None:
        fopdt = FOPDTModel(process_gain=100.0, time_constant=836.8, dead_time=0.5)
        fast = tune_imc_pi(fopdt, closed_loop_tau=60.0)
        slow = tune_imc_pi(fopdt, closed_loop_tau=240.0)

        assert fast.kp > slow.kp
        assert fast.ki > slow.ki
        assert fast.kd == 0.0

    def test_ziegler_nichols_requires_positive_dead_time(self) -> None:
        no_delay = FOPDTModel(process_gain=100.0, time_constant=836.8, dead_time=0.0)
        with pytest.raises(ValueError, match="requires dead_time > 0"):
            tune_ziegler_nichols_fopdt(no_delay)

    def test_imc_pi_achieves_low_overshoot_and_sse(self) -> None:
        thermal = ThermalParameters(mass_water=1.0, c_p=4184.0, ua=5.0, ambient_temperature=25.0)
        heater_params = HeaterParameters(max_power=500.0)
        fopdt = identify_fopdt_from_parameters(thermal, heater_params, dead_time=0.5)
        pid_params = tune_imc_pi(fopdt, closed_loop_tau=120.0, setpoint=60.0, dt=1.0)

        res = simulate_closed_loop(
            thermal_params=thermal,
            heater=Heater(heater_params),
            controller=PIDController(pid_params, anti_windup=True),
            setpoint=60.0,
            initial_temperature=25.0,
            duration_seconds=1800.0,
            dt=1.0,
        )
        m = compute_performance_metrics(res.time, res.temperature, res.setpoint, settling_tolerance_c=0.5)

        assert m.overshoot_c < 0.5
        assert m.steady_state_abs_error_c < 0.05
        assert not np.isnan(m.settling_time_s)
