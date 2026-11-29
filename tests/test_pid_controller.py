"""Automated tests for the discrete-time PID controller (Stage 5)."""

import numpy as np
import pytest

from water_bath.config import ThermalParameters
from water_bath.controllers.pid import PIDController, PIDParameters
from water_bath.heater import Heater, HeaterParameters
from water_bath.simulation import simulate_closed_loop


class TestPIDParametersValidation:
    """Ensure invalid PID configuration parameters are rejected."""

    @pytest.mark.parametrize("bad_gain", [-0.1, -1.0])
    def test_negative_gains_raise(self, bad_gain: float) -> None:
        with pytest.raises(ValueError, match="PID gains must be non-negative"):
            PIDParameters(kp=bad_gain)
        with pytest.raises(ValueError, match="PID gains must be non-negative"):
            PIDParameters(ki=bad_gain)
        with pytest.raises(ValueError, match="PID gains must be non-negative"):
            PIDParameters(kd=bad_gain)

    def test_non_positive_dt_raises(self) -> None:
        with pytest.raises(ValueError, match="Sampling interval dt must be strictly positive"):
            PIDParameters(dt=0.0)

    def test_invalid_output_bounds_raise(self) -> None:
        with pytest.raises(ValueError, match="output_max .* must be strictly greater than output_min"):
            PIDParameters(output_min=1.0, output_max=0.5)

    def test_negative_filter_tau_raises(self) -> None:
        with pytest.raises(ValueError, match="Derivative filter time constant must be non-negative"):
            PIDParameters(derivative_filter_tau=-1.0)


class TestPIDMathAndFeatures:
    """Verify P, I, D math, saturation, anti-windup, and derivative filtering."""

    def test_proportional_integral_derivative_terms(self) -> None:
        # Unfiltered derivative (tau_f = 0) for exact analytical step verification
        params = PIDParameters(
            kp=0.5,
            ki=0.1,
            kd=0.2,
            setpoint=50.0,
            dt=2.0,
            output_min=-100.0,
            output_max=100.0,
            derivative_filter_tau=0.0,
        )
        pid = PIDController(params)

        # Step 1: T = 40 -> error = 10; P = 5.0, I = 0.1*10*2 = 2.0, D = 0.0 (first step)
        u1 = pid.update(40.0)
        assert pid.p_term == pytest.approx(5.0)
        assert pid.i_term == pytest.approx(2.0)
        assert pid.d_term == pytest.approx(0.0)
        assert u1 == pytest.approx(7.0)

        # Step 2: T = 44 -> error = 6; P = 3.0, I = 2.0 + 0.1*6*2 = 3.2, D = -0.2*(44-40)/2 = -0.4
        u2 = pid.update(44.0)
        assert pid.p_term == pytest.approx(3.0)
        assert pid.i_term == pytest.approx(3.2)
        assert pid.d_term == pytest.approx(-0.4)
        assert u2 == pytest.approx(5.8)

    def test_output_saturation_clamping(self) -> None:
        pid = PIDController(PIDParameters(kp=1.0, ki=0.0, kd=0.0, setpoint=60.0, output_min=0.0, output_max=1.0))
        assert pid.update(20.0) == pytest.approx(1.0)  # Large positive error -> clamped at 1.0
        assert pid.update(80.0) == pytest.approx(0.0)  # Negative error -> clamped at 0.0

    def test_anti_windup_prevents_unbounded_integral_accumulation(self) -> None:
        params = PIDParameters(kp=0.5, ki=0.2, kd=0.0, setpoint=60.0, dt=1.0, output_min=0.0, output_max=1.0)
        pid_aw = PIDController(params, anti_windup=True)
        pid_no_aw = PIDController(params, anti_windup=False)

        # Hold saturated error (T=20 -> error=40) for 20 steps
        for _ in range(20):
            u_aw = pid_aw.update(20.0)
            u_no = pid_no_aw.update(20.0)
            assert u_aw == pytest.approx(1.0)
            assert u_no == pytest.approx(1.0)

        # With anti-windup, integral stayed frozen at 0.0 (since P=20 > 1.0 already saturated)
        assert pid_aw.i_term == pytest.approx(0.0)
        # Without anti-windup, integral wound up to 20 * (0.2 * 40 * 1.0) = 160.0!
        assert pid_no_aw.i_term == pytest.approx(160.0)

    def test_no_derivative_kick_on_setpoint_step(self) -> None:
        pid = PIDController(
            PIDParameters(kp=0.1, ki=0.0, kd=2.0, setpoint=50.0, dt=1.0, derivative_filter_tau=0.0)
        )
        pid.update(50.0)
        # Step setpoint to 70°C while temperature stays at 50°C
        pid.set_setpoint(70.0)
        pid.update(50.0)
        # Derivative-on-measurement must remain 0.0 (no derivative kick!)
        assert pid.d_term == pytest.approx(0.0)

    def test_derivative_filter_attenuates_high_frequency_noise(self) -> None:
        unfiltered = PIDController(
            PIDParameters(kp=0.0, ki=0.0, kd=1.0, setpoint=60.0, dt=1.0, output_min=-100.0, output_max=100.0, derivative_filter_tau=0.0)
        )
        filtered = PIDController(
            PIDParameters(kp=0.0, ki=0.0, kd=1.0, setpoint=60.0, dt=1.0, output_min=-100.0, output_max=100.0, derivative_filter_tau=5.0)
        )

        # Alternating +/- 0.5°C sensor noise around 60.0°C
        readings = [60.0 + (0.5 if i % 2 == 0 else -0.5) for i in range(20)]
        d_unfiltered = [abs(unfiltered.update(t)) for t in readings]
        d_filtered = [abs(filtered.update(t)) for t in readings]

        assert np.max(d_filtered[2:]) < np.max(d_unfiltered[2:]) * 0.35


class TestPIDClosedLoopBehaviour:
    """Verify closed-loop PID regulation on the water bath plant."""

    def test_pid_tracks_setpoint_without_limit_cycle(self) -> None:
        params = ThermalParameters(mass_water=1.0, c_p=4184.0, ua=5.0, ambient_temperature=25.0)
        heater = Heater(HeaterParameters(max_power=500.0))
        pid = PIDController(
            PIDParameters(kp=0.12, ki=0.0005, kd=1.5, setpoint=60.0, dt=1.0, derivative_filter_tau=5.0),
            anti_windup=True,
        )

        res = simulate_closed_loop(
            thermal_params=params,
            heater=heater,
            controller=pid,
            setpoint=60.0,
            initial_temperature=25.0,
            duration_seconds=2400.0,
            dt=1.0,
        )

        # Steady-state error near end of run must be small (< 0.2°C)
        assert abs(60.0 - res.temperature[-1]) < 0.2
        # Anti-windup keeps overshoot modest (< 2.0°C)
        assert np.max(res.temperature) - 60.0 < 2.0
