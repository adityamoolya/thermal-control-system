"""Stage 5 demonstration: Discrete-time PID controller simulation.

Demonstrates:
1. Smooth setpoint tracking (25°C -> 60°C) using discrete PID control.
2. Continuous proportional/integral/derivative power modulation settling at steady-state heat loss (87.5 W at 60°C, 35.0% of 250 W).
3. Anti-windup protection: comparing conditional integration (anti-windup ON)
   against naive integration (anti-windup OFF) during initial 100% saturation.

Note: Baseline gains here are conservative initial values for demonstrating
PID mechanics; systematic tuning is performed in Stage 6.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from water_bath.config import ThermalParameters
from water_bath.controllers.pid import PIDController, PIDParameters
from water_bath.heater import Heater, HeaterParameters
from water_bath.simulation import simulate_closed_loop


def run_pid_demonstration(setpoint: float = 60.0) -> None:
    """Execute Stage 5 PID demonstration (anti-windup ON vs OFF) and export artifacts."""
    thermal_params = ThermalParameters(
        mass_water=1.0,
        c_p=4184.0,
        ua=2.5,
        ambient_temperature=25.0,
    )
    heater = Heater(HeaterParameters(max_power=250.0, min_power=0.0))

    initial_temp = 25.0
    duration_s = 1800.0
    dt = 1.0
    steady_power = thermal_params.ua * (setpoint - thermal_params.ambient_temperature)

    # Preliminary conservative baseline gains (systematic tuning in Stage 6)
    pid_params = PIDParameters(
        kp=0.12,
        ki=0.0004,
        kd=1.5,
        setpoint=setpoint,
        dt=dt,
        output_min=0.0,
        output_max=1.0,
        derivative_filter_tau=5.0,
    )

    ctrl_aw = PIDController(pid_params, anti_windup=True)
    ctrl_no_aw = PIDController(pid_params, anti_windup=False)

    res_aw = simulate_closed_loop(
        thermal_params=thermal_params,
        heater=heater,
        controller=ctrl_aw,
        setpoint=setpoint,
        initial_temperature=initial_temp,
        duration_seconds=duration_s,
        dt=dt,
    )
    res_no_aw = simulate_closed_loop(
        thermal_params=thermal_params,
        heater=heater,
        controller=ctrl_no_aw,
        setpoint=setpoint,
        initial_temperature=initial_temp,
        duration_seconds=duration_s,
        dt=dt,
    )

    peak_aw = float(np.max(res_aw.temperature))
    peak_no_aw = float(np.max(res_no_aw.temperature))
    overshoot_aw = max(0.0, peak_aw - setpoint)
    overshoot_no_aw = max(0.0, peak_no_aw - setpoint)
    final_err_aw = float(setpoint - res_aw.temperature[-1])
    final_err_no_aw = float(setpoint - res_no_aw.temperature[-1])

    print("=" * 74)
    print("STAGE 5: DISCRETE PID CONTROLLER DEMONSTRATION (PRELIMINARY GAINS)")
    print("=" * 74)
    print(f"Gains: Kp={pid_params.kp}, Ki={pid_params.ki}, Kd={pid_params.kd}, "
          f"dt={pid_params.dt} s, tau_f={pid_params.derivative_filter_tau} s")
    print(f"Setpoint: {setpoint:.1f}°C | Initial: {initial_temp:.1f}°C | Theoretical Steady Power: {steady_power:.1f} W")
    print("-" * 74)
    print(f"[Anti-Windup ON ] Peak: {peak_aw:.2f}°C | Overshoot: {overshoot_aw:.2f}°C | "
          f"Final Error: {final_err_aw:+.3f}°C | Final Power: {res_aw.heater_power[-1]:.1f} W")
    print(f"[Anti-Windup OFF] Peak: {peak_no_aw:.2f}°C | Overshoot: {overshoot_no_aw:.2f}°C | "
          f"Final Error: {final_err_no_aw:+.3f}°C | Final Power: {res_no_aw.heater_power[-1]:.1f} W")

    plots_dir = Path("reports/plots")
    data_dir = Path("reports/data")
    plots_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / "stage5_pid_trajectory.csv"
    pd.DataFrame(
        {
            "time_s": res_aw.time,
            "time_min": res_aw.time / 60.0,
            "temp_anti_windup_C": res_aw.temperature,
            "power_anti_windup_W": res_aw.heater_power,
            "temp_no_anti_windup_C": res_no_aw.temperature,
            "power_no_anti_windup_W": res_no_aw.heater_power,
        }
    ).to_csv(csv_path, index=False)

    fig, (ax_temp, ax_power) = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    ax_temp.plot(
        res_aw.time / 60.0,
        res_aw.temperature,
        "b-",
        linewidth=2.0,
        label=f"PID with Anti-Windup (Peak={peak_aw:.2f}°C, Overshoot={overshoot_aw:.2f}°C)",
    )
    ax_temp.plot(
        res_no_aw.time / 60.0,
        res_no_aw.temperature,
        "r--",
        linewidth=1.8,
        label=f"PID without Anti-Windup (Peak={peak_no_aw:.2f}°C, Overshoot={overshoot_no_aw:.2f}°C)",
    )
    ax_temp.axhline(setpoint, color="black", linestyle=":", linewidth=1.3, label=f"Setpoint ({setpoint:.0f}°C)")
    ax_temp.set_ylabel("Water Temperature [°C]", fontsize=12)
    ax_temp.set_title(
        "Stage 5: Discrete PID Control — Smooth Regulation & Anti-Windup Effect\n"
        f"Kp={pid_params.kp}, Ki={pid_params.ki}, Kd={pid_params.kd}, dt={dt:.0f} s, τ_f={pid_params.derivative_filter_tau} s",
        fontsize=12,
        fontweight="bold",
    )
    ax_temp.grid(True, linestyle="--", alpha=0.6)
    ax_temp.legend(loc="lower right", fontsize=9)

    ax_power.plot(
        res_aw.time / 60.0,
        res_aw.heater_power,
        "b-",
        linewidth=1.8,
        label="Heater Power (Anti-Windup ON)",
    )
    ax_power.plot(
        res_no_aw.time / 60.0,
        res_no_aw.heater_power,
        "r--",
        linewidth=1.5,
        label="Heater Power (Anti-Windup OFF)",
    )
    ax_power.axhline(steady_power, color="gray", linestyle=":", linewidth=1.0, label=f"Steady-State Heat Loss ({steady_power:.0f} W)")
    ax_power.set_xlabel("Time [minutes]", fontsize=12)
    ax_power.set_ylabel("Heater Power [W]", fontsize=12)
    ax_power.set_ylim(-25, heater.params.max_power + 40)
    ax_power.grid(True, linestyle="--", alpha=0.6)
    ax_power.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plot_path = plots_dir / "stage5_pid_control.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("-" * 74)
    print(f"[Export] Trajectory CSV: {csv_path}")
    print(f"[Plot]   Saved plot to:  {plot_path}")
    print("=" * 74)


if __name__ == "__main__":
    run_pid_demonstration()
