"""Stage 4 demonstration: Hysteresis ON/OFF temperature control simulation.

Demonstrates:
1. Closed-loop setpoint tracking (e.g., 25°C -> 60°C).
2. Discrete heater relay switching (0 W vs 250 W).
3. Steady-state limit-cycle oscillations around the setpoint.
4. Effect of hysteresis deadband width (0.5°C vs 2.0°C vs 5.0°C) on
   temperature ripple and relay switching frequency.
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
from water_bath.controllers.on_off import OnOffController, OnOffParameters
from water_bath.heater import Heater, HeaterParameters
from water_bath.simulation import simulate_closed_loop


def count_switches(control_signal: np.ndarray) -> int:
    """Count total ON<->OFF transitions in a binary control signal."""
    return int(np.sum(np.abs(np.diff(control_signal)) > 0.5))


def run_on_off_demonstration(setpoint: float = 60.0) -> None:
    """Execute ON/OFF hysteresis sweep, print metrics, and export plots/CSVs."""
    thermal_params = ThermalParameters(
        mass_water=1.0,
        c_p=4184.0,
        ua=2.5,
        ambient_temperature=25.0,
    )
    heater = Heater(HeaterParameters(max_power=250.0, min_power=0.0))

    initial_temp = 25.0
    duration_s = 2400.0  # 40 minutes
    dt = 1.0  # 1-second microcontroller sampling loop
    hysteresis_widths = [0.5, 2.0, 5.0]

    print("=" * 74)
    print("STAGE 4: HYSTERESIS ON/OFF TEMPERATURE CONTROLLER DEMONSTRATION")
    print("=" * 74)
    print(f"Plant: m={thermal_params.mass_water} kg, UA={thermal_params.ua} W/K, "
          f"T_amb={thermal_params.ambient_temperature}°C, P_max={heater.params.max_power} W")
    print(f"Target Setpoint: {setpoint:.1f}°C | Initial Temp: {initial_temp:.1f}°C | dt: {dt:.1f} s")
    print("-" * 74)

    results = {}
    summary_rows = []

    for width in hysteresis_widths:
        controller = OnOffController(OnOffParameters(setpoint=setpoint, hysteresis=width))
        res = simulate_closed_loop(
            thermal_params=thermal_params,
            heater=heater,
            controller=controller,
            setpoint=setpoint,
            initial_temperature=initial_temp,
            duration_seconds=duration_s,
            dt=dt,
        )
        results[width] = res

        # Steady-state window: after initial warm-up (t >= 1800 s allows up to 90°C to reach setpoint)
        ss_mask = res.time >= 1800.0 if setpoint >= 75.0 else res.time >= 1200.0
        ss_temp = res.temperature[ss_mask]
        ss_ctrl = res.control_signal[ss_mask]

        switches_total = count_switches(res.control_signal)
        switches_ss = count_switches(ss_ctrl)
        temp_min_ss = float(np.min(ss_temp))
        temp_max_ss = float(np.max(ss_temp))
        ripple_ss = temp_max_ss - temp_min_ss
        duty_ss_pct = float(np.mean(ss_ctrl) * 100.0)

        # Time to first reach setpoint
        reached_idx = np.where(res.temperature >= setpoint)[0]
        time_to_sp = float(res.time[reached_idx[0]]) if len(reached_idx) > 0 else float("nan")

        summary_rows.append(
            {
                "hysteresis_C": width,
                "time_to_setpoint_s": time_to_sp,
                "total_switches": switches_total,
                "steady_state_switches_15min": switches_ss,
                "ss_temp_min_C": temp_min_ss,
                "ss_temp_max_C": temp_max_ss,
                "ss_ripple_pk_pk_C": ripple_ss,
                "ss_duty_cycle_pct": duty_ss_pct,
            }
        )

        print(
            f"Hysteresis = {width:4.1f}°C | Reach SP: {time_to_sp:5.1f} s | "
            f"Switches (total/SS): {switches_total:3d}/{switches_ss:3d} | "
            f"SS Ripple: [{temp_min_ss:.2f}, {temp_max_ss:.2f}]°C (Δ={ripple_ss:.2f}°C) | "
            f"Duty: {duty_ss_pct:.1f}%"
        )

    # Ensure output directories exist
    plots_dir = Path("reports/plots")
    data_dir = Path("reports/data")
    plots_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Export summary table
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = data_dir / "stage4_on_off_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    # Export trajectory dataset
    traj_dict: dict[str, np.ndarray] = {"time_s": results[2.0].time, "time_min": results[2.0].time / 60.0}
    for width, res in results.items():
        tag = f"hyst_{str(width).replace('.', 'p')}C"
        traj_dict[f"{tag}_temp_C"] = res.temperature
        traj_dict[f"{tag}_power_W"] = res.heater_power
    traj_csv = data_dir / "stage4_on_off_trajectory.csv"
    pd.DataFrame(traj_dict).to_csv(traj_csv, index=False)

    # Plot results
    fig, (ax_temp, ax_power) = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    colors = {0.5: "tab:blue", 2.0: "tab:green", 5.0: "tab:red"}
    for width, res in results.items():
        ax_temp.plot(
            res.time / 60.0,
            res.temperature,
            color=colors[width],
            linewidth=1.8,
            label=f"Hysteresis = {width:.1f}°C (±{width/2:.2f}°C)",
        )

    ax_temp.axhline(setpoint, color="black", linestyle="--", linewidth=1.2, label=f"Setpoint ({setpoint:.0f}°C)")
    ax_temp.set_ylabel("Water Temperature [°C]", fontsize=12)
    ax_temp.set_title(
        "Stage 4: Hysteresis ON/OFF Control — Setpoint Tracking & Deadband Comparison\n"
        f"Plant: m={thermal_params.mass_water} kg, UA={thermal_params.ua} W/K, P_max={heater.params.max_power:.0f} W, dt={dt:.0f} s",
        fontsize=12,
        fontweight="bold",
    )
    ax_temp.grid(True, linestyle="--", alpha=0.6)
    ax_temp.legend(loc="lower right", fontsize=9)

    # Bottom panel: Heater switching for baseline 2.0°C vs 5.0°C
    res_base = results[2.0]
    res_wide = results[5.0]
    ax_power.step(
        res_base.time / 60.0,
        res_base.heater_power,
        where="post",
        color="tab:green",
        alpha=0.85,
        linewidth=1.3,
        label="Heater Power (Hysteresis = 2.0°C)",
    )
    ax_power.step(
        res_wide.time / 60.0,
        res_wide.heater_power,
        where="post",
        color="tab:red",
        alpha=0.55,
        linestyle="--",
        linewidth=1.3,
        label="Heater Power (Hysteresis = 5.0°C)",
    )
    ax_power.set_xlabel("Time [minutes]", fontsize=12)
    ax_power.set_ylabel("Heater Power [W]", fontsize=12)
    ax_power.set_ylim(-30, heater.params.max_power + 50)
    ax_power.grid(True, linestyle="--", alpha=0.6)
    ax_power.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plot_path = plots_dir / "stage4_on_off_control.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("-" * 74)
    print(f"[Export] Summary CSV:    {summary_csv}")
    print(f"[Export] Trajectory CSV: {traj_csv}")
    print(f"[Plot]   Saved plot to:  {plot_path}")
    print("=" * 74)


if __name__ == "__main__":
    run_on_off_demonstration()
