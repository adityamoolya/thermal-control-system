"""Stage 6 demonstration: Systematic PID tuning and performance evaluation.

Identifies the analytical FOPDT model of the water bath + heater, computes gains
using Internal Model Control (IMC / Lambda tuning) and Ziegler-Nichols (FOPDT),
simulates closed-loop step responses, and evaluates:
- Rise time (10% -> 90%)
- Settling time (±0.5°C band)
- Overshoot (°C and %)
- Steady-state error (signed & absolute)
- IAE (Integrated Absolute Error)
- ISE (Integrated Squared Error)
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib.pyplot as plt
import pandas as pd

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


def run_pid_tuning_analysis(setpoint: float = 60.0) -> None:
    """Run systematic PID tuning comparison and export metrics & plots."""
    thermal_params = ThermalParameters(
        mass_water=1.0,
        c_p=4184.0,
        ua=2.5,
        ambient_temperature=25.0,
    )
    heater_params = HeaterParameters(max_power=250.0, min_power=0.0)
    heater = Heater(heater_params)

    initial_temp = 25.0
    duration_s = 2400.0
    dt = 1.0

    # Identify FOPDT plant model from physical parameters
    fopdt_sampling = identify_fopdt_from_parameters(thermal_params, heater_params, dead_time=0.5)
    # Realistic hardware effective delay (e.g., 10s sensor/sheath thermal lag) for ZN comparison
    fopdt_with_lag = FOPDTModel(
        process_gain=fopdt_sampling.process_gain,
        time_constant=fopdt_sampling.time_constant,
        dead_time=10.0,
    )

    strategies = {
        "IMC-PI (Conservative, λ=250s)": tune_imc_pi(fopdt_sampling, closed_loop_tau=250.0, setpoint=setpoint, dt=dt),
        "IMC-PI (Balanced, λ=120s)": tune_imc_pi(fopdt_sampling, closed_loop_tau=120.0, setpoint=setpoint, dt=dt),
        "IMC-PID (Fast, λ=60s, θ=5s)": tune_imc_pid(
            FOPDTModel(fopdt_sampling.process_gain, fopdt_sampling.time_constant, 5.0),
            closed_loop_tau=60.0,
            setpoint=setpoint,
            dt=dt,
        ),
        "Ziegler-Nichols (θ=10s)": tune_ziegler_nichols_fopdt(fopdt_with_lag, setpoint=setpoint, dt=dt),
    }

    print("=" * 84)
    print("STAGE 6: SYSTEMATIC PID TUNING & PERFORMANCE EVALUATION")
    print("=" * 84)
    print(f"Identified Plant: K_plant = {fopdt_sampling.process_gain:.1f} °C/unit_u, "
          f"tau = {fopdt_sampling.time_constant:.1f} s, T_sp = {setpoint:.1f}°C")
    print("-" * 84)

    results = {}
    rows = []

    for name, pid_params in strategies.items():
        ctrl = PIDController(pid_params, anti_windup=True)
        res = simulate_closed_loop(
            thermal_params=thermal_params,
            heater=heater,
            controller=ctrl,
            setpoint=setpoint,
            initial_temperature=initial_temp,
            duration_seconds=duration_s,
            dt=dt,
        )
        m = compute_performance_metrics(
            time=res.time,
            temperature=res.temperature,
            setpoint=res.setpoint,
            settling_tolerance_c=0.5,
        )
        results[name] = res
        rows.append(
            {
                "strategy": name,
                "kp": round(pid_params.kp, 5),
                "ki": round(pid_params.ki, 6),
                "kd": round(pid_params.kd, 4),
                "rise_time_s": round(m.rise_time_s, 2),
                "settling_time_s": round(m.settling_time_s, 2),
                "overshoot_C": round(m.overshoot_c, 3),
                "overshoot_pct": round(m.overshoot_pct, 3),
                "sse_signed_C": round(m.steady_state_error_c, 4),
                "sse_abs_C": round(m.steady_state_abs_error_c, 4),
                "iae_C_s": round(m.iae, 1),
                "ise_C2_s": round(m.ise, 1),
            }
        )
        print(
            f"{name:<30} | Kp={pid_params.kp:6.4f} Ki={pid_params.ki:8.6f} Kd={pid_params.kd:6.3f} | "
            f"Tr={m.rise_time_s:5.1f}s Ts={m.settling_time_s:5.1f}s OS={m.overshoot_c:4.2f}°C "
            f"SSE={m.steady_state_abs_error_c:5.3f}°C IAE={m.iae:7.1f} ISE={m.ise:8.1f}"
        )

    plots_dir = Path("reports/plots")
    data_dir = Path("reports/data")
    plots_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / "stage6_pid_tuning_metrics.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    fig, (ax_temp, ax_power) = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    styles = {
        "IMC-PI (Conservative, λ=250s)": ("tab:purple", "-."),
        "IMC-PI (Balanced, λ=120s)": ("tab:blue", "-"),
        "IMC-PID (Fast, λ=60s, θ=5s)": ("tab:green", "-"),
        "Ziegler-Nichols (θ=10s)": ("tab:red", "--"),
    }

    for name, res in results.items():
        color, ls = styles[name]
        ax_temp.plot(res.time / 60.0, res.temperature, color=color, linestyle=ls, linewidth=1.8, label=name)
        ax_power.plot(res.time / 60.0, res.heater_power, color=color, linestyle=ls, linewidth=1.4, label=name)

    ax_temp.axhline(setpoint, color="black", linestyle=":", linewidth=1.2, label=f"Setpoint ({setpoint:.0f}°C)")
    ax_temp.axhspan(setpoint - 0.5, setpoint + 0.5, color="gray", alpha=0.12, label="Settling Band (±0.5°C)")
    ax_temp.set_ylabel("Water Temperature [°C]", fontsize=12)
    ax_temp.set_title(
        "Stage 6: Systematic PID Tuning Comparison (IMC vs Ziegler-Nichols)\n"
        f"FOPDT Model: K={fopdt_sampling.process_gain:.1f} °C/u, τ={fopdt_sampling.time_constant:.1f} s",
        fontsize=12,
        fontweight="bold",
    )
    ax_temp.grid(True, linestyle="--", alpha=0.6)
    ax_temp.legend(loc="lower right", fontsize=9)

    ax_power.set_xlabel("Time [minutes]", fontsize=12)
    ax_power.set_ylabel("Heater Power [W]", fontsize=12)
    ax_power.set_ylim(-25, heater.params.max_power + 40)
    ax_power.grid(True, linestyle="--", alpha=0.6)
    ax_power.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plot_path = plots_dir / "stage6_pid_tuning_comparison.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("-" * 84)
    print(f"[Export] Metrics CSV: {csv_path}")
    print(f"[Plot]   Saved plot:  {plot_path}")
    print("=" * 84)


if __name__ == "__main__":
    run_pid_tuning_analysis()
