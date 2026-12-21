"""Stage 7 demonstration: Head-to-head ON/OFF vs PID comparison & disturbance testing.

Benchmarks hysteresis ON/OFF control (H = 2.0°C) against systematically tuned
IMC-PID (lambda = 60 s, theta = 5 s) under identical plant and operating conditions:
1. Baseline step response (25°C -> 60°C, or --setpoint override)
2. Setpoint sweep (30°C, 45°C, 60°C, 75°C, 90°C)
3. Initial temperature variations (15°C cold start, 25°C room, 45°C warm start)
4. Ambient temperature step drop (25°C -> 15°C at t = 900 s)
5. Thermal load disturbance (-250 W pulse from t = 900 s to t = 1020 s)
6. Heater power rating variations (300 W, 500 W, 800 W) with nominal PID gains
7. Heat-loss coefficient UA variations (2.0, 5.0, 10.0 W/K) with nominal PID gains
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from water_bath.comparison import (
    ComparisonScenario,
    ControllerBenchmark,
    HeadToHeadResult,
    run_head_to_head,
)
from water_bath.config import ThermalParameters
from water_bath.heater import HeaterParameters


def _ambient_drop_func(t: float) -> float:
    """Room temperature drops from 25°C to 15°C at t = 900 s (15 min)."""
    return 15.0 if t >= 900.0 else 25.0


def _cold_load_disturbance(t: float) -> float:
    """Negative 250 W thermal disturbance between 900 s and 1020 s (e.g., cold sample / lid open)."""
    return -250.0 if 900.0 <= t < 1020.0 else 0.0


def build_scenarios(baseline_setpoint: float = 60.0) -> list[ComparisonScenario]:
    """Construct the complete Stage 7 benchmark and disturbance suite."""
    nom_thermal = ThermalParameters(mass_water=1.0, c_p=4184.0, ua=2.5, ambient_temperature=25.0)
    nom_heater = HeaterParameters(max_power=250.0, min_power=0.0)
    base_name = f"Baseline ({baseline_setpoint:g}°C)"

    scenarios = [
        # 1. Baseline
        ComparisonScenario(
            name=base_name,
            category="baseline",
            thermal_params=nom_thermal,
            heater_params=nom_heater,
            setpoint_c=baseline_setpoint,
            initial_temp_c=25.0,
            duration_s=2700.0 if baseline_setpoint >= 75.0 else 1800.0,
        ),
    ]

    # 2. Setpoint sweep across full 30-90°C operating spec
    for sp in (30.0, 45.0, 60.0, 75.0, 90.0):
        if sp == baseline_setpoint:
            continue
        scenarios.append(
            ComparisonScenario(
                name=f"Setpoint {sp:g}°C",
                category="setpoint_sweep",
                thermal_params=nom_thermal,
                heater_params=nom_heater,
                setpoint_c=sp,
                initial_temp_c=25.0,
                duration_s=2700.0 if sp >= 75.0 else 1800.0,
            )
        )

    scenarios.extend(
        [
            # 3. Initial temperature variations
            ComparisonScenario(
                name=f"Cold Start (15°C -> {baseline_setpoint:g}°C)",
                category="initial_temp",
                thermal_params=nom_thermal,
                heater_params=nom_heater,
                setpoint_c=baseline_setpoint,
                initial_temp_c=15.0,
                duration_s=2700.0 if baseline_setpoint >= 75.0 else 1800.0,
            ),
            ComparisonScenario(
                name=f"Warm Start (45°C -> {baseline_setpoint:g}°C)",
                category="initial_temp",
                thermal_params=nom_thermal,
                heater_params=nom_heater,
                setpoint_c=baseline_setpoint,
                initial_temp_c=45.0,
                duration_s=2700.0 if baseline_setpoint >= 75.0 else 1800.0,
            ),
            # 4. Disturbances
            ComparisonScenario(
                name="Ambient Drop (25°C -> 15°C @15m)",
                category="disturbance",
                thermal_params=nom_thermal,
                heater_params=nom_heater,
                setpoint_c=baseline_setpoint,
                initial_temp_c=25.0,
                duration_s=2400.0,
                ambient_func=_ambient_drop_func,
            ),
            ComparisonScenario(
                name="Cold Load (-250W @15-17m)",
                category="disturbance",
                thermal_params=nom_thermal,
                heater_params=nom_heater,
                setpoint_c=baseline_setpoint,
                initial_temp_c=25.0,
                duration_s=2400.0,
                disturbance_power_func=_cold_load_disturbance,
            ),
            # 5. Heater power variations
            ComparisonScenario(
                name="Heater 300 W",
                category="heater_power",
                thermal_params=nom_thermal,
                heater_params=HeaterParameters(max_power=300.0, min_power=0.0),
                setpoint_c=baseline_setpoint,
                initial_temp_c=25.0,
                duration_s=2400.0,
            ),
            ComparisonScenario(
                name="Heater 800 W",
                category="heater_power",
                thermal_params=nom_thermal,
                heater_params=HeaterParameters(max_power=800.0, min_power=0.0),
                setpoint_c=baseline_setpoint,
                initial_temp_c=25.0,
            ),
            # 6. Heat loss UA variations
            ComparisonScenario(
                name="Insulated (UA = 2.0 W/K)",
                category="ua_variation",
                thermal_params=ThermalParameters(mass_water=1.0, c_p=4184.0, ua=2.0, ambient_temperature=25.0),
                heater_params=nom_heater,
                setpoint_c=baseline_setpoint,
                initial_temp_c=25.0,
            ),
            ComparisonScenario(
                name="High Loss (UA = 10.0 W/K)",
                category="ua_variation",
                thermal_params=ThermalParameters(mass_water=1.0, c_p=4184.0, ua=10.0, ambient_temperature=25.0),
                heater_params=nom_heater,
                setpoint_c=baseline_setpoint,
                initial_temp_c=25.0,
                duration_s=2400.0,
            ),
        ]
    )
    return scenarios


def _benchmark_to_row(scenario: ComparisonScenario, bench: ControllerBenchmark) -> dict:
    m = bench.metrics
    return {
        "scenario": scenario.name,
        "category": scenario.category,
        "controller": bench.controller_name,
        "setpoint_C": scenario.setpoint_c,
        "initial_temp_C": scenario.initial_temp_c,
        "heater_Pmax_W": scenario.heater_params.max_power,
        "UA_W_K": scenario.thermal_params.ua,
        "rise_time_s": round(m.rise_time_s, 2) if not np.isnan(m.rise_time_s) else None,
        "settling_time_s": round(m.settling_time_s, 2) if not np.isnan(m.settling_time_s) else None,
        "overshoot_C": round(m.overshoot_c, 3),
        "overshoot_pct": round(m.overshoot_pct, 3),
        "sse_signed_C": round(m.steady_state_error_c, 4),
        "sse_abs_C": round(m.steady_state_abs_error_c, 4),
        "iae_C_s": round(m.iae, 1),
        "ise_C2_s": round(m.ise, 1),
        "relay_switches": bench.relay_switches,
        "energy_kJ": round(bench.energy_kj, 2),
    }


def _plot_baseline_and_setpoints(
    results: dict[str, HeadToHeadResult], out_path: Path, baseline_setpoint: float = 60.0
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    base_name = f"Baseline ({baseline_setpoint:g}°C)"

    # Top-left: Baseline temperature
    base = results[base_name]
    ax = axes[0, 0]
    ax.plot(base.on_off.result.time / 60.0, base.on_off.result.temperature, "tab:red", ls="--", lw=1.6, label="ON/OFF (H=2°C)")
    ax.plot(base.pid.result.time / 60.0, base.pid.result.temperature, "tab:green", lw=1.8, label="IMC-PID (λ=60s)")
    ax.axhline(baseline_setpoint, color="black", ls=":", lw=1.1, label=f"Setpoint ({baseline_setpoint:g}°C)")
    ax.set_title(f"Baseline Step Response (25°C -> {baseline_setpoint:g}°C)", fontweight="bold")
    ax.set_ylabel("Temperature [°C]")
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(fontsize=8)

    # Bottom-left: Baseline heater power
    ax_p = axes[1, 0]
    ax_p.plot(base.on_off.result.time / 60.0, base.on_off.result.heater_power, "tab:red", ls="--", lw=1.2, alpha=0.85, label="ON/OFF Power")
    ax_p.plot(base.pid.result.time / 60.0, base.pid.result.heater_power, "tab:green", lw=1.6, label="IMC-PID Power")
    ax_p.set_xlabel("Time [minutes]")
    ax_p.set_ylabel("Heater Power [W]")
    ax_p.set_ylim(-15, 280)
    ax_p.grid(True, ls="--", alpha=0.5)
    ax_p.legend(fontsize=8)

    # Top-right: Setpoint sweep (30°C, 45°C, 60°C, 75°C, 90°C)
    ax_sp = axes[0, 1]
    sp_values = (30.0, 45.0, 60.0, 75.0, 90.0)
    sp_keys = [base_name if sp == baseline_setpoint else f"Setpoint {sp:g}°C" for sp in sp_values]
    sp_colors = ["tab:purple", "tab:blue", "tab:green", "tab:orange", "tab:red"]
    for key, col in zip(sp_keys, sp_colors):
        r = results[key]
        ax_sp.plot(r.pid.result.time / 60.0, r.pid.result.temperature, color=col, lw=1.8, label=f"PID ({r.scenario.setpoint_c:g}°C)")
        ax_sp.plot(r.on_off.result.time / 60.0, r.on_off.result.temperature, color=col, ls="--", lw=1.1, alpha=0.65)
    ax_sp.set_title("Setpoint Sweep (30°C, 45°C, 60°C, 75°C, 90°C)", fontweight="bold")
    ax_sp.set_ylabel("Temperature [°C]")
    ax_sp.grid(True, ls="--", alpha=0.5)
    ax_sp.legend(fontsize=7.5, ncol=2)

    # Bottom-right: Initial temperature sweep
    ax_init = axes[1, 1]
    init_keys = [
        f"Cold Start (15°C -> {baseline_setpoint:g}°C)",
        base_name,
        f"Warm Start (45°C -> {baseline_setpoint:g}°C)",
    ]
    init_colors = ["tab:blue", "tab:green", "tab:orange"]
    for key, col in zip(init_keys, init_colors):
        r = results[key]
        ax_init.plot(r.pid.result.time / 60.0, r.pid.result.temperature, color=col, lw=1.8, label=f"PID T0={r.scenario.initial_temp_c:.0f}°C")
        ax_init.plot(r.on_off.result.time / 60.0, r.on_off.result.temperature, color=col, ls="--", lw=1.2, alpha=0.75)
    ax_init.axhline(baseline_setpoint, color="black", ls=":", lw=1.0)
    ax_init.set_title(f"Initial Temperature Variations -> {baseline_setpoint:g}°C", fontweight="bold")
    ax_init.set_xlabel("Time [minutes]")
    ax_init.set_ylabel("Temperature [°C]")
    ax_init.grid(True, ls="--", alpha=0.5)
    ax_init.legend(fontsize=8)

    fig.suptitle("Stage 7: ON/OFF vs IMC-PID — Baseline, Setpoints, and Initial Conditions", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def _plot_disturbances(
    results: dict[str, HeadToHeadResult], out_path: Path, baseline_setpoint: float = 60.0
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)

    dist_keys = ["Ambient Drop (25°C -> 15°C @15m)", "Cold Load (-250W @15-17m)"]
    for col_idx, key in enumerate(dist_keys):
        r = results[key]
        ax_t = axes[0, col_idx]
        ax_p = axes[1, col_idx]

        ax_t.plot(r.on_off.result.time / 60.0, r.on_off.result.temperature, "tab:red", ls="--", lw=1.5, label="ON/OFF (H=2°C)")
        ax_t.plot(r.pid.result.time / 60.0, r.pid.result.temperature, "tab:green", lw=1.8, label="IMC-PID (λ=60s)")
        ax_t.axhline(baseline_setpoint, color="black", ls=":", lw=1.1, label=f"Setpoint ({baseline_setpoint:g}°C)")
        ax_t.axvline(15.0, color="gray", ls="-.", lw=1.0, label="Disturbance Onset (15m)")
        ax_t.set_title(key, fontweight="bold")
        ax_t.set_ylabel("Temperature [°C]")
        ax_t.set_ylim(baseline_setpoint - 8.0, baseline_setpoint + 3.0)
        ax_t.grid(True, ls="--", alpha=0.5)
        ax_t.legend(fontsize=8, loc="lower right")

        ax_p.plot(r.on_off.result.time / 60.0, r.on_off.result.heater_power, "tab:red", ls="--", lw=1.1, alpha=0.8, label="ON/OFF Power")
        ax_p.plot(r.pid.result.time / 60.0, r.pid.result.heater_power, "tab:green", lw=1.6, label="IMC-PID Power")
        ax_p.axvline(15.0, color="gray", ls="-.", lw=1.0)
        ax_p.set_xlabel("Time [minutes]")
        ax_p.set_ylabel("Heater Power [W]")
        ax_p.set_ylim(-15, 280)
        ax_p.grid(True, ls="--", alpha=0.5)
        ax_p.legend(fontsize=8, loc="upper right")

    fig.suptitle("Stage 7: Disturbance Rejection — Ambient Drop & Thermal Load Pulse", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def _plot_parameter_sensitivity(
    results: dict[str, HeadToHeadResult], out_path: Path, baseline_setpoint: float = 60.0
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    colors = ["tab:blue", "tab:green", "tab:orange"]
    base_name = f"Baseline ({baseline_setpoint:g}°C)"

    # Heater power variations
    pwr_keys = ["Heater 300 W", base_name, "Heater 800 W"]
    ax_p_pid = axes[0, 0]
    ax_p_oo = axes[1, 0]
    for key, col in zip(pwr_keys, colors):
        r = results[key]
        label = f"P_max = {r.scenario.heater_params.max_power:.0f} W"
        ax_p_pid.plot(r.pid.result.time / 60.0, r.pid.result.temperature, color=col, lw=1.8, label=label)
        ax_p_oo.plot(r.on_off.result.time / 60.0, r.on_off.result.temperature, color=col, ls="--", lw=1.5, label=label)
    ax_p_pid.axhline(baseline_setpoint, color="black", ls=":", lw=1.0)
    ax_p_oo.axhline(baseline_setpoint, color="black", ls=":", lw=1.0)
    ax_p_pid.set_title("IMC-PID: Heater Power Sensitivity", fontweight="bold")
    ax_p_oo.set_title("ON/OFF: Heater Power Sensitivity", fontweight="bold")
    ax_p_pid.set_ylabel("Temperature [°C]")
    ax_p_oo.set_ylabel("Temperature [°C]")
    ax_p_oo.set_xlabel("Time [minutes]")
    ax_p_pid.grid(True, ls="--", alpha=0.5)
    ax_p_oo.grid(True, ls="--", alpha=0.5)
    ax_p_pid.legend(fontsize=8)
    ax_p_oo.legend(fontsize=8)

    # UA variations
    ua_keys = ["Insulated (UA = 2.0 W/K)", base_name, "High Loss (UA = 10.0 W/K)"]
    ax_u_pid = axes[0, 1]
    ax_u_oo = axes[1, 1]
    for key, col in zip(ua_keys, colors):
        r = results[key]
        label = f"UA = {r.scenario.thermal_params.ua:.1f} W/K"
        ax_u_pid.plot(r.pid.result.time / 60.0, r.pid.result.temperature, color=col, lw=1.8, label=label)
        ax_u_oo.plot(r.on_off.result.time / 60.0, r.on_off.result.temperature, color=col, ls="--", lw=1.5, label=label)
    ax_u_pid.axhline(baseline_setpoint, color="black", ls=":", lw=1.0)
    ax_u_oo.axhline(baseline_setpoint, color="black", ls=":", lw=1.0)
    ax_u_pid.set_title("IMC-PID: Heat-Loss (UA) Robustness", fontweight="bold")
    ax_u_oo.set_title("ON/OFF: Heat-Loss (UA) Robustness", fontweight="bold")
    ax_u_oo.set_xlabel("Time [minutes]")
    ax_u_pid.grid(True, ls="--", alpha=0.5)
    ax_u_oo.grid(True, ls="--", alpha=0.5)
    ax_u_pid.legend(fontsize=8)
    ax_u_oo.legend(fontsize=8)

    fig.suptitle("Stage 7: Plant Parameter Sensitivity (Nominal Gains Under Plant Variations)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_controller_comparison(baseline_setpoint: float = 60.0) -> None:
    """Execute full Stage 7 comparison suite and export CSV + plots."""
    scenarios = build_scenarios(baseline_setpoint=baseline_setpoint)
    results: dict[str, HeadToHeadResult] = {}
    rows: list[dict] = []

    print("=" * 100)
    print("STAGE 7: CONTROLLER COMPARISON (ON/OFF vs IMC-PID) & DISTURBANCE TESTING")
    print("=" * 100)

    for sc in scenarios:
        res = run_head_to_head(sc, hysteresis_c=2.0)
        results[sc.name] = res
        for bench in (res.on_off, res.pid):
            row = _benchmark_to_row(sc, bench)
            rows.append(row)
            tr_str = f"{row['rise_time_s']:5.1f}s" if row["rise_time_s"] is not None else "  N/A "
            ts_str = f"{row['settling_time_s']:6.1f}s" if row["settling_time_s"] is not None else "   N/A "
            print(
                f"{sc.name:<34} | {bench.controller_name:<15} | "
                f"Tr={tr_str} Ts={ts_str} OS={row['overshoot_C']:5.2f}°C "
                f"SSE={row['sse_abs_C']:6.4f}°C IAE={row['iae_C_s']:7.1f} "
                f"Sw={row['relay_switches']:3d} E={row['energy_kJ']:6.1f}kJ"
            )

    plots_dir = Path("reports/plots")
    data_dir = Path("reports/data")
    plots_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / "stage7_controller_comparison.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    p1 = plots_dir / "stage7_baseline_and_setpoints.png"
    p2 = plots_dir / "stage7_disturbances.png"
    p3 = plots_dir / "stage7_parameter_sensitivity.png"

    _plot_baseline_and_setpoints(results, p1, baseline_setpoint=baseline_setpoint)
    _plot_disturbances(results, p2, baseline_setpoint=baseline_setpoint)
    _plot_parameter_sensitivity(results, p3, baseline_setpoint=baseline_setpoint)

    print("-" * 100)
    print(f"[Export] Comparison CSV: {csv_path}")
    print(f"[Plot]   Baseline/Setpoints: {p1}")
    print(f"[Plot]   Disturbances:       {p2}")
    print(f"[Plot]   Sensitivity:        {p3}")
    print("=" * 100)


if __name__ == "__main__":
    run_controller_comparison()
