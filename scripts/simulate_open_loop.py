"""Open-loop thermal simulation demonstration and analytical verification script.

Demonstrates:
1. Heating curve under constant 500 W heater power from 25°C ambient.
2. Passive cooling curve (0 W) from 80°C down towards ambient.
3. Theoretical equilibrium temperature comparison.
4. Numerical integration accuracy verification against the analytical solution.
5. Generation of high-resolution plots and tabular data export.
"""

import sys
from pathlib import Path

# Ensure 'src' is discoverable when executing script directly
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from water_bath.config import ThermalParameters
from water_bath.thermal_model import simulate_open_loop


def run_open_loop_demonstration() -> None:
    # 1. Configure realistic physical parameters for a 1.0 Litre laboratory water bath
    # Mass = 1.0 kg, c_p = 4184 J/(kg·K), UA = 5.0 W/K, T_ambient = 25.0 °C
    params = ThermalParameters(
        mass_water=1.0,
        c_p=4184.0,
        ua=5.0,
        ambient_temperature=25.0,
    )

    print("=" * 70)
    print("STAGE 1: OPEN-LOOP THERMAL SIMULATION & ANALYTICAL VERIFICATION")
    print("=" * 70)
    print(f"Water mass (m):               {params.mass_water:.2f} kg")
    print(f"Specific heat capacity (c_p): {params.c_p:.1f} J/(kg·K)")
    print(f"Heat loss coefficient (UA):   {params.ua:.2f} W/K")
    print(f"Ambient temperature (T_amb):  {params.ambient_temperature:.1f} °C")
    print(f"Thermal capacitance (C_th):   {params.thermal_capacitance:.1f} J/K")
    print(f"Thermal resistance (R_th):    {params.thermal_resistance:.4f} K/W")
    print(f"Thermal time constant (tau):  {params.thermal_time_constant:.1f} s ({params.thermal_time_constant/60:.2f} min)")
    print("-" * 70)

    # Simulation setup:
    # We simulate for 3000 seconds (~3.6 time constants) to observe asymptotic approach to steady-state
    duration = 3000.0  # seconds

    # --- Scenario A: Constant Heating ---
    heater_power_heat = 500.0  # Watts
    t_eq_heat = params.equilibrium_temperature(heater_power_heat)
    print(f"\n[Scenario A: Heating from 25.0°C with {heater_power_heat:.0f} W]")
    print(f"Theoretical Equilibrium T_eq = {params.ambient_temperature} + ({heater_power_heat} / {params.ua}) = {t_eq_heat:.2f} °C")

    res_heating = simulate_open_loop(
        params=params,
        initial_temperature=25.0,
        heater_power=heater_power_heat,
        duration_seconds=duration,
        num_points=1001,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    print(f"Numerical T at t={duration:.0f}s:        {res_heating.temperature[-1]:.4f} °C")
    print(f"Analytical T at t={duration:.0f}s:       {res_heating.temperature_analytical[-1]:.4f} °C")
    print(f"Max absolute integration error: {res_heating.max_error:.2e} °C")
    print(f"Mean absolute error (MAE):      {res_heating.mean_absolute_error:.2e} °C")

    # --- Scenario B: Passive Cooling (Zero Heater Power) ---
    heater_power_cool = 0.0  # Watts
    t_eq_cool = params.equilibrium_temperature(heater_power_cool)
    print(f"\n[Scenario B: Natural Cooling from 80.0°C with 0 W]")
    print(f"Theoretical Equilibrium T_eq = {t_eq_cool:.2f} °C (Ambient)")

    res_cooling = simulate_open_loop(
        params=params,
        initial_temperature=80.0,
        heater_power=heater_power_cool,
        duration_seconds=duration,
        num_points=1001,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    print(f"Numerical T at t={duration:.0f}s:        {res_cooling.temperature[-1]:.4f} °C")
    print(f"Analytical T at t={duration:.0f}s:       {res_cooling.temperature_analytical[-1]:.4f} °C")
    print(f"Max absolute integration error: {res_cooling.max_error:.2e} °C")
    print(f"Mean absolute error (MAE):      {res_cooling.mean_absolute_error:.2e} °C")

    # --- Ensure output directories exist ---
    output_dir_plots = Path("reports/plots")
    output_dir_data = Path("reports/data")
    output_dir_plots.mkdir(parents=True, exist_ok=True)
    output_dir_data.mkdir(parents=True, exist_ok=True)

    # --- Export Numerical Data to CSV ---
    df_export = pd.DataFrame(
        {
            "time_s": res_heating.time,
            "time_min": res_heating.time / 60.0,
            "heating_T_num_C": res_heating.temperature,
            "heating_T_exact_C": res_heating.temperature_analytical,
            "heating_error_C": res_heating.temperature - res_heating.temperature_analytical,
            "cooling_T_num_C": res_cooling.temperature,
            "cooling_T_exact_C": res_cooling.temperature_analytical,
            "cooling_error_C": res_cooling.temperature - res_cooling.temperature_analytical,
        }
    )
    csv_path = output_dir_data / "stage1_open_loop_results.csv"
    df_export.to_csv(csv_path, index=False)
    print(f"\n[Export] Saved simulation trajectory dataset to: {csv_path}")

    # --- Visualisation: Engineering Plot ---
    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2.5, 1]}
    )

    t_min = res_heating.time / 60.0

    # Top Subplot: Temperature Responses
    ax_top.plot(
        t_min,
        res_heating.temperature,
        "b-",
        linewidth=2.0,
        label=f"Heating: Numerical RK45 ($P = {heater_power_heat:.0f}$ W)",
    )
    ax_top.plot(
        t_min[::40],
        res_heating.temperature_analytical[::40],
        "k+",
        markersize=7,
        label="Heating: Analytical Exact Solution",
    )
    ax_top.axhline(
        y=t_eq_heat,
        color="r",
        linestyle="--",
        alpha=0.8,
        label=f"Theoretical $T_{{eq}}$ Heating ({t_eq_heat:.1f}°C)",
    )

    ax_top.plot(
        t_min,
        res_cooling.temperature,
        "g-",
        linewidth=2.0,
        label=f"Cooling: Numerical RK45 ($P = 0$ W)",
    )
    ax_top.plot(
        t_min[::40],
        res_cooling.temperature_analytical[::40],
        "mx",
        markersize=6,
        label="Cooling: Analytical Exact Solution",
    )
    ax_top.axhline(
        y=params.ambient_temperature,
        color="gray",
        linestyle=":",
        alpha=0.8,
        label=f"Ambient $T_{{amb}}$ ({params.ambient_temperature:.1f}°C)",
    )

    # College project requirement limits
    ax_top.axhspan(30, 90, color="orange", alpha=0.08, label="Project Operating Range (30°C–90°C)")

    ax_top.set_ylabel("Water Temperature [°C]", fontsize=12)
    ax_top.set_title(
        "Water Bath Thermal System: Open-Loop Heating and Cooling Verification\n"
        f"Lumped Model: $m={params.mass_water}$ kg, $c_p={params.c_p}$ J/(kg·K), $UA={params.ua}$ W/K, $\\tau={params.thermal_time_constant:.1f}$ s",
        fontsize=13,
        fontweight="bold",
    )
    ax_top.grid(True, linestyle="--", alpha=0.6)
    ax_top.legend(loc="upper right", fontsize=9, framealpha=0.9)

    # Bottom Subplot: Solver Error (Residual = Numerical - Analytical)
    ax_bottom.plot(
        t_min,
        (res_heating.temperature - res_heating.temperature_analytical) * 1e6,
        "b-",
        linewidth=1.2,
        label="Heating Solver Residual ($T_{num} - T_{exact}$)",
    )
    ax_bottom.plot(
        t_min,
        (res_cooling.temperature - res_cooling.temperature_analytical) * 1e6,
        "g-",
        linewidth=1.2,
        label="Cooling Solver Residual ($T_{num} - T_{exact}$)",
    )
    ax_bottom.set_xlabel("Time [minutes]", fontsize=12)
    ax_bottom.set_ylabel(r"Residual Error [$\mu$°C]", fontsize=11)
    ax_bottom.grid(True, linestyle="--", alpha=0.6)
    ax_bottom.legend(loc="lower right", fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plot_path = output_dir_plots / "stage1_open_loop_validation.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[Plot] Saved engineering verification plot to: {plot_path}")
    print("=" * 70)


if __name__ == "__main__":
    run_open_loop_demonstration()
