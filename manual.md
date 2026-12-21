# Live Demo Manual — Water Bath Temperature Control System

This simulation suite models an insulated 1 L laboratory water bath ($UA = 2.5\text{ W/K}$) heated by a **250 W** electric element ($T_{\text{eq}} = 125\text{ °C}$) and compares two closed-loop controllers—ON/OFF hysteresis and discrete PID—across the full **30–90 °C** operating specification at **1 °C** resolution. Every run validates physics against exact analytical equations, computes step-response and energy metrics, and exports publication-ready plots and CSV data for live demonstration.

---

## 1. Setup

Requires **Python 3.14+** and [uv](https://docs.astral.sh/uv/).

```bash
# Install locked dependencies into .venv
uv sync

# Verify everything works before the demo (runs all stages + 72 automated tests)
uv run main.py --all
```

---

## 2. Running Individual Stages

| Command | What It Demonstrates | Key Takeaway |
| :--- | :--- | :--- |
| `uv run main.py --stage 1` | **Open-loop thermal validation.** Heats the bath at 250 W ($T_{\text{eq}} = 125\text{ °C}$) and cools passively at 0 W, comparing the numerical ODE solver against the exact analytical curve. | Proves the thermal physics simulator is accurate to ~$10^{-7}$ °C before adding any controller. |
| `uv run main.py --stage 4` | **ON/OFF hysteresis (bang-bang) control.** Sweeps deadband widths (`0.5 °C`, `2.0 °C`, `5.0 °C`) tracking 60 °C. | Shows the unavoidable trade-off: tighter deadbands reduce temperature ripple but cause heavy relay wear (84 vs 9 switches over 40 min). |
| `uv run main.py --stage 5` | **Discrete PID & anti-windup.** Compares PID with conditional-integration anti-windup ON vs OFF during warm-up saturation. | Demonstrates smooth steady-state power regulation (87.5 W, no relay chatter) and how anti-windup eliminates large overshoot (0.72 °C vs 17.25 °C). |
| `uv run main.py --stage 6` | **Systematic PID tuning.** Derives plant FOPDT parameters ($K = 100\text{ °C/unit\_u}$, $\tau = 1673.6\text{ s}$) and benchmarks IMC-PI, IMC-PID, and Ziegler-Nichols rules. | Shows how **IMC-PID ($\lambda=60$ s)** achieves fast settling (804 s) with near-zero overshoot (0.01 °C). |
| `uv run main.py --stage 7` | **Head-to-head comparison & disturbances.** Benchmarks ON/OFF vs IMC-PID across 13 scenarios: 30–90 °C setpoint sweep, cold/warm starts, ambient drops, cold load pulses, and plant uncertainty. | Proves IMC-PID covers the full 30–90 °C spec with a 250 W heater, recovers cleanly from disturbances, and eliminates relay wear at slightly lower energy use. |
| `uv run main.py --test` | **Automated test suite.** Runs all 72 pytest checks covering physics, actuator bounds, controllers, tuning, and benchmarks. | Confirms code and physics invariants pass cleanly. |

---

## 3. Setting a Custom Target Temperature (`--setpoint`)

To target any temperature in the **30–90 °C** range during a live demo without editing source files, pass `--setpoint <temp>` with any closed-loop stage (`4`, `5`, `6`, or `7`):

```bash
# Example: demonstrate PID anti-windup at 75 °C
uv run main.py --stage 5 --setpoint 75

# Example: compare ON/OFF vs IMC-PID at 85 °C
uv run main.py --stage 7 --setpoint 85
```

- **Valid range:** `30.0` to `90.0` °C (values outside this range are rejected by the CLI).
- **Default:** `60.0` °C when `--setpoint` is omitted.
- **Note:** Running with a custom `--setpoint` overwrites that stage's plot and CSV files. Re-run `uv run main.py --all` afterward to restore the default 60 °C report artifacts.

---

## 4. Where Outputs Land

All figures and data tables are written automatically under `reports/`:

| Stage | Generated Plot (`reports/plots/`) | Generated Data (`reports/data/`) |
| :--- | :--- | :--- |
| **Stage 1** | `stage1_open_loop_validation.png` | `stage1_open_loop_results.csv` |
| **Stage 4** | `stage4_on_off_control.png` | `stage4_on_off_summary.csv`, `stage4_on_off_trajectory.csv` |
| **Stage 5** | `stage5_pid_control.png` | `stage5_pid_trajectory.csv` |
| **Stage 6** | `stage6_pid_tuning_comparison.png` | `stage6_pid_tuning_metrics.csv` |
| **Stage 7** | `stage7_baseline_and_setpoints.png`<br>`stage7_disturbances.png`<br>`stage7_parameter_sensitivity.png` | `stage7_controller_comparison.csv` |

---

## 5. Suggested Live Presentation Order

1. **Stage 1 (`--stage 1` → `stage1_open_loop_validation.png`):**
   Open by showing that the simulated heating (250 W toward 125 °C equilibrium) and passive cooling curves overlap the exact analytical solution with sub-micro-degree residual error. This establishes trust in the thermal plant model before introducing control logic.
2. **Stage 4 vs Stage 5 (`--stage 4` & `--stage 5` → `stage4_on_off_control.png`, `stage5_pid_control.png`):**
   Show ON/OFF control first—point out the constant temperature cycling and relay switching trade-off. Then pull up Stage 5 to show how PID holds the bath flat at 60 °C with smooth power modulation (87.5 W), and highlight why anti-windup prevents the ~17 °C overshoot spike.
3. **Stage 6 (`--stage 6` → `stage6_pid_tuning_comparison.png`):**
   Briefly show how gains were derived systematically from plant physics rather than trial-and-error, explaining why IMC-PID ($\lambda = 60$ s) was chosen over Ziegler-Nichols for near-zero overshoot.
4. **Stage 7 (`--stage 7` → `stage7_baseline_and_setpoints.png`, `stage7_disturbances.png`):**
   Close with the head-to-head results: point to the **30, 45, 60, 75, 90 °C** setpoint sweep proving full-range compliance on the 250 W heater, then show the disturbance plot where IMC-PID recovers from both a 10 °C ambient drop (87.5 W → 112.5 W) and a -250 W cold-load pulse. Optionally run `uv run main.py --stage 5 --setpoint 80` live to show instant re-targeting.

---

For the governing differential equations, FOPDT/IMC math, software architecture, and hardware porting notes, see [README.md](README.md).
