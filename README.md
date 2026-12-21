# Water Bath Temperature Control System

[![Python 3.14+](https://img.shields.io/badge/python-3.14%2B-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/uv-managed-de5fe9.svg)](https://docs.astral.sh/uv/)
[![Tests](https://img.shields.io/badge/pytest-72%20passing-brightgreen.svg)](#quick-start)

A Python simulation and control framework for a temperature-regulated laboratory water bath. It models the lumped-capacitance thermal plant, actuator dynamics, ON/OFF hysteresis and discrete PID controllers, systematic FOPDT/IMC/Ziegler-Nichols tuning, and head-to-head disturbance benchmarks—validated against exact analytical solutions and structured for porting to an embedded microcontroller.

---

## Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Physical Model](#physical-model)
- [Control Strategies](#control-strategies)
- [Results & Benchmarks](#results--benchmarks)
- [Limitations & Hardware Deployment](#limitations--hardware-deployment)

---

## Overview

| Specification               | Details                                                   |
| :-------------------------- | :-------------------------------------------------------- |
| **Application**             | Temperature-controlled laboratory water bath              |
| **Simulation Range**        | 30–90 °C (1 °C control resolution)                        |
| **Target Hardware Range**   | 30–60 °C (embedded prototype)                             |
| **Tech Stack**              | Python 3.14, NumPy, SciPy, Matplotlib, Pandas, Pytest, uv |
| **Verification**            | 72 / 72 pytest checks passing                             |

### Key Capabilities

- **First-Principles Thermal Modelling:** Models thermal energy storage and environmental heat loss in SI units, with configurable mass, specific heat, heat-loss coefficient ($UA$), and ambient temperature.
- **Decoupled Actuator Model:** Separates heater power limits, saturation, relay switching, and time-proportioned PWM from the water thermal dynamics.
- **Closed-Loop Control:** Implements both ON/OFF hysteresis (bang-bang) control and a discrete PID controller featuring output clamping, conditional-integration anti-windup, derivative-on-measurement, and low-pass derivative filtering.
- **Systematic Tuning:** Analytical First-Order Plus Dead Time (FOPDT) identification paired with Internal Model Control (IMC / Skogestad SIMC) and classical Ziegler-Nichols open-loop tuning rules.
- **Automated Benchmarking:** Evaluates rise time, settling time, overshoot, steady-state error (SSE), IAE, ISE, switching count, and energy consumption across ambient drops, thermal load disturbances, and parameter uncertainties.

---

## Quick Start

Requires **Python 3.14+** and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Create the virtual environment and install locked dependencies
uv sync

# 2. Run all simulation stages and the full test suite
uv run main.py --all

# 3. Run the test suite only
uv run main.py --test
```

### Running Individual Simulations

```bash
uv run main.py --stage 1               # Open-loop analytical validation
uv run main.py --stage 4               # ON/OFF hysteresis control
uv run main.py --stage 5               # Discrete PID and anti-windup
uv run main.py --stage 6               # FOPDT, IMC, and Ziegler-Nichols tuning
uv run main.py --stage 7               # Controller comparison and disturbances
uv run main.py --stage 5 --setpoint 75 # Override target setpoint (30–90 °C)
```

Standalone scripts in `scripts/` can also be executed directly:

```bash
uv run python scripts/compare_controllers.py
```

---

## Architecture

```text
ASI/
├── main.py                       # Unified CLI entry point
├── pyproject.toml                # Project metadata and dependencies
├── uv.lock                       # Locked dependency graph
├── src/
│   └── water_bath/
│       ├── config.py             # Physical constants and frozen parameter dataclasses
│       ├── thermal_model.py      # Lumped-capacitance ODE and analytical solution
│       ├── heater.py             # Actuator limits, saturation, relay/PWM switching
│       ├── simulation.py         # Sampled closed-loop runner (zero-order hold)
│       ├── metrics.py            # Rise time, settling time, overshoot, SSE, IAE, ISE
│       ├── tuning.py             # FOPDT identification, IMC/SIMC, Ziegler-Nichols
│       ├── comparison.py         # Head-to-head benchmark and effort metrics
│       └── controllers/
│           ├── on_off.py         # Hysteresis bang-bang controller
│           └── pid.py            # Discrete PID with anti-windup & derivative filter
├── tests/                        # 72 pytest checks (one suite per module)
├── scripts/                      # Standalone simulation and plotting scripts
└── reports/
    ├── plots/                    # Generated figures
    └── data/                     # CSV result tables
```

### Data Flow & Closed-Loop Execution

```text
config.py  ─┐
            ├─> simulation.py ─> metrics.py ─> comparison.py
heater.py  ─┘        │
                     └─> controllers/on_off.py
                         controllers/pid.py
```

`simulation.py` mirrors a microcontroller's zero-order hold loop while integrating the continuous-time plant:

1. Sample the bath temperature $T(t_k)$.
2. Evaluate the controller (`update(measured_temperature) -> float`) for a normalized command $u_k \in [0, 1]$.
3. Map $u_k$ through `Heater.compute_power` with saturation to $[0, P_{\max}]$.
4. Hold heater power constant over $[t_k, t_k + T_s]$ and integrate the ODE using SciPy's `solve_ivp` (RK45, `rtol=1e-6`, `atol=1e-9`).

### Design Decisions

- **Separation of Concerns:** Plant physics, actuator behavior, and control algorithms live in independent modules so hardware models can be swapped without touching the thermal ODE.
- **Structural `Controller` Protocol:** Controllers only implement `update(measured_temperature) -> float`, keeping `on_off.py` and `pid.py` decoupled from the simulation runner with no inheritance required.
- **Immutable Configuration:** Frozen dataclasses prevent physical or tuning parameters from being mutated mid-run.

---

## Physical Model

### Lumped Capacitance Formulation

The water bath is modelled using the first-order lumped capacitance method:

$$
m c_p \frac{dT}{dt} = P_{\text{heater}}(t) - UA \left( T(t) - T_{\text{ambient}} \right)
$$

This treats the liquid volume as spatially uniform at any instant, reducing the transient conduction PDE ($\rho c_p \frac{\partial T}{\partial t} = k \nabla^2 T$) to an ODE. The approximation holds when internal mixing is much faster than heat loss to the environment, quantified by the Biot number:

$$
\text{Bi} = \frac{h L_c}{k} < 0.1
$$

where $h$ is the convective coefficient, $L_c = V / A_{\text{surface}}$ is the characteristic length, and $k$ is thermal conductivity.

### Parameters & Units

| Parameter             | Symbol                  | SI Unit | Baseline    | Significance                                      |
| :-------------------- | :---------------------- | :------ | :---------- | :------------------------------------------------ |
| Water mass            | $m$                     | kg      | 1.0–2.0     | Thermal inertia ($m = \rho V$)                    |
| Specific heat         | $c_p$                   | J/(kg·K)| 4184        | Energy required to raise 1 kg by 1 K              |
| Thermal capacitance   | $C_{\text{th}} = m c_p$ | J/K     | 4184 (1 kg) | Total energy storage capacity                     |
| Heat loss coefficient | $UA$                    | W/K     | 2.5 (nominal) | Combined conductive, convective, radiative loss   |
| Thermal resistance    | $R_{\text{th}} = 1/UA$  | K/W     | $1/UA$      | Opposition to heat flow                           |
| Time constant         | $\tau = m c_p / UA$     | s       | 500–2000    | Response speed to a power step                    |
| Ambient temperature   | $T_{\text{ambient}}$    | °C      | 20–25       | Environmental boundary condition                  |
| Heater power          | $P_{\text{heater}}$     | W       | 250 (nominal) | Rate of thermal energy input                      |

### Analytical Equilibrium & Transient Solution

Rearranging into standard first-order dynamic form:

$$
\frac{dT}{dt} + \frac{1}{\tau} T(t) = \frac{1}{\tau} \left( T_{\text{ambient}} + \frac{P_{\text{heater}}}{UA} \right)
$$

At steady-state equilibrium ($\frac{dT}{dt} = 0$):

$$
T_{\text{equilibrium}} = T_{\text{ambient}} + \frac{P_{\text{heater}}}{UA}
$$

For a constant power input with initial temperature $T(0) = T_0$, the exact analytical solution is:

$$
T(t) = T_{\text{equilibrium}} + \left( T_0 - T_{\text{equilibrium}} \right) e^{-t/\tau}
$$

### Modeling Assumptions

1. Uniform liquid temperature (physically requires stirring or circulation).
2. Container wall and heating element jacket thermal mass are neglected.
3. Non-linear evaporative cooling above 60 °C is omitted from the linear $UA$ term.
4. Density, specific heat, and $UA$ remain constant across the operating range.
5. Heater power is delivered instantaneously without coil thermal lag.

---

## Control Strategies

- **ON/OFF Hysteresis:** Energizes the heater when $T \le T_{\text{sp}} - H/2$ and de-energizes when $T \ge T_{\text{sp}} + H/2$. Requires no tuning, but introduces a steady-state limit cycle whose amplitude and relay switching frequency trade off directly with deadband width $H$.
- **Discrete PID:** Implemented with backward Euler integration, conditional-integration anti-windup to prevent overshoot during warm-up saturation, derivative-on-measurement to eliminate setpoint kick, and a first-order low-pass derivative filter ($\tau_f = 5\text{ s}$) to reject sensor noise.
- **Systematic Tuning (`tuning.py`):** Analytically extracts FOPDT parameters ($K = P_{\max}/UA$, $\tau = m c_p / UA$) and computes gains via Internal Model Control with the Skogestad SIMC integral cap $T_i = \min(\tau, 4(\lambda + \theta))$, alongside classical Ziegler-Nichols open-loop rules.

---

## Results & Benchmarks

### Analytical Model Verification

Numerical RK45 integration matches the exact closed-form thermal solution to within floating-point tolerances:

| Test Case                                 | Max Numerical Error        | Mean Absolute Error        |
| :---------------------------------------- | :------------------------- | :------------------------- |
| **Heating** (250 W, 25 → 108.35 °C, 3000 s) | $1.39 \times 10^{-7}$ °C   | $6.18 \times 10^{-8}$ °C   |
| **Cooling** (0 W, 80 → 34.16 °C, 3000 s)    | $1.95 \times 10^{-7}$ °C   | $4.76 \times 10^{-8}$ °C   |

![Open-loop analytical validation](reports/plots/stage1_open_loop_validation.png)

> Data: [stage1_open_loop_results.csv](reports/data/stage1_open_loop_results.csv)

---

### ON/OFF Hysteresis Trade-Off

Tightening the deadband reduces temperature ripple at the expense of significantly higher relay switching frequency (40 min / 2400 s run at 250 W, $UA = 2.5\text{ W/K}$):

| Hysteresis ($H$) | Time to Setpoint | Total Switches | Peak-to-Peak Ripple |
| :--------------- | :--------------- | :------------- | :------------------ |
| 0.5 °C           | 721 s            | 84             | 0.55 °C             |
| 2.0 °C           | 721 s            | 23             | 2.04 °C             |
| 5.0 °C           | 721 s            | 9              | 5.05 °C             |

![ON/OFF hysteresis control](reports/plots/stage4_on_off_control.png)

> Data: [stage4_on_off_summary.csv](reports/data/stage4_on_off_summary.csv)

---

### PID Anti-Windup Protection

During initial warm-up, the heater saturates at 100% duty cycle (250 W). Without anti-windup, the integrator accumulates error and drives a **77.25 °C** peak (**17.25 °C** overshoot) for a 60 °C setpoint. Enabling conditional integration keeps the peak at **60.72 °C** (**0.72 °C** overshoot).

![PID anti-windup comparison](reports/plots/stage5_pid_control.png)

> Data: [stage5_pid_trajectory.csv](reports/data/stage5_pid_trajectory.csv)

---

### PID Tuning Comparison (60 °C Setpoint)

| Strategy                               | $K_p$  | $K_i$    | $K_d$  | Rise Time | Settling Time | Overshoot | IAE     |
| :------------------------------------- | :----: | :------: | :----: | :-------: | :-----------: | :-------: | :-----: |
| IMC-PI Conservative ($\lambda=250$ s)  | 0.0668 | 0.000067 | 0.000  | 792 s     | 1677 s        | 0.00 °C   | 14329.4 |
| IMC-PI Balanced ($\lambda=120$ s)      | 0.1389 | 0.000288 | 0.000  | 606 s     | 997 s         | 0.00 °C   | 12308.7 |
| **IMC-PID Fast ($\lambda=60$ s)**      | 0.2682 | 0.001073 | 0.669  | 574 s     | 804 s         | 0.01 °C   | 11869.0 |
| Ziegler-Nichols ($\theta=10$ s)        | 2.0083 | 0.100416 | 10.042 | 574 s     | 709 s         | 0.10 °C   | 11719.4 |

Ziegler-Nichols achieves the fastest rise time but introduces aggressive control effort and higher overshoot. **IMC-PID ($\lambda = 60\text{ s}$)** provides the best balance of speed, smoothness, and near-zero overshoot.

![PID tuning strategies comparison](reports/plots/stage6_pid_tuning_comparison.png)

> Data: [stage6_pid_tuning_metrics.csv](reports/data/stage6_pid_tuning_metrics.csv)

---

### Head-to-Head Benchmark & Disturbance Rejection

Comparing **ON/OFF ($H = 2\text{ °C}$)** against **IMC-PID ($\lambda = 60\text{ s}$)** across 13 operating, disturbance, and parameter-mismatch scenarios (including a full 30–90 °C setpoint sweep):

| Scenario                               | ON/OFF ($H = 2\text{ °C}$)                                             | IMC-PID ($\lambda = 60\text{ s}$)                                         | Key Takeaway                                                         |
| :------------------------------------- | :--------------------------------------------------------------------- | :------------------------------------------------------------------------ | :------------------------------------------------------------------- |
| **Baseline (60 °C)**                   | Never settles, 1.02 °C overshoot, 0.5485 °C SSE, 15 switches, 277.6 kJ | Settling 804 s, 0.01 °C overshoot, 0.0012 °C SSE, 0 switches, 274.2 kJ    | PID eliminates limit-cycle ripple and relay wear at slightly lower energy |
| **Setpoint Sweep (30–90 °C)**          | 5–23 switches, 1.01–1.04 °C overshoot, 0.45–0.52 °C SSE                | Settling 119–1910 s, ≤ 0.41 °C overshoot, ≤ 0.0086 °C SSE                 | 250 W @ $UA = 2.5\text{ W/K}$ ($T_{\text{eq}} = 125\text{ °C}$) covers full 30–90 °C band |
| **Ambient Drop (25 → 15 °C @ 15 min)** | Never settles, 24 switches, 368.2 kJ, 0.4893 °C SSE                    | Recovers, settling 804 s, 0.0002 °C SSE, 364.0 kJ                         | Integral action raises steady power from 87.5 W to 112.5 W cleanly   |
| **Cold Load (-250 W @ 15–17 min)**     | Never settles, 21 switches, 352.6 kJ, 0.4972 °C SSE                    | Recovers, settling 1112 s, 0.45 °C OS, 0.0023 °C SSE, 356.1 kJ            | PID rejects transient thermal loads and returns smoothly to 60 °C    |
| **Heater Rating (300 W & 800 W)**      | 27 & 29 switches, 1.03–1.04 °C overshoot                               | Settling 650 s & 222 s, 0.00 °C overshoot, 0.0000 °C SSE                  | Nominal 250 W gains remain stable across higher actuator ratings     |
| **Heat Loss ($UA$ 2.0 & 10.0 W/K)**    | 2.0 W/K: 13 switches, 0.4878 °C SSE; 10.0 W/K: capped at 50 °C         | 2.0 W/K: settling 754 s, 0.07 °C OS, 0.0020 °C SSE; 10.0 W/K: capped at 50 °C | Tracks cleanly up to $T_{\text{eq}} = T_{\text{amb}} + 250/UA$       |

![Baseline and setpoint tracking](reports/plots/stage7_baseline_and_setpoints.png)

![Disturbance rejection](reports/plots/stage7_disturbances.png)

![Parameter sensitivity](reports/plots/stage7_parameter_sensitivity.png)

> Data: [stage7_controller_comparison.csv](reports/data/stage7_controller_comparison.csv)

---

## Limitations & Hardware Deployment

### Physical Limitations

1. **Spatial Uniformity:** The lumped model assumes $\text{Bi} < 0.1$; physical hardware requires stirring or circulation to prevent vertical thermal stratification.
2. **Evaporative Loss:** Above 60 °C, open-surface evaporation introduces non-linear heat loss not captured by constant $UA$. Using a lid mitigates this physically.
3. **Actuator & Sensor Lag:** Heating element thermal inertia and sensor sheath lag are approximated as a lumped dead time during tuning rather than a second-order node.
4. **Unipolar Actuation:** Resistive heaters cannot actively cool, so downward setpoint steps rely on passive cooling to ambient.

### Assumed vs. Empirical Hardware Parameters

| Parameter              | Simulation Value | Classification             | Hardware Characterization                             |
| :--------------------- | :--------------- | :------------------------- | :---------------------------------------------------- |
| Specific heat of water | 4184 J/(kg·K)    | Standard constant          | Literature value for 20–90 °C                         |
| Water mass             | 1.0 kg           | Nominal design choice      | Mass difference between full and empty vessel         |
| Ambient temperature    | 25.0 °C          | Environmental              | Calibrated thermometer reading prior to heating       |
| Maximum heater power   | 250.0 W          | Nominal rating             | Measured RMS voltage and current                      |
| Heat loss coefficient  | 2.5 W/K          | Assumed estimate           | Fit passive cooling curve, then $UA = m c_p / \tau$   |
| Effective dead time    | 0.5–5.0 s        | Assumed (sampling + lag)   | Open-loop step bump test (tangent intersection)       |

### Embedded Porting Checklist

1. **System Identification:** Run a passive cooling test on the physical vessel to extract $\tau$, compute $UA = m c_p / \tau$, and generate tuned gains via `identify_fopdt_from_parameters` and `tune_imc_pid`.
2. **Firmware Translation:** Port `PIDController.update` to C or MicroPython at a fixed 1.0 s sample period, driving a solid-state relay (SSR) with time-proportioned PWM as modelled in `Heater.pwm_power`.
3. **Hardware Safety:** Add an independent hardware thermal fuse and sensor open/short-circuit fault detection before energizing the relay.
