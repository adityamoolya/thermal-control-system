# Water Bath Temperature Control System

**College Engineering Project — Part A: Mathematical Modelling, Simulation, and Control**

This repository contains the Python-based engineering simulation and closed-loop control system for a temperature-regulated water bath. It serves as the theoretical and numerical foundation (Part A) preceding physical microcontroller implementation (Part B).

---

## 1. Project Overview, Completion Status & Requirements

- **Application**: Temperature-controlled laboratory/industrial water bath.
- **Operating Range (Part A Simulation)**: 30°C to 90°C.
- **Control Resolution**: 1°C.
- **Hardware Prototype Range (Part B Context)**: 30°C to 60°C.
- **Tech Stack**: Python 3.14, NumPy, SciPy (`solve_ivp`), Matplotlib, Pandas, Pytest, managed with `uv`.
- **Current Completion**: **All Stages (0 through 8 of 8) complete (100%)** — open-loop physics, automated validation, heater actuator, ON/OFF hysteresis control, discrete PID control, systematic FOPDT/IMC tuning, head-to-head disturbance/sensitivity benchmarking, and final college project documentation are complete (`70/70` `pytest` checks passing).

### Classified Project Objectives

The engineering objectives for Part A are grouped into four functional areas:

#### A. Physical & Thermal Modelling
1. **Water Heating & Heat Loss**: Model thermal energy storage ($m c_p \frac{dT}{dt}$) and environmental heat dissipation ($UA(T - T_{\text{ambient}})$) using SI units.
2. **Configurable Physical Plant**: Parameterize mass, specific heat, heat-loss coefficient, and ambient temperature cleanly without hardcoding unmeasured constants.

#### B. Actuator & Closed-Loop Control
3. **Heater Actuator Modelling**: Represent realistic heater limits ($0 \le P \le P_{\max}$), saturation, and switching/duty-cycle behaviour separately from the water thermal model.
4. **Feedback Regulation & Setpoints**: Close the temperature feedback loop to track arbitrary user-defined setpoints within the 30°C–90°C range.
5. **ON/OFF Hysteresis Control**: Implement bang-bang control with configurable deadband/hysteresis width to manage relay switching frequency vs temperature ripple.
6. **Discrete-Time PID Control**: Implement and systematically tune a discrete PID controller with output clamping, integral anti-windup, and derivative filtering suitable for microcontroller translation.

#### C. Performance Evaluation & Robustness
7. **Quantitative Metrics**: Measure rise time, settling time, percentage overshoot, steady-state error, IAE, and ISE.
8. **Comparative Benchmarking**: Compare ON/OFF and PID strategies under identical operating conditions.
9. **Disturbance & Sensitivity Testing**: Evaluate controller resilience against ambient temperature shifts, varying initial/setpoint temperatures, heater ratings, heat-loss coefficients, and thermal disturbances.

#### D. Reproducibility & Part B Hardware Basis
10. **Reproducible Engineering Artifacts & Hardware Baseline**: Generate automated `pytest` verification, CSV datasets, and publication-ready plots while clearly distinguishing assumed simulation parameters from experimentally measured parameters for Part B microcontroller validation.

---

## 2. Engineering Concepts & Physical Principles

### The Lumped-Capacitance Assumption
We model the water bath using the first-order **lumped-capacitance method**:

$$m \cdot c_p \frac{dT}{dt} = P_{\text{heater}}(t) - UA (T(t) - T_{\text{ambient}})$$

#### 1. Why "Lumped Capacitance"?
In classical heat transfer, thermal conduction within a body and convection at its boundaries occur simultaneously. A distributed model would require solving the partial differential equation (PDE) for transient conduction:
$$\rho c_p \frac{\partial T}{\partial t} = k \nabla^2 T$$

The **lumped-capacitance approximation** simplifies this by treating the entire liquid volume as having a **spatially uniform temperature** $T(t)$ at any instant in time, reducing the system to an ordinary differential equation (ODE).

*Physical Validity and Justification*:
- This assumption is valid if internal thermal conduction/mixing is orders of magnitude faster than heat loss to the ambient environment. This is governed by the dimensionless **Biot number**:
  $$\text{Bi} = \frac{h L_c}{k} < 0.1$$
  Where $h$ is the convective heat transfer coefficient, $L_c = \frac{V}{A_{\text{surface}}}$ is the characteristic length, and $k$ is thermal conductivity.
- In stagnant water, natural convection alone can create vertical temperature stratification (warmer water rising to the top). In a practical physical water bath, **continuous mechanical stirring or water circulation** is employed to enforce spatial uniformity, ensuring the lumped-capacitance model closely mirrors reality.

---

### Physical Meaning of System Parameters

All calculations are maintained strictly in **SI units**:

| Parameter | Symbol | SI Unit | Typical Baseline | Physical Significance |
| :--- | :--- | :--- | :--- | :--- |
| **Water Mass** | $m$ | $\text{kg}$ | $1.0\text{ to }2.0\text{ kg}$ | Fluid mass governing thermal inertia ($m = \rho \cdot V$). |
| **Specific Heat Capacity** | $c_p$ | $\text{J}/(\text{kg}\cdot\text{K})$ | $\approx 4184\text{ J}/(\text{kg}\cdot\text{K})$ | Energy required to raise $1\text{ kg}$ of water by $1\text{ K}$. |
| **Thermal Capacitance** | $C_{\text{th}} = m c_p$ | $\text{J}/\text{K}$ | $4184\text{ J}/\text{K}$ (at $1\text{ kg}$) | Overall capacity of the liquid body to store thermal energy. |
| **Overall Heat Loss Coefficient** | $UA$ | $\text{W}/\text{K}$ | $2.0\text{ to }10.0\text{ W}/\text{K}$ | Lumped rate of conductive, convective, and radiative heat loss per Kelvin difference to ambient. |
| **Thermal Resistance** | $R_{\text{th}} = \frac{1}{UA}$| $\text{K}/\text{W}$ | Inverse of $UA$ | Resistance opposing heat flow from the bath to the surroundings. |
| **Thermal Time Constant** | $\tau = R_{\text{th}} C_{\text{th}} = \frac{m c_p}{UA}$ | $\text{s}$ | $500\text{ to }2000\text{ s}$ | Characteristic time for the system to respond to a step change in power. |
| **Ambient Temperature** | $T_{\text{ambient}}$ | $\text{K}$ (or $^\circ\text{C}$) | $20\text{ to }25^\circ\text{C}$ | Boundary temperature of the surrounding air/room. |
| **Heater Power** | $P_{\text{heater}}$ | $\text{W}$ | $300\text{ to }1000\text{ W}$ | Thermal heat input rate delivered into the liquid by the electric element. |

---

### Mathematical Derivation: Equilibrium & Transient Response

Rearranging the governing first-order linear differential equation into standard dynamic form:
$$\frac{dT}{dt} + \frac{UA}{m c_p} T(t) = \frac{UA}{m c_p} T_{\text{ambient}} + \frac{P_{\text{heater}}}{m c_p}$$

Substituting the thermal time constant $\tau = \frac{m c_p}{UA}$:
$$\frac{dT}{dt} + \frac{1}{\tau} T(t) = \frac{1}{\tau} \left( T_{\text{ambient}} + \frac{P_{\text{heater}}}{UA} \right)$$

#### 1. Steady-State Equilibrium Temperature ($T_{\text{equilibrium}}$)
At thermal equilibrium, the temperature ceases to change ($\frac{dT}{dt} = 0$). The rate of electrical heat supplied equals the rate of heat lost to the environment:
$$P_{\text{heater}} = UA (T_{\text{equilibrium}} - T_{\text{ambient}})$$
$$T_{\text{equilibrium}} = T_{\text{ambient}} + \frac{P_{\text{heater}}}{UA}$$

#### 2. Exact Analytical Transient Solution
Using the integrating factor $\mu(t) = e^{t/\tau}$, the closed-form exact solution for constant $P_{\text{heater}}$ and $T_{\text{ambient}}$ with initial temperature $T(0) = T_0$ is:
$$T(t) = T_{\text{equilibrium}} + (T_0 - T_{\text{equilibrium}}) \cdot e^{-t / \tau}$$

**Significance for Verification**:
Because this exact closed-form analytical equation exists for constant inputs, we can benchmark numerical solvers (`scipy.integrate.solve_ivp`) directly against analytical truth to verify integration tolerance and energy conservation before introducing complex non-linear controllers.

---

### Engineering Assumptions & Model Limitations
1. **Lumped Capacitance**: Assumes zero spatial temperature gradients ($\nabla T \approx 0$). Physically requires a circulation pump or stirrer.
2. **Container Thermal Mass**: The thermal mass of the container walls, insulation, and the heating element jacket is neglected in this initial model.
3. **Evaporative Cooling**: At temperatures approaching 60°C–90°C, surface evaporation becomes an increasingly significant non-linear heat loss mechanism ($q_{\text{evap}} = \dot{m}_{\text{evap}} \cdot h_{fg}$). This is initially omitted in the linear $UA$ model and will be evaluated during disturbance analysis.
4. **Constant Thermophysical Properties**: Density ($\rho$), specific heat capacity ($c_p$), and heat transfer coefficient ($UA$) are treated as constant over the operating range.
5. **Actuator Idealisation**: In the initial model, heater power is assumed to be instantaneously delivered without internal thermal lag of the heating coil.

---

## 3. Project Architecture

The codebase follows a modular structure separating physical models, actuator dynamics, controllers, simulation runners, and performance metrics:

```text
ASI/
├── pyproject.toml               # Project metadata & dependencies
├── README.md                    # Project documentation & engineering explanations
├── src/
│   └── water_bath/
│       ├── __init__.py
│       ├── config.py            # Physical constants & system parameters dataclasses
│       ├── thermal_model.py     # Lumped thermal ODE & analytical solutions
│       ├── heater.py            # Actuator saturation, limits & duty-cycle switching
│       ├── simulation.py        # Closed-loop discrete-sampling ODE simulation runner
│       ├── metrics.py           # Performance metrics: rise time, settling time, overshoot, SSE, IAE, ISE
│       ├── tuning.py            # Systematic FOPDT identification, IMC-PI/PID, and Ziegler-Nichols tuning
│       ├── comparison.py        # Head-to-head ON/OFF vs PID benchmark & disturbance helpers
│       └── controllers/
│           ├── __init__.py
│           ├── on_off.py        # Hysteresis-based bang-bang controller
│           └── pid.py           # Discrete PID with anti-windup & derivative filter
├── tests/                       # Automated test suite
│   ├── conftest.py
│   ├── test_thermal_model.py
│   ├── test_heater.py
│   ├── test_on_off_controller.py
│   ├── test_pid_controller.py
│   ├── test_tuning_and_metrics.py
│   └── test_comparison.py
├── scripts/                     # Standalone simulation & demonstration scripts
│   ├── simulate_open_loop.py
│   ├── simulate_on_off_control.py
│   ├── simulate_pid_control.py
│   ├── tune_and_evaluate_pid.py
│   └── compare_controllers.py
└── reports/                     # Simulation results, plots, and CSV tabular data
    ├── plots/
    └── data/
```

---

## 4. Detailed Staged Roadmap & Progress

| Stage | Title | Status | Key Deliverables & Verification |
| :--- | :--- | :--- | :--- |
| **0** | Repository Inspection & Planning | **Completed** | Repo audit, `uv`/Python 3.14 setup, mathematical formulation, architecture plan. |
| **1** | Open-Loop Thermal Modelling | **Completed** | `config.py`, `thermal_model.py` (`solve_ivp` RK45), analytical comparison (max error $2.14 \times 10^{-7\ \circ}\text{C}$), plots & CSV export. |
| **2** | Model Validation & Testing | **Completed** | `tests/test_thermal_model.py` (20/20 `pytest` checks: zero-power cooling, equilibrium, First Law energy balance, multi-solver parity), `main.py` CLI. |
| **3** | Heater Modelling | **Completed** | Separate `heater.py` (`HeaterParameters`, `Heater`): $P_{\max}$ rating, $0 \le u \le 1$ normalization, power saturation, ON/OFF & PWM switching, 15 `pytest` unit tests. |
| **4** | ON/OFF Temperature Controller | **Completed** | `on_off.py` (`OnOffController`), `simulation.py`, `simulate_on_off_control.py`, hysteresis trade-off plots/CSVs, 5 `pytest` tests. |
| **5** | PID Controller | **Completed** | `pid.py` (`PIDParameters`, `PIDController` with conditional anti-windup & low-pass derivative filter), `simulate_pid_control.py`, 11 `pytest` tests. |
| **6** | PID Tuning & Performance Analysis | **Completed** | `metrics.py` (rise time, settling time, overshoot, SSE, IAE, ISE), `tuning.py` (FOPDT identification, IMC-PI/PID, Ziegler-Nichols), 4 strategies compared, 6 `pytest` tests. |
| **7** | Controller Comparison & Disturbances | **Completed** | `comparison.py`, `compare_controllers.py` (11 scenarios: setpoints, initial temps, ambient drop, cold load, $P_{\max}$ & $UA$ sensitivity), 3 plots + CSV, 13 `pytest` tests. |
| **8** | Final Results & Documentation | **Completed** | Complete college report documentation, assumed vs. measured parameter tables, reproduction guide, numerical results, and Part B hardware transition notes. |

### Stage-by-Stage Roadmap Details

- [x] **Stage 0: Repository Inspection and Project Planning**
  - Inspected repository structure, toolchain, Python 3.14 runtime, and Git environment.
  - Documented physical equations, unit conventions, analytical derivations, and system architecture.
- [x] **Stage 1: Open-Loop Thermal Modelling**
  - Implemented `ThermalParameters` and continuous-time thermal ODE using `scipy.integrate.solve_ivp` (RK45).
  - Simulated open-loop heating ($500\text{ W}$) and passive cooling ($0\text{ W}$) trajectories.
  - Verified numerical results against closed-form analytical solutions and exported CSV/plot artifacts.
- [x] **Stage 2: Model Validation and Testing**
  - Implemented 20 `pytest` tests verifying parameter bounds, monotonic cooling/heating, equilibrium invariance, First Law energy conservation ($<0.05\%$ imbalance), and multi-solver equivalence (`RK45`, `Radau`, `BDF`).
  - Built unified CLI entrypoint in `main.py`.
- [x] **Stage 3: Heater Modelling**
  - Implemented separate actuator sub-model (`src/water_bath/heater.py`) with configurable max rated power ($P_{\max}$), minimum/maximum control bounds, power saturation clamping, normalized control-to-Watt mapping, discrete relay `switch()`, and time-proportioned `pwm_power()`.
  - Added 15 unit and integration tests in `tests/test_heater.py`.
- [x] **Stage 4: ON/OFF Temperature Controller**
  - Implemented hysteresis-based bang-bang controller (`src/water_bath/controllers/on_off.py`) and reusable sampled closed-loop runner (`src/water_bath/simulation.py`).
  - Demonstrated setpoint tracking ($60^\circ\text{C}$), relay switching, steady-state oscillations, and hysteresis width trade-offs ($0.5^\circ\text{C}$ vs $2.0^\circ\text{C}$ vs $5.0^\circ\text{C}$) via `scripts/simulate_on_off_control.py`.
  - Added 5 unit and closed-loop tests in `tests/test_on_off_controller.py`.
- [x] **Stage 5: PID Controller**
  - Implemented discrete-time PID controller (`src/water_bath/controllers/pid.py`) with configurable sampling interval $T_s$, gains ($K_p, K_i, K_d$), output saturation, conditional integration anti-windup, and low-pass filtered derivative-on-measurement.
  - Demonstrated anti-windup protection ($0.08^\circ\text{C}$ vs $11.02^\circ\text{C}$ overshoot) via `scripts/simulate_pid_control.py`.
  - Added 11 unit and closed-loop tests in `tests/test_pid_controller.py`.
- [x] **Stage 6: PID Tuning and Performance Analysis** *(Completed)*
  - Implemented quantitative performance evaluator (`src/water_bath/metrics.py`): rise time ($t_r$, 10%→90%), settling time ($t_s$, within 2% band), absolute overshoot, steady-state error, IAE ($\int |e| \, dt$), and ISE ($\int e^2 \, dt$).
  - Built systematic FOPDT-based tuning module (`src/water_bath/tuning.py`): plant identification ($K = P_{\max}/UA$, $\tau = mc_p/UA$, $\theta = T_s/2$), IMC-PI tuning with Skogestad SIMC integral cap, IMC-PID tuning with derivative action, and classical Ziegler-Nichols open-loop rules.
  - Compared 4 tuning strategies in `scripts/tune_and_evaluate_pid.py`: IMC-PI Conservative ($\lambda=250\text{s}$), IMC-PI Balanced ($\lambda=120\text{s}$), IMC-PID Fast ($\lambda=60\text{s}$), and Ziegler-Nichols. ZN achieved fastest rise/settling times; IMC-PID balanced speed with minimal overshoot.
  - Added 6 unit tests covering metrics calculation, FOPDT parameter validity, IMC/ZN gain correctness, and closed-loop tuning outcomes.
- [x] **Stage 7: Controller Comparison and Disturbance Testing** *(Completed)*
  - Implemented reusable head-to-head benchmarking and actuator effort utilities (`src/water_bath/comparison.py`), including relay switch counting and integrated energy consumption ($\text{kJ}$).
  - Executed 11 controlled comparison scenarios in `scripts/compare_controllers.py` across setpoints ($40^\circ\text{C}, 60^\circ\text{C}, 80^\circ\text{C}$), initial temperatures ($15^\circ\text{C}, 25^\circ\text{C}, 45^\circ\text{C}$), ambient step drop ($25^\circ\text{C} \to 15^\circ\text{C}$), thermal load disturbance ($-250\text{ W}$ pulse), heater power ratings ($300\text{ W}, 500\text{ W}, 800\text{ W}$), and $UA$ variations ($2.0, 5.0, 10.0\text{ W/K}$).
  - Exported `reports/data/stage7_controller_comparison.csv` and 3 multi-panel comparison plots; added 13 `pytest` tests in `tests/test_comparison.py` (70/70 total tests passing).
- [x] **Stage 8: Final Results and College Project Documentation** *(Completed)*
  - Consolidated final mathematical model documentation, assumed vs. to-be-measured parameter tables, controller trade-offs, limitations, reproduction commands, and Part B microcontroller readiness notes.
  - Verified full end-to-end execution via `uv run python main.py --all` (`70/70` `pytest` checks passing).


---

## 5. Assumed vs. To-Be-Measured Parameters (Part A vs. Part B)

To maintain engineering rigour between simulation (Part A) and physical hardware prototyping (Part B), all parameters are explicitly classified below:

| Parameter | Symbol | Part A Value | Classification | Part B Hardware Determination Method |
| :--- | :---: | :--- | :--- | :--- |
| **Specific Heat of Water** | $c_p$ | $4184.0\text{ J/(kg}\cdot\text{K)}$ | **Standard Physical Constant** | Literature value for liquid water at $20\text{–}90^\circ\text{C}$. |
| **Water Mass** | $m$ | $1.0\text{ kg}$ | **Nominal Design Choice** | Measure empty vessel mass vs filled mass on calibrated digital scale ($m = m_{\text{full}} - m_{\text{empty}}$). |
| **Ambient Temperature** | $T_{\text{ambient}}$ | $25.0^\circ\text{C}$ | **Measured / Environmental** | Read calibrated room thermometer or bath sensor prior to heating. |
| **Max Heater Power** | $P_{\max}$ | $500.0\text{ W}$ | **Nominal Rated Spec** | Measure AC RMS voltage & current ($P = V_{\text{rms}} I_{\text{rms}}$) across heating element. |
| **Heat-Loss Coefficient** | $UA$ | $5.0\text{ W/K}$ | **Assumed (Estimated)** | Fit passive cooling curve $T(t) = T_{\text{amb}} + (T_0 - T_{\text{amb}})e^{-t/\tau}$ to extract $\tau$, then $UA = m c_p / \tau$. |
| **Effective Dead Time** | $\theta$ | $0.5\text{–}5.0\text{ s}$ | **Assumed (Sampling + Lag)** | Perform open-loop step bump test on hardware and measure tangent-intersection delay on reaction curve. |

---

## 6. Simulation Methodology & Controller Architecture

### Discrete-Continuous Hybrid Loop (`simulation.py`)
Physical microcontroller loops sample at a fixed period $T_s$ (`dt = 1.0 s`) while the thermal plant evolves continuously in time. Our simulation runner mirrors this **Zero-Order Hold (ZOH)** architecture:
1. Sample current bath temperature $T(t_k)$.
2. Evaluate controller (`OnOffController.update` or `PIDController.update`) to obtain normalized command $u_k \in [0, 1]$.
3. Map $u_k$ through `Heater.compute_power(u_k)` with actuator saturation ($[0, P_{\max}]$).
4. Hold heater power constant over $[t_k, t_k + T_s]$ and integrate the continuous ODE via `scipy.integrate.solve_ivp` (`RK45`, `rtol=1e-6`, `atol=1e-9`).

### Controller Strategies Compared
- **ON/OFF Hysteresis (`OnOffController`)**: Turns heater ON when $T \le T_{\text{sp}} - H/2$ and OFF when $T \ge T_{\text{sp}} + H/2$. Simple and requires zero tuning, but inherently produces steady-state limit-cycle oscillations and mechanical relay wear.
- **Discrete PID (`PIDController`)**: Implements backward-Euler integration with **conditional-integration anti-windup**, **derivative-on-measurement** (eliminating setpoint derivative kick), and a **first-order low-pass derivative filter** ($\tau_f = 5\text{ s}$) to reject sensor noise.
- **Systematic Tuning (`tuning.py`)**: Derives FOPDT parameters analytically ($K = P_{\max}/UA = 100\ ^\circ\text{C/u}$, $\tau = m c_p / UA = 836.8\text{ s}$) and applies **Internal Model Control (IMC)** with **Skogestad SIMC** integral cap ($T_i = \min(\tau, 4(\lambda + \theta))$) alongside classical **Ziegler-Nichols** open-loop rules.

---

## 7. Final Numerical Results & Visual Verification

### Stage 1: Open-Loop Analytical Verification
- **500 W Heating ($25^\circ\text{C} \to 122.23^\circ\text{C}$ over $3000\text{ s}$)**: Max numerical error $= 2.14 \times 10^{-7\ \circ}\text{C}$, MAE $= 7.64 \times 10^{-8\ \circ}\text{C}$.
- **0 W Passive Cooling ($80^\circ\text{C} \to 26.53^\circ\text{C}$ over $3000\text{ s}$)**: Max numerical error $= 1.89 \times 10^{-7\ \circ}\text{C}$, MAE $= 4.04 \times 10^{-8\ \circ}\text{C}$.

![Stage 1 Open-Loop Validation](reports/plots/stage1_open_loop_validation.png)

### Stage 4 & Stage 5: Hysteresis Trade-Off & Anti-Windup Protection
- **ON/OFF Hysteresis ($T_{\text{sp}}=60^\circ\text{C}$, $3000\text{ s}$)**:
  - $H = 0.5^\circ\text{C}$: $144$ total switches, steady-state ripple $\Delta = 0.54^\circ\text{C}$.
  - $H = 2.0^\circ\text{C}$: $38$ total switches, steady-state ripple $\Delta = 2.11^\circ\text{C}$.
  - $H = 5.0^\circ\text{C}$: $15$ total switches, steady-state ripple $\Delta = 5.06^\circ\text{C}$.
- **PID Anti-Windup ($T_{\text{sp}}=60^\circ\text{C}$, preliminary gains)**:
  - **Anti-Windup ON**: Peak $60.08^\circ\text{C}$ ($0.08^\circ\text{C}$ overshoot), final error $-0.002^\circ\text{C}$.
  - **Anti-Windup OFF**: Peak $71.02^\circ\text{C}$ ($11.02^\circ\text{C}$ overshoot) due to integrator windup during warm-up saturation.

![Stage 5 PID Anti-Windup Comparison](reports/plots/stage5_pid_control.png)

### Stage 6: Systematic PID Tuning Comparison ($T_{\text{sp}} = 60^\circ\text{C}$, $1800\text{ s}$)

| Strategy | $K_p$ | $K_i$ | $K_d$ | Rise Time $t_r$ | Settling Time $t_s$ | Overshoot | $\|\text{SSE}\|$ | IAE ($^\circ\text{C}\cdot\text{s}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IMC-PI Conservative ($\lambda=250\text{s}$)** | $0.0334$ | $0.000040$ | $0.000$ | $621.0\text{ s}$ | $1461.0\text{ s}$ | $0.00^\circ\text{C}$ | $0.337^\circ\text{C}$ | $9947.0$ |
| **IMC-PI Balanced ($\lambda=120\text{s}$)** | $0.0694$ | $0.000144$ | $0.000$ | $388.0\text{ s}$ | $809.0\text{ s}$ | $0.00^\circ\text{C}$ | $0.038^\circ\text{C}$ | $7115.1$ |
| **IMC-PID Fast ($\lambda=60\text{s}, \theta=5\text{s}$)** | $0.1343$ | $0.000537$ | $0.335$ | $306.0\text{ s}$ | $500.0\text{ s}$ | $0.01^\circ\text{C}$ | $0.000^\circ\text{C}$ | $6163.9$ |
| **Ziegler-Nichols ($\theta=10\text{s}$)** | $1.0042$ | $0.050208$ | $5.021$ | $287.0\text{ s}$ | $357.0\text{ s}$ | $0.20^\circ\text{C}$ | $0.000^\circ\text{C}$ | $5868.2$ |

![Stage 6 PID Tuning Comparison](reports/plots/stage6_pid_tuning_comparison.png)

### Stage 7: Head-to-Head Comparison, Disturbances & Sensitivity

| Scenario | ON/OFF ($H=2^\circ\text{C}$) | IMC-PID ($\lambda=60\text{s}$) | Engineering Interpretation |
| :--- | :--- | :--- | :--- |
| **Baseline ($60^\circ\text{C}$)** | $T_s=\text{N/A}$, $\text{OS}=1.08^\circ\text{C}$, $\text{SSE}=0.5254^\circ\text{C}$, $38\text{ sw}$, $430.0\text{ kJ}$ | $T_s=500.0\text{ s}$, $\text{OS}=0.01^\circ\text{C}$, $\text{SSE}=0.0001^\circ\text{C}$, $0\text{ sw}$, $430.5\text{ kJ}$ | PID eliminates limit-cycle ripple & relay wear at identical energy cost. |
| **Ambient Drop ($25^\circ\text{C}\to 15^\circ\text{C}$ @15m)** | $57\text{ sw}$, $610.8\text{ kJ}$, $\text{SSE}=0.5173^\circ\text{C}$ | Recovers ($T_s=1058.0\text{ s}$), $\text{SSE}=0.0010^\circ\text{C}$, $609.6\text{ kJ}$ | Integral action raises steady power to match higher ambient loss. |
| **Cold Load ($-250\text{ W}$ @15–17m)** | $53\text{ sw}$, $571.2\text{ kJ}$, never settles | Recovers ($T_s=1400.0\text{ s}$), $\text{SSE}=0.0048^\circ\text{C}$, $565.5\text{ kJ}$ | PID restores $60^\circ\text{C}$ smoothly after transient heat loss. |
| **$P_{\max} \in \{300, 800\}\text{ W}$ (Nominal Gains)** | $28\text{–}49\text{ sw}$, $\text{OS}\approx 1.03\text{–}1.10^\circ\text{C}$ | $T_s=879.0\text{ / }297.0\text{ s}$, $\text{OS}\le 0.10^\circ\text{C}$, $\text{SSE}\le 0.0004^\circ\text{C}$ | Nominal IMC-PID remains stable across wide actuator ratings. |
| **$UA \in \{2.0, 10.0\}\text{ W/K}$ (Nominal Gains)** | $21\text{–}46\text{ sw}$, $\text{SSE}\approx 0.52\text{–}0.53^\circ\text{C}$ | $\text{OS}=0.51^\circ\text{C} / 0.00^\circ\text{C}$, $\text{SSE}\le 0.0008^\circ\text{C}$ | Robust against $\pm 2\times$ uncertainty in unmeasured $UA$. |

![Stage 7 Disturbances](reports/plots/stage7_disturbances.png)

---

## 8. Known Limitations & Engineering Trade-Offs

1. **Spatial Uniformity**: Lumped-capacitance assumes $\text{Bi} < 0.1$; physical hardware requires continuous stirring/circulation to avoid vertical thermal stratification.
2. **Neglected Evaporative Loss**: Above $60^\circ\text{C}$, open-surface evaporation adds non-linear heat loss not captured by constant $UA$ (mitigated physically with a bath lid).
3. **Idealized Actuator Lag**: Heating element thermal inertia and sensor sheath lag are approximated as a lumped dead time $\theta$ during PID tuning rather than a second-order thermal node.
4. **No Active Cooling**: Resistive heaters are unipolar ($P \ge 0$); downward setpoint steps rely solely on passive cooling to $T_{\text{ambient}}$.

---

## 9. Reproducing Results & Part B Hardware Transition

### Reproducibility Commands
```bash
# Run every simulation stage (1, 4, 5, 6, 7) and the full pytest suite (70 tests)
uv run python main.py --all

# Or run individual stages:
uv run python main.py --stage 1   # Open-loop validation
uv run python main.py --stage 4   # ON/OFF hysteresis control
uv run python main.py --stage 5   # Discrete PID & anti-windup
uv run python main.py --stage 6   # Systematic FOPDT / IMC / ZN tuning
uv run python main.py --stage 7   # Controller comparison & disturbances
uv run python main.py --test      # Run 70 pytest verification checks
```

### Part B Microcontroller Readiness Checklist
1. **Experimental Calibration**: Run a passive cooling test to measure $\tau$, compute $UA = m c_p / \tau$, and run `identify_fopdt_from_parameters()` + `tune_imc_pid()` with the measured $UA$ and $P_{\max}$.
2. **Firmware Mapping**: Port `PIDController.update()` directly to C/MicroPython at fixed $T_s = 1.0\text{ s}$ and drive a Solid-State Relay (SSR) via low-frequency time-proportioned PWM (`Heater.pwm_power()` semantics, e.g., $1\text{–}2\text{ s}$ window).
3. **Hardware Safety**: Add a physical thermal fuse / over-temperature cutoff above $65^\circ\text{C}$ (for the $30\text{–}60^\circ\text{C}$ prototype) and sensor-fault open-circuit detection before energizing the SSR.
