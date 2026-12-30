# Fuzzy Dynamic Simulation of a Distillation Valve Tray

**PROCESS MODELING · DISTILLATION**  
[Research portfolio](https://github.com/AmirHajibeygi) · [All projects](https://github.com/AmirHajibeygi?tab=repositories)

---

<div align="center">

<img src="figures/valve_tray_animation.gif" alt="Conceptual animation of flow across a valve tray; it is not simulation output." width="680">

<sub>Conceptual animation of flow across a valve tray; it is not simulation output.</sub>

</div>

## Project at a glance

| | |
| --- | --- |
| **Problem** | How can the dynamic hydraulic and physical-property behavior of a valve tray be represented? |
| **Method** | Cascade fuzzy inference systems across representative tray positions and aggregate their outputs. |
| **Result and scope** | The supplied example plots show modeled transient responses; they are not experimental validation. |

**Contents:** [Animated valve-tray schematic](#animated-valve-tray-schematic) · [Model overview](#model-overview) · [Example results](#example-results) · [Repository contents](#repository-contents) · [Requirements](#requirements) · [Configuration and interpretation](#configuration-and-interpretation) · [Project contributors](#project-contributors) · [Verification](#verification)

**Related projects:** [distillation optimization and control](https://github.com/AmirHajibeygi/Cuckoo-Optimization-Neural-Distillation-Control)

---

> **Python setup:** Install the project dependencies with `python -m pip install -r requirements.txt`. Versions are unpinned; see the setup and limitations below for external software and configuration.

This project implements a rule-based dynamic simulator for one valve tray in a distillation column. It uses a cascade of eleven coupled fuzzy inference systems to model selected hydraulic, thermal, and physical-property behaviors. The supplied Python program simulates three representative tray-slope positions and forms a weighted aggregate of their outputs.

## Animated valve-tray schematic

![Animated schematic of vapor and liquid flow on a valve tray](figures/valve_tray_animation.gif)

Vapor rises through the valve caps and contacts liquid flowing across the tray; liquid enters and leaves through the downcomers. This animation is a **conceptual illustration** from the project presentation, not a live visualization or a quantitative output of the Python simulation.

## Model overview

The fuzzy subsystems cover:

1. Total pressure drop.
2. Vapor velocity and Reynolds number.
3. Weeping and entrainment.
4. Downcomer backup.
5. Flooding.
6. Froth performance, including aeration, efficiency, stability, foaming, and ripple indicators.
7. Liquid inflow, outflow, and reflux dynamics.
8. Thermal dynamics.
9. Physical-property updates.
10. Liquid holdup.
11. Pressure dynamics.

The implementation uses current and previous state variables, fuzzy membership functions and rules, and a reflux-history buffer. Its default script configures 100 time steps and a step size of one; plots label time in arbitrary units. The three slope categories—upslope, center, and downslope—are combined with weights of 0.30, 0.40, and 0.30, respectively.

## Example results

These plots were extracted from the supplied project report. They illustrate the simulated responses for the scenarios shown in that report; they should not be treated as independently reproduced results or experimental validation.

### Aggregated liquid height

![Aggregated tray liquid height against time](figures/report-000.png)

The plotted aggregate liquid height rises during the initial transient and approaches a nearly steady value in the displayed run.

### Physical properties

![Aggregated physical-property responses](figures/report-003.png)

Illustrative trajectories for vapor density, liquid viscosity, surface tension, and vapor viscosity. Some variables show transient oscillations or sustained variations in the displayed results.

### Hydraulic behavior

![Aggregated hydraulic and froth indicators](figures/report-007.png)

The example displays the simulated flooding, downcomer-backup, foaming, and ripple indicators. These are outputs of the fuzzy model and depend on its rules, inputs, and scaling.

Additional plots are available in the [figure guide](figures/README.md).

## Repository contents

| Path | Description |
| --- | --- |
| `Fuzzy_01.py` | Original Python simulation, fuzzy rule bases, default parameters, aggregation, and plotting. |
| `figures/` | Result plots extracted from the supplied project report. |
| `figures/README.md` | Figure index with source PDF page numbers. |

## Requirements

The source imports Python libraries NumPy, pandas, Matplotlib, and scikit-fuzzy. A suitable environment can be prepared with:

```bash
python -m pip install numpy pandas matplotlib scikit-fuzzy
```

Run the script from the repository directory:

```bash
python Fuzzy_01.py
```

The script executes the simulation when run and displays a sequence of Matplotlib plots. A graphical plotting backend may be needed. Version compatibility and execution time have not been independently verified here.

## Configuration and interpretation

- Default parameters are defined in the `baseline_params` dictionary near the end of `Fuzzy_01.py`; fuzzy universes, memberships, and rules are defined earlier in the file.
- The script records and aggregates simulated variables in a pandas DataFrame named `df_agg` and displays plots; it does not explicitly export that DataFrame to a file.
- The source header mentions a reflux disturbance at step 50, but the inspected simulation loop does not contain an explicit step-50 assignment. Confirm or implement the intended disturbance before using the script for that scenario.
- The figures include results and sensitivity cases from the report. Their exact input settings should be checked against the report before attributing them to the default run.
- This is a fuzzy rule-based simulator. Predictions depend on membership functions, expert rules, initial conditions, and parameter ranges; the plots alone do not establish quantitative agreement with an industrial tray.

## Project contributors

Amir Hajibeygi and Mobin Vandalvand, Sharif University of Technology. Course instructor: Ramin Bozorgmehry Boozarjomehry.

## Verification

The supplied Python code is included without modifications and passed a syntax check. The simulation was not run during repository preparation because scikit-fuzzy was not installed in the available environment; the plots have not been independently regenerated.
