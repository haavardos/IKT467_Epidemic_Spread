# School Epidemic Spread

A discrete-time SEIR agent-based model of infection spread in a small school setting
implemented using Python and Mesa. Includes an interactive visualization and scripts
for running experiments.

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

In our project Python version: 3.11.9 was used

## Project Structure

```
agent.py         # PersonAgent with SEIR and movement
model.py         # SchoolModel, classroom layout, mixing logic
intervention.py  # Masks, distancing and vaccination interventions
viz.py           # Solara/Mesa interactive visualization
experiments.py   # Experiments and scenario runner
correctness.py   # Validation against real outbreak data
requirements.txt # Dependencies
```

## Running the Visualization

```bash
solara run viz.py
```

This launches a browser-based UI allowing parameter adjustment and live simulation.

## Running Experriments

```bash
python experiments.py
```

Outputs scenario results and saves comparison plots.

## Running Correctness

```bash
python correctness.py
```

## Model Overview

- Discrete-time SEIR process (S -> E -> I -> R)
- Spatial grid for within-classroom contacts
- Optional cross-classroom mixing
- Optional interventions that modify transmission

## Model Parameters

**students_per_class:** Number of students assigned to each classroom.

**num_classes:** How many classrooms the school contains.

**cross_class_mixing_rate:** Probability of random contact between students from different classrooms.

**initial_infected:** Number of students starting in the infectious state at day 0.

**beta:** Base probability of transmission per contact.

**gamma:** Recovery rate, determines the duration of the infectious period.

**incubation_days:** Days an exposed agent stays non-infectious before becoming infectious.

**vaccination_rate:** Fraction of students initially vaccinated when the model starts.

**vaccine_efficacy:** Reduction in infection probability for vaccinated agents.

**infection_radius_cells:** Maximum grid distance at which transmission is possible.

**masks_start_day:** Day the mask intervention begins (0 disables it).

**masks_protection:** Reduction factor applied to transmission probability when masks are active.

**distancing_start_day:** Day distancing begins (0 disables it).

**distancing_reduction:** Reduction in effective transmission under distancing.

**vaccination_campaign_start_day:** Day the dynamic vaccination campaign begins (0 disables it).

**vaccination_daily_coverage:** Fraction of susceptible agents vaccinated per day during the campaign.

**seed:** Random seed ensuring reproducible simulations.
