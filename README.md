# School Epidemic Spread

A discrete-time SEIR agent-based model of infection spread in a small school setting
implemented using Python and Mesa. Includes an interactive visualization and scripts
for running experiments.

## Requirements

- python -m venv venv
- venv\Scripts\activate
- pip install -r requirements.txt

## Project Structure

- agent.py # PersonAgent with SEIR
- model.py # SchoolModel, classroom layout, mixing logic
- intervention.py # Mask and distancing interventions
- viz.py # Solara/Mesa interactive run
- demo.py # Experiments and scenario runner
- requirements.txt # Dependencies

## Running the Visualization

- solara run viz.py

This launches a browser-based UI allowing parameter adjustment and live simulation.

## Running Experriments

- python experiments.py

Outputs scenario results and saves comparison plots.

## Model Overview

- Discrete-time SEIR process (S -> E -> I -> R)
- Spatial grid for within-classroom contacts
- Optional cross-classroom mixing
- Optional interventions that modify transmission rate
