from mesa.visualization import SolaraViz, SpaceRenderer, make_plot_component
from mesa.visualization.components import AgentPortrayalStyle

from agent import PersonAgent, HealthState
from model import SchoolModel
import matplotlib.patches as patches


STATE_COLORS = {
    "Susceptible": "#1f77b4",
    "Exposed": "#ff7f0e",
    "Infectious": "#ff0000",
    "Recovered": "#2ca02c",
}

# How the agents look in the simualation
def agent_portrayal(agent):
    if not isinstance(agent, PersonAgent):
        return None

    color_map = {
        HealthState.SUSCEPTIBLE: STATE_COLORS["Susceptible"],
        HealthState.EXPOSED: STATE_COLORS["Exposed"],
        HealthState.INFECTIOUS: STATE_COLORS["Infectious"],
        HealthState.RECOVERED: STATE_COLORS["Recovered"],
    }

    color = color_map.get(agent.health, "#808080")

    return AgentPortrayalStyle(
        size=600,
        marker="o",
        alpha=0.9,
        color=color,
        zorder=2,
        edgecolors="black",
        linewidths=1,
    )

# Graphs
def post_process_grid(ax):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    

    fig = ax.get_figure()
    fig.set_size_inches(18, 8)
    fig.patch.set_facecolor("white")

    ax.set_title(
        "School Epidemic Simulation (SEIR Model)",
        fontsize=14,
        fontweight="bold"
    )

    legend_handles = [
        patches.Patch(color=STATE_COLORS["Susceptible"], label="Susceptible"),
        patches.Patch(color=STATE_COLORS["Exposed"], label="Exposed"),
        patches.Patch(color=STATE_COLORS["Infectious"], label="Infectious"),
        patches.Patch(color=STATE_COLORS["Recovered"], label="Recovered"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        fontsize=12,
        framealpha=0.9,
        edgecolor="black",
        title="Health States",
    )



# Sliders
model_params = {
    "students_per_class": {
        "type": "SliderInt",
        "value": 20,
        "label": "Students per Class",
        "min": 10,
        "max": 30,
        "step": 5,
    },
    "num_classes": {
        "type": "SliderInt",
        "value": 3,
        "label": "Number of Classes",
        "min": 1,
        "max": 3,
        "step": 1,
    },
    "cross_class_mixing_rate": {
        "type": "SliderFloat",
        "value": 0.06,
        "label": "Cross-Class Mixing Rate",
        "min": 0.0,
        "max": 0.2,
        "step": 0.01,
    },
    "initial_infected": {
        "type": "SliderInt",
        "value": 4,
        "label": "Initial Infected",
        "min": 1,
        "max": 10,
        "step": 1,
    },
    "beta": {
        "type": "SliderFloat",
        "value": 0.075,
        "label": "Infection Rate (beta)",
        "min": 0.0,
        "max": 0.15,
        "step": 0.005,
    },
    "gamma": {
        "type": "SliderFloat",
        "value": 0.1,
        "label": "Recovery Rate (gamma)",
        "min": 0.01,
        "max": 0.5,
        "step": 0.01,
    },
    "incubation_days": {
        "type": "SliderInt",
        "value": 2,
        "label": "Incubation Period (days)",
        "min": 1,
        "max": 7,
        "step": 1,
    },
    "vaccination_rate": {
        "type": "SliderFloat",
        "value": 0.0,
        "label": "Vaccination Rate",
        "min": 0.0,
        "max": 1.0,
        "step": 0.1,
    },
    "vaccine_efficacy": {
        "type": "SliderFloat",
        "value": 0.7,
        "label": "Vaccine Efficacy",
        "min": 0.0,
        "max": 1.0,
        "step": 0.1,
    },    
    "infection_radius_cells": {
        "type": "SliderInt",
        "value": 3,
        "label": "Infection Radius (cells)",
        "min": 1,
        "max": 4,
        "step": 1,
    },
    "masks_start_day": {
        "type": "SliderInt",
        "value": 0,
        "label": "Masks Start Day (0=off)",
        "min": 0,
        "max": 30,
        "step": 1,
    },
    "masks_protection": {
        "type": "SliderFloat",
        "value": 0.7,
        "label": "Masks Protection",
        "min": 0.0,
        "max": 0.9,
        "step": 0.1,
    },
    "distancing_start_day": {
        "type": "SliderInt",
        "value": 0,
        "label": "Distancing Start Day (0=off)",
        "min": 0,
        "max": 30,
        "step": 1,
    },
    "distancing_reduction": {
        "type": "SliderFloat",
        "value": 0.5,
        "label": "Distancing Reduction",
        "min": 0.0,
        "max": 0.9,
        "step": 0.1,
    },
    "vaccination_campaign_start_day": {
        "type": "SliderInt",
        "value": 0,
        "label": "Vaccination Campaign Start (0=off)",
        "min": 0,
        "max": 30,
        "step": 1,
    },
    "vaccination_daily_coverage": {
        "type": "SliderFloat",
        "value": 0.25,
        "label": "Daily Vaccination Coverage",
        "min": 0.0,
        "max": 0.3,
        "step": 0.05,
    },
    "seed": {
        "type": "SliderInt",
        "value": 42,
        "label": "Random Seed",
        "min": 1,
        "max": 100,
        "step": 1,
    },
}
# Create model and run
model = SchoolModel()

renderer = SpaceRenderer(model, backend="matplotlib")
renderer.draw_agents(agent_portrayal)
renderer.post_process = post_process_grid

seir_chart = make_plot_component(
    {
        "Susceptible": STATE_COLORS["Susceptible"],
        "Exposed": STATE_COLORS["Exposed"],
        "Infectious": STATE_COLORS["Infectious"],
        "Recovered": STATE_COLORS["Recovered"],
    }
)

page = SolaraViz(
    model,
    renderer,
    components=[seir_chart],
    model_params=model_params,
    name="School Epidemic Model",
)

page