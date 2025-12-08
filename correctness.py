import os
import numpy as np
import matplotlib.pyplot as plt

from model import SchoolModel
# Correctness script: calibrates the baseline model against the Georgia summer camp
# COVID-19 outbreak (597 participants, ~44% infected).

# Real camp data
REAL_POPULATION = 597
REAL_INFECTIONS = 260
REAL_INFECTION_RATE = REAL_INFECTIONS / REAL_POPULATION * 100.0 
REAL_DURATION = 6  

# Model camp approximation
MODEL_STUDENTS_PER_CLASS = 20
MODEL_NUM_CLASSES = 30
MODEL_POPULATION = MODEL_STUDENTS_PER_CLASS * MODEL_NUM_CLASSES  # 600

# Calibrated transmission rate
BETA = 0.075


def run_camp(seed, beta=BETA, duration=REAL_DURATION):
    """Run camp-like scenario for a fixed number of days."""
    model = SchoolModel(
        students_per_class=MODEL_STUDENTS_PER_CLASS,
        num_classes=MODEL_NUM_CLASSES,
        cross_class_mixing_rate=0.08,
        beta=beta,
        gamma=0.1,
        incubation_days=2,
        initial_infected=1,
        vaccination_rate=0.0,
        infection_radius_cells=2,
        seed=seed,
    )

    for _ in range(duration):
        model.step()

    data = model.datacollector.get_model_vars_dataframe()
    df_last = data.iloc[-1]

    total = model.num_students
    final_infected = int(
        df_last["Exposed"] + df_last["Infectious"] + df_last["Recovered"]
    )
    infection_rate = final_infected / total * 100.0

    return {
        "total_infected": final_infected,
        "infection_rate": infection_rate,
        "susceptible": data["Susceptible"].tolist(),
        "exposed": data["Exposed"].tolist(),
        "infectious": data["Infectious"].tolist(),
        "recovered": data["Recovered"].tolist(),
    }


def validate_baseline(beta=BETA, n_runs=50, duration=REAL_DURATION):
    os.makedirs("validation", exist_ok=True)

    print("\n" + "=" * 70)
    print("BASELINE VALIDATION: Georgia Summer Camp (no intervention)")
    print("=" * 70)
    print("\nReal outbreak:")
    print(f"  Population: {REAL_POPULATION}")
    print(f"  Infections: {REAL_INFECTIONS} ({REAL_INFECTION_RATE:.1f}% infection rate)")
    print(f"  Exposure window: {duration} days")
    print("\nModel setup:")
    print(f"  Population: {MODEL_POPULATION} ({MODEL_NUM_CLASSES} rooms x {MODEL_STUDENTS_PER_CLASS})")
    print(f"  beta = {beta:.3f}, runs = {n_runs}")

    results = []
    for seed in range(n_runs):
        r = run_camp(seed, beta=beta, duration=duration)
        results.append(r)
        if (seed + 1) % 10 == 0:
            print(f"  Completed {seed + 1}/{n_runs} runs...")

    total_infected = np.array([r["total_infected"] for r in results])
    infection_rates = np.array([r["infection_rate"] for r in results])

    mean_inf = total_infected.mean()
    mean_ir = infection_rates.mean()
    std_ir = infection_rates.std()

    print("\n" + "-" * 70)
    print("RESULTS")
    print("-" * 70)
    print(f"Model mean infections:   {mean_inf:.1f}/{MODEL_POPULATION} "
        f"({mean_ir:.1f}% ± {std_ir:.1f}%)")
    print(f"Infection rate range:    {infection_rates.min():.1f}% - {infection_rates.max():.1f}%")


    # Example 6-day trajectory
    example = results[0]
    days = list(range(len(example["susceptible"])))

    #  infection rate + SEIR over 6 days
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Figure 1: real vs model infection rate
    ax = axes[0]
    bars = ax.bar(
        ["Real\n(597)", "Model mean\n(600)"],
        [REAL_INFECTION_RATE, mean_ir],
        alpha=0.8,
    )
    ax.errorbar(
        [1], [mean_ir], yerr=[std_ir],
        fmt="none", color="black", capsize=5, capthick=2,
    )
    ax.set_ylabel("Infection rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Infection rate: real vs model")

    for i, bar in enumerate(bars):
        h = bar.get_height()
        label = f"{h:.1f}%"
        if i == 1:
            label = f"{h:.1f}±{std_ir:.1f}%"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h,
            label,
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Figure 2: SEIR for first 6 days
    ax = axes[1]
    ax.plot(days, example["susceptible"], label="Susceptible", color="#1f77b4", linewidth=2)
    ax.plot(days, example["exposed"],     label="Exposed",     color="#ff7f0e", linewidth=2)
    ax.plot(days, example["infectious"],  label="Infectious",  color="#ff0000", linewidth=2)
    ax.plot(days, example["recovered"],   label="Recovered",   color="#2ca02c", linewidth=2)

    ax.axvline(x=duration, linestyle="--", linewidth=1.5, label="Day 6")
    ax.set_xlabel("Day")
    ax.set_ylabel("Number of people")
    ax.set_title("Camp window (first 6 days)")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(0, duration)

    plt.tight_layout()
    out_path = "validation/camp_correctness.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved to: {out_path}\n")


if __name__ == "__main__":
    validate_baseline(beta=BETA, n_runs=50)
