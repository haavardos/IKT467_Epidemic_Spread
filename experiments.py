import matplotlib.pyplot as plt
import os
from model import SchoolModel
from intervention import MaskUse, Distancing,Vaccination

# Create organized results directory structure
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(f"{RESULTS_DIR}/test1_single_classroom", exist_ok=True)
os.makedirs(f"{RESULTS_DIR}/test2_all_combinations", exist_ok=True)
os.makedirs(f"{RESULTS_DIR}/test3_timing", exist_ok=True)

# Baseline parameters
BASELINE = {
    "students_per_class": 20,
    "beta": 0.075, 
    "gamma": 0.1,
    "incubation_days": 2,
    "initial_infected": 2,
    "infection_radius_cells": 3,
    "vaccine_efficacy": 0.7,
    "seed": 42,
}

# Multi-class baseline
BASELINE_MULTICLASS = {
    **BASELINE,
    "initial_infected": 4,
}

# Cross-class mixing rate
MIXING_RATE = 0.06


def run_scenario(name, model, steps=100):
    """Run a single scenario and collect results"""
    print(f"\nRunning: {name}")
    print("-" * 60)

    results = {
        "step": [],
        "susceptible": [],
        "exposed": [],
        "infectious": [],
        "recovered": [],
        "total_infected": [],
    }

    for step in range(steps):
        if not model.running:
            break
            
        model.step()
        data = model.datacollector.get_model_vars_dataframe().iloc[-1]

        S = int(data["Susceptible"])
        E = int(data["Exposed"])
        I = int(data["Infectious"])
        R = int(data["Recovered"])

        results["step"].append(step)
        results["susceptible"].append(S)
        results["exposed"].append(E)
        results["infectious"].append(I)
        results["recovered"].append(R)
        results["total_infected"].append(model.num_students - S)
    # Final statistics
    final = model.datacollector.get_model_vars_dataframe().iloc[-1]
    attack_rate = int(final["Recovered"]) / model.num_students * 100
    print(f"  Total infected: {attack_rate:.1f}%")
    print(f"  Never infected: {int(final['Susceptible'])} students")
    print(f"  Peak infectious: {max(results['infectious'])} students")

    return results


def plot_single_seir(results, title, filename,intervention_day=None):
    """Plot SEIR curve for a single scenario"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    ax.plot(results["step"], results["susceptible"], 
            label="Susceptible", color="#1f77b4", linewidth=2.5)
    ax.plot(results["step"], results["exposed"], 
            label="Exposed", color="#ff7f0e", linewidth=2.5)
    ax.plot(results["step"], results["infectious"], 
            label="Infectious", color="#ff0000", linewidth=2.5)
    ax.plot(results["step"], results["recovered"], 
            label="Recovered", color="#2ca02c", linewidth=2.5)
    if intervention_day is not None:
        ax.axvline(x=intervention_day, linestyle='--', color='gray', 
                   linewidth=2, alpha=0.7, label=f'Intervention starts (day {intervention_day})')
    ax.set_title(title, fontweight="bold", fontsize=13)
    ax.set_xlabel("Day", fontsize=11)
    ax.set_ylabel("Number of Students", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    plt.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"  Saved: {filename}")
    plt.close(fig)


def plot_seir_comparison(results_dict, title, filename):
    """Plot SEIR curves for multiple scenarios in subplots"""
    n_scenarios = len(results_dict)
    cols = min(4, n_scenarios)
    rows = (n_scenarios + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    
    if n_scenarios == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for ax, (scenario_name, results) in zip(axes, results_dict.items()):
        ax.plot(results["step"], results["susceptible"], 
                label="Susceptible", color="#1f77b4", linewidth=2)
        ax.plot(results["step"], results["exposed"], 
                label="Exposed", color="#ff7f0e", linewidth=2)
        ax.plot(results["step"], results["infectious"], 
                label="Infectious", color="#ff0000", linewidth=2)
        ax.plot(results["step"], results["recovered"], 
                label="Recovered", color="#2ca02c", linewidth=2)
        
        ax.set_title(scenario_name, fontweight="bold", fontsize=11)
        ax.set_xlabel("Day", fontsize=10)
        ax.set_ylabel("Students", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    # Hide unused subplots
    for idx in range(n_scenarios, len(axes)):
        axes[idx].set_visible(False)
    
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.00)
    plt.tight_layout()
    
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"Saved combined: {filename}")
    plt.close(fig)


def test1_single_classroom():
    """TEST 1: Single classroom with 4 interventions - individual and combined plots"""
    
    print("\n" + "=" * 60)
    print("TEST 1: SINGLE CLASSROOM - INDIVIDUAL INTERVENTIONS")
    print("=" * 60)
    
    results_dict = {}
    
    # T1: Baseline
    model1 = SchoolModel(**BASELINE, num_classes=1, cross_class_mixing_rate=0.0, vaccination_rate=0.0)
    results1 = run_scenario("T1: Baseline", model1)
    results_dict["T1: Baseline"] = results1
    plot_single_seir(results1, "T1: Baseline (No Intervention)", 
                     f"{RESULTS_DIR}/test1_single_classroom/t1_baseline.png")
    
    # T2: Masks
    model2 = SchoolModel(**BASELINE, num_classes=1, cross_class_mixing_rate=0.0, vaccination_rate=0.0)
    model2.add_intervention(MaskUse(start_day=3, end_day=100, protection_factor=0.7))
    results2 = run_scenario("T2: Masks", model2)
    results_dict["T2: Masks"] = results2
    plot_single_seir(results2, "T2: Masks Only (from day 3)", 
                     f"{RESULTS_DIR}/test1_single_classroom/t2_masks.png",  intervention_day=3)
    
    # T3: Distancing
    model3 = SchoolModel(**BASELINE, num_classes=1, cross_class_mixing_rate=0.0, vaccination_rate=0.0)
    model3.add_intervention(Distancing(start_day=3, end_day=100, reduction_factor=0.5))
    results3 = run_scenario("T3: Distancing", model3)
    results_dict["T3: Distancing"] = results3
    plot_single_seir(results3, "T3: Distancing Only (from day 3)", 
                     f"{RESULTS_DIR}/test1_single_classroom/t3_distancing.png",intervention_day=3)
    
    # T4: Vaccination
    model4 = SchoolModel(**BASELINE, num_classes=1, cross_class_mixing_rate=0.0, vaccination_rate=0.0,
                        vaccination_campaign_start_day=3, vaccination_daily_coverage=0.25)
    results4 = run_scenario("T4: Vaccination", model4)
    results_dict["T4: Vaccination"] = results4
    plot_single_seir(results4, "T4: Vaccination Only (from day 3)", 
                     f"{RESULTS_DIR}/test1_single_classroom/t4_vaccination.png",intervention_day=3)
    
    # Combined plot
    plot_seir_comparison(results_dict, "Test 1: Single Classroom - Individual Interventions",
                        f"{RESULTS_DIR}/test1_single_classroom/combined_comparison.png")


def test2_all_combinations():
    """TEST 2: All 7 intervention combinations in a 3-classroom setting"""
    
    print("\n" + "=" * 60)
    print("TEST 2: MULTI-CLASSROOM - ALL INTERVENTION COMBINATIONS")
    print("=" * 60)
    
    results_dict = {}
    
    # C1: Baseline (no intervention)
    print("\n[C1] Baseline")
    model = SchoolModel(**BASELINE_MULTICLASS, num_classes=3, cross_class_mixing_rate=MIXING_RATE, vaccination_rate=0.0)
    model.run_model(100)
    data = model.datacollector.get_model_vars_dataframe()
    total = (data["Class_A_Infected"].iloc[-1] + data["Class_B_Infected"].iloc[-1] + data["Class_C_Infected"].iloc[-1])
    print(f"  School-wide: {total/60*100:.1f}% ({int(total)}/60 students)")
    results_dict["C1: Baseline"] = {
        "step": list(range(len(data))),
        "susceptible": data["Susceptible"].tolist(),
        "exposed": data["Exposed"].tolist(),
        "infectious": data["Infectious"].tolist(),
        "recovered": data["Recovered"].tolist(),
    }
    plot_single_seir(results_dict["C1: Baseline"], "C1: Baseline (No Intervention)",
                     f"{RESULTS_DIR}/test2_all_combinations/c1_baseline.png")
    
    # C2: Masks only
    print("\n[C2] Masks Only")
    model = SchoolModel(**BASELINE_MULTICLASS, num_classes=3, cross_class_mixing_rate=MIXING_RATE, vaccination_rate=0.0)
    model.add_intervention(MaskUse(start_day=3, end_day=100, protection_factor=0.7))
    model.run_model(100)
    data = model.datacollector.get_model_vars_dataframe()
    total = (data["Class_A_Infected"].iloc[-1] + data["Class_B_Infected"].iloc[-1] + data["Class_C_Infected"].iloc[-1])
    print(f"  School-wide: {total/60*100:.1f}% ({int(total)}/60 students)")
    results_dict["C2: Masks Only"] = {
        "step": list(range(len(data))),
        "susceptible": data["Susceptible"].tolist(),
        "exposed": data["Exposed"].tolist(),
        "infectious": data["Infectious"].tolist(),
        "recovered": data["Recovered"].tolist(),
    }
    plot_single_seir(results_dict["C2: Masks Only"], "C2: Masks Only (from day 3)",
                     f"{RESULTS_DIR}/test2_all_combinations/c2_masks_only.png",intervention_day=3)
    
    # C3: Distancing only
    print("\n[C3] Distancing Only")
    model = SchoolModel(**BASELINE_MULTICLASS, num_classes=3, cross_class_mixing_rate=MIXING_RATE, vaccination_rate=0.0)
    model.add_intervention(Distancing(start_day=3, end_day=100, reduction_factor=0.5))
    model.run_model(100)
    data = model.datacollector.get_model_vars_dataframe()
    total = (data["Class_A_Infected"].iloc[-1] + data["Class_B_Infected"].iloc[-1] + data["Class_C_Infected"].iloc[-1])
    print(f"  School-wide: {total/60*100:.1f}% ({int(total)}/60 students)")
    results_dict["C3: Distancing Only"] = {
        "step": list(range(len(data))),
        "susceptible": data["Susceptible"].tolist(),
        "exposed": data["Exposed"].tolist(),
        "infectious": data["Infectious"].tolist(),
        "recovered": data["Recovered"].tolist(),
    }
    plot_single_seir(results_dict["C3: Distancing Only"], "C3: Distancing Only (from day 3)",
                     f"{RESULTS_DIR}/test2_all_combinations/c3_distancing_only.png",intervention_day=3)
    
    # C4: Vaccination only
    print("\n[C4] Vaccination Only")
    model = SchoolModel(**BASELINE_MULTICLASS, num_classes=3, cross_class_mixing_rate=MIXING_RATE, 
                       vaccination_rate=0.0, vaccination_campaign_start_day=3, vaccination_daily_coverage=0.25)
    model.run_model(100)
    data = model.datacollector.get_model_vars_dataframe()
    total = (data["Class_A_Infected"].iloc[-1] + data["Class_B_Infected"].iloc[-1] + data["Class_C_Infected"].iloc[-1])
    print(f"  School-wide: {total/60*100:.1f}% ({int(total)}/60 students)")
    results_dict["C4: Vaccination Only"] = {
        "step": list(range(len(data))),
        "susceptible": data["Susceptible"].tolist(),
        "exposed": data["Exposed"].tolist(),
        "infectious": data["Infectious"].tolist(),
        "recovered": data["Recovered"].tolist(),
    }
    plot_single_seir(results_dict["C4: Vaccination Only"], "C4: Vaccination",
                     f"{RESULTS_DIR}/test2_all_combinations/c4_vaccination_only.png",intervention_day=3)
    
    # C5: Masks + Distancing
    print("\n[C5] Masks + Distancing")
    model = SchoolModel(**BASELINE_MULTICLASS, num_classes=3, cross_class_mixing_rate=MIXING_RATE, vaccination_rate=0.0)
    model.add_intervention(MaskUse(start_day=3, end_day=100, protection_factor=0.7))
    model.add_intervention(Distancing(start_day=3, end_day=100, reduction_factor=0.5))
    model.run_model(100)
    data = model.datacollector.get_model_vars_dataframe()
    total = (data["Class_A_Infected"].iloc[-1] + data["Class_B_Infected"].iloc[-1] + data["Class_C_Infected"].iloc[-1])
    print(f"  School-wide: {total/60*100:.1f}% ({int(total)}/60 students)")
    results_dict["C5: Masks + Distancing"] = {
        "step": list(range(len(data))),
        "susceptible": data["Susceptible"].tolist(),
        "exposed": data["Exposed"].tolist(),
        "infectious": data["Infectious"].tolist(),
        "recovered": data["Recovered"].tolist(),
    }
    plot_single_seir(results_dict["C5: Masks + Distancing"], "C5: Masks + Distancing (from day 3)",
                     f"{RESULTS_DIR}/test2_all_combinations/c5_masks_distancing.png",intervention_day=3)
    
    # C6: Masks + Vaccination
    print("\n[C6] Masks + Vaccination")
    model = SchoolModel(**BASELINE_MULTICLASS, num_classes=3, cross_class_mixing_rate=MIXING_RATE,
                       vaccination_rate=0.0, vaccination_campaign_start_day=3, vaccination_daily_coverage=0.25)
    model.add_intervention(MaskUse(start_day=3, end_day=100, protection_factor=0.7))
    model.run_model(100)
    data = model.datacollector.get_model_vars_dataframe()
    total = (data["Class_A_Infected"].iloc[-1] + data["Class_B_Infected"].iloc[-1] + data["Class_C_Infected"].iloc[-1])
    print(f"  School-wide: {total/60*100:.1f}% ({int(total)}/60 students)")
    results_dict["C6: Masks + Vaccination"] = {
        "step": list(range(len(data))),
        "susceptible": data["Susceptible"].tolist(),
        "exposed": data["Exposed"].tolist(),
        "infectious": data["Infectious"].tolist(),
        "recovered": data["Recovered"].tolist(),
    }
    plot_single_seir(results_dict["C6: Masks + Vaccination"], "C6: Masks + Vaccination Campaign",
                     f"{RESULTS_DIR}/test2_all_combinations/c6_masks_vaccination.png",intervention_day=3)
    
    # C7: Distancing + Vaccination
    print("\n[C7] Distancing + Vaccination")
    model = SchoolModel(**BASELINE_MULTICLASS, num_classes=3, cross_class_mixing_rate=MIXING_RATE,
                       vaccination_rate=0.0, vaccination_campaign_start_day=3, vaccination_daily_coverage=0.25)
    model.add_intervention(Distancing(start_day=3, end_day=100, reduction_factor=0.5))
    model.run_model(100)
    data = model.datacollector.get_model_vars_dataframe()
    total = (data["Class_A_Infected"].iloc[-1] + data["Class_B_Infected"].iloc[-1] + data["Class_C_Infected"].iloc[-1])
    print(f"  School-wide: {total/60*100:.1f}% ({int(total)}/60 students)")
    results_dict["C7: Distancing + Vaccination"] = {
        "step": list(range(len(data))),
        "susceptible": data["Susceptible"].tolist(),
        "exposed": data["Exposed"].tolist(),
        "infectious": data["Infectious"].tolist(),
        "recovered": data["Recovered"].tolist(),
    }
    plot_single_seir(results_dict["C7: Distancing + Vaccination"], "C7: Distancing + Vaccination Campaign",
                     f"{RESULTS_DIR}/test2_all_combinations/c7_distancing_vaccination.png",intervention_day=3)
    
    # C8: All three interventions
    print("\n[C8] All Three Interventions")
    model = SchoolModel(**BASELINE_MULTICLASS, num_classes=3, cross_class_mixing_rate=MIXING_RATE,
                       vaccination_rate=0.0, vaccination_campaign_start_day=3, vaccination_daily_coverage=0.25)
    model.add_intervention(MaskUse(start_day=3, end_day=100, protection_factor=0.7))
    model.add_intervention(Distancing(start_day=3, end_day=100, reduction_factor=0.5))
    model.run_model(100)
    data = model.datacollector.get_model_vars_dataframe()
    total = (data["Class_A_Infected"].iloc[-1] + data["Class_B_Infected"].iloc[-1] + data["Class_C_Infected"].iloc[-1])
    print(f"  School-wide: {total/60*100:.1f}% ({int(total)}/60 students)")
    results_dict["C8: All Three"] = {
        "step": list(range(len(data))),
        "susceptible": data["Susceptible"].tolist(),
        "exposed": data["Exposed"].tolist(),
        "infectious": data["Infectious"].tolist(),
        "recovered": data["Recovered"].tolist(),
    }
    plot_single_seir(results_dict["C8: All Three"], "C8: Masks + Distancing + Vaccination",
                     f"{RESULTS_DIR}/test2_all_combinations/c8_all_three.png",intervention_day=3)
    
    # Combined plot 
    plot_seir_comparison(results_dict, "Test 2: Multi-Classroom - All Intervention Combinations",
                        f"{RESULTS_DIR}/test2_all_combinations/combined_all_combinations.png")
    
    # Also create infectious-only comparison plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    for name, results in results_dict.items():
        ax.plot(results["step"], results["infectious"], label=name, linewidth=2.5)
    ax.set_title("Multi-Classroom: Infectious Count Comparison (All Combinations)", 
                 fontweight="bold", fontsize=13)
    ax.set_xlabel("Day", fontsize=11)
    ax.set_ylabel("Infectious Students", fontsize=11)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    plt.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/test2_all_combinations/infectious_comparison.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {RESULTS_DIR}/test2_all_combinations/infectious_comparison.png")
    plt.close(fig)



def test3_intervention_timing():
    """TEST 3: Effect of intervention timing (masks, distancing, vaccination at day 3/10/15)"""
    
    print("\n" + "=" * 60)
    print("TEST 3: MULTI-CLASSROOM - INTERVENTION TIMING")
    print("=" * 60)

    timing_config = [(3, "Early"), (10, "Moderate"), (15, "Late")]

    interventions = [
        ("masks", "Masks"),
        ("distancing", "Distancing"),
        ("vaccination", "Vaccination"),
    ]

    for folder_name, intervention_name in interventions:
        print("\n" + "-" * 60)
        print(f"INTERVENTION TIMING: {intervention_name}")
        print("-" * 60)

        out_dir = f"{RESULTS_DIR}/test3_timing/{folder_name}"
        os.makedirs(out_dir, exist_ok=True)

        results_list = []
        scenario_names = []

        for day, label in timing_config:
            print(f"\n[{intervention_name} - day {day}] {intervention_name} from day {day} ({label})")

            if intervention_name == "Vaccination":
                model = SchoolModel(
                    **BASELINE_MULTICLASS,
                    num_classes=3,
                    cross_class_mixing_rate=MIXING_RATE,
                    vaccination_rate=0.0,
                    vaccination_campaign_start_day=day,
                    vaccination_daily_coverage=0.25,  
                )
            else:
                model = SchoolModel(
                    **BASELINE_MULTICLASS,
                    num_classes=3,
                    cross_class_mixing_rate=MIXING_RATE,
                    vaccination_rate=0.0,
                )
                if intervention_name == "Masks":
                    model.add_intervention(
                        MaskUse(start_day=day, end_day=100, protection_factor=0.7)
                    )
                elif intervention_name == "Distancing":
                    model.add_intervention(
                        Distancing(start_day=day, end_day=100, reduction_factor=0.5)
                    )

            model.run_model(100)
            data = model.datacollector.get_model_vars_dataframe()

            final_a = data["Class_A_Infected"].iloc[-1]
            final_b = data["Class_B_Infected"].iloc[-1]
            final_c = data["Class_C_Infected"].iloc[-1]
            total = final_a + final_b + final_c

            initial_a = data["Class_A_Infected"].iloc[0]
            initial_b = data["Class_B_Infected"].iloc[0]
            initial_c = data["Class_C_Infected"].iloc[0]

            print(f"  Class A: {final_a/20*100:.1f}% ({int(final_a)} students, initial: {initial_a})")
            print(f"  Class B: {final_b/20*100:.1f}% ({int(final_b)} students, initial: {initial_b})")
            print(f"  Class C: {final_c/20*100:.1f}% ({int(final_c)} students, initial: {initial_c})")
            print(f"  School-wide: {total/60*100:.1f}% ({int(total)}/60 students)")

            results_list.append({
                "class_a": data["Class_A_Infected"].tolist(),
                "class_b": data["Class_B_Infected"].tolist(),
                "class_c": data["Class_C_Infected"].tolist(),
                "steps": list(range(len(data))),
                "start_day": day,
            })
            scenario_names.append(f"Day {day} ({label})")

            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            ax.plot(results_list[-1]["steps"], results_list[-1]["class_a"],
                    label="Class A", linewidth=2.5)
            ax.plot(results_list[-1]["steps"], results_list[-1]["class_b"],
                    label="Class B", linewidth=2.5)
            ax.plot(results_list[-1]["steps"], results_list[-1]["class_c"],
                    label="Class C", linewidth=2.5)

            ax.axvline(x=day, linestyle='--', alpha=0.7, linewidth=2,
                       label=f'Intervention starts (day {day})')

            ax.set_title(f"{intervention_name} from Day {day} ({label}) - Per-Class Infections",
                         fontweight="bold", fontsize=12)
            ax.set_xlabel("Day", fontsize=11)
            ax.set_ylabel("Cumulative Infected", fontsize=11)
            ax.set_ylim(0, 20)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
            plt.tight_layout()

            fig.savefig(f"{out_dir}/{folder_name}_day{day}_{label.lower()}.png",
                        dpi=150, bbox_inches="tight")
            print(f"  Saved: {out_dir}/{folder_name}_day{day}_{label.lower()}.png")
            plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for idx, (ax, results, name) in enumerate(zip(axes, results_list, scenario_names)):
            ax.plot(results["steps"], results["class_a"],
                    label="Class A", linewidth=2.5)
            ax.plot(results["steps"], results["class_b"],
                    label="Class B", linewidth=2.5)
            ax.plot(results["steps"], results["class_c"],
                    label="Class C", linewidth=2.5)

            ax.axvline(x=results["start_day"], linestyle='--', alpha=0.7, linewidth=2)

            ax.set_title(f"{intervention_name} from {name}", fontweight="bold", fontsize=12)
            ax.set_xlabel("Day", fontsize=10)
            ax.set_ylabel("Cumulative Infected", fontsize=10)
            ax.set_ylim(0, 20)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))

        fig.suptitle(
            f"Test 3: Effect of {intervention_name} Timing on Cross-Class Spread",
            fontsize=14, fontweight="bold", y=1.02,
        )
        plt.tight_layout()

        combined_path = f"{out_dir}/{folder_name}_combined_timing_comparison.png"
        fig.savefig(combined_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {combined_path}")
        plt.close(fig)


def main():
    """Run all experiments"""
    print("=" * 60)
    print("SCHOOL EPIDEMIC MODEL")
    print("=" * 60)
    print(f"\nBaseline parameters:")
    for key, value in BASELINE.items():
        print(f"  {key}: {value}")
    
    # Run all tests
    test1_single_classroom()
    test2_all_combinations()
    test3_intervention_timing()
    
    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 60)
    print(f"\nResults saved in: {RESULTS_DIR}/")

   
if __name__ == "__main__":
    main()