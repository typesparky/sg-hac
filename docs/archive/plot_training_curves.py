#!/usr/bin/env python3
"""
Generate training curve plots for SG-HAC thesis.

Usage:
    python plot_training_curves.py

Requires: matplotlib, numpy

Reads from Modal volume at /root/vol/results/controlled/ (when run on Modal)
or from local results/ directory.
"""

import json, os, sys, glob
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 11,
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'legend.fontsize': 9,
        'figure.dpi': 150,
    })
except ImportError:
    print("pip install matplotlib")
    sys.exit(1)

# Try Modal volume path first, then local
VOLUME_PATH = "/root/vol/results/controlled"
LOCAL_PATH = os.path.join(os.path.dirname(__file__) or ".", "results")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__) or ".", "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _find_results():
    """Find experiment results directory."""
    if os.path.exists(VOLUME_PATH):
        return VOLUME_PATH
    # Check for local experiment subdirectories
    for d in os.listdir(LOCAL_PATH):
        subdir = os.path.join(LOCAL_PATH, d)
        if os.path.isdir(subdir) and glob.glob(os.path.join(subdir, "*_seed*.json")):
            return LOCAL_PATH
    return None


def _load_experiments(results_dir):
    """Load all experiment seed logs."""
    experiments = {}
    for name in sorted(os.listdir(results_dir)):
        exp_dir = os.path.join(results_dir, name)
        if not os.path.isdir(exp_dir):
            continue
        seeds = {}
        for f in sorted(glob.glob(os.path.join(exp_dir, f"{name}_seed*.json"))):
            seed = os.path.basename(f).replace(f"{name}_seed", "").replace(".json", "")
            with open(f) as fh:
                data = json.load(fh)
            seeds[seed] = data
        if seeds:
            experiments[name] = seeds
    return experiments


def plot_convergence_comparison(experiments):
    """Plot 1: Val F1 convergence for key experiments (fast convergence evidence)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    key_experiments = [
        ("rest_mult_alpha_100", "SG-HAC (α₀=1.0)", "red"),
        ("rest_mult", "SG-HAC (α₀=0.5)", "orange"),
        ("rest_v2_best", "Additive (α₀=0.5)", "blue"),
        ("rest_encoder_only", "Encoder only (no LCR)", "green"),
        ("rest_no_bs", "Pure BERT (no structure)", "gray"),
    ]
    
    for exp_name, label, color in key_experiments:
        if exp_name not in experiments:
            continue
        seeds = experiments[exp_name]
        # Average across seeds
        max_ep = max(len(s.get("log", [])) for s in seeds.values())
        avg_f1 = []
        for ep in range(max_ep):
            vals = []
            for seed, data in seeds.items():
                log = data.get("log", [])
                if ep < len(log):
                    vals.append(log[ep].get("val_f1", 0))
            if vals:
                avg_f1.append(np.mean(vals))
            else:
                avg_f1.append(avg_f1[-1] if avg_f1 else 0)
        
        epochs = range(1, len(avg_f1) + 1)
        ax.plot(epochs, avg_f1, label=label, color=color, linewidth=2, marker="o", markersize=3)
    
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("SG-HAC Converges Within 6–11 Epochs")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.5, 0.82)
    
    # Add annotation showing fast convergence
    ax.annotate("Majority of gain\nachieved by epoch 4–6",
                xy=(5, 0.73), xytext=(8, 0.68),
                arrowprops=dict(arrowstyle="->", color="red"),
                fontsize=9, color="red")
    
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "convergence_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def plot_alpha_gamma_dynamics(experiments):
    """Plot 2: Alpha and Gamma evolution over training (Golden Model)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    exp_name = "rest_mult_alpha_100"
    if exp_name not in experiments:
        return
    
    seeds = experiments[exp_name]
    colors = ["#e41a1c", "#377eb8", "#4daf4a"]
    
    for i, (seed, data) in enumerate(sorted(seeds.items())):
        log = data.get("log", [])
        epochs = [e["epoch"] for e in log]
        alphas = [e.get("alpha", 0) for e in log]
        gammas = [e.get("gamma", 0) for e in log]
        
        ax1.plot(epochs, alphas, label=f"Seed {seed}", color=colors[i % len(colors)], linewidth=2)
        ax2.plot(epochs, gammas, label=f"Seed {seed}", color=colors[i % len(colors)], linewidth=2)
    
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean α (structural bias strength)")
    ax1.set_title("α Growth Over Training")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("γ (LCR bias weight)")
    ax2.set_title("γ Convergence Over Training")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "alpha_gamma_dynamics.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def plot_delta_sensitivity(experiments):
    """Plot 3: Delta window size vs F1."""
    fig, ax = plt.subplots(figsize=(7, 5))
    
    delta_exps = [
        ("rest_delta_2", 2),
        ("rest_mult_alpha_100", 4),  # Golden = delta 4
        ("rest_delta_6", 6),
        ("rest_delta_8", 8),
        ("rest_delta_10", 10),
    ]
    
    deltas = []
    f1s = []
    labels = []
    
    for exp_name, delta in delta_exps:
        if exp_name not in experiments:
            continue
        seeds = experiments[exp_name]
        seed_f1s = []
        for seed, data in seeds.items():
            log = data.get("log", [])
            if log:
                best_f1 = max(e.get("val_f1", 0) for e in log)
                seed_f1s.append(best_f1)
        if seed_f1s:
            deltas.append(delta)
            f1s.append(np.mean(seed_f1s))
            labels.append(f"δ={delta}")
    
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336", "#9C27B0"]
    bars = ax.bar(range(len(deltas)), f1s, color=colors[:len(deltas)], edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(deltas)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Best Validation Macro-F1")
    ax.set_title("Sensitivity to Candidate Window Size δ")
    ax.set_ylim(0.70, 0.80)
    ax.grid(True, alpha=0.3, axis="y")
    
    # Add value labels on bars
    for bar, f1 in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{f1:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    
    # Highlight the winner
    best_idx = np.argmax(f1s)
    bars[best_idx].set_edgecolor("red")
    bars[best_idx].set_linewidth(2)
    
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "delta_sensitivity.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def plot_ablation_f1(experiments):
    """Plot 4: Ablation F1 comparison (bar chart)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ablation_exps = [
        ("rest_no_bs", "Pure BERT\n(no biases)"),
        ("rest_classifier_only", "LCR only\n(γ only)"),
        ("rest_encoder_only", "Structural only\n(α only)"),
        ("rest_mult_alpha_100", "Full SG-HAC\n(α + γ)"),
    ]
    
    means = []
    stds = []
    labels = []
    colors = ["#9E9E9E", "#FF9800", "#2196F3", "#4CAF50"]
    
    for exp_name, label in ablation_exps:
        if exp_name not in experiments:
            means.append(0)
            stds.append(0)
            labels.append(label)
            continue
        seeds = experiments[exp_name]
        seed_f1s = []
        for seed, data in seeds.items():
            log = data.get("log", [])
            if log:
                best_f1 = max(e.get("val_f1", 0) for e in log)
                seed_f1s.append(best_f1)
        means.append(np.mean(seed_f1s) if seed_f1s else 0)
        stds.append(np.std(seed_f1s) if len(seed_f1s) > 1 else 0)
        labels.append(label)
    
    x = range(len(labels))
    bars = ax.bar(x, means, yerr=stds, color=colors, edgecolor="black", linewidth=0.5,
                  capsize=5, error_kw={"linewidth": 1.5})
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Best Validation Macro-F1")
    ax.set_title("Ablation Study: Contribution of Each Component")
    ax.set_ylim(0.6, 0.82)
    ax.grid(True, alpha=0.3, axis="y")
    
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{mean:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "ablation_f1.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


if __name__ == "__main__":
    results_dir = _find_results()
    if results_dir is None:
        print("No results found. Run on Modal or download results to results/")
        sys.exit(1)
    
    print(f"Reading results from: {results_dir}")
    experiments = _load_experiments(results_dir)
    print(f"Found {len(experiments)} experiments: {', '.join(experiments.keys())}")
    
    print("\nGenerating plots...")
    plot_convergence_comparison(experiments)
    plot_alpha_gamma_dynamics(experiments)
    plot_delta_sensitivity(experiments)
    plot_ablation_f1(experiments)
    
    print(f"\nAll plots saved to: {OUTPUT_DIR}/")
