#!/usr/bin/env python3
"""
Plot per-epoch training curves from SG-HAC experiment logs.

Usage:
    python plot_results.py                         # all results in results/
    python plot_results.py rest_v2_best             # single experiment
    python plot_results.py results/run_log_*.json   # specific run

Output: PNG plots with train_loss, val_f1, test_f1, per-class F1, alpha, gamma
"""

import json, os, sys, glob
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive for Modal / headless
    import matplotlib.pyplot as plt
except ImportError:
    print("Install matplotlib: pip install matplotlib")
    sys.exit(1)

RESULTS_DIR = os.path.join(os.path.dirname(__file__) or ".", "results")
OUTPUT_DIR = os.path.join(RESULTS_DIR, "plots")


def _load_logs(exp_name):
    """Load per-seed JSON logs for an experiment."""
    logs = {}
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, exp_name, f"{exp_name}_seed*.json"))):
        with open(path) as f:
            data = json.load(f)
        seed = os.path.basename(path).replace(f"{exp_name}_seed", "").replace(".json", "")
        logs[seed] = data
    return logs


def plot_experiment(exp_name):
    logs = _load_logs(exp_name)
    if not logs:
        # Try direct path
        files = glob.glob(exp_name) or glob.glob(os.path.join(RESULTS_DIR, exp_name))
        if not files:
            print(f"No logs found for {exp_name}")
            return
        # Single file case
        return _plot_single_seed(exp_name)

    seeds = sorted(logs.keys())
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"{exp_name}", fontsize=14, fontweight="bold")

    for seed in seeds:
        data = logs[seed]
        log = data.get("log", [])
        epochs = [e["epoch"] for e in log]

        # 1. Train loss
        if "train_loss" in log[0]:
            axes[0, 0].plot(epochs, [e["train_loss"] for e in log], label=f"seed {seed}", marker=".")
        axes[0, 0].set_title("Training Loss")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].legend()

        # 2. Validation F1
        axes[0, 1].plot(epochs, [e["val_f1"] for e in log], label=f"seed {seed}", marker=".")
        axes[0, 1].axhline(y=data.get("f1", 0), color="gray", linestyle="--", alpha=0.3)
        axes[0, 1].set_title("Validation Macro-F1")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].legend()

        # 3. Test F1 (per-epoch if available)
        if "test_f1" in log[0]:
            axes[0, 2].plot(epochs, [e["test_f1"] for e in log], label=f"seed {seed}", marker=".")
            axes[0, 2].set_title("Test Macro-F1")
            axes[0, 2].set_xlabel("Epoch")
            axes[0, 2].legend()

        # 4. Per-class F1 (test)
        if "test_f1_neu" in log[0]:
            neg = [e["test_f1_neg"] for e in log]
            neu = [e["test_f1_neu"] for e in log]
            pos = [e["test_f1_pos"] for e in log]
            axes[1, 0].plot(epochs, neg, label=f"neg (s{seed})", marker=".", linestyle="--")
            axes[1, 0].plot(epochs, neu, label=f"neu (s{seed})", marker=".", linestyle=":")
            axes[1, 0].plot(epochs, pos, label=f"pos (s{seed})", marker=".", linestyle="-")
        axes[1, 0].set_title("Per-Class Test F1")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].legend(fontsize=6)

        # 5. Alpha
        axes[1, 1].plot(epochs, [e["alpha"] for e in log], label=f"seed {seed}", marker=".")
        axes[1, 1].axhline(y=0.5, color="gray", linestyle="--", alpha=0.3, label="init")
        axes[1, 1].set_title("Alpha (structural bias strength)")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].legend()

        # 6. Gamma
        axes[1, 2].plot(epochs, [e["gamma"] for e in log], label=f"seed {seed}", marker=".")
        axes[1, 2].axhline(y=0.5, color="gray", linestyle="--", alpha=0.3, label="init")
        axes[1, 2].set_title("Gamma (LCR bias weight)")
        axes[1, 2].set_xlabel("Epoch")
        axes[1, 2].legend()

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"{exp_name.replace('/', '_')}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def _plot_single_seed(path):
    """Plot a single seed JSON file."""
    with open(path) as f:
        data = json.load(f)
    log = data.get("log", [])
    if not log:
        print(f"No training log in {path}")
        return
    epochs = [e["epoch"] for e in log]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    base = os.path.basename(path).replace(".json", "")
    fig.suptitle(base, fontsize=14, fontweight="bold")

    ax_i = 0
    plots = [
        ("train_loss", "Training Loss", None, {}),
        ("val_f1", "Validation Macro-F1", data.get("f1"), {}),
        ("test_f1", "Test Macro-F1", data.get("f1"), {}),
    ]
    for key, title, hline, _ in plots:
        if key not in log[0]:
            continue
        ax = axes[ax_i // 3, ax_i % 3]
        vals = [e[key] for e in log]
        ax.plot(epochs, vals, marker=".", color="steelblue")
        if hline:
            ax.axhline(y=hline, color="gray", linestyle="--", alpha=0.4, label="final")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax_i += 1

    # Per-class
    if "test_f1_neu" in log[0]:
        ax = axes[1, 0]
        ax.plot(epochs, [e["test_f1_neg"] for e in log], label="neg", linestyle="--")
        ax.plot(epochs, [e["test_f1_neu"] for e in log], label="neu", linestyle=":")
        ax.plot(epochs, [e["test_f1_pos"] for e in log], label="pos", linestyle="-")
        ax.set_title("Per-Class Test F1")
        ax.set_xlabel("Epoch")
        ax.legend()

    # Alpha / Gamma
    if "alpha" in log[0]:
        ax = axes[1, 1]
        ax.plot(epochs, [e["alpha"] for e in log], marker=".", color="steelblue")
        ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.4, label="init")
        ax.set_title("Alpha")
        ax.set_xlabel("Epoch")
    if "gamma" in log[0]:
        ax = axes[1, 2]
        ax.plot(epochs, [e["gamma"] for e in log], marker=".", color="steelblue")
        ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.4, label="init")
        ax.set_title("Gamma")
        ax.set_xlabel("Epoch")

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, f"{base}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else sorted([
        d for d in os.listdir(RESULTS_DIR)
        if os.path.isdir(os.path.join(RESULTS_DIR, d)) and d != "plots"
    ])
    for t in targets:
        plot_experiment(t)

    # Summary table
    summary_path = os.path.join(OUTPUT_DIR, "summary_table.txt")
    with open(summary_path, "w") as f:
        f.write(f"{'Experiment':<22} {'Acc':>8} {'F1':>6}  {'Neg':>6} {'Neu':>6} {'Pos':>6}  {'Best Ep':>7}\n")
        f.write("-" * 65 + "\n")
        for t in targets:
            logs = _load_logs(t)
            if logs:
                seed = sorted(logs.keys())[0]
                d = logs[seed]
                f1_pc = d.get("f1_per_class", {})
                f.write(f"{t:<22} {d.get('acc',0):>8.4f} {d.get('f1',0):>6.4f}  "
                        f"{f1_pc.get('neg',0):>6.4f} {f1_pc.get('neu',0):>6.4f} {f1_pc.get('pos',0):>6.4f}  "
                        f"{d.get('best_epoch', '-'):>7}\n")
    print(f"Summary: {summary_path}")