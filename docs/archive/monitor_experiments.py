#!/usr/bin/env python3
"""Monitor Modal experiment progress."""

import subprocess
import time
import re

APP_ID = "ap-bnBZnw51zIx6uuBCRerWYR"

print(f"Monitoring experiments: {APP_ID}")
print("=" * 80)
print()

completed = {}
last_status = {}

while True:
    try:
        result = subprocess.run(
            ["modal", "app", "logs", APP_ID, "--tail", "100"],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        logs = result.stdout
        
        # Parse logs
        current_status = {}
        
        for exp in ["rest_hops_2", "rest_lambda_1e2", "rest_alpha_gamma_0"]:
            # Check if experiment has completed
            if f"EXPERIMENT {exp} COMPLETE" in logs:
                if exp not in completed:
                    # Extract results
                    match = re.search(rf"Test Acc: ([\d.]+).*Test F1:\s+([\d.]+)", logs)
                    if match:
                        acc, f1 = match.groups()
                        completed[exp] = (float(acc), float(f1))
                        print(f"✓ {exp} COMPLETE: Acc={acc}%, F1={f1}%")
                        current_status[exp] = "DONE"
            else:
                # Check current epoch
                epoch_match = re.search(rf"Experiment: {exp}\s*\(.*?\).*?Epoch\s+(\d+)/", logs, re.DOTALL)
                if epoch_match:
                    epoch = epoch_match.group(1)
                    current_status[exp] = f"Epoch {epoch}"
                else:
                    # Check if computing B-cache
                    if f"Computing feature stats and B-cache" in logs and exp not in last_status:
                        current_status[exp] = "Computing B-cache"
                    else:
                        current_status[exp] = "Initializing"
        
        # Print summary
        print(f"\r{' ' * 80}", end="")
        status_line = " | ".join([f"{exp}: {current_status.get(exp, '...')}" for exp in ["rest_hops_2", "rest_lambda_1e2", "rest_alpha_gamma_0"]])
        print(f"\r{status_line}", end="", flush=True)
        
        # Check if all complete
        if len(completed) == 3:
            print("\n\n" + "=" * 80)
            print("ALL EXPERIMENTS COMPLETE!")
            print("=" * 80)
            print(f"\n{'Experiment':<25} {'Test Acc':>10} {'Test F1':>10}")
            print("-" * 50)
            for exp in sorted(completed.keys()):
                acc, f1 = completed[exp]
                print(f"{exp:<25} {acc:>9.2f}% {f1:>9.2f}%")
            
            # Add rest_hops_1 (already completed earlier)
            print("-" * 50)
            print(f"{'rest_hops_1 (completed earlier)':<25} {'79.10':>9}% {'69.96':>9}%")
            print()
            break
        
        time.sleep(30)
        
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped by user")
        break
    except subprocess.TimeoutExpired:
        print("\nTimeout checking logs, retrying...")
        time.sleep(5)
        continue
    except Exception as e:
        print(f"\nError: {e}")
        time.sleep(10)
        continue