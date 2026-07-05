#!/usr/bin/env python3
"""
Simplified ablations - just runs training without precomputation phase.
B-caches are computed on-the-fly per experiment.
"""

import modal, json, os, sys, time, math
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score

# ═══════════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════════
SEED = 42
EPOCHS = 15
BATCH_SIZE = 4
MAX_LEN = 128
VAL_SPLIT = 0.2
PATIENCE = 10

BASE_CFG = dict(
    alpha_init=1.0,
    gamma_init=0.5,
    n_hops=2,
    delta=4,
    structural_lr=5e-3,
    lr=2e-5,
    warmup_ratio=0.1,
    weight_decay=1e-2,
    grad_clip=0.5,
)

CLASS_WEIGHTS = [3.3, 3.3, 1.0]

# ═══════════════════════════════════════════════════════════════════════════════
# CRITICAL EXPERIMENTS (Parallel execution to avoid timeout)
# ═══════════════════════════════════════════════════════════════════════════════
EXPERIMENTS = [
    # Main baseline
    ("rest_hops_2", "restaurant", {**BASE_CFG, "n_hops": 2}, "Hops=2 (baseline)"),
    # Lambda sweep (supervisor requirement)
    ("rest_lambda_1e2", "restaurant", {**BASE_CFG, "weight_decay": 1e-2}, "λ=1e-2 (baseline)"),
    # Baseline comparison
    ("rest_alpha_gamma_0", "restaurant", {**BASE_CFG, "alpha_init": 0.0, "gamma_init": 0.0, "freeze_alpha": True, "freeze_lcr": True}, "α=0,γ=0 frozen"),
    # Missing hops
    ("rest_hops_3", "restaurant", {**BASE_CFG, "n_hops": 3}, "Hops=3"),
    ("rest_hops_4", "restaurant", {**BASE_CFG, "n_hops": 4}, "Hops=4"),
    # Missing lambda values
    ("rest_lambda_1e3", "restaurant", {**BASE_CFG, "weight_decay": 1e-3}, "λ=1e-3"),
    ("rest_lambda_1e1", "restaurant", {**BASE_CFG, "weight_decay": 1e-1}, "λ=1e-1"),
    # Missing primary ablations
    ("rest_alpha_0", "restaurant", {**BASE_CFG, "alpha_init": 0.0, "freeze_alpha": True}, "α=0 frozen"),
    ("rest_gamma_0", "restaurant", {**BASE_CFG, "gamma_init": 0.0, "freeze_lcr": True}, "γ=0 frozen"),
]

# NOTE: rest_hops_1 already completed: Acc=79.10%, F1=69.96%
# Reference: https://modal.com/apps/lprmgbusiness/main/ap-Ecinu5cxT5YF6qfHfwxwuP

print(f"\n{'='*80}")
print(f"SIMPLIFIED ABLATIONS - Run each separately")
print(f"Total: {len(EXPERIMENTS)} experiments")
print(f"{'='*80}\n")

# ═══════════════════════════════════════════════════════════════════════════════
# Modal setup
# ═══════════════════════════════════════════════════════════════════════════════
app = modal.App("sg-hac-simple-ablations")
vol = modal.Volume.from_name("sg-hac-results", create_if_missing=True)
R = "/root/vol/results/simple_ablations"

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-runtime-ubuntu22.04", add_python="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.0.0",
        "spacy>=3.8.0",
        "scikit-learn>=1.5.0",
        "scipy>=1.14.0",
        "numpy>=1.26.0",
    )
    .run_commands("python -m spacy download en_core_web_sm")
    .add_local_dir("data", "/root/host_data")
    .add_local_python_source("run_simple_ablations", "sghac_model", "sghac_model_v3", "sghac_data")
)

def _set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@app.function(image=image, gpu="T4", volumes={"/root/vol": vol}, timeout=72000, memory=16384, cpu=2)
def run_one_experiment(name, ds_name, flags, desc):
    """Run ONE complete experiment."""
    sys.path.insert(0, "/root")
    from sghac_model_v3 import SGHACModelV3
    from sghac_data import get_dataloaders

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

    tl, vl, testl = get_dataloaders(
        "/root/host_data", ds_name, tokenizer,
        max_len=MAX_LEN, batch_size=BATCH_SIZE, val_split=VAL_SPLIT, seed=42,
    )

    os.makedirs(os.path.join(R, name), exist_ok=True)

    _set_seed(SEED)
    print(f"\n{'='*80}")
    print(f"Experiment: {name}")
    print(f"Description: {desc}")
    print(f"Config: {flags}")
    print(f"{'='*80}\n")

    # Build model
    model_only_keys = ["injection_mode", "use_distance_decay", "use_gate", "use_aspect_conditioning",
                      "use_soft_incidence", "use_syntax_only_cluster", "use_complete_linkage",
                      "use_opinion_anchor", "use_no_anchor_filter", "use_learned_cluster_n",
                      "use_multi_scale", "use_syntax_amplify", "layer_delta", "compile", "use_amp",
                      "use_learned_feature_weights", "no_clipping", "no_standardization", "feature_subset",
                      "parser_type", "n_classes", "n_hops", "delta", "alpha_init", "gamma_init"]
    mflags = {k: v for k, v in flags.items() if k in model_only_keys}
    
    model = SGHACModelV3(n_classes=3, use_amp=True, compile=False, **mflags).to(device)

    # Freeze parameters for ablations
    if flags.get("freeze_lcr", False):
        for n, p in model.named_parameters():
            if "gamma" in n:
                p.requires_grad_(False)
        print(f"  LCR gamma frozen at {flags.get('gamma_init', 0.0)}")

    if flags.get("freeze_alpha", False):
        for n, p in model.named_parameters():
            if "alpha_h" in n:
                p.requires_grad_(False)
        print(f"  Structural alpha frozen at {flags.get('alpha_init', 0.0)}")

    # Compute feature stats and B-cache on-the-fly
    print("  Computing feature stats and B-cache...")
    model.compute_feature_stats(tl, device)
    model.precompute_bias_matrices(tl, device)
    model.precompute_bias_matrices(vl, device)
    model.precompute_bias_matrices(testl, device)
    print("  B-cache ready\n")

    # Parameter groups
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    param_groups = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay) and "bert" in n
                    and "alpha" not in n and "gate" not in n and p.requires_grad],
         "weight_decay": flags.get("weight_decay", BASE_CFG["weight_decay"]), "lr": BASE_CFG["lr"], "max_grad_norm": 0.5},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay) and "bert" in n
                    and "alpha" not in n and "gate" not in n and p.requires_grad],
         "weight_decay": 0.0, "lr": BASE_CFG["lr"], "max_grad_norm": 0.5},
        {"params": [p for n, p in model.named_parameters()
                    if "alpha_h" in n or "gate" in n],
         "weight_decay": 0.0, "lr": BASE_CFG["structural_lr"], "max_grad_norm": 0.1},
    ]
    if not flags.get("freeze_lcr", False):
        param_groups.append({"params": [p for n, p in model.named_parameters() if "gamma" in n],
                             "weight_decay": 0.0, "lr": 1e-3, "max_grad_norm": 0.5})

    optimizer = AdamW(param_groups)
    total_steps = len(tl) * EPOCHS
    warmup_steps = int(total_steps * BASE_CFG["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(CLASS_WEIGHTS, device=device))

    best_val_f1 = -1.0; best_epoch = -1; best_state = None; patience_counter = 0
    training_log = []

    for epoch in range(1, EPOCHS + 1):
        model.train(); avg_train_loss = 0.0
        for batch in tl:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            span = batch["aspect_span"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            off = batch.get("offsets")
            raw = batch.get("raw_text", [])
            if off is not None:
                off = off.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                o = model(ids, mask, span, raw, off, labels)
                loss = criterion(o["logits"], labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for g in param_groups for p in g["params"]], BASE_CFG["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            avg_train_loss += loss.item()

        avg_train_loss /= len(tl)

        # Validation
        model.eval()
        val_preds, val_labels = [], []
        val_loss = 0.0
        with torch.no_grad():
            for batch in vl:
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                span = batch["aspect_span"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                off = batch.get("offsets")
                raw = batch.get("raw_text", [])
                if off is not None:
                    off = off.to(device, non_blocking=True)

                with torch.amp.autocast("cuda"):
                    o = model(ids, mask, span, raw, off, labels)
                    loss = criterion(o["logits"], labels)

                val_loss += loss.item()
                preds = torch.argmax(o["logits"], dim=-1).cpu().numpy()
                val_preds.extend(preds)
                val_labels.extend(labels.cpu().numpy())

        val_loss /= len(vl)
        val_acc = accuracy_score(val_labels, val_preds) * 100
        val_f1 = f1_score(val_labels, val_preds, average="macro") * 100

        training_log.append({"epoch": epoch, "train_loss": avg_train_loss, "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1})
        print(f"Epoch {epoch:2d}/{EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:5.2f}% | Val F1: {val_f1:5.2f}%")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    # Test evaluation
    model.load_state_dict(best_state)
    model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for batch in testl:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            span = batch["aspect_span"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            off = batch.get("offsets")
            raw = batch.get("raw_text", [])
            if off is not None:
                off = off.to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                o = model(ids, mask, span, raw, off, labels)

            preds = torch.argmax(o["logits"], dim=-1).cpu().numpy()
            test_preds.extend(preds)
            test_labels.extend(labels.cpu().numpy())

    test_acc = accuracy_score(test_labels, test_preds) * 100
    test_f1 = f1_score(test_labels, test_preds, average="macro") * 100

    # Save results
    result = {
        "test_acc": test_acc,
        "test_f1": test_f1,
        "val_f1": best_val_f1,
        "best_epoch": best_epoch,
        "training_log": training_log,
        "config": flags,
        "seed": SEED,
    }
    
    result_path = os.path.join(R, name, f"{name}_result.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    # Save summary
    summary_path = os.path.join(R, f"_{name}_result.json")
    summary = {"name": name, "description": desc, "dataset": ds_name, "flags": flags, **result}
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*80}")
    print(f"EXPERIMENT {name} COMPLETE")
    print(f"Test Acc: {test_acc:.2f}%")
    print(f"Test F1:  {test_f1:.2f}%")
    print(f"{'='*80}\n")

    return summary

@app.local_entrypoint()
def main():
    print("\n" + "="*80)
    print("SG-HAC CRITICAL EXPERIMENTS - RUNNING IN PARALLEL")
    print("="*80 + "\n")

    print(f"Total experiments: {len(EXPERIMENTS)}")
    print(f"Will run on available GPUs in parallel\n")

    # Spawn all experiments in parallel (non-blocking)
    print(">>> Spawning all experiments...")
    futures = []
    for name, ds_name, flags, desc in EXPERIMENTS:
        print(f"  {name}: {desc}")
        future = run_one_experiment.spawn(name, ds_name, flags, desc)
        futures.append((name, future))
    
    print(f"\n>>> {len(futures)} experiments spawned, waiting for completion...\n")

    # Collect results as they complete
    all_results = []
    for name, future in futures:
        summary = future.get()
        all_results.append(summary)
        print(f"✓ {name}: Acc={summary['test_acc']:.2f}%, F1={summary['test_f1']:.2f}%")

    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETE")
    print("="*80 + "\n")

    print(f"{'Experiment':<25} {'Test Acc':>10} {'Test F1':>10}")
    print("-" * 50)
    for result in sorted(all_results, key=lambda x: x['test_f1'], reverse=True):
        print(f"{result['name']:<25} {result['test_acc']:>9.2f}% {result['test_f1']:>9.2f}%")
    print()

if __name__ == "__main__":
    main()