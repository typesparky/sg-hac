#!/usr/bin/env python3
"""
Final ablations for thesis - focused run for July 5 deadline.

Experiments:
  1. Hops: 1, 2, 3, 4 (Restaurant, 1 seed)
  2. Lambda: 1e-3, 1e-2, 1e-1 (Restaurant, 1 seed)
  3. Primary ablations: α=0, γ=0 (Restaurant, 1 seed)

Estimated time: ~4 hours total on Modal T4 × 4 (parallel)
"""

import modal, json, os, sys, time, math, hashlib, pickle
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score

# ═══════════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════════
SEEDS = [42]  # Single seed for ablations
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
    weight_decay=1e-2,  # λ = 10⁻²
    grad_clip=0.5,
)

CLASS_WEIGHTS = [3.3, 3.3, 1.0]  # neg, neu, pos (inverse freq)

# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENTS
# ═══════════════════════════════════════════════════════════════════════════════
EXPERIMENTS = [
    # ═══════════════════════════════════════════════════════════════════════════
    # 1. HOPS ABLATION (Restaurant)
    # ═══════════════════════════════════════════════════════════════════════════
    ("rest_hops_1", "restaurant",
     {**BASE_CFG, "n_hops": 1},
     SEEDS,
     "Hops=1 (1 refinement)"),

    ("rest_hops_2", "restaurant",
     {**BASE_CFG, "n_hops": 2},
     SEEDS,
     "Hops=2 (baseline)"),

    ("rest_hops_3", "restaurant",
     {**BASE_CFG, "n_hops": 3},
     SEEDS,
     "Hops=3 (3 refinements)"),

    ("rest_hops_4", "restaurant",
     {**BASE_CFG, "n_hops": 4},
     SEEDS,
     "Hops=4 (4 refinements)"),

    # ═══════════════════════════════════════════════════════════════════════════
    # 2. LAMBDA ABLATION (Restaurant)
    # ═══════════════════════════════════════════════════════════════════════════
    ("rest_lambda_1e3", "restaurant",
     {**BASE_CFG, "weight_decay": 1e-3},
     SEEDS,
     "λ=1e-3 (10× lower)"),

    ("rest_lambda_1e2", "restaurant",
     {**BASE_CFG, "weight_decay": 1e-2},
     SEEDS,
     "λ=1e-2 (baseline)"),

    ("rest_lambda_1e1", "restaurant",
     {**BASE_CFG, "weight_decay": 1e-1},
     SEEDS,
     "λ=1e-1 (10× higher)"),

    # ═══════════════════════════════════════════════════════════════════════════
    # 3. PRIMARY ABLATIONS (α=0 frozen, γ=0 frozen)
    # ═══════════════════════════════════════════════════════════════════════════
    # NOTE: freeze_alpha and freeze_lcr prevent parameters from being updated
    #       This ensures they remain at their init values during training

    # α=0 (frozen): No structural bias in BERT attention layers
    ("rest_alpha_0", "restaurant",
     {**BASE_CFG, "alpha_init": 0.0, "freeze_alpha": True},
     SEEDS,
     "α=0 frozen (no BERT structural bias)"),

    # γ=0 (frozen): No structural bias in LCR-Rot++ classification head
    ("rest_gamma_0", "restaurant",
     {**BASE_CFG, "gamma_init": 0.0, "freeze_lcr": True},
     SEEDS,
     "γ=0 frozen (no LCR-Rot++ structural bias)"),

    # α=0, γ=0 (both frozen): No structural bias anywhere
    ("rest_alpha_gamma_0", "restaurant",
     {**BASE_CFG, "alpha_init": 0.0, "gamma_init": 0.0, "freeze_alpha": True, "freeze_lcr": True},
     SEEDS,
     "α=0, γ=0 frozen (no structural bias anywhere)"),
]

print(f"\n{'='*80}")
print(f"FINAL ABLATIONS FOR THESIS")
print(f"{'='*80}")
print(f"Total experiments: {len(EXPERIMENTS)}")
print(f"Seeds per experiment: {SEEDS}")
print(f"Estimated time: ~{len(EXPERIMENTS) * 0.75:.1f} hours (parallel on 4 GPUs)\n")

for name, ds, flags, seeds, desc in EXPERIMENTS:
    freeze_info = []
    if flags.get("freeze_alpha", False):
        freeze_info.append(f"α={flags['alpha_init']:.0f} frozen")
    if flags.get("freeze_lcr", False):
        freeze_info.append(f"γ={flags['gamma_init']:.0f} frozen")
    if freeze_info:
        desc = f"{desc} ({', '.join(freeze_info)})"
    print(f"  {name:25s} {desc:45s} seed={seeds[0]}")

print(f"\n{'='*80}\n")

# ═══════════════════════════════════════════════════════════════════════════════
# Modal setup
# ═══════════════════════════════════════════════════════════════════════════════
app = modal.App("sg-hac-final-ablations")
vol = modal.Volume.from_name("sg-hac-results", create_if_missing=True)
R = "/root/vol/results/final_ablations"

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
    .add_local_python_source("run_final_ablations", "sghac_model", "sghac_model_v3", "sghac_data")
)

def _flags_hash(flags: dict) -> str:
    s = json.dumps(sorted(flags.items()), sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:10]

def _set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1: Precompute B-caches
# ═══════════════════════════════════════════════════════════════════════════════
@app.function(image=image, gpu="T4", volumes={"/root/vol": vol}, timeout=7200, memory=16384, cpu=2)
def precompute_all_caches():
    """Compute all B-caches once."""
    sys.path.insert(0, "/root")
    from sghac_model_v3 import SGHACModelV3
    from sghac_data import get_dataloaders

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    os.makedirs(R, exist_ok=True)

    # Group experiments by (dataset, flags_hash)
    cache_groups: dict = {}
    for name, ds_name, flags, exp_seeds, desc in EXPERIMENTS:
        fh = _flags_hash(flags)
        cache_path = os.path.join(R, f"b_cache_{ds_name}_{fh}.pkl")
        if cache_path not in cache_groups:
            cache_groups[cache_path] = (ds_name, flags)

    # Load datasets once
    datasets = {}
    for ds_name in ["restaurant", "laptop", "mams"]:
        try:
            tl, vl, testl = get_dataloaders(
                "/root/host_data", ds_name, tokenizer,
                max_len=MAX_LEN, batch_size=BATCH_SIZE, val_split=VAL_SPLIT, seed=42,
            )
            datasets[ds_name] = (tl, vl, testl)
        except FileNotFoundError:
            datasets[ds_name] = None

    # Compute each unique B-cache
    for cache_path, (ds_name, flags) in sorted(cache_groups.items()):
        if os.path.exists(cache_path):
            print(f"  EXISTS: {os.path.basename(cache_path)}")
            continue

        loaders = datasets.get(ds_name)
        if loaders is None:
            print(f"  SKIP: {ds_name} not available")
            continue

        print(f"  COMPUTING: {ds_name} flags={flags} ...")
        tl, vl, testl = loaders

        # Model-only parameters (filter out training config)
        model_only_keys = ["injection_mode", "use_distance_decay", "use_gate", "use_aspect_conditioning",
                          "use_soft_incidence", "use_syntax_only_cluster", "use_complete_linkage",
                          "use_opinion_anchor", "use_no_anchor_filter", "use_learned_cluster_n",
                          "use_multi_scale", "use_syntax_amplify", "layer_delta", "compile", "use_amp",
                          "use_learned_feature_weights", "no_clipping", "no_standardization", "feature_subset",
                          "parser_type", "n_classes", "n_hops", "delta", "alpha_init", "gamma_init"]

        mflags = {k: v for k, v in flags.items() if k in model_only_keys}

        model = SGHACModelV3(**mflags).to(device)
        model.compute_feature_stats(tl, device)
        model.precompute_bias_matrices(tl, device)
        model.precompute_bias_matrices(vl, device)
        model.precompute_bias_matrices(testl, device)
        model.save_cache(cache_path)
        del model
        torch.cuda.empty_cache()
        vol.commit()
        print(f"  SAVED: {cache_path}")

    print(f"\nAll {len(cache_groups)} B-caches ready!")
    return list(cache_groups.keys())

# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2: Run experiments (parallel)
# ═══════════════════════════════════════════════════════════════════════════════
@app.function(image=image, gpu="T4", volumes={"/root/vol": vol}, timeout=72000, memory=16384, cpu=2)
def run_experiment(name, ds_name, flags, exp_seeds, cw, desc):
    """Run a single experiment across all seeds."""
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

    results = {}

    for seed in exp_seeds:
        _set_seed(seed)
        print(f"\n{'='*80}")
        print(f"Experiment: {name}")
        print(f"Description: {desc}")
        print(f"Seed: {seed}")
        print(f"Flags: {flags}")
        print(f"{'='*80}")

        # Load precomputed cache
        fh = _flags_hash(flags)
        cache_path = os.path.join(R, f"b_cache_{ds_name}_{fh}.pkl")

        # Build model
        model = SGHACModelV3(n_classes=3, use_amp=True, compile=False, **flags).to(device)

        # Freeze parameters for ablations
        if flags.get("freeze_lcr", False):
            for n, p in model.named_parameters():
                if "gamma" in n:
                    p.requires_grad_(False)
            print(f"  LCR gamma frozen at {flags.get('gamma_init', 0.0)} (no LCR bias training)")

        if flags.get("freeze_alpha", False):
            for n, p in model.named_parameters():
                if "alpha_h" in n:
                    p.requires_grad_(False)
            print(f"  Structural alpha frozen at {flags.get('alpha_init', 0.0)} (no BERT bias training)")

        if os.path.exists(cache_path):
            print(f"Loading B-cache from {cache_path}")
            model.load_cache(cache_path)
        else:
            print("Precomputing B-cache on-the-fly (should not happen!)")
            model.compute_feature_stats(tl, device)
            model.precompute_bias_matrices(tl, device)
            model.precompute_bias_matrices(vl, device)
            model.precompute_bias_matrices(testl, device)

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
        # Only add gamma to optimizer if not frozen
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

        criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, device=device) if cw else None)

        best_val_acc = -1.0; best_epoch = -1; best_state = None; patience_counter = 0
        training_log = []; start = time.time()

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
                torch.nn.utils.clip_grad_norm_(
                    [p for g in param_groups for p in g["params"]], BASE_CFG["grad_clip"]
                )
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

            training_log.append({
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1": val_f1,
            })

            print(f"Epoch {epoch:2d}/{EPOCHS} | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val Acc: {val_acc:5.2f}% | "
                  f"Val F1:  {val_f1:5.2f}%")

            # Early stopping on val F1
            if val_f1 > best_val_acc:
                best_val_acc = val_f1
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

        results[seed] = {
            "test_acc": test_acc,
            "test_f1": test_f1,
            "val_f1": best_val_acc,
            "best_epoch": best_epoch,
            "training_log": training_log,
            "config": flags,
        }

        # Save per-seed result
        result_path = os.path.join(R, name, f"{name}_seed{seed}.json")
        with open(result_path, "w") as f:
            json.dump(results[seed], f, indent=2)
        print(f"\nSeed {seed} completed: Test Acc={test_acc:.2f}%, Test F1={test_f1:.2f}%")

        del model
        torch.cuda.empty_cache()

    # Save summary
    summary_path = os.path.join(R, f"_{name}_result.json")
    summary = {
        "name": name,
        "description": desc,
        "dataset": ds_name,
        "flags": flags,
        "seeds": list(results.keys()),
        "test_acc": np.mean([r["test_acc"] for r in results.values()]),
        "test_f1": np.mean([r["test_f1"] for r in results.values()]),
        "results": results,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*80}")
    print(f"EXPERIMENT {name} COMPLETE")
    print(f"Test Acc: {summary['test_acc']:.2f}%")
    print(f"Test F1:  {summary['test_f1']:.2f}%")
    print(f"{'='*80}\n")

    return summary

# ═══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════════
@app.local_entrypoint()
def main():
    print("\n" + "="*80)
    print("SG-HAC FINAL ABLATIONS FOR THESIS")
    print("="*80 + "\n")

    # Phase 1: Precompute B-caches
    print("PHASE 1: Precomputing B-caches...")
    cache_keys = precompute_all_caches.remote()
    print(f"B-caches ready: {len(cache_keys)}\n")

    # Phase 2: Run experiments in parallel
    print("PHASE 2: Running experiments...")
    futures = []
    for name, ds_name, flags, exp_seeds, desc in EXPERIMENTS:
        cw = CLASS_WEIGHTS if ds_name == "restaurant" else None
        future = run_experiment.spawn(name, ds_name, flags, exp_seeds, cw, desc)
        futures.append((name, future))

    # Collect results
    all_results = {}
    for name, future in futures:
        result = future.get()
        all_results[name] = result
        print(f"✓ {name}: Acc={result['test_acc']:.2f}%, F1={result['test_f1']:.2f}%")

    # Final summary
    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETE")
    print("="*80 + "\n")

    print(f"{'Experiment':<25} {'Test Acc':>10} {'Test F1':>10}")
    print("-" * 50)
    for name, result in sorted(all_results.items()):
        print(f"{name:<25} {result['test_acc']:>9.2f}% {result['test_f1']:>9.2f}%")
    print()

if __name__ == "__main__":
    main()