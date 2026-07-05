#!/usr/bin/env python3
"""
Unified SG-HAC experiment runner for Modal.

Two-phase execution:
  Phase 1: Precompute all B-caches (sequential, 1 T4, ~25 min)
  Phase 2: Train experiments in parallel (N T4s, ~2-4 hr wall time)

Cost: ~$24 total ($0.40/hr/T4 × ~60 GPU-hours + ~$0.17 precompute)
"""

import modal, json, os, sys, time, math, hashlib, pickle
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score

# ── Config ───────────────────────────────────────────────────────────────────
SEEDS         = [42]  # Default 1 seed; override per-exp below
EPOCHS        = 15
BATCH_SIZE    = 4
MAX_LEN       = 128
VAL_SPLIT     = 0.2  # Increased from 0.1 for more stable val F1 (neutral class)
PATIENCE      = 10

BASE_CFG = dict(
    alpha_init=0.5,
    gamma_init=0.5,
    n_hops=2,
    delta=4,
    structural_lr=5e-3,
    lr=2e-5,
    warmup_ratio=0.1,
    weight_decay=0.01,
    grad_clip=0.5,
)

# Computed from training data: neg=18.9%, neu=18.8%, pos=62.3% → inverse freq normalized
CLASS_WEIGHTS = [3.3, 3.3, 1.0]

EXPERIMENTS = [
    # ═══════════════════════════════════════════════════════════════════════════
    # BASELINE: Golden model — multiplicative α=1.0, n_hops=2 (currently running)
    # ═══════════════════════════════════════════════════════════════════════════
    ("rest_mult_hops_2", "restaurant", {"injection_mode": "multiplicative", "alpha_init": 1.0, "n_hops": 2}, [42],
     "Multiplicative α=1.0, n_hops=2 (baseline)"),

    # ═══════════════════════════════════════════════════════════════════════════
    # n_hops sweep: test effect of number of rotatory attention hops
    # ═══════════════════════════════════════════════════════════════════════════
    ("rest_mult_hops_1", "restaurant", {"injection_mode": "multiplicative", "alpha_init": 1.0, "n_hops": 1}, [42],
     "Multiplicative α=1.0, n_hops=1 (1 hop)"),
    ("rest_mult_hops_3", "restaurant", {"injection_mode": "multiplicative", "alpha_init": 1.0, "n_hops": 3}, [42],
     "Multiplicative α=1.0, n_hops=3 (3 hops)"),
    ("rest_mult_hops_4", "restaurant", {"injection_mode": "multiplicative", "alpha_init": 1.0, "n_hops": 4}, [42],
     "Multiplicative α=1.0, n_hops=4 (4 hops)"),
]

# ═══════════════════════════════════════════════════════════════════════════════
# Modal app and image definition
# ═══════════════════════════════════════════════════════════════════════════════
app = modal.App("sg-hac-unified")
vol = modal.Volume.from_name("sg-hac-results", create_if_missing=True)
R = "/root/vol/results/controlled"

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
    .add_local_python_source("modal_run", "sghac_model", "sghac_model_v3", "sghac_data")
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
# PHASE 1: Precompute all B-caches (sequential, reuses one T4 for ~25 min)
# ═══════════════════════════════════════════════════════════════════════════════
@app.function(image=image, gpu="T4", volumes={"/root/vol": vol}, timeout=7200, memory=16384, cpu=2)
def precompute_all_caches():
    """Compute all B-caches once. Saves ~$2 vs each GPU doing it separately."""
    sys.path.insert(0, "/root")

    from sghac_model_v3 import SGHACModelV3
    from sghac_data import get_dataloaders

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    os.makedirs(R, exist_ok=True)

    # Group experiments by (dataset, flags) — same cache = same (dataset, flags_hash)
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
        model_flags = {k: v for k, v in flags.items() if k not in ("freeze_lcr", "freeze_alpha")}
        mflags = dict(alpha_init=BASE_CFG["alpha_init"],
                      gamma_init=BASE_CFG["gamma_init"],
                      n_hops=BASE_CFG["n_hops"],
                      delta=BASE_CFG["delta"])
        mflags.update(model_flags)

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
# PHASE 2: Run individual experiment (parallelizable)
# ═══════════════════════════════════════════════════════════════════════════════
@app.function(image=image, gpu="T4", volumes={"/root/vol": vol}, timeout=72000, memory=16384, cpu=2)
def run_experiment(name, ds_name, flags, exp_seeds, cw, desc):
    """Run a single experiment across all seeds. Call via spawn/map for parallelism."""
    sys.path.insert(0, "/root")

    from sghac_model_v3 import SGHACModelV3
    from sghac_data import get_dataloaders

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

    # Load B-cache
    cache_path = os.path.join(R, f"b_cache_{ds_name}_{_flags_hash(flags)}.pkl")
    if os.path.exists(cache_path):
        print(f"[{name}] Loading B-cache...")
        cache = cache_path  # Pass path, not dict
    else:
        print(f"[{name}] ERROR: B-cache not found at {cache_path}")
        return {"status": "failed", "error": "B-cache missing", "desc": desc}

    # Load data
    tl, vl, testl = get_dataloaders(
        "/root/host_data", ds_name, tokenizer,
        max_len=MAX_LEN, batch_size=BATCH_SIZE, val_split=VAL_SPLIT, seed=42,
    )
    train_size = len(tl.dataset) if hasattr(tl.dataset, "__len__") else "N/A"
    val_size = len(vl.dataset) if hasattr(vl.dataset, "__len__") else "N/A"
    test_size = len(testl.dataset) if hasattr(testl.dataset, "__len__") else "N/A"

    print(f"  Train={train_size} Val={val_size} Test={test_size}")

    # Train per seed
    seed_results = []
    for seed in exp_seeds:
        _set_seed(seed)
        print(f"\n  [{name}] seed {seed}")

        # Setup model
        model_flags = {k: v for k, v in flags.items() if k not in ("freeze_lcr", "freeze_alpha")}
        mflags = dict(alpha_init=BASE_CFG["alpha_init"],
                      gamma_init=BASE_CFG["gamma_init"],
                      n_hops=BASE_CFG["n_hops"],
                      delta=BASE_CFG["delta"])
        mflags.update(model_flags)

        model = SGHACModelV3(**mflags).to(device)
        model.load_cache(cache)

        # Freeze params if requested
        if "freeze_lcr" in flags and flags["freeze_lcr"]:
            for n, p in model.named_parameters():
                if "gamma" in n:
                    p.requires_grad_(False)
            print(f"  LCR gamma frozen at 0 (no LCR bias training)")

        if "freeze_alpha" in flags and flags["freeze_alpha"]:
            for n, p in model.named_parameters():
                if "alpha_h" in n:
                    p.requires_grad_(False)
            print(f"  Structural alpha frozen at {flags.get('alpha_init', 0.0)} (no BERT bias training)")

        # Optimizer
        no_decay = ["bias", "LayerNorm.weight"]
        param_groups = [
            {"params": [p for n, p in model.named_parameters()
                        if not any(nd in n for nd in no_decay) and "bert" in n
                        and "alpha" not in n and "gate" not in n and p.requires_grad],
             "weight_decay": BASE_CFG["weight_decay"], "lr": BASE_CFG["lr"], "max_grad_norm": 0.5},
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

        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(cw, device=device) if cw else None
        )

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
                    o = model(ids, mask, span, raw, off)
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

            # Val
            model.eval()
            vp, vl_ = [], []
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
                    o = model(ids, mask, span, raw, off)
                    vp.extend(o["logits"].argmax(dim=-1).cpu().numpy())
                    vl_.extend(labels.cpu().numpy())

            val_acc = accuracy_score(vl_, vp)
            val_f1 = f1_score(vl_, vp, average="macro")
            val_f1_pc = f1_score(vl_, vp, average=None)
            am = model.alpha_h.data.mean().item()
            gv = model.lcr_rot.gamma.data.item() if hasattr(model.lcr_rot, "gamma") else 0

            # Test eval each epoch
            tp, tl_ = [], []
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
                    o = model(ids, mask, span, raw, off)
                    tp.extend(o["logits"].argmax(dim=-1).cpu().numpy())
                    tl_.extend(labels.cpu().numpy())
            te_acc = accuracy_score(tl_, tp)
            te_f1 = f1_score(tl_, tp, average="macro")
            te_f1_pc = f1_score(tl_, tp, average=None)

            training_log.append({"epoch": epoch, "train_loss": round(avg_train_loss, 4),
                                "val_acc": round(val_acc, 4), "val_f1": round(val_f1, 4),
                                "val_f1_neg": round(val_f1_pc[0], 4), "val_f1_neu": round(val_f1_pc[1], 4), "val_f1_pos": round(val_f1_pc[2], 4),
                                "test_acc": round(te_acc, 4), "test_f1": round(te_f1, 4),
                                "test_f1_neg": round(te_f1_pc[0], 4), "test_f1_neu": round(te_f1_pc[1], 4), "test_f1_pos": round(te_f1_pc[2], 4),
                                "alpha": round(am, 4), "gamma": round(gv, 4)})

            imp = "*" if val_acc > best_val_acc else ""
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1

            print(f"    Ep {epoch:2d}: l={avg_train_loss:.4f} va={val_acc:.4f} vf={val_f1:.4f} te={te_acc:.4f}/{te_f1:.4f} n={te_f1_pc[1]:.4f} a={am:.3f} g={gv:.3f}{imp}", flush=True)
            if patience_counter >= PATIENCE:
                print(f"    Early stopping at epoch {epoch}", flush=True)
                break

        if best_state:
            model.load_state_dict(best_state)

        # Final test
        model.eval()
        tp, tl_ = [], []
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
                o = model(ids, mask, span, raw, off)
                tp.extend(o["logits"].argmax(dim=-1).cpu().numpy())
                tl_.extend(labels.cpu().numpy())
        acc = accuracy_score(tl_, tp)
        f1 = f1_score(tl_, tp, average="macro")
        f1_pc = f1_score(tl_, tp, average=None)

        elapsed = time.time() - start
        print(f"  [{name}] seed {seed}: acc={acc:.4f} f1={f1:.4f} neu={f1_pc[1]:.4f} ({elapsed/60:.0f}min)", flush=True)

        # Save per-seed
        sd = os.path.join(R, name)
        os.makedirs(sd, exist_ok=True)
        with open(os.path.join(sd, f"{name}_seed{seed}.json"), "w") as fh:
            json.dump({"acc": acc, "f1": f1, "f1_pc": f1_pc.tolist(),
                       "best_epoch": best_epoch, "gamma": gv,
                       "log": training_log}, fh, indent=2)

        # Save model checkpoint for error analysis
        if best_state:
            ckpt_path = os.path.join(sd, f"{name}_seed{seed}.pt")
            torch.save({"model_state_dict": best_state, "best_epoch": best_epoch}, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

        vol.commit()

        del model, optimizer, scheduler, best_state
        torch.cuda.empty_cache()

        seed_results.append({"acc": acc, "f1": f1, "f1_pc": f1_pc.tolist(),
                             "best_epoch": best_epoch, "gamma": gv,
                             "log": training_log})

    # Aggregate
    if seed_results:
        accs = [s["acc"] for s in seed_results]
        f1s = [s["f1"] for s in seed_results]
        f1_pc_list = [s["f1_pc"] for s in seed_results]
        f1_pc_mean = [np.mean([p[i] for p in f1_pc_list]) for i in range(3)]

        result = {
            "mean": {"acc": round(float(np.mean(accs)), 4), "f1": round(float(np.mean(f1s)), 4),
                     "f1_pc": [round(x, 4) for x in f1_pc_mean]},
            "std": {"acc": round(float(np.std(accs)), 4), "f1": round(float(np.std(f1s)), 4)},
            "desc": desc, "status": "done",
        }
    else:
        result = {"status": "failed", "error": "no seeds completed", "desc": desc}

    # Save experiment result
    with open(os.path.join(R, f"_{name}_result.json"), "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    vol.commit()
    return result

# ═══════════════════════════════════════════════════════════════════════════════
# LOCAL ENTRYPOINT
# ═══════════════════════════════════════════════════════════════════════════════
@app.local_entrypoint()
def main(names=None, max_parallel=2, skip_precompute=False):
    if names:
        selected = [n.strip() for n in names.split(",")]
        experiments = [e for e in EXPERIMENTS if e[0] in selected]
        if not experiments:
            print("No matching experiments. Available:")
            for e in EXPERIMENTS:
                print(f"  {e[0]}  -- {e[4]}")
            return
    else:
        experiments = EXPERIMENTS[:]

    import datetime
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    total_runs = sum(len(e[3]) for e in experiments)
    print(f"SG-HAC Unified Runner — {ts}")
    print(f"  Experiments: {len(experiments)}")
    print(f"  Seeds: {len(SEEDS)} per exp = {total_runs} runs total")
    print(f"  Max parallel: {max_parallel}")
    print(f"  Skip precompute: {skip_precompute}")

    # Phase 2: Run experiments in parallel
    print("\n═══ Phase 2: Running experiments ═══")
    futures = []
    for i, (name, ds_name, flags, exp_seeds, desc) in enumerate(experiments):
        print(f"\n[{i+1}/{len(experiments)}] {name}: {desc}")
        print(f"  Dataset: {ds_name}")
        print(f"  Seeds: {exp_seeds}")
        print(f"  Flags: {flags}")

        f = run_experiment.spawn(name, ds_name, flags, exp_seeds, CLASS_WEIGHTS, desc)
        futures.append(f)

        # Limit concurrency
        if (i + 1) % max_parallel == 0:
            for f in futures:
                f.get()
            futures = []

    # Wait for remaining
    for f in futures:
        f.get()

    print("\n✓ All experiments complete!")