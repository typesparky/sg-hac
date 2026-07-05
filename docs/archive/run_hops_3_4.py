#!/usr/bin/env python3
"""
Quick run of remaining n_hops experiments (3 and 4) to complete the sweep.
"""
import modal
import os
import sys
import torch  # Import at top level

# Modal setup
image = (
    modal.Image.debian_slim()
    .apt_install("python3-pip", "git", "spacy")
    .run_commands("python -m pip install --upgrade pip")
    .pip_install(
        "transformers[torch]==4.45.0",
        "torch==2.3.1",
        "numpy<2.0",
        "spacy-stanza",
        "stanza",
        "tqdm",
        "scikit-learn",
    )
    .run_commands("python -m spacy download en_core_web_sm")
    .add_local_dir("data", "/root/host_data")
    .add_local_python_source("modal_run", "sghac_model", "sghac_model_v3", "sghac_data")
)

vol = modal.Volume.from_name("sg-hac-results", create_if_missing=False)

app = modal.App("sg-hac-n_hops_final")

CLASS_WEIGHTS = {
    "restaurant": torch.tensor([2.0, 1.5, 1.0]),
    "laptop": torch.tensor([2.0, 1.5, 1.0]),
    "mams": torch.tensor([2.0, 1.5, 1.0]),
}

@app.function(
    image=image,
    gpu="T4",
    volumes={"/root/vol": vol},
    timeout=72000,
    memory=16384,
    cpu=2
)
def run_single_experiment(name, ds_name, flags, seed):
    """Run a single seed experiment."""
    import torch
    import json
    import os
    import pickle
    import numpy as np
    from datetime import datetime

    sys.path.insert(0, "/root")

    from sghac_model_v3 import SGHACModelV3
    from sghac_data import get_dataloaders
    from transformers import BertTokenizerFast

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

    R = "/root/vol/results/controlled"

    # Compute hash for cache filename
    def _flags_hash(f):
        import hashlib
        s = sorted(f.items())
        return hashlib.md5(str(s).encode()).hexdigest()[:12]

    # Load B-cache
    cache_path = os.path.join(R, f"b_cache_{ds_name}_{_flags_hash(flags)}.pkl")
    if not os.path.exists(cache_path):
        return {"status": "failed", "error": "B-cache missing"}

    # Load data
    tl, vl, testl = get_dataloaders("/root/host_data", ds_name, tokenizer, val_split=0.2)
    print(f"Train={len(tl)} Val={len(vl)} Test={len(testl)}")

    # Build model
    from modal_run import BASE_CFG
    model_flags = {k: v for k, v in flags.items() if k not in ("freeze_lcr", "freeze_alpha")}
    mflags = dict(
        alpha_init=BASE_CFG["alpha_init"],
        gamma_init=BASE_CFG["gamma_init"],
        n_hops=BASE_CFG["n_hops"],
        delta=BASE_CFG["delta"]
    )
    mflags.update(model_flags)
    model = SGHACModelV3(**mflags).to(device)
    model.load_cache(cache_path)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = torch.nn.CrossEntropyLoss(weight=CLASS_WEIGHTS[ds_name].to(device))

    # Training
    best_val_f1 = 0
    for epoch in range(1, 51):
        model.train()
        avg_loss = 0
        for batch in tl:
            optimizer.zero_grad()
            labels = batch["label"].to(device)
            logits = model(batch)["logits"]
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            avg_loss += loss.item()
        avg_loss /= len(tl)

        # Val
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in vl:
                logits = model(batch)["logits"]
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch["label"].numpy())

        val_f1 = f1_score(all_labels, all_preds, average="macro")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1

        if epoch % 10 == 0:
            print(f"Ep {epoch}: l={avg_loss:.4f} vf={val_f1:.4f}*")

    # Test
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in testl:
            logits = model(batch)["logits"]
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch["label"].numpy())

    from sklearn.metrics import accuracy_score, f1_score
    test_acc = accuracy_score(all_labels, all_preds)
    test_f1 = f1_score(all_labels, all_preds, average="macro")
    test_f1_pc = f1_score(all_labels, all_preds, average=None)

    result = {
        "seed": seed,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "test_f1_pc": test_f1_pc.tolist(),
        "val_f1_best": best_val_f1,
        "status": "done"
    }

    # Save
    out_path = os.path.join(R, f"_{name}_seed{seed}_raw.json")
    with open(out_path, "w") as f:
        json.dump(result, f)

    print(f"[{name}] seed {seed}: acc={test_acc:.4f} f1={test_f1:.4f}")

    return result


@app.local_entrypoint()
def main():
    experiments = [
        ("rest_mult_hops_3", "restaurant", {"injection_mode": "multiplicative", "alpha_init": 1.0, "n_hops": 3}, 42),
        ("rest_mult_hops_4", "restaurant", {"injection_mode": "multiplicative", "alpha_init": 1.0, "n_hops": 4}, 42),
    ]

    print("Running remaining n_hops experiments...")

    for name, ds_name, flags, seed in experiments:
        print(f"\n{name} (n_hops={flags['n_hops']})")
        run_single_experiment.remote(name, ds_name, flags, seed)

    print("\n✓ All experiments complete!")


if __name__ == "__main__":
    import torch
    from sklearn.metrics import f1_score
    main()