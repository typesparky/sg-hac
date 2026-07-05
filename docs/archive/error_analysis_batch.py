#!/usr/bin/env python3
"""Batch error analysis for SG-HAC. Run: modal run error_analysis_batch.py"""
import os, sys, json, glob
import modal
app = modal.App("sg-hac-error-analysis")
vol = modal.Volume.from_name("sg-hac-results", create_if_missing=True)
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-runtime-ubuntu22.04", add_python="3.12")
    .env({"MODAL_CACHE_BUST": str(__import__("time").time())})  # Force rebuild
    .pip_install("torch>=2.5.0", "numpy>=1.26.0", "transformers>=5.0.0", "spacy>=3.8.0",
                 "scikit-learn>=1.5.0", "scipy>=1.14.0")
    .run_commands("python -m spacy download en_core_web_sm")
    .add_local_file("error_analysis_batch.py", "/root/error_analysis_batch.py")
    .add_local_file("sghac_model_v3.py", "/root/sghac_model_v3.py")
    .add_local_file("sghac_model.py", "/root/sghac_model.py")
    .add_local_file("sghac_data.py", "/root/sghac_data.py")
    .add_local_dir("data", "/root/host_data")
)


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


@app.function(image=image, gpu="T4", volumes={"/root/vol": vol}, timeout=72000, memory=16384)
def main(dataset: str = "restaurant", seeds: str = "42,43,44"):
    import torch
    import torch.nn as nn
    import spacy
    from transformers import BertTokenizerFast
    sys.path.insert(0, "/root")
    from sghac_model_v3 import SGHACModelV3
    from sghac_data import get_dataloaders

    try:
        nlp = spacy.load("en_core_web_sm")
    except:
        nlp = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}
    VOLUME_PATH = "/root/vol/results/controlled"
    seeds_list = [int(s.strip()) for s in seeds.split(",")]

    def count_clauses(text):
        if nlp is None: return max(1, text.count(",") + 1)
        doc = nlp(text)
        clauses = len(list(doc.sents))
        for sent in doc.sents:
            for token in sent:
                if token.dep_ in ("advcl", "relcl", "ccomp", "xcomp"):
                    clauses += 1
        return max(1, clauses)

    def is_pronominal(text):
        if nlp is None: return False
        pronouns = {"it","they","them","this","that","he","she","its","their"}
        return any(t.text.lower() in pronouns and t.pos_ == "PRON" for t in nlp(text))

    def has_explicit_sentiment(text):
        words = {"good","great","excellent","amazing","wonderful","love","bad","terrible",
                 "awful","hate","worst","poor","nice","okay","disappointing","tasty",
                 "bland","delicious","perfect","friendly","rude","overpriced","expensive"}
        if nlp is None: return None
        return any(t.text.lower() in words for t in nlp(text))

    def get_parse_confidence(text):
        if nlp is None: return 0.5
        doc = nlp(text)
        total = sum(1 for t in doc if not t.is_punct and not t.is_space)
        if total == 0: return 0.0
        content = sum(1 for t in doc if t.pos_ in ("NOUN","VERB","ADJ","ADV"))
        return content / total

    def analyze(model, dataloader):
        model.eval()
        cats = {"correct":0,"neutral_confusion":0,"cross_clause_drift":0,
                "implicit_sentiment":0,"pronominal_aspect":0,"parser_error":0,"other_failure":0}
        examples = {k: [] for k in cats}
        total = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in dataloader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                span = batch["aspect_span"].to(device)
                labels = batch["label"].to(device)
                offs = batch.get("offsets")
                raw = batch.get("raw_text", [""] * ids.shape[0])
                if offs is not None: offs = offs.to(device)
                outputs = model(ids, mask, span, raw, offs)
                preds = outputs["logits"].argmax(dim=-1).cpu().tolist()
                labels_list = labels.cpu().tolist()
                all_preds.extend(preds)
                all_labels.extend(labels_list)
                for i in range(len(preds)):
                    total += 1; tl, pl = labels_list[i], preds[i]
                    text = raw[i] if i < len(raw) else ""
                    ex = {"text": text[:150], "true": LABEL_MAP.get(tl,str(tl)), "pred": LABEL_MAP.get(pl,str(pl))}
                    if pl == tl:
                        cats["correct"] += 1
                        if len(examples["correct"]) < 3: examples["correct"].append(ex)
                        continue
                    clauses = count_clauses(text); is_pro = is_pronominal(text)
                    has_sent = has_explicit_sentiment(text); pc = get_parse_confidence(text)
                    if is_pro:
                        cats["pronominal_aspect"] += 1; tgt = examples["pronominal_aspect"]
                    elif has_sent is False:
                        cats["implicit_sentiment"] += 1; tgt = examples["implicit_sentiment"]
                    elif clauses >= 4:
                        cats["cross_clause_drift"] += 1; tgt = examples["cross_clause_drift"]
                    elif pc < 0.35:
                        cats["parser_error"] += 1; tgt = examples["parser_error"]
                    elif tl == 1 or pl == 1:
                        cats["neutral_confusion"] += 1; tgt = examples["neutral_confusion"]
                    else:
                        cats["other_failure"] += 1; tgt = examples["other_failure"]
                    if len(tgt) < 5: tgt.append(ex)
        return cats, examples, total, all_preds, all_labels

    def load_model(exp_name, seed):
        model_dir = os.path.join(VOLUME_PATH, exp_name)
        pt_files = glob.glob(os.path.join(model_dir, f"{exp_name}_seed{seed}.pt"))
        if not pt_files: return None
        alpha_init = 1.0 if "alpha_100" in exp_name else (0.0 if "alpha_000" in exp_name else 0.5)
        delta = 4
        if "delta_2" in exp_name: delta = 2
        elif "delta_6" in exp_name: delta = 6
        elif "delta_8" in exp_name: delta = 8
        elif "delta_10" in exp_name: delta = 10
        injection_mode = "multiplicative" if "mult" in exp_name or "delta" in exp_name or "gamma" in exp_name or "no_clip" in exp_name or "no_std" in exp_name or "cont_only" in exp_name or "disc_only" in exp_name or "depth_only" in exp_name or "no_neg" in exp_name else "additive"
        gamma_init = 0.0 if "encoder_only" in exp_name or "gamma_000" in exp_name else (0.1 if "gamma_010" in exp_name else (0.5 if "gamma_050" in exp_name else (1.0 if "gamma_100" in exp_name else 0.5)))
        # Ablation flags
        no_clipping = "no_clip" in exp_name
        no_standardization = "no_std" in exp_name
        feature_subset = None
        if "cont_only" in exp_name: feature_subset = "continuous"
        elif "disc_only" in exp_name: feature_subset = "discrete"
        elif "depth_only" in exp_name: feature_subset = "depth_dep"
        elif "no_neg" in exp_name: feature_subset = "no_neg"
        freeze_lcr = "gamma_000" in exp_name
        freeze_alpha = "no_bs" in exp_name
        model = SGHACModelV3(n_classes=3, n_hops=2, delta=delta, alpha_init=alpha_init,
                              gamma_init=gamma_init, injection_mode=injection_mode, use_amp=True,
                              no_clipping=no_clipping, no_standardization=no_standardization,
                              feature_subset=feature_subset).to(device)
        if freeze_lcr:
            for n, p in model.named_parameters():
                if "gamma" in n: p.requires_grad_(False)
        if freeze_alpha:
            for n, p in model.named_parameters():
                if "alpha_h" in n: p.requires_grad_(False)
        ckpt = torch.load(pt_files[0], map_location=device)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        return model
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    tl, vl, testl = get_dataloaders("/root/host_data", dataset, tokenizer, max_len=128, batch_size=4, val_split=0.2)

    experiments = []
    for d in sorted(os.listdir(VOLUME_PATH)):
        exp_dir = os.path.join(VOLUME_PATH, d)
        if not os.path.isdir(exp_dir) or d == "plots": continue
        pt_files = glob.glob(os.path.join(exp_dir, f"{d}_seed*.pt"))
        if pt_files:
            exp_seeds = sorted(set(int(os.path.basename(f).replace(f"{d}_seed","").replace(".pt","")) for f in pt_files))
            experiments.append((d, exp_seeds))

    print(f"Found {len(experiments)} experiments")
    for n, s in experiments: print(f"  {n}: seeds {s}")

    all_results = {}
    for exp_name, exp_seeds in experiments:
        print(f"\nAnalyzing: {exp_name}")
        seed_results = {}
        for seed in exp_seeds:
            if seed not in seeds_list: continue
            model = load_model(exp_name, seed)
            if model is None:
                print(f"  Seed {seed}: NO .pt file found, skipping")
                continue
            print(f"  Seed {seed}...", end=" ", flush=True)
            cats, examples, total, all_preds, all_labels = analyze(model, testl)
            acc = cats["correct"] / total
            print(f"Acc={acc:.4f}")
            # Compute confusion matrix
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
            seed_results[str(seed)] = {
                "total": total, "correct": cats["correct"], "accuracy": acc,
                "confusion_matrix": cm.tolist(),
                "error_categories": {k: {"count": v} for k, v in cats.items() if k != "correct"},
                "examples": {k: v for k, v in examples.items()},
            }
            del model; torch.cuda.empty_cache()
        if seed_results: all_results[exp_name] = seed_results

    out_path = os.path.join(VOLUME_PATH, f"error_analysis_{dataset}.json")
    with open(out_path, "w") as f: json.dump(all_results, f, indent=2)
    print(f"\nSaved: {out_path}")

    print(f"\n{'='*100}")
    print(f"ERROR ANALYSIS — {dataset.upper()}")
    print(f"{'='*100}")
    print(f"{'Experiment':<25} {'Acc':>6} {'Err%':>6} {'NeutConf':>10} {'CrossCl':>10} {'ImplSent':>10} {'Pronom':>8} {'Parse':>7}")
    print(f"{'─'*100}")
    for en, sr in all_results.items():
        aa = _mean([s["accuracy"] for s in sr.values()])
        ae = _mean([1-s["accuracy"] for s in sr.values()])
        ac = {}
        for c in ["neutral_confusion","cross_clause_drift","implicit_sentiment","pronominal_aspect","parser_error"]:
            vals = [s["error_categories"].get(c,{}).get("count",0)/max(1,s["total"]-s["correct"])*100 for s in sr.values()]
            ac[c] = _mean(vals)
        print(f"{en:<25} {aa:>6.3f} {ae*100:>5.1f}% {ac['neutral_confusion']:>9.1f}% {ac['cross_clause_drift']:>9.1f}% {ac['implicit_sentiment']:>9.1f}% {ac['pronominal_aspect']:>7.1f}% {ac['parser_error']:>6.1f}%")


@app.local_entrypoint()
def run_main():
    main.remote("restaurant", "42")  # Just seed 42 (only checkpoint we have)
