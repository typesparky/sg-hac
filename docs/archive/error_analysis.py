#!/usr/bin/env python3
"""
Run error analysis on Modal. Execute with:
    modal run error_analysis.py

Or interactively in a Modal container.
"""
import os, sys, json, glob
import numpy as np
import torch
import torch.nn as nn

# Add project root to path
sys.path.insert(0, "/root")
sys.path.insert(0, "/root/host_data/../")

from sghac_model_v3 import SGHACModelV3
from sghac_data import SGHACDataset, get_dataloaders

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    print(f"spaCy loaded: {nlp.meta['name']}")
except Exception as e:
    print(f"spaCy not available: {e}")
    nlp = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}


def count_clauses(text):
    """Count clauses using spaCy."""
    if nlp is None:
        return max(1, text.count(",") + text.count(" and ") + text.count(" but ") + 1)
    doc = nlp(text)
    clauses = len(list(doc.sents))
    for sent in doc.sents:
        for token in sent:
            if token.dep_ in ("advcl", "relcl", "ccomp", "xcomp"):
                clauses += 1
    return max(1, clauses)


def is_pronominal(text):
    """Check if aspect is a pronoun."""
    if nlp is None:
        return False
    doc = nlp(text)
    pronouns = {"it", "they", "them", "this", "that", "these", "those", "he", "she", "its", "their", "him", "her"}
    for token in doc:
        if token.text.lower() in pronouns and token.pos_ == "PRON":
            return True
    return False


def has_explicit_sentiment(text):
    """Check for explicit sentiment words."""
    sentiment_words = {
        "good", "great", "excellent", "amazing", "wonderful", "fantastic", "love", "loved",
        "bad", "terrible", "awful", "horrible", "hate", "hated", "worst", "poor",
        "nice", "fine", "okay", "decent", "disappointing", "disappointed", "mediocre",
        "overpriced", "expensive", "cheap", "fresh", "stale", "cold", "hot", "slow",
        "fast", "friendly", "rude", "attentive", "dirty", "clean", "tasty", "bland",
        "delicious", "yummy", "gross", "perfect", "impressive", "outstanding"
    }
    if nlp is None:
        return None
    doc = nlp(text)
    for token in doc:
        if token.text.lower() in sentiment_words:
            return True
    return False


def get_parse_confidence(text):
    """Estimate parse confidence."""
    if nlp is None:
        return 0.5
    doc = nlp(text)
    total = sum(1 for t in doc if not t.is_punct and not t.is_space)
    if total == 0:
        return 0.0
    content = sum(1 for t in doc if t.pos_ in ("NOUN", "VERB", "ADJ", "ADV"))
    return content / total


def analyze(model, dataloader):
    """Run error analysis."""
    model.eval()
    
    categories = {
        "correct": 0,
        "neutral_confusion": 0,
        "cross_clause_drift": 0,
        "implicit_sentiment": 0,
        "pronominal_aspect": 0,
        "parser_error": 0,
        "other_failure": 0,
    }
    
    examples = {k: [] for k in categories}
    total = 0
    
    with torch.no_grad():
        for batch in dataloader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            span = batch["aspect_span"].to(device)
            labels = batch["label"].to(device)
            offs = batch.get("offsets")
            raw = batch.get("raw_text", [""] * ids.shape[0])
            if offs is not None:
                offs = offs.to(device)
            
            outputs = model(ids, mask, span, raw, offs)
            logits = outputs["logits"]
            preds = logits.argmax(dim=-1).cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            for i in range(len(preds)):
                total += 1
                true_label = labels_np[i]
                pred_label = preds[i]
                text = raw[i] if i < len(raw) else ""
                
                example = {
                    "text": text[:150],
                    "true": LABEL_MAP.get(true_label, str(true_label)),
                    "pred": LABEL_MAP.get(pred_label, str(pred_label)),
                }
                
                if pred_label == true_label:
                    categories["correct"] += 1
                    if len(examples["correct"]) < 3:
                        examples["correct"].append(example)
                    continue
                
                # Categorize failure
                clauses = count_clauses(text)
                is_pro = is_pronominal(text)
                has_sent = has_explicit_sentiment(text)
                parse_conf = get_parse_confidence(text)
                
                if is_pro:
                    categories["pronominal_aspect"] += 1
                    target = examples["pronominal_aspect"]
                elif has_sent is False:
                    categories["implicit_sentiment"] += 1
                    target = examples["implicit_sentiment"]
                elif clauses >= 4:
                    categories["cross_clause_drift"] += 1
                    target = examples["cross_clause_drift"]
                elif parse_conf < 0.35:
                    categories["parser_error"] += 1
                    target = examples["parser_error"]
                elif true_label == 1 or pred_label == 1:
                    categories["neutral_confusion"] += 1
                    target = examples["neutral_confusion"]
                else:
                    categories["other_failure"] += 1
                    target = examples["other_failure"]
                
                if len(target) < 5:
                    target.append(example)
    
    return categories, examples, total


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--exp-name", default="rest_mult_alpha_100")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset", default="restaurant")
    args = p.parse_args()
    
    # Load model
    model_dir = f"/root/vol/results/controlled/{args.exp_name}"
    model_path = os.path.join(model_dir, f"{args.exp_name}_seed{args.seed}.pt")
    
    if not os.path.exists(model_path):
        # Try loading from state dict in the directory
        pt_files = glob.glob(os.path.join(model_dir, f"*.pt"))
        if pt_files:
            model_path = pt_files[0]
        else:
            print(f"No model found at {model_path}")
            print("Looking for checkpoint files...")
            # The model might be saved differently
            sys.exit(1)
    
    print(f"Loading model: {model_path}")
    
    # Load data
    print(f"Loading {args.dataset} dataset...")
    tokenizer = torch.hub.load("huggingface/transformers", "tokenizer", "bert-base-uncased")
    from transformers import BertTokenizerFast
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    
    tl, vl, testl = get_dataloaders("data", args.dataset, tokenizer, max_len=128, batch_size=4, val_split=0.1)
    
    # Build model with same config as training
    model = SGHACModelV3(
        n_classes=3, n_hops=2, delta=4, alpha_init=1.0, gamma_init=0.5,
        injection_mode="multiplicative", use_amp=True
    ).to(device)
    
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    print(f"Model loaded successfully")
    
    # Run analysis
    print(f"\nRunning error analysis on {args.dataset}...")
    categories, examples, total = analyze(model, testl)
    
    # Print results
    print(f"\n{'='*70}")
    print(f"  ERROR ANALYSIS — {args.dataset.upper()} | {args.exp_name} seed {args.seed}")
    print(f"{'='*70}")
    print(f"\nTotal: {total} | Correct: {categories['correct']} ({categories['correct']/total*100:.1f}%)")
    
    errors = total - categories["correct"]
    print(f"Errors: {errors} ({errors/total*100:.1f}%)\n")
    
    cat_order = [
        ("neutral_confusion", "Neutral/Polar Confusion"),
        ("cross_clause_drift", "Cross-Clause Drift (4+ clauses)"),
        ("implicit_sentiment", "Implicit Sentiment"),
        ("pronominal_aspect", "Pronominal Aspect"),
        ("parser_error", "Parser-Induced Errors"),
        ("other_failure", "Other Misclassifications"),
    ]
    
    for cat_key, cat_label in cat_order:
        count = categories[cat_key]
        pct_total = count / total * 100
        pct_errors = count / max(1, errors) * 100
        print(f"  {cat_label:<35} {count:>4} ({pct_total:5.1f}% of total, {pct_errors:5.1f}% of errors)")
        for ex in examples[cat_key][:2]:
            print(f"    True: {ex['true']:<10} Pred: {ex['pred']:<10} | \"{ex['text'][:80]}\"")
        print()
    
    # Save results
    output = {
        "total": total,
        "correct": categories["correct"],
        "accuracy": categories["correct"] / total,
        "categories": {k: {"count": v, "pct_of_total": v/total*100, "pct_of_errors": v/max(1,errors)*100} 
                      for k, v in categories.items() if k != "correct"},
        "examples": {k: v for k, v in examples.items()},
    }
    
    out_path = f"/root/vol/results/controlled/error_analysis_{args.dataset}_seed{args.seed}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
