#!/usr/bin/env python3
"""
Evaluation utilities for SG-HAC
"""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def evaluate(model, dataloader, device):
    """Evaluate model on a dataset."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids, attention_mask)
            preds = torch.argmax(outputs.logits if hasattr(outputs, 'logits') else outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Compute metrics
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    f1_per_class = f1_score(all_labels, all_preds, average=None)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'accuracy': acc,
        'f1': f1,
        'f1_per_class': f1_per_class.tolist(),
        'confusion_matrix': cm.tolist()
    }


def summarize_results(seeds_results):
    """Aggregate results across multiple seeds."""
    if not seeds_results:
        return None
    
    # Extract metrics
    accuracies = [r['accuracy'] for r in seeds_results]
    f1s = [r['f1'] for r in seeds_results]
    
    # Compute mean and std
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    mean_f1 = np.mean(f1s)
    std_f1 = np.std(f1s)
    
    # Average per-class F1
    f1_per_class_arrays = [np.array(r['f1_per_class']) for r in seeds_results]
    mean_f1_pc = np.mean(f1_per_class_arrays, axis=0)
    
    return {
        'mean': {
            'acc': mean_acc,
            'f1': mean_f1,
            'f1_pc': mean_f1_pc.tolist()
        },
        'std': {
            'acc': std_acc,
            'f1': std_f1
        }
    }


def print_results(results, config_name=""):
    """Print formatted results."""
    print(f"\n{'='*60}")
    print(f"Results: {config_name}")
    print(f"{'='*60}")
    
    mean = results['mean']
    std = results['std']
    
    print(f"Accuracy: {mean['acc']:.4f} ± {std['acc']:.4f}")
    print(f"Macro-F1:  {mean['f1']:.4f} ± {std['f1']:.4f}")
    print(f"\nPer-class F1:")
    print(f"  Negative: {mean['f1_pc'][0]:.3f}")
    print(f"  Neutral:  {mean['f1_pc'][1]:.3f}")
    print(f"  Positive: {mean['f1_pc'][2]:.3f}")
    print(f"{'='*60}\n")