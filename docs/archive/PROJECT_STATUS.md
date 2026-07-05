# SG-HAC Project Status & Complete Results

**Last updated**: 2026-06-18  
**Project**: `/Users/robertalexandrou/Projects/sg-hac/`

---

## Architecture Overview

SG-HAC = Syntactic-Guided Hypergraph Attention Classifier for Aspect-Based Sentiment Analysis (ABSA).

**Pipeline**:
1. **BERT-base-uncased** encodes the sentence (frozen backbone)
2. **Syntactic Feature Extractor** (spaCy) produces 7-dim features per token
3. **Hypergraph Construction**: augment embeddings, cluster with Ward HAC, build incidence matrix H
4. **Spectral Affinity**: B = D_v^{-1/2} H D_e^{-1} H^T D_v^{-1/2}
5. **Bias Injection** (two levels): feature-level in BERT attention (144 alpha params), overall in LCR-Rot++ head (1 gamma param)
6. **LCR-Rot++ Classification**: L/C/R split, rotatory hops, hierarchical gating, Linear(4d -> 3)

---

## ALL RESULTS (SemEval-2014 Restaurant, 445 test samples)

### Section A: Bias Injection Ablation (v1 model, seed 42)

| Experiment | Acc | Macro-F1 | Neu F1 | Description |
|---|---|---|---|---|
| no_structural_bias | 81.80% | 0.7412 | 0.5897 | BERT + LCR-Rot++ only, no B |
| lcr_bias_only | 80.45% | 0.7412 | 0.5907 | B only in LCR-Rot++ head |
| v1 baseline (3ep) | 80.22% | 0.6985 | 0.5031 | Original v1, 3 epochs |
| converged_baseline | 74.61% | 0.6328 | 0.4396 | Full dual-injection, seed 42 |
| bert_bias_only | 75.51% | 0.6313 | 0.4556 | B only in BERT attention |

**Finding**: LCR bias alone ~ no-baseline. BERT attention bias (alpha params) appears harmful.

### Section B: Multiplicative vs Additive (v3 model, seed 42)

| Mode | Acc | Macro-F1 | Neu F1 |
|---|---|---|---|
| Multiplicative | 80.22% | 0.7186 | 0.6199 |
| Additive | 75.96% | 0.6250 | 0.4444 |

**Finding**: Multiplicative >> Additive (+4.3% acc, +0.09 F1).

### Section C: Improved Variants (v3 model, seed 42) -- BEST RESULTS

| Variant | alpha_init | gamma_init | structural_lr | Acc | Macro-F1 | Neu F1 |
|---|---|---|---|---|---|---|
| improved_v2 | 0.5 | 0.5 | 5e-3 | 84.04% | 0.7577 | 0.6324 |
| improved_lcr_only | 0.0 | 0.3 | 5e-3 | 83.60% | 0.7427 | 0.5645 |
| improved_v1 | 0.3 | 0.3 | 5e-3 | 79.33% | 0.7055 | -- |
| improved_v3 | 0.3 | 0.3 | 1e-3 | 78.88% | 0.6779 | -- |
| improved_v4 | 0.3 | 0.3 | 5e-3 | 77.08% | 0.6445 | 0.4648 |

**improved_v2 is the single best result: 84.04% acc, 0.7577 macro-F1, 0.6324 neutral F1.**

What makes improved_v2 work (vs v1 baseline):
- alpha_init: 0.1 -> 0.5 (5x larger initial structural bias)
- gamma_init: 0.1 -> 0.5 (5x larger initial LCR bias)
- structural_lr: 0.0005 -> 0.005 (10x higher LR for structural params)
- delta: 8 -> 4 (smaller clustering window)
- n_hops: 3 -> 2 (fewer rotatory hops)
- batch_size: 8 -> 4 (smaller batches)
- Grad clipping: per-group (BERT: 0.5, structural: 0.1)

### Section D: V3 Ablation Variants (additive bias, seed 42)

| Experiment | Acc | Macro-F1 | Neu F1 | Description |
|---|---|---|---|---|
| v3_mult | 80.22% | 0.7186 | 0.6199 | Multiplicative bias |
| v3_syn_only | 79.10% | 0.6860 | 0.4571 | Syntax-only clustering |
| v3_class_wt | 79.33% | 0.6819 | 0.4380 | Class-weighted loss |
| v3_asp_cond | 78.88% | 0.6724 | 0.4000 | Aspect-conditioned bias |
| v3_gated | 78.43% | 0.6664 | 0.4366 | Learned gate on bias |
| v3_soft_inc | 78.20% | 0.6456 | 0.3520 | Soft incidence |
| v3_no_anchor | 77.53% | 0.6545 | 0.3910 | No anchor filter |
| v3_all | 76.85% | 0.6306 | 0.4528 | ALL flags combined |
| v3_dist_decay | 75.28% | 0.6185 | 0.3973 | Distance decay |
| v3_complete | 73.48% | 0.6029 | 0.3448 | Complete linkage |

### Section E: Feature Ablation (v3 model, seed 42)

| Removed Feature | Acc | Macro-F1 | Neu F1 |
|---|---|---|---|
| (none -- baseline) | 75.96% | 0.6250 | 0.4444 |
| wo_depth | 78.88% | 0.6809 | 0.5325 |
| wo_nsubj | 79.10% | 0.6694 | 0.4412 |
| wo_advmod | 77.53% | 0.6404 | 0.3846 |
| wo_amod | 75.96% | 0.6347 | 0.5181 |
| wo_linear_offset | 76.85% | 0.6612 | 0.4458 |
| wo_neg | 76.63% | 0.6115 | 0.3939 |
| wo_syntax | 76.18% | 0.6196 | 0.4487 |
| wo_spectral | 71.24% | 0.5933 | 0.4510 |

**Finding**: Removing depth improves F1. Removing spectral normalization hurts most.

### Section F: Hyperparameter Sensitivity (v3 model, seed 42)

| Experiment | Acc | Macro-F1 | Neu F1 |
|---|---|---|---|
| default (delta=8, hops=3) | 75.96% | 0.6250 | 0.4444 |
| delta_4 | 78.65% | 0.6592 | 0.3876 |
| seed_43 | 79.55% | 0.6861 | 0.4380 |
| seed_44 | 77.53% | 0.6658 | 0.4718 |
| hops_1 | 76.40% | 0.6461 | 0.4663 |

---

## TRAINING CURVES

### no_structural_bias (8 epochs, seed 42)

| Epoch | Train Loss | Val Acc | Val F1 |
|---|---|---|---|
| 1 | 0.677 | 80.20% | 0.7331 |
| 2 | 0.404 | 84.84% | 0.7795 |
| 3 | 0.232 | 85.33% | 0.7912 |
| 4 | 0.121 | 84.84% | 0.7720 |
| 5 | 0.058 | 85.82% | 0.7904 |
| 6 | 0.026 | 85.09% | 0.7729 |
| 7 | 0.026 | 85.09% | 0.7692 |
| 8 | 0.015 | 85.09% | 0.7852 |

### lcr_bias_only (6 epochs, seed 42)

| Epoch | Train Loss | Val Acc | Val F1 |
|---|---|---|---|
| 1 | 0.666 | 81.17% | 0.6918 |
| 2 | 0.367 | 82.40% | 0.7398 |
| 3 | 0.203 | 85.09% | 0.7994 |
| 4 | 0.100 | 85.33% | 0.7849 |
| 5 | 0.048 | 83.62% | 0.7675 |
| 6 | 0.026 | 83.86% | 0.7567 |

### improved_v2 (15 epochs, seed 42) -- BEST

| Epoch | Train Loss | Val Acc | Val F1 | Alpha Mean |
|---|---|---|---|---|
| 1 | 0.850 | 77.26% | 0.5561 | 0.513 |
| 2 | 0.887 | 71.15% | 0.6708 | 0.545 |
| 3 | 0.724 | 80.20% | 0.6573 | 0.615 |
| 4 | 0.602 | 81.42% | 0.6864 | 0.719 |
| 5 | 0.478 | 80.44% | 0.6723 | 0.807 |
| 6 | 0.440 | 82.15% | 0.7435 | 0.889 |
| 7 | 0.334 | 81.66% | 0.7309 | 0.939 |
| 8 | 0.285 | 83.86% | 0.7562 | 0.941 |
| 9 | 0.211 | 84.35% | 0.7560 | 0.980 |
| 10 | 0.174 | 83.37% | 0.7548 | 0.985 |
| 11 | 0.124 | 83.62% | 0.7568 | 0.975 |
| 12 | 0.081 | 85.09% | 0.7715 | 0.977 (best) |
| 13 | 0.092 | 82.89% | 0.7489 | 0.984 |
| 14 | 0.058 | 84.11% | 0.7653 | 0.981 |
| 15 | 0.034 | 83.62% | 0.7593 | 0.982 |

### v3_mult (15 epochs, seed 42)

| Epoch | Val F1 | Alpha Mean |
|---|---|---|
| 1 | 0.6846 | 0.501 |
| 2 | 0.7326 | 0.510 |
| 3 | 0.7279 | 0.537 |
| 4 | 0.7333 | 0.588 |
| 5 | 0.7199 | 0.719 |
| 6 | 0.7010 | 0.823 |
| 7 | 0.6793 | 0.902 |
| 8 | 0.7519 | 0.995 |
| 9 | 0.7957 | 1.021 |
| 10 | 0.7843 | 1.054 |
| 11 | 0.7878 | 1.054 |
| 12 | 0.7940 | 1.071 |
| 13 | 0.7981 | 1.076 (best) |
| 14 | 0.7835 | 1.080 |
| 15 | 0.7965 | 1.079 |

---

## CRITICAL ANALYSIS

1. **Multiplicative >> Additive**: +4.3% acc, +0.09 F1. Neutral class +0.18 F1.
2. **BERT attention bias (alpha) may be harmful**: converged_baseline (74.61%) << no_structural_bias (81.80%). LCR-only (80.45%) ~ no-baseline.
3. **improved_v2 is best**: 84.04% acc, 0.7577 F1. Key: higher alpha_init + structural_lr + smaller delta + per-group grad clipping.
4. **"All combined" worse than individual**: v3_all (76.85%) < v3_mult (80.22%). Flags interfere.
5. **Class weights hardcoded**: [1.0, 1.5, 0.8] for [neg, neu, pos]. Not data-driven.
6. **Only Restaurant dataset**: No Laptop or MAMS results exist.

---

## SOLIDIFIED ABLATION PLAN

### Base config (improved_v2, proven best):
`n_hops=2, delta=4, alpha_init=0.5, gamma_init=0.5, structural_lr=0.005, batch_size=4, patience=5, per-group grad clipping`

### Phase 1: Core Results (MUST DO -- thesis needs these)

**1a. Multi-seed (Restaurant)**: improved_v2 with seeds 42, 43, 44, 45, 46
- Purpose: mean +/- std for statistical significance
- Est: 5 x ~48 min = ~4 GPU-hours

**1b. Multi-dataset**: improved_v2 on Laptop (seed 42), improved_v2 on MAMS (seed 42)
- Purpose: prove generalization
- Est: 2 x ~48 min = ~1.5 GPU-hours

### Phase 2: Architecture Ablations (SHOULD DO -- thesis needs these)

All use improved_v2 base, change ONE thing:

| ID | Experiment | Change | Tests |
|---|---|---|---|
| A1 | improved_lcr_only | alpha_init=0.0, no BERT attn bias | Is BERT attn bias needed? |
| A2 | no_structural_bias | use_sghac=False | Is any structural bias needed? |
| A3 | additive | injection_mode="additive" | Mult vs additive |
| A4 | delta=8 | delta=8 vs 4 | Window size |
| A5 | hops=3 | n_hops=3 vs 2 | Hop count |

Est: 5 x ~48 min = ~4 GPU-hours.

### Phase 3: Feature Ablations (NICE TO HAVE)

Each feature individually removed from improved_v2:

| ID | Experiment | Removed |
|---|---|---|
| F1 | wo_tree_distance | Tree distance to aspect head |
| F2 | wo_neg | Negation dependency |
| F3 | wo_amod | Adjective modifier |
| F4 | wo_advmod | Adverbial modifier |
| F5 | wo_depth | Dependency tree depth |
| F6 | wo_nsubj | Nominal subject |
| F7 | wo_linear_offset | Linear token offset |
| F8 | wo_syntax | All 7 syntax features |
| F9 | wo_spectral | Spectral normalization |

Est: 9 x ~48 min = ~7 GPU-hours.

### Phase 4: Advanced (IF TIME)

| ID | Experiment | Tests |
|---|---|---|
| X1 | improved_v2 + class_weights | Class weighting on top? |
| X2 | improved_v2 + soft_incidence | Soft hyperedge incidence? |
| X3 | improved_v2 + distance_decay | Distance-weighted bias? |
| X4 | improved_v2 + gate | Learned gating? |

### TOTAL ESTIMATE: 25 runs, ~20 GPU-hours, ~$8.00 on T4

### What NOT to Run:
- v3_all, v3_complete -- already proven worse
- More v3 variants -- improved_v2 supersedes all
- Laptop/MAMS with v3 flags -- only improved_v2

### Key Decision: One Architecture or Two?

**Option A: Dual-injection (improved_v2)**: Both BERT attn bias + LCR bias. 84.04%.
**Option B: LCR-only (improved_lcr_only)**: Only LCR bias. 83.60% (0.44% below).

Recommendation: Run Phase 2 A1/A2 to decide. If LCR-only is competitive, use Option B for simplicity.

---

## THESIS STATUS

Thesis (`thesis/chapters/05_results.tex`) is written around v1 results. improved_v2 is NOT in the thesis.

**Gaps**:
- All ablation sections are "(pending)"
- No v3 or improved_v2 results anywhere
- No multi-dataset results
- Multiplicative vs additive not discussed

---

## FILE INVENTORY

**Source**: modal_run.py, sghac_model_v3.py, sghac_model.py, sghac_data.py  
**Legacy**: modal_laptop.py, modal_v3.py, modal_v3_ablations.py, modal_v3_final.py, modal_improved.py, modal_clean_ablations.py, modal_research.py, modal_mult_final.py, modal_mult_test.py, modal_ensemble.py  
**Results**: Modal volume sg-hac-results, path results/controlled/  
**Thesis**: thesis/chapters/05_results.tex, 03_methodology.tex, 04_methodology.tex
