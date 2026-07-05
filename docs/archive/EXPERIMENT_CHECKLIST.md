# SG-HAC Experiment Checklist (Streamlined)

## 3-Step Strategy

**Step 1 (done):** Multiplicative > Additive at α=0.5 — proven ✓
**Step 2:** α sweep in multiplicative mode → find **Golden α**
**Step 3:** Two B's ablation using Golden α
**Step 4:** Identify which of the 7 syntactic features matter most (feature importance)

---

## ☐ Phase 1: Find Golden Model
Run all 4 on Modal (caches ready):

```bash
modal run --detach modal_run.py \
  --names "rest_v2_best,rest_mult,rest_mult_alpha_075,rest_mult_alpha_100"
```

| Experiment | Mode | α_init | Status | Result |
|---|---|---|---|---|
| rest_v2_best | additive | 0.5 | ✅ done | 0.7536/0.6319 |
| rest_mult | mult | 0.5 | 🔴 | |
| rest_mult_alpha_075 | mult | **0.75** | 🔴 | |
| rest_mult_alpha_100 | mult | **1.0** | 🔴 | |

**Golden α =** the one with highest mean F1 across 3 seeds ☐

---

## ☐ Phase 1.5: Feature Importance (BEFORE ablation)
Run this BEFORE Phase 2 — it informs your thesis §3.2 (feature engineering):

```bash
modal run --detach modal_run.py \
  --names "rest_feature_weights" --skip-precompute true
```

Prints top-3 features each epoch (e.g., `dep_dist=0.43, depth=0.28, abs_dist=0.15`).
Tells you which of the 7 syntactic features actually drive HAC clustering.

| Feature | Weight | Description |
|---|---|---|
| depth | □ | Parse tree depth (normalized) |
| dep_dist | □ | Dependency path length |
| amod | □ | Adjectival modifier flag |
| neg | □ | Negation flag |
| nsubj | □ | Nominal subject flag |
| advmod | □ | Adverbial modifier flag |
| abs_dist | □ | Absolute distance from aspect center |

---

## ☐ Phase 2: Two B's Ablation
Using Golden α from Phase 1, run:

```bash
modal run --detach modal_run.py \
  --names "rest_no_bs,rest_encoder_only,rest_classifier_only" \
  --skip-precompute true
```

| Experiment | α | γ | Tests |
|---|---|---|---|
| rest_no_bs | **0 frozen** | **0 frozen** | Pure BERT — no structure at all |
| rest_encoder_only | **trains** | **0 frozen** | BERT bias only, no LCR |
| rest_classifier_only | **0 frozen** | **trains** | LCR only, no BERT bias |

---

## Thesis Table (fill after results)

| Config | Mean Acc | Mean F1 | vs pure BERT |
|---|---|---|---|
| Pure BERT (no biases) | □ | □ | — |
| Encoder bias only | □ | □ | ±□ |
| Classifier bias only | □ | □ | ±□ |
| Full SG-HAC (both) | □ | □ | ±□ |

## Feature weights (fill after Phase 1.5)

```
Top-3 features: _________, _________, _________
Weights:         ______    ______    ______
```