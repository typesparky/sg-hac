# SG-HAC — Complete Results (Accuracy + Macro-F1)

## Phase 1: Architecture Search

### Additive vs Multiplicative (α₀=0.5, γ₀=0.5)

| Mode | Seed 42 Acc/F1 | Seed 43 Acc/F1 | Seed 44 Acc/F1 | Mean Acc | Mean F1 |
|---|---|---|---|---|---|
| Additive | 0.7348/0.5943 | 0.7753/0.6858 | 0.7774/0.6528 | 0.7625 | 0.6457 |
| **Multiplicative** | **0.7798/0.6781** | **0.8202/0.7360** | **0.8337/0.7159** | **0.8112** | **0.7100** |

### Multiplicative α Sweep (γ₀=0.5, δ=4)

| Config | α₀ | Seed 42 Acc/F1 | Seed 43 Acc/F1 | Seed 44 Acc/F1 | Mean Acc | Mean F1 |
|---|---|---|---|---|---|---|
| rest_mult | 0.5 | 0.7798/0.6781 | 0.8202/0.7360 | 0.8337/0.7159 | 0.8112 | 0.7100 |
| mult_α=0.75 | 0.75 | 0.7910/0.7105 | 0.7618/0.6280 | 0.7685/0.6450 | 0.7738 | 0.6612 |
| **mult_α=1.0** ⭐ | **1.0** | **0.8157/0.7345** | **0.8157/0.7354** | **0.8247/0.7542** | **0.8187** | **0.7414** |

---

## Phase 2: Two B's Ablation (PATIENCE=10, α₀=1.0, δ=4)

| Experiment | α | γ | Seed 42 Acc/F1 | Seed 43 Acc/F1 | Seed 44 Acc/F1 | Mean Acc | Mean F1 |
|---|---|---|---|---|---|---|---|
| **Golden** | trains | trains | **0.8157/0.7345** | **0.8157/0.7354** | **0.8247/0.7542** | **0.8187** | **0.7414** |
| rest_no_bs | 0 froz | 0 froz | 0.7978/0.6934 | 0.7596/0.6365 | 0.7820/0.6528 | 0.7798 | 0.6609 |
| rest_encoder_only | trains | 0 froz | 0.8000/0.7072 | 0.7843/0.7010 | 0.7820/0.6557 | 0.7888 | 0.6880 |
| rest_classifier_only | 0 froz | trains | 0.7775/0.6753 | — | — | — | — |
| rest_feature_weights | trains | trains | 0.8000/0.7066 | — | — | — | — |

---

## Phase 3: δ Window Sweep (α₀=1.0, γ₀=0.5)

| Config | δ | Seed 42 Acc/F1 | Seed 43 Acc/F1 | Seed 44 Acc/F1 | Mean Acc | Mean F1 |
|---|---|---|---|---|---|---|
| rest_delta_2 | 2 | 0.8022/0.7177 | 0.7955/0.6966 | 0.7910/0.7081 | 0.7962 | 0.7075 |
| **Golden** | **4** | **0.8157/0.7345** | **0.8157/0.7354** | **0.8247/0.7542** | **0.8187** | **0.7414** |
| rest_delta_6 | 6 | — | — | — | — | — |
| rest_delta_8 | 8 | 0.8090/0.7310 | 0.8112/0.7214 | 0.8045/0.7152 | 0.8082 | 0.7225 |
| rest_delta_10 | 10 | 0.8157/0.7317 | 0.7708/0.6759 | 0.7730/0.6509 | 0.7865 | 0.6862 |

**F1 ranking: δ=4 (0.7414) > δ=8 (0.7225) > δ=2 (0.7075) > δ=10 (0.6862)**

---

## MAMS Multi-Dataset (α₀=1.0, γ₀=0.5, δ=4)

| Seed | Acc | F1 | Neu F1 |
|---|---|---|---|
| 42 | 0.8151 | 0.8080 | 0.8458 |
| 43 | 0.8361 | 0.8300 | 0.8619 |
| **Mean (42-43)** | **0.8256** | **0.8190** | **0.8539** |

---

## Summary: Key Numbers for Thesis

| Metric | Value |
|---|---|
| **Restaurant Acc (Golden)** | **81.87%** |
| **Restaurant F1 (Golden)** | **74.14%** |
| **Restaurant best seed** | 82.47% / 75.42% (seed 44) |
| **MAMS Acc** | **82.56%** |
| **MAMS F1** | **81.90%** |
| **vs Additive (F1)** | +9.57% (0.7414 vs 0.6457) |
| **vs BERT baseline (F1)** | +8.05% (0.7414 vs 0.6609) |
| **α contribution** | +2.7 F1 (encoder vs no_bs) |
| **γ contribution** | +5.3 F1 (golden vs encoder) |
| **Structural params** | 145 |
| **GPU** | NVIDIA T4 |
| **Epoch time** | ~2.5 min |
| **Total training** | ~1.5 hr per experiment |
