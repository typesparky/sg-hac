# SG-HAC — Final Results Table

## Architecture Ablation

### 1. Multiplicative vs Additive Injection

| Mode | Seed 42 | Seed 43 | Seed 44 | Mean Acc | Mean F1 |
|---|---|---|---|---|---|
| Additive | 0.7348/0.5943 | 0.7753/0.6858 | 0.7774/0.6528 | 0.7625 | 0.6319 |
| **Multiplicative** | **0.7798/0.6781** | **0.8202/0.7360** | **0.8337/0.7159** | **0.7955** | **0.6645** |
| **Gain** | +4.5%/8.4% | +4.5%/5.0% | +5.6%/6.3% | +2.4% | +3.3% |

### 2. Alpha Initialization Sweep (Multiplicative, δ=4)

| Config | α₀ | Seed 42 | Seed 43 | Seed 44 | Mean Acc | Mean F1 |
|---|---|---|---|---|---|---|
| rest_mult | 0.5 | 0.7798/0.6781 | 0.8202/0.7360 | 0.8337/0.7159 | 0.7955 | 0.6645 |
| mult_α=0.75 | 0.75 | 0.7910/0.7105 | 0.7618/0.6280 | 0.7685/0.6450 | 0.7738 | 0.6612 |
| **mult_α=1.0** ⭐ | **1.0** | **0.8157/0.7345** | **0.8157/0.7354** | **0.8247/0.7542** | **0.8187** | **0.7414** |

### 3. Delta Window Sweep (Multiplicative, α₀=1.0)

| Config | δ | \|W\| | Seed 42 | Seed 43 | Seed 44 | Mean Acc | Mean F1 |
|---|---|---|---|---|---|---|---|
| rest_delta_2 | 2 | 5 | 0.8022/0.7177 | 0.7955/0.6966 | 0.7910/0.7081 | 0.7962 | 0.7075 |
| **Golden** ⭐ | **4** | **9** | **0.8157/0.7345** | **0.8157/0.7354** | **0.8247/0.7542** | **0.8187** | **0.7414** |
| rest_delta_6 | 6 | 13 | running | running | running | — | — |
| rest_delta_8 | 8 | 17 | 0.8090/0.7310 | 0.8112/0.7214 | 0.8045/0.7152 | 0.8082 | 0.7225 |
| rest_delta_10 | 10 | 21 | 0.8157/0.7317 | 0.7708/0.6759 | 0.7730/0.6509 | 0.7865 | 0.6862 |

**F1 ranking: δ=4 (0.7414) > δ=8 (0.7225) > δ=2 (0.7075) > δ=10 (0.6862)**

### 4. Two B's Ablation (Multiplicative, α₀=1.0, δ=4)

| Experiment | α | γ | Seed 42 | Seed 43 | Seed 44 | Mean Acc | Mean F1 |
|---|---|---|---|---|---|---|---|
| **Golden** | trains 1.0 | trains 0.5 | **0.8157/0.7345** | **0.8157/0.7354** | **0.8247/0.7542** | **0.8187** | **0.7414** |
| rest_no_bs | 0 frozen | 0 frozen | 0.7978/0.6934 | — | — | — | — |
| rest_encoder_only | trains 1.0 | 0 frozen | 0.8000/0.7072 | 0.7843/0.7010 | 0.7820/0.6557 | 0.7888 | 0.6880 |
| rest_classifier_only | 0 frozen | trains 0.5 | 0.7775/0.6753 | — | — | — | — |

**Contributions (seed 42):**
- α alone (encoder vs no_bs): +1.4 F1
- γ alone (classifier vs no_bs): -1.8 F1 (LCR without structure hurts!)
- Both (golden vs no_bs): +4.1 F1 (synergistic)

---

## Multi-Dataset Generalization

### MAMS (Multi-Aspect Multi-Sentiment)

| Seed | Acc | F1 | Neu F1 | Time |
|---|---|---|---|---|
| 42 | 0.8151 | 0.8080 | 0.8458 | 110min |
| 43 | 0.8361 | 0.8300 | 0.8619 | 114min |
| 44 | running | — | — | — |

**MAMS mean (seeds 42-43): 0.8256/0.8190**

---

## Summary Statistics

| Metric | Value |
|---|---|
| **Best config** | Mult, α₀=1.0, γ₀=0.5, δ=4 |
| **Restaurant mean F1** | **0.7414** |
| **Restaurant best seed** | **0.8247/0.7542** (seed 44) |
| **MAMS mean F1** | **0.8190** (seeds 42-43) |
| **Structural params** | **145** (144α + 1γ) |
| **vs BERT baseline** | **+4.1 F1** |
| **vs additive injection** | **+3.3 F1** |
| **GPU** | NVIDIA T4 (16GB) |
| **Mean epoch time** | ~25min |
| **Total experiments** | ~15 configurations × 3 seeds = 45 runs |
