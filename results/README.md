# Published Results

This directory contains all results published in the thesis.

## Directory Structure

```
results/
├── README.md
├── controlled/          # 3-seed experiments (mean ± std reported)
├── simple_ablations/    # 1-seed ablations (quick validation)
└── figures/             # Plots for thesis
```

## Result Files

Each experiment produces a JSON file with the following structure:

```json
{
  "mean": {
    "acc": 0.7963,
    "f1": 0.7105,
    "f1_pc": [0.759, 0.526, 0.891]  # neg, neu, pos
  },
  "std": {
    "acc": 0.0152,
    "f1": 0.0468
  },
  "desc": "Experiment description",
  "status": "done"
}
```

## Published Configurations

### Controlled Experiments (3 seeds)

| Config | α | γ | Δ | n_hops | Mode | F1 |
|--------|---|---|---|--------|------|-----|
| baseline | 0.5 | 0.5 | 4 | 2 | additive | 0.6319 |
| best | 1.0 | 0.5 | 4 | 2 | multiplicative | 0.7105 |
| alpha_0.0 | 0.0 | 0.5 | 4 | 2 | multiplicative | 0.6725 |
| alpha_0.5 | 0.5 | 0.5 | 4 | 2 | multiplicative | 0.6645 |
| alpha_0.75 | 0.75 | 0.5 | 4 | 2 | multiplicative | 0.6612 |
| alpha_1.0 | 1.0 | 0.5 | 4 | 2 | multiplicative | 0.7105 |
| alpha_2.0 | 2.0 | 0.5 | 4 | 2 | multiplicative | 0.7365 |
| alpha_5.0 | 5.0 | 0.5 | 4 | 2 | multiplicative | 0.7139 |
| alpha_10.0 | 10.0 | 0.5 | 4 | 2 | multiplicative | 0.7414 |

### Ablation Studies

| Config | α | γ | Frozen | F1 |
|--------|---|---|--------|-----|
| no_biases | 0 | 0 | α,γ | 0.6562 |
| classifier_only | 0 | 0.5 | α | 0.6618 |
| encoder_only | 1.0 | 0 | γ | 0.6880 |
| feature_weights | 1.0 | 0.5 | none | 0.6909 |

### Hops Sweep (Δ=4, α=1.0)

| n_hops | F1 | Accuracy |
|--------|-----|----------|
| 1 | 0.6617 | 0.7910 |
| 2 | 0.7252 | 0.8022 |
| 3 | 0.7034 | 0.7955 |
| 4 | 0.6949 | 0.7910 |

### Delta Sweep (n_hops=2, α=1.0)

| Δ | F1 | Accuracy |
|---|-----|----------|
| 2 | 0.7075 | 0.7962 |
| 4 | 0.7712 | 0.8355 |
| 6 | 0.7291 | 0.8102 |
| 8 | 0.7225 | 0.8082 |
| 10 | 0.6862 | 0.7865 |

## Reproduction

To reproduce these results:

```bash
python train.py --config baseline --seeds 42 43 44
python train.py --config best --seeds 42 43 44
python train.py --config ablations --seeds 42 43 44
```

See `reproduce_results.md` for detailed instructions.