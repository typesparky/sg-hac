"""
SG-HAC Configuration for Thesis Results

All hyperparameters used in published experiments.
Change these values to explore alternative configurations.
"""

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================
DATASET_DIR = "data"
VAL_SPLIT = 0.2
MAX_LEN = 128
BATCH_SIZE = 4

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================
# BERT backbone
BERT_MODEL = "bert-base-uncased"
HIDDEN_DIM = 768

# Structural gating parameters
ALPHA_INIT = 1.0          # Multiplicative gating coefficient
GAMMA_INIT = 0.5         # Classifier bias coefficient
DELTA = 4                # Clustering window size
N_HOPS = 2               # Syntactic hop count

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================
SEEDS = [42, 43, 44]      # Random seeds for reproducibility
EPOCHS = 15              # Maximum epochs
PATIENCE = 10            # Early stopping patience

# Optimization
LR = 2e-5                # BERT learning rate
STRUCTURAL_LR = 5e-3      # Structural parameters learning rate
WEIGHT_DECAY = 1e-2      # L2 regularization (λ)
WARMUP_RATIO = 0.1       # Linear warmup over first 10% of steps
GRAD_CLIP = 0.5          # Gradient norm clipping

# ============================================================================
# EXPERIMENT CONFIGURATIONS
# ============================================================================

# Baseline: additive gating
BASELINE_CONFIG = {
    "injection_mode": "additive",
    "alpha_init": 0.5,
    "gamma_init": 0.5,
    "n_hops": 2,
    "delta": 4,
}

# Best model: multiplicative gating
BEST_CONFIG = {
    "injection_mode": "multiplicative",
    "alpha_init": 1.0,
    "gamma_init": 0.5,
    "n_hops": 2,
    "delta": 4,
}

# Ablation studies
ABLATION_CONFIGS = {
    "no_biases": {
        "injection_mode": "multiplicative",
        "alpha_init": 0.0,
        "gamma_init": 0.0,
        "freeze_alpha": True,
        "freeze_lcr": True,
    },
    "classifier_only": {
        "injection_mode": "multiplicative",
        "alpha_init": 0.0,
        "gamma_init": 0.5,
        "freeze_alpha": True,
    },
    "encoder_only": {
        "injection_mode": "multiplicative",
        "alpha_init": 1.0,
        "gamma_init": 0.0,
        "freeze_lcr": True,
    },
}

# Hyperparameter sweeps
HOP_SWEEP = [1, 2, 3, 4]
DELTA_SWEEP = [2, 4, 6, 8, 10]
ALPHA_SWEEP = [0.0, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0]
LAMBDA_SWEEP = [1e-3, 1e-2, 1e-1]

# ============================================================================
# CLASS WEIGHTS (computed from training data)
# ============================================================================
CLASS_WEIGHTS = [3.3, 3.3, 1.0]  # neg, neu, pos (inverse frequency)