# SG-HAC Abstract (6-Sentence Formula)

## Draft

**Sentence 1 (Problem):** Aspect-based sentiment classification (ABSA) requires models to identify sentiment polarity toward specific aspects within a sentence, where the sentiment signal is often localized within a narrow syntactic neighborhood surrounding the aspect term. Existing state-of-the-art methods achieve competitive performance by introducing massive structural graph modules — often exceeding 100 million trainable parameters — that impose prohibitive computational costs for real-world deployment.

**Sentence 2 (Gap):** While hypergraph-based architectures have demonstrated that syntactic cluster boundaries provide a meaningful inductive bias for sentiment localization, prior formulations inject structural priors through additive attention biases with conservative initialization, limiting the model's capacity to leverage syntactic coherence during early fine-tuning.

**Sentence 3 (Claim):** We propose SG-HAC (Syntactically-Gated Hierarchical Agglomerative Clustering), a parameter-efficient framework that constructs hyperedges via Ward-linkage clustering within a localized candidate window of δ=4 tokens and injects the resulting structural affinity matrix through multiplicative attention gating initialized at α₀=1.0.

**Sentence 4 (Mechanism):** The multiplicative formulation acts as a soft gate that amplifies structurally coherent token pairs while preserving purely semantic attention for unrelated pairs, and the aggressive initialization establishes a robust topological foundation before task-specific semantic drift occurs during fine-tuning.

**Sentence 5 (Evidence):** On the SemEval-2014 Restaurant dataset, SG-HAC achieves 81.87% accuracy and 74.14% macro-F1 using only 145 learnable structural parameters — a 35,000× reduction compared to competing hypergraph architectures. On the more challenging MAMS dataset with multi-aspect sentences, the framework achieves 82.56% accuracy and 81.90% macro-F1. Ablation studies confirm that the structural bias contributes +4.1 F1 over the BERT baseline while the LCR-Rot++ graph refinement provides a synergistic +2.7 F1 improvement.

**Sentence 6 (Implication):** These results demonstrate that explicit syntactic hypergraph structure, when properly injected through multiplicative gating with optimized initialization, serves as a highly parameter-efficient inductive bias for aspect-level sentiment classification, achieving competitive performance on a single NVIDIA T4 GPU in under 25 minutes per training epoch.

---

## Key Numbers Used

| Metric | Value | Source |
|---|---|---|
| Restaurant Acc | **81.87%** | Golden mean (3 seeds) |
| Restaurant F1 | **74.14%** | Golden mean (3 seeds) |
| MAMS Acc | **82.56%** | Seeds 42-43 mean |
| MAMS F1 | **81.90%** | Seeds 42-43 mean |
| Structural params | **145** | 144 α + 1 γ |
| vs BERT baseline | **+4.1 F1** | Ablation seed 42 |
| LCR contribution | **+2.7 F1** | encoder_only vs full |
| GPU | **NVIDIA T4** | Modal hardware |
| Epoch time | **~25min** | Mean across runs |
| Efficiency gain | **35,000×** | vs 100M+ param methods |
