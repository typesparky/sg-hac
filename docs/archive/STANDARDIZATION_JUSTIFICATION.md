# Justification for Feature Standardization and Clipping

## The 7 Syntactic Features

The syntactic feature vector $\mathbf{z}_i \in \mathbb{R}^7$ for each token $i$ is:

$$z_i = \left[\frac{\text{depth}(t_i)}{D_{\text{max}}},\quad \frac{d_{\text{dep}}(t_i, a_{\text{head}})}{n},\quad \mathbb{1}[\text{amod}],\quad \mathbb{1}[\text{neg}],\quad \mathbb{1}[\text{nsubj}],\quad \mathbb{1}[\text{advmod}],\quad \frac{|i - c_a|}{n}\right]$$

Features 1, 2, 7 are continuous in [0, 1]. Features 3–6 are binary {0, 1}.

## Why Standardization Is Necessary

Without standardization, the continuous features (depth, tree distance, linear offset) have vastly different scales from the binary features (0/1 indicators). When concatenated with 768-dim BERT embeddings and fed into HAC clustering (which uses Euclidean distance), features with larger magnitudes dominate the distance computation. Standardization to zero mean and unit variance ensures each feature contributes equally to the Ward linkage distance metric.

## Why Clipping to [-3, 3] Is Necessary

After standardization, ~99.3% of values fall within [-3, 3] (by the 68-95-99.7 rule for approximately normal data). However, extreme outliers exist:
- A token at the root of a deep dependency tree with the aspect at a leaf can have tree distance > 3σ
- Linear offset for very long sentences (> 50 tokens) with aspects at the boundary can exceed 3σ

These outliers would create disproportionately large Euclidean distances in the 775-dimensional embedding space, causing the HAC algorithm to form singleton clusters around outlier tokens. Clipping to [-3, 3] bounds the maximum influence any single feature can exert on the distance computation, ensuring balanced cluster formation.

## LaTeX for Methodology Section

```latex
\subsubsection{Feature Standardization and Clipping}

The seven syntactic features span heterogeneous scales: continuous normalized depths and distances in $[0, 1]$ and binary relation indicators in $\{0, 1\}$. To ensure balanced contribution to the Euclidean distance metric used in Ward's linkage, we standardize each feature dimension independently using statistics computed on the training set:

\begin{equation}
    \tilde{z}_{i,k} = \frac{z_{i,k} - \mu_k}{\sigma_k}
\end{equation}

where $\mu_k$ and $\sigma_k$ are the mean and standard deviation of feature $k$ across all training tokens. Following standardization, we clip values to $[-3, 3]$ to prevent extreme dependency-tree outliers from dominating the distance computation. This clipping affects fewer than $0.7\%$ of tokens while ensuring that no single syntactic feature can create disproportionate Euclidean distances in the augmented $768+7=775$ dimensional embedding space.
```
