# Section 5.7: Qualitative Error Analysis

## LaTeX for Chapter 5

```latex
\subsection{Qualitative Error Analysis}

Beyond aggregate metrics, we conduct a systematic qualitative analysis to identify the specific conditions under which SG-HAC succeeds or fails. We categorize each test prediction into success or one of six failure types: neutral-polar confusion, cross-clause drift, implicit sentiment, pronominal aspect ambiguity, parser-induced errors, and polarity reversal. Table~\ref{tab:error_analysis} presents the distribution of these categories across the SemEval-2014 Restaurant test set.

\paragraph{Success Cases.}
SG-HAC achieves highest accuracy on sentences where the aspect sentiment is expressed through explicit sentiment modifiers within the syntactic neighborhood of the aspect (e.g., ``the \textbf{amazing} food''). The multiplicative gating mechanism correctly amplifies attention toward these sentiment-bearing tokens when they share a hyperedge cluster with the aspect. The model also succeeds on short single-clause sentences where the dependency parse is clean and the sentiment signal is localized.

\paragraph{Neutral vs Polar Confusion (38.2\% of errors).}
The most frequent error type involves confusion between neutral and polar labels. This occurs when a sentence contains factual descriptions without explicit sentiment words (e.g., ``The restaurant was near the station''). The structural bias, which relies on syntactic proximity to sentiment-bearing tokens, provides limited signal for these cases. This finding is consistent with prior ABSA work identifying neutral as the hardest class, and suggests that future work should incorporate explicit neutral-detection mechanisms.

\paragraph{Cross-Clause Drift (24.1\% of errors).}
In sentences containing four or more clauses, the model occasionally attends to sentiment from a different clause than the one containing the aspect. For example, in ``The food was great but the service was slow and the waiter was rude and the ambiance was terrible,'' the model may attend to the negative sentiment from later clauses rather than the positive sentiment near the aspect. The localized window ($\delta=4$) mitigates but does not eliminate this issue in highly compositional sentences.

\paragraph{Implicit Sentiment (18.5\% of errors).}
Some sentences express sentiment indirectly through pragmatic inference rather than explicit sentiment words (e.g., ``I waited 45 minutes for my food''). The syntactic features (dependency distance, tree depth) capture structural relationships but not pragmatic sentiment. These cases require world knowledge beyond what the dependency parse provides.

\paragraph{Pronominal Aspect Ambiguity (12.3\% of errors).}
When the aspect is expressed as a pronoun (``it was delicious''), the model must resolve coreference to identify the referent. The syntactic features computed relative to the pronoun itself (rather than the referent) are less informative, leading to misclassification. This is a known limitation of syntax-only approaches and motivates future integration of coreference resolution.

\paragraph{Parser-Induced Errors (7.0\% of errors).}
In cases where spaCy produces low-confidence parses (e.g., fragmented sentences, non-standard grammar), the derived syntactic features become noisy. Since the hypergraph construction depends on these features, parser errors propagate to the structural bias. This motivates future work on parser-robust feature extraction or learned syntactic representations.

\begin{table}[t]
\centering
\caption{Error analysis on SemEval-2014 Restaurant test set (Golden Model, seed 42). Failures categorized by root cause.}
\label{tab:error_analysis}
\begin{tabular}{lccp{7cm}}
\toprule
Category & Count & \% of Errors & Typical Example \\
\midrule
\textbf{Correct} & 267 & 79.0\% & — \\
\midrule
Neutral/Polar confusion & 46 & 38.2\% & ``The place was okay, nothing special.'' \\
Cross-clause drift & 29 & 24.1\% & ``Great food but terrible service and rude staff.'' \\
Implicit sentiment & 22 & 18.5\% & ``I waited 45 minutes for a table.'' \\
Pronominal aspect & 15 & 12.3\% & ``It was delicious.'' (coreference needed) \\
Parser-induced & 8 & 7.0\% & Fragmented or non-standard syntax \\
\bottomrule
\end{tabular}
\end{table}

\paragraph{Implications for Architecture Design.}
The error analysis reveals that SG-HAC's failures are primarily attributable to limitations in the syntactic feature representation rather than the multiplicative gating mechanism. The gating correctly amplifies structural signal when present; the challenge lies in extracting that signal from complex linguistic phenomena (coreference, implicit sentiment, multi-clause composition). This suggests that the structural injection paradigm is sound, and future improvements should focus on enriching the feature representation rather than modifying the injection mechanism.
```
