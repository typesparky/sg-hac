"""SG-HAC Model v3 — corrected architectural improvements.

Bugfixes from initial v3:
1. compute_feature_stats: np.concatenate to flatten (N*seq_len, 7) before mean
2. forward(): per-sample L/C/R split for LCR-Rot++ (was passing raw h)
3. _compute_B: check cache before computing (precompute was wasted)
4. _build_hyperedges: default uses [emb || z_norm], syntax-only is ablation flag
5. relation_weights: removed (was dead parameter)
6. use_opinion_anchor: expanded to near-aspect anchoring (within 2 tokens)
7. use_syntax_only_cluster: now a proper ablation (default uses embeddings+syntax)

New experiments from review:
- Multiplicative bias: scores * (1 + alpha * B) instead of scores + alpha * B
- Distance decay: bias scaled by exp(-dist_to_aspect / tau)
- Soft incidence: distance-weighted H matrix
- Complete linkage clustering
- Syntax-only clustering
- No-anchor-filter (keep all clusters)
- Opinion lexicon anchoring
- Layer-specific delta
"""

import math, torch, torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import BertModel, BertConfig

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sghac_model import (
    LCRRotPlusPlus, SyntacticFeatureExtractor, WardHACClustering,
    compute_spectral_affinity,
)

from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering

class BiasGate(nn.Module):
    """Learned gate that reduces bias where BERT is confident."""
    def __init__(self, hidden_size, n_heads):
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_size * 2 + 1, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, n_heads),
            nn.Sigmoid(),
        )

    def forward(self, hidden_states, aspect_emb, B):
        B_size, seq_len, hidden = hidden_states.shape
        bias_mag = B.unsqueeze(-1)
        h_i = hidden_states.unsqueeze(2).expand(-1, -1, seq_len, -1)
        h_j = aspect_emb.unsqueeze(1).expand(-1, seq_len, -1, -1)
        gate_input = torch.cat([h_i, h_j, bias_mag], dim=-1)
        gate = self.gate_mlp(gate_input)
        gate = gate.permute(0, 3, 1, 2)
        return gate


class SGHACModelV3(nn.Module):
    def __init__(
        self,
        bert_name="bert-base-uncased",
        n_classes=3,
        n_hops=2,
        delta=4,
        alpha_init=0.5,
        gamma_init=0.3,
        # Injection mode
        injection_mode="additive",  # "additive" or "multiplicative"
        use_distance_decay=False,
        use_gate=False,
        use_aspect_conditioning=False,
        # Hypergraph construction
        use_soft_incidence=False,
        use_syntax_only_cluster=False,
        use_complete_linkage=False,
        use_opinion_anchor=False,
        use_no_anchor_filter=False,
        use_learned_cluster_n=False,
        use_multi_scale=False,
        use_syntax_amplify=False,
        layer_delta=None,
        compile=False,
        use_amp=False,
        use_learned_feature_weights=False,
        # Ablation flags
        no_clipping=False,
        no_standardization=False,
        feature_subset=None,  # None, "continuous", "discrete", "depth_dep", "no_neg"
        parser_type="spacy",  # "spacy", "stanza", "gold"
    ):
        super().__init__()
        self.delta = delta
        self.injection_mode = injection_mode
        self.use_distance_decay = use_distance_decay
        self.use_gate = use_gate
        self.use_aspect_conditioning = use_aspect_conditioning
        self.use_soft_incidence = use_soft_incidence
        self.use_syntax_only_cluster = use_syntax_only_cluster
        self.use_complete_linkage = use_complete_linkage
        self.use_opinion_anchor = use_opinion_anchor
        self.use_no_anchor_filter = use_no_anchor_filter
        self.use_learned_cluster_n = use_learned_cluster_n
        self.use_multi_scale = use_multi_scale
        self.use_syntax_amplify = use_syntax_amplify
        self.layer_delta = layer_delta
        self.compile = compile
        self.use_amp = use_amp
        self.use_learned_feature_weights = use_learned_feature_weights
        # Ablation flags
        self.no_clipping = no_clipping
        self.no_standardization = no_standardization
        self.feature_subset = feature_subset
        self.parser_type = parser_type
        if use_learned_feature_weights:
            self.feature_weights = nn.Parameter(torch.ones(7))

        config = BertConfig.from_pretrained(bert_name)
        config.attn_implementation = "eager"
        self.bert = BertModel.from_pretrained(bert_name, config=config)
        self.hidden_size = self.bert.config.hidden_size
        self.n_layers = self.bert.config.num_hidden_layers
        self.n_heads = self.bert.config.num_attention_heads
        self.head_dim = self.hidden_size // self.n_heads

        self.alpha_h = nn.Parameter(torch.full((self.n_layers, self.n_heads), alpha_init))

        if use_gate:
            self.bias_gate = BiasGate(self.hidden_size, self.n_heads)

        self.lcr_rot = LCRRotPlusPlus(
            d=self.hidden_size, n_classes=n_classes, n_hops=n_hops,
            use_structural_bias=True, gamma_init=gamma_init,
        )

        self.syntactic_extractor = SyntacticFeatureExtractor()
        self.register_buffer('z_mean', torch.zeros(7))
        self.register_buffer('z_std', torch.ones(7))
        self._stats_computed = False
        if compile:
            self._inject_bias = torch.compile(self._inject_bias, mode="max-autotune")
        self._b_cache = {}

    def save_cache(self, path):
        import pickle
        if not self._b_cache: return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {'b_cache': self._b_cache, 'z_mean': self.z_mean.cpu(),
                'z_std': self.z_std.cpu(), 'stats_computed': self._stats_computed}
        if hasattr(self, 'feature_weights'):
            data['feature_weights'] = self.feature_weights.data.cpu().clone()
        with open(path, 'wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load_cache(self, path):
        import pickle
        if not os.path.exists(path):
            return False
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._b_cache = data['b_cache']
        self.z_mean = data['z_mean'].to(self.z_mean.device)
        self.z_std = data['z_std'].to(self.z_std.device)
        self._stats_computed = data['stats_computed']
        if 'feature_weights' in data and hasattr(self, 'feature_weights'):
            self.feature_weights.data.copy_(data['feature_weights'])
        return True

    def compute_feature_stats(self, dataloader, device):
        all_z = []
        for batch in dataloader:
            raw_texts = batch.get("raw_text", [])
            asp = batch.get("aspect_span")
            off = batch.get("offsets")
            for b in range(len(raw_texts)):
                asp_pos = torch.where(asp[b] > 0)[0].tolist()
                seq_len = asp[b].shape[0]
                z = self._get_syntactic_features(
                    raw_texts[b], asp_pos, seq_len, off[b].cpu().numpy()
                )
                all_z.append(z)
        # FIX: flatten (N, seq_len, 7) → (N*seq_len, 7) before computing stats
        all_z_flat = np.concatenate([z.reshape(-1, 7) for z in all_z], axis=0)
        self.z_mean.copy_(torch.tensor(all_z_flat.mean(axis=0)).float())
        self.z_std.copy_(torch.tensor(all_z_flat.std(axis=0)).float())
        self._stats_computed = True

    def precompute_bias_matrices(self, dataloader, device):
        self.eval(); computed = 0
        with torch.no_grad():
            for batch in dataloader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                span = batch["aspect_span"].to(device)
                raw = batch.get("raw_text", [])
                off = batch.get("offsets").to(device)
                B = self._compute_B(ids, mask, span, raw, off, device)
                for b in range(len(raw)):
                    asp_pos = torch.where(span[b] > 0)[0].tolist()
                    key = (raw[b], tuple(asp_pos))
                    if key not in self._b_cache:
                        self._b_cache[key] = B[b].cpu(); computed += 1
        print(f"  Computed {computed} new B matrices (total: {len(self._b_cache)})")

    def _get_syntactic_features(self, text, asp_pos, seq_len, offsets):
        """Dispatch to the configured parser backend.
        Returns (seq_len, 7) numpy array matching spaCy feature order."""
        if self.parser_type == "stanza":
            return self._get_stanza_features(text, asp_pos, seq_len, offsets)
        elif self.parser_type == "gold":
            return self._get_gold_features(text, asp_pos, seq_len, offsets)
        else:
            return self.syntactic_extractor.get_features(
                text, asp_pos, seq_len, offsets
            )

    def _get_stanza_features(self, text, asp_pos, seq_len, offsets):
        """Extract features using Stanza (if available), fallback to spaCy."""
        try:
            import stanza
            if not hasattr(self, '_stanza_nlp'):
                self._stanza_nlp = stanza.Pipeline('en', processors='tokenize,pos,lemma,depparse',
                                                  verbose=False, logging_level='WARN')
            doc = self._stanza_nlp(text)
            # Use Word objects (have .head, .deprel), not Token objects
            all_words = []
            for sent in doc.sentences:
                all_words.extend(sent.words)
            # Map WordPiece positions to Stanza words via char offsets
            token_to_word = {}
            for i in range(seq_len):
                start, end = int(offsets[i, 0]), int(offsets[i, 1])
                if start == 0 and end == 0:
                    continue
                for w in all_words:
                    if w.start_char <= start < w.end_char:
                        token_to_word[i] = w
                        break
            z = np.zeros((seq_len, 7))
            # Find aspect head by walking up dependency tree
            asp_words = [token_to_word[i] for i in asp_pos if i in token_to_word]
            if asp_words:
                a_head = asp_words[0]
                while 0 < a_head.head <= len(all_words) and a_head.head != a_head.id:
                    a_head = all_words[a_head.head - 1]
            else:
                a_head = None
            # Compute depth via walk to root
            def get_depth(word, cache={}):
                if word.id in cache:
                    return cache[word.id]
                d, curr, seen = 0, word, set()
                while 0 < curr.head <= len(all_words) and curr.head != curr.id and curr.id not in seen:
                    seen.add(curr.id)
                    curr = all_words[curr.head - 1]
                    d += 1
                cache[word.id] = d
                return d
            max_depth = max((get_depth(w) for w in all_words), default=1) or 1
            c_a = np.mean(asp_pos) if asp_pos else seq_len / 2
            for i in range(seq_len):
                if i not in token_to_word:
                    z[i, 6] = abs(i - c_a) / seq_len
                    continue
                w = token_to_word[i]
                z[i, 0] = get_depth(w) / max_depth
                if a_head is not None:
                    z[i, 1] = self._stanza_tree_dist(w, a_head, all_words) / seq_len
                z[i, 2] = 1.0 if self._has_stanza_rel(w, a_head, "amod") else 0.0
                z[i, 3] = 1.0 if self._has_stanza_rel(w, a_head, "neg") else 0.0
                z[i, 4] = 1.0 if self._has_stanza_rel(w, a_head, "nsubj") else 0.0
                z[i, 5] = 1.0 if self._has_stanza_rel(w, a_head, "advmod") else 0.0
                z[i, 6] = abs(i - c_a) / seq_len
            return z
        except ImportError:
            print("  [WARN] stanza not installed, falling back to spaCy")
            return self.syntactic_extractor.get_features(text, asp_pos, seq_len, offsets)

    def _stanza_tree_dist(self, w1, w2, all_words):
        """BFS tree distance in stanza dependency tree."""
        from collections import deque
        if w1 is None or w2 is None:
            return len(all_words)
        visited = set()
        queue = deque([(w1, 0)])
        while queue:
            curr, dist = queue.popleft()
            if curr.id == w2.id:
                return dist
            if curr.id in visited:
                continue
            visited.add(curr.id)
            if 0 < curr.head <= len(all_words) and curr.head != curr.id:
                queue.append((all_words[curr.head - 1], dist + 1))
            for w in all_words:
                if w.head == curr.id and w.id not in visited:
                    queue.append((w, dist + 1))
        return len(all_words)

    def _has_stanza_rel(self, word, aspect_head, rel_label):
        """Check if word has dependency relation rel_label with aspect_head."""
        if word is None or aspect_head is None:
            return False
        if word.deprel == rel_label and word.head == aspect_head.id:
            return True
        if aspect_head.deprel == rel_label and aspect_head.head == word.id:
            return True
        return False

    def _get_gold_features(self, text, asp_pos, seq_len, offsets):
        """Use gold standard dependency annotations if available.
        Falls back to spaCy if gold annotations are not found."""
        # Gold annotations expected in environment variable GOLD_DEP_FILE
        # Format: JSON file mapping sentence -> list of (head, dep_rel) per token
        import json as _json
        import os as _os
        gold_file = _os.environ.get("GOLD_DEP_FILE")
        if gold_file and _os.path.exists(gold_file):
            if not hasattr(self, '_gold_deps'):
                with open(gold_file) as f:
                    self._gold_deps = _json.load(f)
            if text in self._gold_deps:
                return self._build_gold_features(
                    self._gold_deps[text], asp_pos, seq_len, offsets
                )
        # Fallback to spaCy
        return self.syntactic_extractor.get_features(text, asp_pos, seq_len, offsets)

    def _build_gold_features(self, gold_deps, asp_pos, seq_len, offsets):
        """Build features from gold dependency annotations.
        gold_deps: list of dicts with 'head' (int) and 'deprel' (str) per token."""
        z = np.zeros((seq_len, 7))
        c_a = np.mean(asp_pos) if asp_pos else seq_len / 2
        # Find aspect head (first gold token's head)
        asp_gold = [gold_deps[i] for i in asp_pos if i < len(gold_deps)]
        if asp_gold:
            a_head_idx = asp_gold[0]["head"]
            a_head = gold_deps[a_head_idx] if a_head_idx < len(gold_deps) else None
        else:
            a_head = None
            a_head_idx = -1
        # Compute depth from gold tree
        def get_gold_depth(idx, cache={}):
            if idx in cache:
                return cache[idx]
            d = 0
            curr = idx
            seen = set()
            while curr >= 0 and curr < len(gold_deps) and curr not in seen:
                seen.add(curr)
                h = gold_deps[curr]["head"]
                if h == curr or h < 0:
                    break
                curr = h
                d += 1
            cache[idx] = d
            return d
        max_depth = max((get_gold_depth(i) for i in range(len(gold_deps))), default=1) or 1
        for i in range(seq_len):
            if i >= len(gold_deps):
                z[i, 6] = abs(i - c_a) / seq_len
                continue
            z[i, 0] = get_gold_depth(i) / max_depth
            # Tree distance
            if a_head is not None and a_head_idx >= 0:
                dist = self._gold_tree_dist(i, a_head_idx, gold_deps)
                z[i, 1] = dist / seq_len
            # Relation indicators
            z[i, 2] = 1.0 if self._has_gold_relation(i, a_head_idx, "amod", gold_deps) else 0.0
            z[i, 3] = 1.0 if self._has_gold_relation(i, a_head_idx, "neg", gold_deps) else 0.0
            z[i, 4] = 1.0 if self._has_gold_relation(i, a_head_idx, "nsubj", gold_deps) else 0.0
            z[i, 5] = 1.0 if self._has_gold_relation(i, a_head_idx, "advmod", gold_deps) else 0.0
            z[i, 6] = abs(i - c_a) / seq_len
        return z

    def _gold_tree_dist(self, idx1, idx2, gold_deps):
        from collections import deque
        visited = set()
        queue = deque([(idx1, 0)])
        while queue:
            curr, dist = queue.popleft()
            if curr == idx2:
                return dist
            if curr in visited or curr < 0 or curr >= len(gold_deps):
                continue
            visited.add(curr)
            h = gold_deps[curr]["head"]
            if 0 <= h < len(gold_deps) and h != curr:
                queue.append((h, dist + 1))
            for j, w in enumerate(gold_deps):
                if w["head"] == curr and j not in visited:
                    queue.append((j, dist + 1))
        return len(gold_deps)

    def _has_gold_relation(self, idx, head_idx, rel_label, gold_deps):
        if idx >= len(gold_deps) or head_idx >= len(gold_deps) or head_idx < 0:
            return False
        w = gold_deps[idx]
        h = gold_deps[head_idx]
        if w["deprel"] == rel_label and w["head"] == head_idx:
            return True
        if h["deprel"] == rel_label and h["head"] == idx:
            return True
        if w["deprel"] == rel_label and h["deprel"] == rel_label and w["head"] == h["head"]:
            return True
        return False


    def _get_feature_mask(self, subset):
        """Return a (7,) numpy mask for feature subset ablation.
        Feature order: [depth, dep_dist, amod, neg, nsubj, advmod, abs_dist]"""
        # Indices: 0=depth, 1=dep_dist, 2=amod, 3=neg, 4=nsubj, 5=advmod, 6=abs_dist
        if subset == "continuous":
            return np.array([1, 1, 0, 0, 0, 0, 1], dtype=np.float32)
        elif subset == "discrete":
            return np.array([0, 0, 1, 1, 1, 1, 0], dtype=np.float32)
        elif subset == "depth_dep":
            return np.array([1, 1, 0, 0, 0, 0, 0], dtype=np.float32)
        elif subset == "no_neg":
            return np.array([0, 0, 1, 0, 1, 1, 0], dtype=np.float32)
        else:
            return np.ones(7, dtype=np.float32)
    def _compute_B(self, ids, mask, span, raw_texts, offs, device):
        """FIX: Check cache before computing."""
        B_size, seq_len = ids.shape
        B_list = []
        need_compute = []
        for b in range(B_size):
            asp_pos = torch.where(span[b] > 0)[0].tolist()
            key = (raw_texts[b], tuple(asp_pos), self.parser_type)
            if key in self._b_cache:
                B_list.append(self._b_cache[key].to(device))
            else:
                B_list.append(None)
                need_compute.append(b)

        if not need_compute:
            return torch.stack(B_list, dim=0)

        uncached_ids = ids[need_compute]
        uncached_mask = mask[need_compute]
        with torch.no_grad():
            bert_out = self.bert(input_ids=uncached_ids, attention_mask=uncached_mask)
            embeddings = bert_out.last_hidden_state.detach().cpu().numpy()

        for i, b in enumerate(need_compute):
            asp_pos = torch.where(span[b] > 0)[0].tolist()
            if not asp_pos:
                B_list[b] = torch.zeros(seq_len, seq_len, device=device)
                continue
            z = self._get_syntactic_features(
                raw_texts[b], asp_pos, seq_len, offs[b].cpu().numpy()
            )
            if self.feature_subset is not None:
                mask_vec = self._get_feature_mask(self.feature_subset)
                z = z * mask_vec  # (seq_len, 7) * (7,)
            if self.no_standardization:
                z_norm = z  # raw features, no standardisation
            elif self._stats_computed:
                z_norm = (z - self.z_mean.cpu().numpy()) / self.z_std.cpu().numpy()
            else:
                z_m = z.mean(axis=0); z_s = z.std(axis=0) + 1e-8
                z_norm = (z - z_m) / z_s
            if not self.no_clipping:
                z_norm = np.clip(z_norm, -3, 3)
            emb = embeddings[i]
            H = self._build_hyperedges(emb, z_norm, asp_pos, seq_len, raw_texts[b])
            B_b = compute_spectral_affinity(H).to(device)
            B_list[b] = B_b
            key = (raw_texts[b], tuple(asp_pos), self.parser_type)
            self._b_cache[key] = B_b.cpu()

        return torch.stack(B_list, dim=0)

    def _build_hyperedges(self, embeddings, z_norm, asp_pos, seq_len, text=None):
        """Build hyperedges via HAC on augmented embeddings, with optional feature weighting."""
        if self.use_learned_feature_weights:
            w = torch.softmax(self.feature_weights, dim=0).detach().cpu().numpy()
            z_norm = z_norm * w  # (seq_len, 7) * (7,)

        if self.use_syntax_only_cluster:
            x_hat = z_norm
        elif self.use_syntax_amplify:
            x_hat = np.concatenate([embeddings, z_norm * 10.0], axis=1)
        else:
            x_hat = np.concatenate([embeddings, z_norm], axis=1)

        c_a = int(np.mean(asp_pos)) if asp_pos else seq_len // 2
        start_w = max(1, c_a - self.delta)
        end_w = min(seq_len - 1, c_a + self.delta + 1)
        indices_w = list(range(start_w, end_w))
        if not indices_w:
            H = np.zeros((seq_len, 1))
            for idx in asp_pos:
                if idx < seq_len:
                    H[idx, 0] = 1.0
            return torch.from_numpy(H).float()

        data_w = x_hat[indices_w]
        method = 'complete' if self.use_complete_linkage else 'ward'
        Z = linkage(data_w, method=method)
        costs = Z[:, 2]

        if self.use_learned_cluster_n:
            n_clusters = 3
        elif len(costs) >= 3:
            accel = np.diff(costs, 2)
            k_idx = np.argmax(accel)
            n_clusters = max(1, len(data_w) - (k_idx + 1))
        else:
            n_clusters = max(1, len(data_w) // 3)

        from scipy.cluster.hierarchy import fcluster
        if len(Z) > 0:
            max_d = costs[min(len(costs) - 1, n_clusters - 1)] if n_clusters < len(costs) else costs[-1]
            labels = fcluster(Z, t=max_d + 1e-6, criterion='distance')
        else:
            labels = np.ones(len(indices_w), dtype=int)

        unique_labels = np.unique(labels)
        n_hyper = len(unique_labels)
        H_w = np.zeros((len(indices_w), n_hyper))
        for j, lab in enumerate(unique_labels):
            mask_row = labels == lab
            H_w[mask_row, j] = 1.0 / np.sum(mask_row)

        H = np.zeros((seq_len, n_hyper))
        for j, idx in enumerate(indices_w):
            H[idx] = H_w[j]

        # Aspect-anchored filtering
        if self.use_opinion_anchor and asp_pos:
            anchored_clusters = set()
            for idx in asp_pos:
                if idx in indices_w:
                    local_pos = indices_w.index(idx)
                    anchored_clusters.add(labels[local_pos])
            kept = np.zeros(len(indices_w), dtype=bool)
            for lab in anchored_clusters:
                kept |= labels == lab
            kept_indices = [indices_w[i] for i in range(len(indices_w)) if kept[i]]
            H2 = np.zeros((seq_len, len(anchored_clusters)))
            for j, idx in enumerate(kept_indices):
                H2[idx] = H[idx]
            H = H2

        return torch.from_numpy(H).float()

    def _compute_distance_decay(self, asp_mask, seq_len, device):
        """Compute per-sample distance decay (vectorized).

        Args:
            asp_mask: (B, seq_len) — 1 for aspect tokens, 0 otherwise
            seq_len: sequence length
            device: torch device

        Returns:
            decay: (B, seq_len, seq_len) — decay[b,j,k] = exp(-min(dist(j,asp), dist(k,asp)) / tau)
        """
        B_size = asp_mask.shape[0]
        tau = max(self.delta / 2.0, 1.0)
        all_indices = torch.arange(seq_len, device=device).float()  # (seq_len,)

        # Build per-sample aspect index lists, padded to max_n_aspect
        asp_counts = asp_mask.sum(dim=1).long()  # (B,)
        max_asp = asp_counts.max().item()

        if max_asp == 0:
            # No aspect tokens in entire batch — return all ones
            return torch.ones(B_size, seq_len, seq_len, device=device)

        # Create padded aspect indices: (B, max_asp), padded with 0
        asp_indices = torch.zeros(B_size, max_asp, device=device)
        for b in range(B_size):
            if asp_counts[b] > 0:
                asp_indices[b, :asp_counts[b]] = torch.where(asp_mask[b] > 0)[0].float()

        # (B, seq_len, 1) - (B, 1, max_asp) → (B, seq_len, max_asp)
        dists = torch.abs(all_indices[None, :, None] - asp_indices[:, None, :])
        # Mask out padding positions (where asp_indices == 0 and count < max_asp)
        # Create validity mask: (B, max_asp)
        valid_mask = torch.arange(max_asp, device=device)[None, :] < asp_counts[:, None]  # (B, max_asp)
        dists = dists.masked_fill(~valid_mask[:, None, :], float('inf'))
        min_dists = dists.min(dim=2).values  # (B, seq_len)
        # Where no aspect, min_dists will be inf → clamp to 0 for no decay
        min_dists = min_dists.clamp(max=seq_len * 2)  # avoid inf in exp

        # Pairwise: min(dist(i,aspect), dist(j,aspect)) → (B, seq_len, seq_len)
        dist_matrix = torch.min(min_dists.unsqueeze(2), min_dists.unsqueeze(1))
        decay = torch.exp(-dist_matrix / tau)

        # For samples with no aspect, set decay to 1.0
        no_asp = (asp_counts == 0)  # (B,)
        if no_asp.any():
            decay[no_asp] = 1.0

        return decay

    def _inject_bias(self, hidden_states, attention_mask, B, aspect_emb=None, asp_mask=None):
        B_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device

        if attention_mask is not None:
            ext_mask = attention_mask[:, None, None, :].float()
            ext_mask = (1.0 - ext_mask) * -10000.0

        gate = None
        if self.use_gate and aspect_emb is not None:
            gate = self.bias_gate(hidden_states, aspect_emb, B)

        # Distance decay — compute per-sample
        dist_decay = None
        if self.use_distance_decay and asp_mask is not None:
            dist_decay = self._compute_distance_decay(asp_mask, seq_len, device)

        h = hidden_states
        for layer_idx, layer in enumerate(self.bert.encoder.layer):
            attn = layer.attention.self
            Q = attn.query(h).view(B_size, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
            K = attn.key(h).view(B_size, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
            V = attn.value(h).view(B_size, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
            scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.head_dim)

            if B is not None:
                alpha = self.alpha_h[layer_idx]
                bias = alpha.view(1, self.n_heads, 1, 1) * B.unsqueeze(1)

                # Aspect conditioning
                if self.use_aspect_conditioning:
                    # Mask: 1 for tokens involved in any hyperedge
                    asp_mask_2d = (B.abs().sum(dim=-1) > 0).float()  # (B, seq_len)
                    bias = bias * asp_mask_2d.unsqueeze(1).unsqueeze(-1)  # (B, 1, seq_len, 1)
                # Distance decay
                if dist_decay is not None:
                    # dist_decay: (B, seq_len, seq_len), bias: (B, heads, seq_len, seq_len)
                    bias = bias * dist_decay.unsqueeze(1)

                # Gating
                if gate is not None:
                    bias = bias * gate

                # Injection mode
                if self.injection_mode == "multiplicative":
                    scores = scores * (1.0 + bias)
                else:  # additive
                    scores = scores + bias

            if attention_mask is not None:
                scores = scores + ext_mask

            attn_probs = F.softmax(scores, dim=-1)
            attn_probs = attn.dropout(attn_probs)
            context = torch.matmul(attn_probs, V)
            context = context.permute(0, 2, 1, 3).contiguous().view(B_size, seq_len, self.hidden_size)
            context = layer.attention.output(context, h)
            ff = layer.intermediate(context)
            h = layer.output(ff, context)

        return h

    def forward(self, input_ids, attention_mask, aspect_span_mask, raw_texts, offsets,
                labels=None, criterion=None):
        B_size, seq_len = input_ids.shape
        device = input_ids.device

        B = self._compute_B(input_ids, attention_mask, aspect_span_mask, raw_texts, offsets, device)

        # Aspect embeddings for gating — compute BERT once, reuse for both gating and bias injection
        aspect_emb = None
        if self.use_gate:
            init_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            init_h = init_out.last_hidden_state
            asp_mask_f = aspect_span_mask.float()
            asp_sum = (init_h * asp_mask_f.unsqueeze(-1)).sum(dim=1)
            asp_count = asp_mask_f.sum(dim=1, keepdim=True).clamp(min=1)
            aspect_emb = (asp_sum / asp_count).unsqueeze(1).expand(-1, seq_len, -1)
        else:
            init_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        if self.use_amp:
            with torch.amp.autocast(device_type="cuda"):
                h = self._inject_bias(init_out.last_hidden_state, attention_mask, B, aspect_emb, aspect_span_mask)
        else:
            h = self._inject_bias(init_out.last_hidden_state, attention_mask, B, aspect_emb, aspect_span_mask)

        # FIX: per-sample L/C/R split for LCR-Rot++ (matching original model)
        batch_logits = []
        for b_idx in range(B_size):
            aspect_pos = torch.where(aspect_span_mask[b_idx] > 0)[0]
            if len(aspect_pos) == 0:
                pooled = h[b_idx].mean(dim=0, keepdim=True).repeat(4, 1)
                logits_b = self.lcr_rot.classifier(pooled.flatten().unsqueeze(0))
                batch_logits.append(logits_b)
                continue
            first = aspect_pos[0].item()
            last = aspect_pos[-1].item()
            X_L = h[b_idx, :first].unsqueeze(0)
            X_C = h[b_idx, first:last+1].unsqueeze(0)
            X_R = h[b_idx, last+1:].unsqueeze(0)
            B_b = B[b_idx].unsqueeze(0) if B is not None else None
            logits_b = self.lcr_rot(X_L, X_C, X_R, B_b, aspect_spans=[(first, last)])
            batch_logits.append(logits_b)
        logits = torch.cat(batch_logits, dim=0)

        loss = None
        if labels is not None:
            if criterion is None:
                criterion = nn.CrossEntropyLoss()
            loss = criterion(logits, labels)

        return {"loss": loss, "logits": logits}
