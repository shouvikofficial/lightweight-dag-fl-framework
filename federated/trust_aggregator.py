"""
===========================================================
 MULTI-FACTOR ADAPTIVE TRUST-AWARE AGGREGATOR
===========================================================

Computes dynamic Trust Scores using a 4-Factor Adaptive Formula:
  Trust_i = 0.35 * Historical_Trust_i
           + 0.25 * Gradient_Similarity_i
           + 0.20 * Validation_Accuracy_i
           + 0.20 * Blockchain_Verification_i

Additionally applies a Multi-Factor Anomaly Gating layer:
  - If gradient cosine similarity < 0.0 → REJECT (sign inversion detected)
  - If validation accuracy < 0.45       → REJECT (model corruption detected)
  These gates operate independently of the 4-factor score and override it.

Implements a 3-Tier Security Action System:
  - Trust >= 0.8  : ACCEPT  (Full aggregation weight)
  - 0.5 <= T < 0.8: PENALIZE (50% aggregation weight)
  - Trust < 0.5   : REJECT  (Excluded from global update)

Design Choices:
  - Historical trust is initialized optimistically at 1.0 for new clients.
    This assumes new participants are legitimate until proven otherwise.
  - The consensus reference vector is computed from ALL clients under an assumed
    honest-majority setting. With 3 honest clients and 1 adversarial, the honest
    majority (75%) dominates the unit-norm reference direction. This is NOT a
    mathematically guaranteed Byzantine-robust consensus for arbitrary updates.
  - Gradient similarity is a global cosine similarity computed across all model
    layers without constructing a flattened vector (memory-efficient).
  - Blockchain verification is binary (1.0 if valid, 0.0 if invalid).
    In the Byzantine benchmark experiments, blockchain is held True to isolate
    the gradient similarity and accuracy detection factors.
  - Free-rider detection: a zero-delta update has cosine similarity = 0
    (handled as zero-norm → returns 0.0), giving scaled_sim = 0.5.
    This reduces trust score across rounds (trust decay mechanism).

Supports Adaptive Trust Decay & Gradual Recovery across FL rounds.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional


def _cosine_similarity_global(weights1: List[np.ndarray], weights2: List[np.ndarray]) -> float:
    """
    Computes global cosine similarity across all model layer weight tensors.

    Mathematically equivalent to cosine similarity on the flattened parameter
    vector, but computed layer-by-layer to avoid constructing a large flat vector.

    Note: This is a GLOBAL similarity metric (not an average of per-layer values).
    The dot products and norms are accumulated across all layers before the final
    cosine is computed.
    """
    dot_prod  = 0.0
    norm1_sq  = 0.0
    norm2_sq  = 0.0
    for w1, w2 in zip(weights1, weights2):
        w1_f = w1.astype(np.float32)
        w2_f = w2.astype(np.float32)
        dot_prod  += float(np.sum(w1_f * w2_f))
        norm1_sq  += float(np.sum(w1_f * w1_f))
        norm2_sq  += float(np.sum(w2_f * w2_f))
    norm1 = np.sqrt(norm1_sq)
    norm2 = np.sqrt(norm2_sq)
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0  # Zero-delta update (e.g., free-rider) returns sim=0
    return float(dot_prod / (norm1 * norm2))


class TrustAwareAggregator:
    """
    4-Factor Adaptive Trust-Aware Aggregator with Anomaly Gating and 3-Tier Security.

    The full detection pipeline is:
      1. Compute 4-factor trust score for each client.
      2. Apply anomaly gating rules (sim < 0 or acc < 0.45 → force REJECT).
      3. Apply 3-tier decision (ACCEPT / PENALIZE / REJECT) based on trust score.

    Weights:
        w_hist = 0.35  (Historical Trust — optimistic initialization at 1.0)
        w_sim  = 0.25  (Global Gradient Cosine Similarity)
        w_acc  = 0.20  (Validation Accuracy on client's local hold-out set)
        w_bc   = 0.20  (Blockchain Verification — binary: 1.0 valid, 0.0 invalid)
    """

    def __init__(
        self,
        w_hist: float = 0.35,
        w_sim:  float = 0.25,
        w_acc:  float = 0.20,
        w_bc:   float = 0.20,
        accept_threshold: float = 0.80,
        reject_threshold: float = 0.50,
    ):
        self.w_hist = w_hist
        self.w_sim  = w_sim
        self.w_acc  = w_acc
        self.w_bc   = w_bc
        self.accept_threshold = accept_threshold
        self.reject_threshold = reject_threshold

        # Stores trust scores across rounds — enables historical trust decay/recovery
        self.client_trust_scores: Dict[str, float] = {}

    def compute_trust_scores(
        self,
        client_ids:              List[str],
        client_weights:          List[List[np.ndarray]],
        client_accuracies:       Optional[Dict[str, float]] = None,
        blockchain_validations:  Optional[Dict[str, bool]]  = None,
        prev_global_weights:     Optional[List[np.ndarray]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Computes the 4-factor adaptive trust score for each client, then applies
        anomaly gating to determine the final security action.
        """
        if not client_weights or not client_ids:
            return {}

        client_accuracies      = client_accuracies     or {cid: 0.80 for cid in client_ids}
        blockchain_validations = blockchain_validations or {cid: True for cid in client_ids}

        # Compute layer-wise weight update deltas: ΔW_i = W_client_i - W_global
        client_deltas = []
        for weights in client_weights:
            if prev_global_weights is not None:
                delta = [w - g for w, g in zip(weights, prev_global_weights)]
            else:
                delta = weights
            client_deltas.append(delta)

        # ── Consensus Reference Vector ──
        # Built from unit-norm normalized deltas of ALL clients (including any adversarial one).
        # With honest majority (≥ 3 of 4 clients), the reference direction is dominated
        # by honest updates. Unit-norm normalization prevents high-magnitude attacks
        # (e.g., Gaussian noise) from skewing the reference direction.
        num_layers = len(client_deltas[0])
        ref_delta  = []
        for layer_idx in range(num_layers):
            layer_sum = np.zeros_like(client_deltas[0][layer_idx], dtype=np.float32)
            for c_delta in client_deltas:
                l_vec  = c_delta[layer_idx].astype(np.float32)
                l_norm = np.linalg.norm(l_vec)
                normalized_l = l_vec / (l_norm + 1e-7) if l_norm > 1e-7 else l_vec
                layer_sum += normalized_l
            layer_sum /= float(len(client_deltas))
            ref_delta.append(layer_sum)

        results = {}
        for cid, delta_layers in zip(client_ids, client_deltas):

            # Factor 1: Global Cosine Similarity of client delta vs. consensus reference
            # sim ∈ [-1, 1]; scaled_sim ∈ [0, 1]
            sim        = _cosine_similarity_global(delta_layers, ref_delta)
            scaled_sim = float(np.clip((sim + 1.0) / 2.0, 0.0, 1.0))

            # Factor 2: Validation Accuracy on client's local hold-out partition
            acc = float(np.clip(client_accuracies.get(cid, 0.5), 0.0, 1.0))

            # Factor 3: Blockchain Verification Score
            bc_valid  = bool(blockchain_validations.get(cid, True))
            bc_score  = 1.0 if bc_valid else 0.0

            # Factor 4: Historical Trust (optimistic initialization: 1.0 for new clients)
            prev_trust = self.client_trust_scores.get(cid, 1.0)

            # ── 4-Factor Dynamic Trust Score ──
            new_trust = (
                self.w_hist * prev_trust
                + self.w_sim  * scaled_sim
                + self.w_acc  * acc
                + self.w_bc   * bc_score
            )
            new_trust = float(np.clip(new_trust, 0.0, 1.0))

            # ── Multi-Factor Anomaly Gating (overrides trust score) ──
            #
            # Gate 1: Gradient sign inversion detected — cosine similarity < 0
            #   e.g., sign-flip attack: ΔW' = -2.5·ΔW gives sim ≈ -1.0
            #
            # Gate 2: Model corruption detected — validation accuracy collapse
            #   e.g., Gaussian noise N(0, 1.0) destroys model → val_acc ≈ 0.20
            #
            # Free-rider (zero delta): sim=0 → scaled_sim=0.5, acc≈valid.
            # Not caught by these hard gates. Instead, the below-consensus similarity
            # (scaled_sim=0.5 vs honest clients ~0.75-1.0) progressively reduces the
            # trust score across rounds. The client may transition from ACCEPT to
            # PENALIZE/REJECT depending on the accumulated historical trust.
            if sim < 0.0 or acc < 0.45:
                action    = "REJECT"
                new_trust = min(new_trust, 0.35)
            elif new_trust >= self.accept_threshold:
                action = "ACCEPT"
            elif new_trust >= self.reject_threshold:
                action = "PENALIZE"
            else:
                action = "REJECT"

            # Persist updated trust score for next round
            self.client_trust_scores[cid] = new_trust

            results[cid] = {
                "similarity":        float(sim),
                "scaled_similarity": scaled_sim,
                "val_accuracy":      acc,
                "blockchain_valid":  bc_valid,
                "prev_trust":        prev_trust,
                "trust_score":       new_trust,
                "action":            action,
            }

        return results

    def aggregate(
        self,
        client_ids:             List[str],
        client_weights:         List[List[np.ndarray]],
        client_sizes:           List[int],
        client_accuracies:      Optional[Dict[str, float]] = None,
        blockchain_validations: Optional[Dict[str, bool]]  = None,
        prev_global_weights:    Optional[List[np.ndarray]] = None,
    ) -> Tuple[List[np.ndarray], Dict[str, Dict[str, float]]]:
        """
        Aggregates client parameters using dynamic trust weighting.

        3-Tier Weight Adjustment:
          ACCEPT   → full weight   : Trust_i × DatasetSize_i
          PENALIZE → 50% weight    : Trust_i × 0.5 × DatasetSize_i
          REJECT   → excluded (0%) : no contribution to global update
        """
        trust_info = self.compute_trust_scores(
            client_ids=client_ids,
            client_weights=client_weights,
            client_accuracies=client_accuracies,
            blockchain_validations=blockchain_validations,
            prev_global_weights=prev_global_weights,
        )

        effective_weights = []
        valid_indices     = []

        for i, cid in enumerate(client_ids):
            info    = trust_info[cid]
            action  = info["action"]
            t_score = info["trust_score"]
            size    = client_sizes[i]

            if action == "ACCEPT":
                effective_weights.append(t_score * size)
                valid_indices.append(i)
            elif action == "PENALIZE":
                effective_weights.append(t_score * 0.5 * size)
                valid_indices.append(i)
            # REJECT: excluded — no weight, no contribution

        # Safety fallback: if every client was rejected, use the highest-trust client
        if not valid_indices:
            best_cid = max(trust_info.keys(), key=lambda k: trust_info[k]["trust_score"])
            best_idx = client_ids.index(best_cid)
            valid_indices     = [best_idx]
            effective_weights = [trust_info[best_cid]["trust_score"] * client_sizes[best_idx]]
            trust_info[best_cid]["action"] = "PENALIZE (FALLBACK)"

        total_weight = sum(effective_weights)
        norm_weights = [w / total_weight for w in effective_weights]

        # Weighted layer-wise aggregation in float64 precision → cast back to original dtype
        first_layers = client_weights[valid_indices[0]]
        aggregated   = []
        for layer_idx in range(len(first_layers)):
            l_dtype       = first_layers[layer_idx].dtype
            weighted_layer = np.zeros(first_layers[layer_idx].shape, dtype=np.float64)
            for idx, i in enumerate(valid_indices):
                weighted_layer += client_weights[i][layer_idx].astype(np.float64) * norm_weights[idx]
            aggregated.append(weighted_layer.astype(l_dtype))

        return aggregated, trust_info
