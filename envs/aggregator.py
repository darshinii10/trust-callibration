"""
Evidence aggregation module for fusing multi-source signals.
"""

import numpy as np
from typing import Dict


class EvidenceAggregator:
    """
    Aggregates evidence from multiple sources using trust weights.
    """
    
    SOURCES = ["anomaly_detector", "network_monitor", "rule_engine", "unreliable_feed"]
    DECISIONS = ["IGNORE", "INVESTIGATE", "ESCALATE"]
    
    def aggregate(self, signals: Dict, trust_state: Dict, action: int) -> Dict:
        """
        Aggregate signals into fused score and final decision.
        
        Args:
            signals: Dict with scores, confidences, reliability_factors
            trust_state: Current trust weights and suppression flags
            action: Current action index (affects decision bias)
        
        Returns:
            result: Dict with fused_score, decision, and intermediate values
        """
        scores = signals["scores"]
        confidences = signals["confidences"]
        weights = trust_state["weights"]
        suppressed = trust_state["suppressed"]
        
        # Compute weighted fused score
        fused_score = 0.0
        total_weight = 0.0
        
        for source in self.SOURCES:
            if not suppressed[source]:
                # Weight by trust and confidence
                effective_weight = weights[source] * confidences[source]
                fused_score += effective_weight * scores[source]
                total_weight += effective_weight
        
        if total_weight > 0:
            fused_score /= total_weight
        else:
            fused_score = 0.5  # Default if all suppressed
        
        # ENSEMBLE VOTING: Add majority vote as secondary signal
        ensemble_score = self._compute_ensemble_vote(scores, suppressed)
        
        # Blend weighted average with ensemble vote (85% weighted, 15% ensemble)
        blended_score = 0.85 * fused_score + 0.15 * ensemble_score
        
        # Apply action-specific bias
        decision_bias = self._get_decision_bias(action)
        biased_score = np.clip(blended_score + decision_bias, 0.0, 1.0)
        
        # Map to decision
        decision = self._map_to_decision(biased_score, action)
        
        return {
            "fused_score": blended_score,  # Return blended score
            "biased_score": biased_score,
            "decision": decision,
            "decision_bias": decision_bias,
            "ensemble_score": ensemble_score  # Track ensemble contribution
        }
    
    def _compute_ensemble_vote(self, scores: Dict, suppressed: Dict, threshold: float = 0.5) -> float:
        """
        Compute ensemble voting score (simple majority vote).
        
        Args:
            scores: Source threat scores
            suppressed: Suppression flags
            threshold: Voting threshold
        
        Returns:
            ensemble_score: Normalized vote score (0-1)
        """
        active_scores = [
            scores[source] for source in self.SOURCES 
            if not suppressed[source]
        ]
        
        if not active_scores:
            return 0.5  # Neutral if no active sources
        
        # Count votes above threshold
        votes = sum(1 for score in active_scores if score > threshold)
        total_voters = len(active_scores)
        
        # Normalize to 0-1 range
        vote_ratio = votes / total_voters
        
        # Map vote ratio to threat score
        # 0% voting → 0.0, 50% voting → 0.5, 100% voting → 1.0
        ensemble_score = vote_ratio
        
        return ensemble_score
    
    def _get_decision_bias(self, action: int) -> float:
        """
        Get decision bias based on action.
        
        Args:
            action: Action index
        
        Returns:
            bias: Score adjustment
        """
        if action == 4:  # Conservative - bias toward investigate
            return -0.05
        elif action == 5:  # Aggressive - bias toward escalate
            return 0.10
        elif action == 6:  # Defensive - bias away from escalate
            return -0.10
        else:
            return 0.0
    
    def _map_to_decision(self, score: float, action: int) -> str:
        """
        Map fused score to operational decision.
        
        Args:
            score: Fused threat score (0-1)
            action: Action index (may affect thresholds)
        
        Returns:
            decision: IGNORE, INVESTIGATE, or ESCALATE
        """
        # Adjust thresholds based on action
        if action == 6:  # Defensive - higher escalation threshold
            ignore_threshold = 0.35
            investigate_threshold = 0.70
        else:
            ignore_threshold = 0.30
            investigate_threshold = 0.60
        
        if score < ignore_threshold:
            return "IGNORE"
        elif score < investigate_threshold:
            return "INVESTIGATE"
        else:
            return "ESCALATE"