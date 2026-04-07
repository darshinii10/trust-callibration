"""
Conflict analysis module for measuring inter-source disagreement.
"""

import numpy as np
from typing import Dict


class ConflictAnalyzer:
    """
    Analyzes conflict and disagreement among information sources.
    """
    
    SOURCES = ["anomaly_detector", "network_monitor", "rule_engine", "unreliable_feed"]
    
    def compute(self, signals: Dict, trust_state: Dict) -> float:
        """
        Compute conflict score based on source disagreement.
        
        Args:
            signals: Dict with scores, confidences
            trust_state: Current trust state
        
        Returns:
            conflict: Conflict score (0-1), higher means more disagreement
        """
        scores = signals["scores"]
        confidences = signals["confidences"]
        weights = trust_state["weights"]
        suppressed = trust_state["suppressed"]
        
        # Collect active source scores
        active_scores = []
        active_confidences = []
        active_weights = []
        
        for source in self.SOURCES:
            if not suppressed[source]:
                active_scores.append(scores[source])
                active_confidences.append(confidences[source])
                active_weights.append(weights[source])
        
        if len(active_scores) < 2:
            return 0.0  # No conflict if only one source
        
        active_scores = np.array(active_scores)
        active_confidences = np.array(active_confidences)
        active_weights = np.array(active_weights)
        
        # Compute pairwise disagreement
        n = len(active_scores)
        pairwise_diff = 0.0
        count = 0
        
        for i in range(n):
            for j in range(i + 1, n):
                diff = abs(active_scores[i] - active_scores[j])
                # Weight by confidences and trust
                weight = (active_confidences[i] * active_confidences[j] *
                         active_weights[i] * active_weights[j])
                pairwise_diff += diff * weight
                count += weight
        
        if count > 0:
            conflict = pairwise_diff / count
        else:
            conflict = 0.0
        
        # Also consider variance
        variance = np.var(active_scores)
        
        # Combine pairwise and variance measures
        conflict_combined = 0.7 * conflict + 0.3 * variance
        
        return np.clip(conflict_combined, 0.0, 1.0)