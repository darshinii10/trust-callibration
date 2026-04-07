"""
Uncertainty estimation module.
"""

import numpy as np
from typing import Dict


class UncertaintyEstimator:
    """
    Estimates decision uncertainty from signals and fused results.
    """
    
    SOURCES = ["anomaly_detector", "network_monitor", "rule_engine", "unreliable_feed"]
    
    def compute(self, signals: Dict, fused_result: Dict, trust_state: Dict) -> float:
        """
        Compute uncertainty score.
        
        Args:
            signals: Dict with scores, confidences
            fused_result: Fused aggregation result
            trust_state: Current trust state
        
        Returns:
            uncertainty: Uncertainty score (0-1), higher means more uncertain
        """
        fused_score = fused_result["fused_score"]
        scores = signals["scores"]
        confidences = signals["confidences"]
        suppressed = trust_state["suppressed"]
        
        # Collect active sources
        active_scores = []
        active_confidences = []
        
        for source in self.SOURCES:
            if not suppressed[source]:
                active_scores.append(scores[source])
                active_confidences.append(confidences[source])
        
        if not active_scores:
            return 1.0  # Maximum uncertainty if no active sources
        
        active_scores = np.array(active_scores)
        active_confidences = np.array(active_confidences)
        
        # Component 1: Decision margin
        # Uncertainty is high when fused_score is near decision thresholds
        ignore_threshold = 0.30
        investigate_threshold = 0.60
        
        margin_to_lower = abs(fused_score - ignore_threshold)
        margin_to_upper = abs(fused_score - investigate_threshold)
        min_margin = min(margin_to_lower, margin_to_upper)
        
        # Normalize to 0-1, where small margin = high uncertainty
        margin_uncertainty = 1.0 - min(min_margin / 0.3, 1.0)
        
        # Component 2: Low consensus
        variance_uncertainty = np.var(active_scores)
        
        # Component 3: Low confidence
        avg_confidence = np.mean(active_confidences)
        confidence_uncertainty = 1.0 - avg_confidence
        
        # Combine components
        uncertainty = (
            0.4 * margin_uncertainty +
            0.3 * variance_uncertainty +
            0.3 * confidence_uncertainty
        )
        
        return np.clip(uncertainty, 0.0, 1.0)