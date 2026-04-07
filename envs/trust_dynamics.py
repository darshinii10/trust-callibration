"""
Trust dynamics module for adaptive trust weighting.
"""

import numpy as np
from typing import Dict


class TrustDynamics:
    """
    Manages adaptive trust weights and suppression flags for information sources.
    """
    
    SOURCES = ["anomaly_detector", "network_monitor", "rule_engine", "unreliable_feed"]
    
    def __init__(self):
        self.weights = {}
        self.suppressed = {}
        self.reliability = {}
        self.correctness_history = {}
        self.momentum = 0.8  # Smoothing factor for trust updates
        
        self.reset()
    
    def reset(self):
        """Reset trust state to initial values."""
        # Initialize equal weights
        for source in self.SOURCES:
            self.weights[source] = 0.25
            self.suppressed[source] = False
            self.reliability[source] = 0.7  # Start with neutral reliability
            self.correctness_history[source] = []
    
    def update(self, trust_update: Dict, signals: Dict):
        """
        Update trust state based on action and signal performance.
        
        Args:
            trust_update: Dict with new weights and suppression flags from action
            signals: Current signals including reliability_factors
        """
        # Apply weight updates with momentum
        for source in self.SOURCES:
            new_weight = trust_update["weights"][source]
            self.weights[source] = (
                self.momentum * self.weights[source] + 
                (1 - self.momentum) * new_weight
            )
        
        # Normalize weights
        total_weight = sum(self.weights.values()) + 1e-8
        for source in self.SOURCES:
            self.weights[source] /= total_weight
        
        # Update suppression flags
        for source in self.SOURCES:
            self.suppressed[source] = trust_update["suppress"][source]
        
        # Update reliability based on source reliability factors with DECAY
        for source in self.SOURCES:
            signal_reliability = signals["reliability_factors"][source]
            
            # Exponential moving average
            self.reliability[source] = (
                0.9 * self.reliability[source] + 
                0.1 * signal_reliability
            )
            
            # RELIABILITY DECAY: Accelerate decay for unreliable sources
            if source == "unreliable_feed" and self.reliability[source] < 0.5:
                # Apply faster decay to unreliable feed when it's performing poorly
                self.reliability[source] *= 0.97  # 3% decay per step
            
            # Also apply slight decay to any source that drops below 0.4 reliability
            if self.reliability[source] < 0.4:
                self.reliability[source] *= 0.98  # 2% decay per step
            
            # Clamp reliability to valid range
            self.reliability[source] = np.clip(self.reliability[source], 0.1, 1.0)
    
    def record_correctness(self, source: str, correct: bool):
        """
        Record whether a source's prediction was correct.
        
        Args:
            source: Source name
            correct: Whether the source was correct
        """
        self.correctness_history[source].append(1.0 if correct else 0.0)
        
        # Keep only recent history
        if len(self.correctness_history[source]) > 10:
            self.correctness_history[source].pop(0)
    
    def get_state(self) -> Dict:
        """
        Get current trust state.
        
        Returns:
            state: Dict with weights, suppressed, reliability
        """
        return {
            "weights": self.weights.copy(),
            "suppressed": self.suppressed.copy(),
            "reliability": self.reliability.copy(),
            "correctness_history": {k: v.copy() for k, v in self.correctness_history.items()}
        }
    
    def get_source_performance(self, source: str) -> float:
        """
        Get recent performance score for a source.
        
        Args:
            source: Source name
        
        Returns:
            performance: Average correctness (0-1)
        """
        if not self.correctness_history[source]:
            return 0.5  # Neutral if no history
        return np.mean(self.correctness_history[source])