"""
Signal generation module for information sources.
"""

import numpy as np
from typing import Dict, Any


class SignalGenerator:
    """
    Generates signals from multiple information sources with scenario-dependent behavior.
    """
    
    SOURCES = ["anomaly_detector", "network_monitor", "rule_engine", "unreliable_feed"]
    
    def __init__(self):
        self._np_random = np.random.RandomState()
    
    def seed(self, seed: int = None):
        """Set random seed."""
        self._np_random = np.random.RandomState(seed)
    
    def generate(self, scenario: Dict, step: int, trust_state: Dict) -> Dict:
        """
        Generate signals from all sources based on scenario and current state.
        
        Args:
            scenario: Current scenario dict with type, true_class, ground_truth, etc.
            step: Current episode step
            trust_state: Current trust dynamics state
        
        Returns:
            signals: Dict with scores, confidences, reliability_factors per source
        """
        if self._np_random is None:
            self.seed()
        
        ground_truth = scenario["ground_truth"]
        scenario_type = scenario["type"]
        true_class = scenario["true_class"]
        difficulty = scenario["difficulty"]
        
        signals = {
            "scores": {},
            "confidences": {},
            "reliability_factors": {}
        }
        
        # Generate signals per source
        for source in self.SOURCES:
            if source == "anomaly_detector":
                score, confidence, reliability = self._generate_anomaly_detector(
                    ground_truth, scenario_type, difficulty, step
                )
            elif source == "network_monitor":
                score, confidence, reliability = self._generate_network_monitor(
                    ground_truth, scenario_type, difficulty, step
                )
            elif source == "rule_engine":
                score, confidence, reliability = self._generate_rule_engine(
                    ground_truth, scenario_type, difficulty, step
                )
            elif source == "unreliable_feed":
                score, confidence, reliability = self._generate_unreliable_feed(
                    ground_truth, scenario_type, difficulty, step
                )
            
            signals["scores"][source] = score
            signals["confidences"][source] = confidence
            signals["reliability_factors"][source] = reliability
        
        return signals
    
    def _generate_anomaly_detector(self, ground_truth: float, scenario_type: str, 
                                   difficulty: str, step: int) -> tuple:
        """
        Anomaly detector: High sensitivity, prone to false positives.
        """
        base_score = ground_truth
        
        # Add noise based on difficulty
        noise_scale = {"easy": 0.05, "medium": 0.15, "hard": 0.25}[difficulty]
        noise = self._np_random.normal(0, noise_scale)
        
        # False positive bias on clean consensus
        if scenario_type == "clean_consensus" and ground_truth < 0.3:
            noise += self._np_random.uniform(0.1, 0.3)
        
        # Good on hidden threats
        if scenario_type == "hidden_threat":
            noise -= 0.1
        
        score = np.clip(base_score + noise, 0.0, 1.0)
        
        # Confidence correlates with deviation
        confidence = 0.7 + 0.2 * (1.0 - abs(score - 0.5))
        confidence = np.clip(confidence, 0.5, 0.95)
        
        # Reliability decreases with difficulty
        reliability = {"easy": 0.85, "medium": 0.75, "hard": 0.65}[difficulty]
        
        return score, confidence, reliability
    
    def _generate_network_monitor(self, ground_truth: float, scenario_type: str,
                                  difficulty: str, step: int) -> tuple:
        """
        Network monitor: Baseline detector with Gaussian noise.
        """
        base_score = ground_truth
        
        # Gaussian noise
        noise_scale = {"easy": 0.08, "medium": 0.18, "hard": 0.30}[difficulty]
        noise = self._np_random.normal(0, noise_scale)
        
        score = np.clip(base_score + noise, 0.0, 1.0)
        
        # Moderate confidence
        confidence = self._np_random.uniform(0.6, 0.8)
        
        # Stable reliability
        reliability = {"easy": 0.75, "medium": 0.70, "hard": 0.60}[difficulty]
        
        return score, confidence, reliability
    
    def _generate_rule_engine(self, ground_truth: float, scenario_type: str,
                             difficulty: str, step: int) -> tuple:
        """
        Rule engine: Conservative, reliable on known patterns, weak on novelty.
        """
        base_score = ground_truth
        
        # Low noise in general
        noise = self._np_random.normal(0, 0.05)
        
        # Weak on novel/adversarial scenarios
        if scenario_type in ["hidden_threat", "adversarial_feed", "ambiguous_mixed"]:
            # Tends to underestimate
            bias = -self._np_random.uniform(0.1, 0.25)
        else:
            bias = 0.0
        
        score = np.clip(base_score + noise + bias, 0.0, 1.0)
        
        # High confidence
        confidence = self._np_random.uniform(0.75, 0.95)
        
        # High reliability overall
        reliability = {"easy": 0.90, "medium": 0.85, "hard": 0.75}[difficulty]
        
        return score, confidence, reliability
    
    def _generate_unreliable_feed(self, ground_truth: float, scenario_type: str,
                                 difficulty: str, step: int) -> tuple:
        """
        Unreliable feed: Variable quality, can be adversarially misleading.
        """
        base_score = ground_truth
        
        # High baseline noise
        noise = self._np_random.normal(0, 0.20)
        
        # Adversarial inversion on specific scenarios
        if scenario_type == "adversarial_feed":
            # Flip the signal
            base_score = 1.0 - base_score
            # Add overconfidence
            confidence_boost = 0.3
        else:
            confidence_boost = 0.0
        
        # Random chaos on hard difficulty
        if difficulty == "hard" and self._np_random.random() < 0.3:
            base_score = self._np_random.uniform(0.0, 1.0)
        
        score = np.clip(base_score + noise, 0.0, 1.0)
        
        # Variable confidence, sometimes overconfident
        if scenario_type == "adversarial_feed":
            confidence = self._np_random.uniform(0.7, 0.95) + confidence_boost
        else:
            confidence = self._np_random.uniform(0.4, 0.7)
        
        confidence = np.clip(confidence, 0.3, 0.98)
        
        # Low reliability
        reliability = {"easy": 0.55, "medium": 0.45, "hard": 0.30}[difficulty]
        
        return score, confidence, reliability