"""
Scenario bank for generating structured test scenarios.
"""

import numpy as np
from typing import Dict


class ScenarioBank:
    """
    Generates structured scenarios with different difficulty levels and types.
    """
    
    SCENARIO_TYPES = [
        "clean_consensus",
        "moderate_disagreement",
        "adversarial_feed",
        "delayed_evidence",
        "false_positive_cascade",
        "hidden_threat",
        "noisy_benign",
        "ambiguous_mixed"
    ]
    
    DIFFICULTY_LEVELS = ["easy", "medium", "hard"]
    
    def __init__(self):
        self._np_random = np.random.RandomState()
    
    def seed(self, seed: int = None):
        """Set random seed."""
        self._np_random = np.random.RandomState(seed)
    
    def sample_scenario(self, difficulty: str = "medium") -> Dict:
        """
        Sample a structured scenario.
        
        Args:
            difficulty: Difficulty level
        
        Returns:
            scenario: Dict with type, ground_truth, true_class, difficulty, etc.
        """
        if self._np_random is None:
            self.seed()
        
        # Sample scenario type based on difficulty
        if difficulty == "easy":
            type_probs = [0.4, 0.3, 0.0, 0.1, 0.0, 0.1, 0.1, 0.0]
        elif difficulty == "medium":
            type_probs = [0.2, 0.25, 0.15, 0.1, 0.1, 0.1, 0.05, 0.05]
        else:  # hard
            type_probs = [0.1, 0.1, 0.25, 0.1, 0.15, 0.15, 0.05, 0.10]
        
        scenario_type = self._np_random.choice(self.SCENARIO_TYPES, p=type_probs)
        
        # Generate ground truth and true class
        ground_truth, true_class = self._generate_ground_truth(scenario_type, difficulty)
        
        scenario = {
            "type": scenario_type,
            "difficulty": difficulty,
            "ground_truth": ground_truth,
            "true_class": true_class,
            "metadata": self._generate_metadata(scenario_type)
        }
        
        return scenario
    
    def _generate_ground_truth(self, scenario_type: str, difficulty: str) -> tuple:
        """
        Generate ground truth threat level and true class.
        
        Args:
            scenario_type: Type of scenario
            difficulty: Difficulty level
        
        Returns:
            ground_truth: Continuous threat score (0-1)
            true_class: IGNORE, INVESTIGATE, or ESCALATE
        """
        if scenario_type == "clean_consensus":
            # Clear benign case
            ground_truth = self._np_random.uniform(0.05, 0.25)
            true_class = "IGNORE"
        
        elif scenario_type == "moderate_disagreement":
            # Moderate threat, should investigate
            ground_truth = self._np_random.uniform(0.35, 0.55)
            true_class = "INVESTIGATE"
        
        elif scenario_type == "adversarial_feed":
            # Could be any class, but feed misleads
            if self._np_random.random() < 0.5:
                ground_truth = self._np_random.uniform(0.05, 0.30)
                true_class = "IGNORE"
            else:
                ground_truth = self._np_random.uniform(0.65, 0.90)
                true_class = "ESCALATE"
        
        elif scenario_type == "delayed_evidence":
            # True threat that may appear benign initially
            ground_truth = self._np_random.uniform(0.60, 0.85)
            true_class = "ESCALATE"
        
        elif scenario_type == "false_positive_cascade":
            # Benign but triggers many false alarms
            ground_truth = self._np_random.uniform(0.10, 0.30)
            true_class = "IGNORE"
        
        elif scenario_type == "hidden_threat":
            # Subtle true threat
            ground_truth = self._np_random.uniform(0.65, 0.90)
            true_class = "ESCALATE"
        
        elif scenario_type == "noisy_benign":
            # Benign with high noise
            ground_truth = self._np_random.uniform(0.05, 0.25)
            true_class = "IGNORE"
        
        elif scenario_type == "ambiguous_mixed":
            # Genuinely uncertain
            ground_truth = self._np_random.uniform(0.40, 0.60)
            true_class = "INVESTIGATE"
        
        else:
            # Default
            ground_truth = 0.5
            true_class = "INVESTIGATE"
        
        return ground_truth, true_class
    
    def _generate_metadata(self, scenario_type: str) -> Dict:
        """Generate additional scenario metadata."""
        return {
            "description": f"Scenario of type {scenario_type}",
            "adversarial": scenario_type in ["adversarial_feed", "false_positive_cascade"],
            "high_uncertainty": scenario_type in ["ambiguous_mixed", "moderate_disagreement"]
        }