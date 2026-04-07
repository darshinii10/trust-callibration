"""
Reward engine for computing dense, shaped rewards.
"""

import numpy as np
from typing import Dict, Tuple, List


class RewardEngine:
    """
    Computes step rewards and episode bonuses with multiple shaped components.
    """
    
    def compute(self, reward_info: Dict, signals: Dict) -> Tuple[float, Dict]:
        """
        Compute step reward with multiple components.
        
        Args:
            reward_info: Dict with decision, true_class, fused_score, conflict, etc.
            signals: Current signals from sources
        
        Returns:
            total_reward: Aggregated reward
            breakdown: Dict with individual reward components
        """
        decision = reward_info["decision"]
        true_class = reward_info["true_class"]
        fused_score = reward_info["fused_score"]
        conflict = reward_info["conflict"]
        uncertainty = reward_info["uncertainty"]
        trust_state = reward_info["trust_state"]
        action = reward_info["action"]
        scenario_type = reward_info["scenario_type"]
        
        breakdown = {}
        
        # 1. Decision correctness reward (primary signal)
        if decision == true_class:
            breakdown["decision_correct"] = 1.0
        else:
            breakdown["decision_correct"] = -1.0
        
        # 2. False escalation penalty (less severe than missed threat)
        if decision == "ESCALATE" and true_class != "ESCALATE":
            breakdown["false_escalation"] = -0.3
        else:
            breakdown["false_escalation"] = 0.0
        
        # 3. Missed threat penalty (most severe - critical failures)
        if decision == "IGNORE" and true_class == "ESCALATE":
            breakdown["missed_threat"] = -0.9
        else:
            breakdown["missed_threat"] = 0.0
        
        # 4. Uncertainty-aware decision bonus (FINE-TUNED: lower threshold, higher reward)
        if uncertainty > 0.50 and decision == "INVESTIGATE":  # Lowered from 0.55
            breakdown["calibration"] = 0.25  # Increased from 0.2
        elif uncertainty < 0.25 and decision in ["IGNORE", "ESCALATE"]:
            breakdown["calibration"] = 0.1
        else:
            breakdown["calibration"] = 0.0
        
        # 5. Adversarial suppression bonus (small, focused reward)
        if scenario_type == "adversarial_feed" and trust_state["suppressed"]["unreliable_feed"]:
            breakdown["suppression"] = 0.15
        else:
            breakdown["suppression"] = 0.0
        
        # 6. Trust adaptation quality (simplified, bounded)
        if scenario_type in ["adversarial_feed", "false_positive_cascade"]:
            if trust_state["weights"]["unreliable_feed"] < 0.15:
                breakdown["trust_adaptation"] = 0.1
            else:
                breakdown["trust_adaptation"] = 0.0
        else:
            breakdown["trust_adaptation"] = 0.0
        
        # Sum all components (range approximately -2.2 to +1.60)
        total_reward = sum(breakdown.values())
        
        return total_reward, breakdown
    
    def compute_episode_bonus(self, episode_rewards: List[float], 
                             decision_history: List[str],
                             scenario: Dict) -> float:
        """
        Compute terminal episode bonus based on overall performance.
        
        Args:
            episode_rewards: List of step rewards
            decision_history: List of decisions made
            scenario: Current scenario dict
        
        Returns:
            episode_bonus: Terminal bonus reward
        """
        if not episode_rewards:
            return 0.0
        
        avg_reward = np.mean(episode_rewards)
        
        # Strong performance bonus
        if avg_reward > 0.5:
            bonus = 1.0
        elif avg_reward > 0.0:
            bonus = 0.5
        else:
            bonus = 0.0
        
        # Consistency bonus
        if len(decision_history) >= 3:
            # Penalize if decisions are too chaotic
            decision_changes = sum(
                1 for i in range(1, len(decision_history))
                if decision_history[i] != decision_history[i-1]
            )
            if decision_changes < len(decision_history) * 0.3:
                bonus += 0.2
        
        return bonus