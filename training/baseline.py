"""
Baseline agent for comparison with PPO.
"""

import numpy as np
from typing import Dict


class BaselineAgent:
    """
    Deterministic baseline using fixed weighted average.
    
    Uses fixed trust weights without adaptation or suppression.
    Simple threshold-based decision mapping.
    """
    
    SOURCES = ["anomaly_detector", "network_monitor", "rule_engine", "unreliable_feed"]
    
    def __init__(self):
        # Fixed trust weights
        self.weights = {
            "anomaly_detector": 0.30,
            "network_monitor": 0.25,
            "rule_engine": 0.35,
            "unreliable_feed": 0.10
        }
        
        # Decision thresholds
        self.ignore_threshold = 0.30
        self.investigate_threshold = 0.60
    
    def select_action(self, observation: np.ndarray, info: Dict = None) -> int:
        """
        Select action using deterministic baseline strategy.
        
        Returns:
            action: Always returns 0 (Balanced strategy)
        """
        # Baseline always uses balanced strategy (action 0)
        # It doesn't adapt trust weights dynamically
        return 0
    
    def compute_decision(self, source_scores: Dict) -> str:
        """
        Compute decision from source scores using fixed weights.
        
        Args:
            source_scores: Dict mapping source names to scores
        
        Returns:
            decision: IGNORE, INVESTIGATE, or ESCALATE
        """
        # Compute weighted average
        fused_score = 0.0
        for source in self.SOURCES:
            if source in source_scores:
                fused_score += self.weights[source] * source_scores[source]
        
        # Map to decision
        if fused_score < self.ignore_threshold:
            return "IGNORE"
        elif fused_score < self.investigate_threshold:
            return "INVESTIGATE"
        else:
            return "ESCALATE"


def main(episodes: int = 100, difficulty: str = "medium", seed: int = 42):
    """Evaluate baseline agent."""
    import json
    from pathlib import Path
    from envs.trust_env import TrustCalibrationEnv
    
    env = TrustCalibrationEnv(difficulty=difficulty, max_steps=20)
    env.seed(seed)
    
    agent = BaselineAgent()
    
    episode_rewards = []
    episode_accuracies = []
    
    print("=" * 60)
    print("Baseline Agent Evaluation")
    print("=" * 60)
    
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        episode_reward = 0.0
        correct = 0
        total = 0
        done = False
        
        while not done:
            action = agent.select_action(obs, info)
            obs, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            total += 1
            if step_info.get("decision_correct", False):
                correct += 1
        
        accuracy = correct / total if total > 0 else 0.0
        episode_rewards.append(episode_reward)
        episode_accuracies.append(accuracy)
        
        if (ep + 1) % 10 == 0:
            print(f"Episode {ep+1}/{episodes}: Reward={episode_reward:.2f}, Accuracy={accuracy:.2%}")
    
    metrics = {
        "avg_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "avg_accuracy": float(np.mean(episode_accuracies)),
        "std_accuracy": float(np.std(episode_accuracies))
    }
    
    print(f"\nAverage Reward: {metrics['avg_reward']:.3f} ± {metrics['std_reward']:.3f}")
    print(f"Average Accuracy: {metrics['avg_accuracy']:.2%} ± {metrics['std_accuracy']:.2%}")
    
    # Save metrics
    output_path = Path("outputs/baseline_metrics.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nMetrics saved to {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate baseline")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--difficulty", type=str, default="medium")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    main(episodes=args.episodes, difficulty=args.difficulty, seed=args.seed)