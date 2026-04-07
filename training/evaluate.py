"""
Evaluation script for comparing PPO agent against baseline.
"""

import argparse
import json
import numpy as np
import torch
from pathlib import Path

from envs.trust_env import TrustCalibrationEnv
from agents.ppo_agent import PPOAgent
from training.baseline import BaselineAgent


def evaluate_agent(env, agent, num_episodes: int = 100, seed: int = 42, agent_type: str = "PPO"):
    """
    Evaluate an agent over multiple episodes.
    
    Returns:
        metrics: Dict with evaluation metrics
    """
    episode_rewards = []
    episode_accuracies = []
    false_escalations = []
    missed_threats = []
    conflicts = []
    uncertainties = []
    adversarial_accuracies = []
    
    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed + ep)
        episode_reward = 0.0
        correct_decisions = 0
        total_decisions = 0
        false_esc = 0
        missed = 0
        ep_conflicts = []
        ep_uncertainties = []
        is_adversarial = False
        adversarial_correct = 0
        adversarial_total = 0
        
        done = False
        step = 0
        
        while not done and step < 20:
            if agent_type == "PPO":
                action = agent.select_action(obs, deterministic=True)
            else:  # Baseline
                action = agent.select_action(obs, info)
            
            next_obs, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            total_decisions += 1
            
            if step_info.get("decision_correct", False):
                correct_decisions += 1
            
            if step_info.get("false_escalation", False):
                false_esc += 1
            
            if step_info.get("missed_threat", False):
                missed += 1
            
            ep_conflicts.append(step_info.get("conflict", 0.0))
            ep_uncertainties.append(step_info.get("uncertainty", 0.0))
            
            # Track adversarial scenario performance
            if step_info.get("scenario_type") == "adversarial_feed":
                is_adversarial = True
                adversarial_total += 1
                if step_info.get("decision_correct", False):
                    adversarial_correct += 1
            
            obs = next_obs
            step += 1
        
        episode_rewards.append(episode_reward)
        episode_accuracies.append(correct_decisions / total_decisions if total_decisions > 0 else 0.0)
        false_escalations.append(false_esc)
        missed_threats.append(missed)
        conflicts.append(np.mean(ep_conflicts) if ep_conflicts else 0.0)
        uncertainties.append(np.mean(ep_uncertainties) if ep_uncertainties else 0.0)
        
        if is_adversarial and adversarial_total > 0:
            adversarial_accuracies.append(adversarial_correct / adversarial_total)
    
    metrics = {
        "num_episodes": num_episodes,
        "avg_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "avg_accuracy": float(np.mean(episode_accuracies)),
        "std_accuracy": float(np.std(episode_accuracies)),
        "avg_false_escalations": float(np.mean(false_escalations)),
        "avg_missed_threats": float(np.mean(missed_threats)),
        "avg_conflict": float(np.mean(conflicts)),
        "avg_uncertainty": float(np.mean(uncertainties)),
        "adversarial_robustness": float(np.mean(adversarial_accuracies)) if adversarial_accuracies else 0.0,
        "false_escalation_rate": float(np.sum(false_escalations) / num_episodes),
        "missed_threat_rate": float(np.sum(missed_threats) / num_episodes)
    }
    
    return metrics


def main(model_path: str = "outputs/best_model.pth", episodes: int = 100, seed: int = 123):
    """Main evaluation function."""
    
    print("=" * 60)
    print("Trust Calibration Evaluation: PPO vs Baseline")
    print("=" * 60)
    
    # Create environment
    env = TrustCalibrationEnv(difficulty="medium", max_steps=20)
    env.seed(seed)
    
    # Evaluate PPO
    print("\nEvaluating PPO agent...")
    ppo_agent = PPOAgent(
        observation_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        hidden_dim=128
    )
    
    if Path(model_path).exists():
        ppo_agent.load(model_path)
        ppo_agent.eval_mode()
        print(f"Loaded model from {model_path}")
    else:
        print(f"Warning: Model not found at {model_path}, using random policy")
    
    ppo_metrics = evaluate_agent(env, ppo_agent, num_episodes=episodes, seed=seed, agent_type="PPO")
    
    # Evaluate Baseline
    print("\nEvaluating Baseline agent...")
    baseline_agent = BaselineAgent()
    baseline_metrics = evaluate_agent(env, baseline_agent, num_episodes=episodes, seed=seed, agent_type="Baseline")
    
    # Print comparison
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    print(f"\n{'Metric':<30} {'PPO':<15} {'Baseline':<15} {'Improvement':<15}")
    print("-" * 75)
    
    metrics_to_compare = [
        ("Average Reward", "avg_reward", True),
        ("Decision Accuracy", "avg_accuracy", True),
        ("False Escalation Rate", "false_escalation_rate", False),
        ("Missed Threat Rate", "missed_threat_rate", False),
        ("Adversarial Robustness", "adversarial_robustness", True),
        ("Avg Conflict", "avg_conflict", False),
        ("Avg Uncertainty", "avg_uncertainty", False)
    ]
    
    for name, key, higher_is_better in metrics_to_compare:
        ppo_val = ppo_metrics[key]
        baseline_val = baseline_metrics[key]
        
        if baseline_val != 0:
            if higher_is_better:
                improvement = ((ppo_val - baseline_val) / abs(baseline_val)) * 100
            else:
                improvement = ((baseline_val - ppo_val) / abs(baseline_val)) * 100
        else:
            improvement = 0.0
        
        if key in ["avg_accuracy", "adversarial_robustness"]:
            ppo_str = f"{ppo_val:.2%}"
            baseline_str = f"{baseline_val:.2%}"
        else:
            ppo_str = f"{ppo_val:.3f}"
            baseline_str = f"{baseline_val:.3f}"
        
        improvement_str = f"{improvement:+.1f}%"
        
        print(f"{name:<30} {ppo_str:<15} {baseline_str:<15} {improvement_str:<15}")
    
    # Save results
    results = {
        "ppo": ppo_metrics,
        "baseline": baseline_metrics,
        "comparison": {
            "reward_improvement": ((ppo_metrics["avg_reward"] - baseline_metrics["avg_reward"]) / abs(baseline_metrics["avg_reward"]) * 100) if baseline_metrics["avg_reward"] != 0 else 0,
            "accuracy_improvement": ((ppo_metrics["avg_accuracy"] - baseline_metrics["avg_accuracy"]) / abs(baseline_metrics["avg_accuracy"]) * 100) if baseline_metrics["avg_accuracy"] != 0 else 0
        }
    }
    
    output_path = Path("outputs/evaluation_summary.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PPO vs Baseline")
    parser.add_argument("--model_path", type=str, default="outputs/best_model.pth")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=123)
    
    args = parser.parse_args()
    main(model_path=args.model_path, episodes=args.episodes, seed=args.seed)