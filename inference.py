"""
Standalone inference script for running trained PPO agent on test scenarios.
"""

import argparse
import json
import numpy as np
import torch
from pathlib import Path

from envs.trust_env import TrustCalibrationEnv
from agents.ppo_agent import PPOAgent


def run_inference(model_path: str, difficulty: str = "medium", num_episodes: int = 10, seed: int = 42):
    """Run inference with trained model."""
    
    # Create environment
    env = TrustCalibrationEnv(difficulty=difficulty, max_steps=20)
    env.seed(seed)
    
    # Load agent
    agent = PPOAgent(
        observation_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        hidden_dim=128,
        lr=3e-4
    )
    
    if Path(model_path).exists():
        agent.load(model_path)
        print(f"[START] model_path={model_path} difficulty={difficulty} episodes={num_episodes} seed={seed} status=loaded")
    else:
        print(f"[START] model_path={model_path} difficulty={difficulty} episodes={num_episodes} seed={seed} status=model_not_found")
    
    # Run episodes
    results = {
        "episodes": [],
        "avg_reward": 0.0,
        "avg_accuracy": 0.0,
        "false_escalations": 0,
        "missed_threats": 0
    }
    
    total_reward = 0.0
    total_correct = 0
    total_decisions = 0
    false_esc = 0
    missed = 0
    
    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed + ep)
        episode_reward = 0.0
        episode_correct = 0
        episode_steps = 0
        done = False
        
        trajectory = []
        
        while not done:
            # Get action from policy
            with torch.no_grad():
                action = agent.select_action(obs, deterministic=True)
            
            # Step environment
            next_obs, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            episode_steps += 1
            
            # Track correctness
            if step_info.get("decision_correct", False):
                episode_correct += 1
            
            # Track specific errors
            if step_info.get("false_escalation", False):
                false_esc += 1
            if step_info.get("missed_threat", False):
                missed += 1
            
            trajectory.append({
                "step": episode_steps,
                "action": int(action),
                "reward": float(reward),
                "decision": step_info.get("decision", "UNKNOWN"),
                "true_class": step_info.get("true_class", "UNKNOWN"),
                "conflict": float(step_info.get("conflict", 0.0)),
                "uncertainty": float(step_info.get("uncertainty", 0.0))
            })
            
            obs = next_obs
        
        episode_accuracy = episode_correct / episode_steps if episode_steps > 0 else 0.0
        
        results["episodes"].append({
            "episode": ep + 1,
            "reward": float(episode_reward),
            "accuracy": float(episode_accuracy),
            "steps": episode_steps,
            "trajectory": trajectory
        })
        
        total_reward += episode_reward
        total_correct += episode_correct
        total_decisions += episode_steps
        
        print(f"[STEP] episode={ep+1} reward={episode_reward:.4f} accuracy={episode_accuracy:.4f} steps={episode_steps}")
    
    # Aggregate results
    results["avg_reward"] = total_reward / num_episodes
    results["avg_accuracy"] = total_correct / total_decisions if total_decisions > 0 else 0.0
    results["false_escalations"] = false_esc
    results["missed_threats"] = missed
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run inference with trained model")
    parser.add_argument("--model_path", default="outputs/best_model.pth", help="Path to model checkpoint")
    parser.add_argument("--difficulty", default="medium", choices=["easy", "medium", "hard"])
    parser.add_argument("--episodes", default=10, type=int, help="Number of test episodes")
    parser.add_argument("--seed", default=42, type=int, help="Random seed")
    parser.add_argument("--output", default="outputs/inference_results.json", help="Output file for results")
    
    args = parser.parse_args()
    
    results = run_inference(
        model_path=args.model_path,
        difficulty=args.difficulty,
        num_episodes=args.episodes,
        seed=args.seed
    )
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(
        f"[END] avg_reward={results['avg_reward']:.4f} "
        f"avg_accuracy={results['avg_accuracy']:.4f} "
        f"false_escalations={results['false_escalations']} "
        f"missed_threats={results['missed_threats']} "
        f"output={output_path}"
    )


if __name__ == "__main__":
    main()