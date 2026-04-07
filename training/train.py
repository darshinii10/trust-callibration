"""
Main training script for PPO agent.
"""

import argparse
import json
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict

from envs.trust_env import TrustCalibrationEnv
from agents.ppo_agent import PPOAgent
from agents.replay_utils import compute_gae


def collect_rollout(env, agent, max_steps: int = 20):
    observations = []
    actions = []
    rewards = []
    log_probs = []
    values = []
    dones = []
    info_list = []

    obs, info = env.reset()
    observations.append(obs)

    done = False
    step = 0

    while not done and step < max_steps:
        action, log_prob, value = agent.get_action_and_value(obs)

        next_obs, reward, terminated, truncated, step_info = env.step(action)
        done = terminated or truncated

        actions.append(action)
        rewards.append(reward)
        log_probs.append(log_prob)
        values.append(value)
        dones.append(float(done))
        info_list.append(step_info)

        observations.append(next_obs)
        obs = next_obs
        step += 1

    with torch.no_grad():
        obs_tensor = torch.FloatTensor(observations[-1]).unsqueeze(0)
        _, bootstrap_value = agent.network(obs_tensor)
        bootstrap_value = bootstrap_value.item()

    return (
        np.array(observations[:-1]),
        np.array(actions),
        np.array(rewards),
        np.array(log_probs),
        np.array(values + [bootstrap_value]),
        np.array(dones),
        info_list
    )


def train_ppo(
    env,
    agent,
    num_episodes: int = 2000,
    save_freq: int = 100,
    log_freq: int = 10,
    output_dir: str = "outputs"
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    metrics_history = {
        "episode": [],
        "reward": [],
        "accuracy": [],
        "conflict": [],
        "uncertainty": [],
        "suppression_rate": [],
        "false_escalation": [],
        "missed_threat": [],
        "policy_loss": [],
        "value_loss": [],
        "entropy": []
    }

    best_avg_reward = -np.inf
    reward_window = []
    window_size = 20

    for episode in range(1, num_episodes + 1):

        obs, actions, rewards, log_probs, values, dones, info_list = collect_rollout(env, agent)

        advantages, returns = compute_gae(
            rewards=rewards,
            values=values,
            dones=dones,
            gamma=agent.gamma,
            gae_lambda=agent.gae_lambda
        )

        update_metrics = agent.update(
            observations=obs,
            actions=actions,
            old_log_probs=log_probs,
            returns=returns,
            advantages=advantages,
            epochs=5,
            batch_size=64
        )

        episode_reward = np.sum(rewards)
        episode_accuracy = np.mean([info.get("decision_correct", False) for info in info_list])
        episode_conflict = np.mean([info.get("conflict", 0.0) for info in info_list])
        episode_uncertainty = np.mean([info.get("uncertainty", 0.0) for info in info_list])

        suppression_counts = []
        for info in info_list:
            suppressed = info.get("suppression_flags", {})
            if suppressed:
                suppression_counts.append(sum(1 for v in suppressed.values() if v))
        episode_suppression_rate = np.mean(suppression_counts) / 4 if suppression_counts else 0.0

        false_escalations = sum(1 for info in info_list if info.get("false_escalation", False))
        missed_threats = sum(1 for info in info_list if info.get("missed_threat", False))

        reward_window.append(episode_reward)
        if len(reward_window) > window_size:
            reward_window.pop(0)
        avg_reward = np.mean(reward_window)

        metrics_history["episode"].append(episode)
        metrics_history["reward"].append(float(episode_reward))
        metrics_history["accuracy"].append(float(episode_accuracy))
        metrics_history["conflict"].append(float(episode_conflict))
        metrics_history["uncertainty"].append(float(episode_uncertainty))
        metrics_history["suppression_rate"].append(float(episode_suppression_rate))
        metrics_history["false_escalation"].append(false_escalations)
        metrics_history["missed_threat"].append(missed_threats)
        metrics_history["policy_loss"].append(update_metrics["policy_loss"])
        metrics_history["value_loss"].append(update_metrics["value_loss"])
        metrics_history["entropy"].append(update_metrics["entropy"])

        if episode % log_freq == 0:
            print(f"Episode {episode}/{num_episodes}")
            print(f"  Reward: {episode_reward:.2f} | Avg(20): {avg_reward:.2f}")
            print(f"  Accuracy: {episode_accuracy:.2%}")
            print(f"  Conflict: {episode_conflict:.3f} | Uncertainty: {episode_uncertainty:.3f}")
            print(f"  Suppression Rate: {episode_suppression_rate:.2%}")
            print(f"  False Escalations: {false_escalations}")
            print(f"  Missed Threats: {missed_threats}")
            print(f"  Policy Loss: {update_metrics['policy_loss']:.4f} | Entropy: {update_metrics['entropy']:.4f}")

        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            agent.save(output_path / "best_model.pth")

        if episode % save_freq == 0:
            agent.save(output_path / f"checkpoint_{episode}.pth")

    agent.save(output_path / "final_model.pth")

    with open(output_path / "training_metrics.json", 'w') as f:
        json.dump(metrics_history, f, indent=2)

    print("\nTraining complete!")
    print(f"Best avg reward: {best_avg_reward:.2f}")


def main(episodes: int = 2000, difficulty: str = "medium", seed: int = 42):

    np.random.seed(seed)
    torch.manual_seed(seed)

    env = TrustCalibrationEnv(difficulty=difficulty, max_steps=20)
    env.seed(seed)

    agent = PPOAgent(
        observation_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        hidden_dim=128,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        entropy_coef=0.01,
        value_coef=0.5
    )

    print("=" * 60)
    print("Trust Calibration PPO Training")
    print("=" * 60)
    print(f"Difficulty: {difficulty}")
    print(f"Episodes: {episodes}")
    print(f"Observation dim: {env.observation_space.shape[0]}")
    print(f"Action dim: {env.action_space.n}")
    print(f"Seed: {seed}")
    print("=" * 60)

    train_ppo(
        env=env,
        agent=agent,
        num_episodes=episodes,
        save_freq=100,
        log_freq=10,
        output_dir="outputs"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO agent")
    parser.add_argument("--episodes", type=int, default=2000, help="Number of episodes")
    parser.add_argument("--difficulty", type=str, default="medium", choices=["easy", "medium", "hard"])
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    main(episodes=args.episodes, difficulty=args.difficulty, seed=args.seed)