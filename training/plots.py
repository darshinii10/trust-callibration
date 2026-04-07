"""
Generate plots from training and evaluation metrics.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


sns.set_style("whitegrid")
sns.set_palette("husl")


def plot_training_curves(metrics: dict, output_dir: str = "outputs"):
    """Generate training curve plots."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    episodes = metrics["episode"]
    
    # Plot 1: Reward curve
    plt.figure(figsize=(10, 6))
    plt.plot(episodes, metrics["reward"], alpha=0.6, label="Episode Reward")
    
    # Smooth with moving average
    window = 50
    if len(metrics["reward"]) >= window:
        smoothed = np.convolve(metrics["reward"], np.ones(window)/window, mode='valid')
        plt.plot(episodes[window-1:], smoothed, linewidth=2, label=f"Moving Avg ({window})")
    
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training Reward Over Episodes")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path / "reward_curve.png", dpi=150)
    plt.close()
    
    # Plot 2: Accuracy curve
    plt.figure(figsize=(10, 6))
    plt.plot(episodes, metrics["accuracy"], alpha=0.6, label="Decision Accuracy")
    
    if len(metrics["accuracy"]) >= window:
        smoothed = np.convolve(metrics["accuracy"], np.ones(window)/window, mode='valid')
        plt.plot(episodes[window-1:], smoothed, linewidth=2, label=f"Moving Avg ({window})")
    
    plt.xlabel("Episode")
    plt.ylabel("Accuracy")
    plt.title("Decision Accuracy Over Episodes")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path / "accuracy_curve.png", dpi=150)
    plt.close()
    
    # Plot 3: Conflict and Uncertainty
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    ax1.plot(episodes, metrics["conflict"], alpha=0.6, color='red', label="Conflict")
    if len(metrics["conflict"]) >= window:
        smoothed = np.convolve(metrics["conflict"], np.ones(window)/window, mode='valid')
        ax1.plot(episodes[window-1:], smoothed, linewidth=2, color='darkred', label=f"Moving Avg ({window})")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Conflict Score")
    ax1.set_title("Inter-Source Conflict Over Episodes")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(episodes, metrics["uncertainty"], alpha=0.6, color='orange', label="Uncertainty")
    if len(metrics["uncertainty"]) >= window:
        smoothed = np.convolve(metrics["uncertainty"], np.ones(window)/window, mode='valid')
        ax2.plot(episodes[window-1:], smoothed, linewidth=2, color='darkorange', label=f"Moving Avg ({window})")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Uncertainty Score")
    ax2.set_title("Decision Uncertainty Over Episodes")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / "conflict_uncertainty_curves.png", dpi=150)
    plt.close()
    
    # Plot 4: Suppression behavior
    plt.figure(figsize=(10, 6))
    plt.plot(episodes, metrics["suppression_rate"], alpha=0.6, label="Suppression Rate")
    
    if len(metrics["suppression_rate"]) >= window:
        smoothed = np.convolve(metrics["suppression_rate"], np.ones(window)/window, mode='valid')
        plt.plot(episodes[window-1:], smoothed, linewidth=2, label=f"Moving Avg ({window})")
    
    plt.xlabel("Episode")
    plt.ylabel("Suppression Rate")
    plt.title("Source Suppression Rate Over Episodes")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path / "suppression_behavior.png", dpi=150)
    plt.close()
    
    print(f"Training curves saved to {output_path}")


def plot_ppo_vs_baseline(output_dir: str = "outputs"):
    """Generate PPO vs Baseline comparison plot."""
    eval_path = Path(output_dir) / "evaluation_summary.json"
    
    if not eval_path.exists():
        print(f"Evaluation summary not found at {eval_path}")
        return
    
    with open(eval_path, 'r') as f:
        results = json.load(f)
    
    ppo = results["ppo"]
    baseline = results["baseline"]
    
    # Metrics to compare
    metrics = ["avg_reward", "avg_accuracy", "adversarial_robustness"]
    metric_labels = ["Avg Reward", "Accuracy", "Adversarial Robustness"]
    
    ppo_values = [ppo[m] for m in metrics]
    baseline_values = [baseline[m] for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, ppo_values, width, label='PPO', color='steelblue')
    bars2 = ax.bar(x + width/2, baseline_values, width, label='Baseline', color='coral')
    
    ax.set_xlabel('Metric')
    ax.set_ylabel('Value')
    ax.set_title('PPO vs Baseline Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom',
                       fontsize=9)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "ppo_vs_baseline.png", dpi=150)
    plt.close()
    
    print(f"Comparison plot saved to {Path(output_dir) / 'ppo_vs_baseline.png'}")


def main():
    """Generate all plots."""
    output_dir = "outputs"
    
    # Plot training curves
    metrics_path = Path(output_dir) / "training_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        plot_training_curves(metrics, output_dir)
    else:
        print(f"Training metrics not found at {metrics_path}")
    
    # Plot comparison
    plot_ppo_vs_baseline(output_dir)


if __name__ == "__main__":
    main()