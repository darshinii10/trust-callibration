"""
PPO agent implementation with actor-critic architecture.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Tuple, Dict
from pathlib import Path

from agents.policy_network import ActorCriticNetwork
from agents.replay_utils import compute_gae, normalize_advantages


class PPOAgent:
    """
    Proximal Policy Optimization agent with actor-critic network.
    """
    
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        device: str = "cpu"
    ):
        """
        Initialize PPO agent.
        
        Args:
            observation_dim: Dimension of observation space
            action_dim: Number of discrete actions
            hidden_dim: Hidden layer dimension
            lr: Learning rate
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            clip_epsilon: PPO clipping parameter
            entropy_coef: Entropy bonus coefficient
            value_coef: Value loss coefficient
            max_grad_norm: Gradient clipping norm
            device: Device for computation
        """
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)
        
        # Initialize network
        self.network = ActorCriticNetwork(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
        # Training mode
        self.network.train()
    
    def select_action(self, observation: np.ndarray, deterministic: bool = False) -> int:
        """
        Select action given observation.
        
        Args:
            observation: Current observation
            deterministic: If True, select argmax action; otherwise sample
        
        Returns:
            action: Selected action index
        """
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
            action_logits, _ = self.network(obs_tensor)
            action_probs = torch.softmax(action_logits, dim=-1)
            
            if deterministic:
                action = torch.argmax(action_probs, dim=-1).item()
            else:
                action_dist = torch.distributions.Categorical(action_probs)
                action = action_dist.sample().item()
        
        return action
    
    def get_action_and_value(self, observation: np.ndarray) -> Tuple[int, float, float]:
        """
        Get action, log probability, and value estimate.
        
        Args:
            observation: Current observation
        
        Returns:
            action: Selected action
            log_prob: Log probability of action
            value: State value estimate
        """
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        action_logits, value = self.network(obs_tensor)
        action_probs = torch.softmax(action_logits, dim=-1)
        action_dist = torch.distributions.Categorical(action_probs)
        action = action_dist.sample()
        log_prob = action_dist.log_prob(action)
        
        return action.item(), log_prob.item(), value.item()
    
    def update(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        old_log_probs: np.ndarray,
        returns: np.ndarray,
        advantages: np.ndarray,
        epochs: int = 4,
        batch_size: int = 64
    ) -> Dict[str, float]:
        """
        Update policy and value networks using PPO.
        
        Args:
            observations: Batch of observations
            actions: Batch of actions
            old_log_probs: Batch of old log probabilities
            returns: Batch of returns
            advantages: Batch of advantages
            epochs: Number of update epochs
            batch_size: Minibatch size
        
        Returns:
            metrics: Dict with training metrics
        """
        observations = torch.FloatTensor(observations).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        dataset_size = observations.shape[0]
        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "total_loss": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0
        }
        
        update_count = 0
        
        for epoch in range(epochs):
            # Shuffle data
            indices = torch.randperm(dataset_size)
            
            for start_idx in range(0, dataset_size, batch_size):
                end_idx = min(start_idx + batch_size, dataset_size)
                batch_indices = indices[start_idx:end_idx]
                
                batch_obs = observations[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]
                
                # Forward pass
                action_logits, values = self.network(batch_obs)
                action_probs = torch.softmax(action_logits, dim=-1)
                action_dist = torch.distributions.Categorical(action_probs)
                
                new_log_probs = action_dist.log_prob(batch_actions)
                entropy = action_dist.entropy().mean()
                
                # PPO policy loss
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                values = values.squeeze()
                value_loss = nn.MSELoss()(values, batch_returns)
                
                # Total loss
                total_loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                
                # Backward pass
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                # Track metrics
                with torch.no_grad():
                    approx_kl = (batch_old_log_probs - new_log_probs).mean().item()
                    clip_fraction = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean().item()
                
                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += entropy.item()
                metrics["total_loss"] += total_loss.item()
                metrics["approx_kl"] += approx_kl
                metrics["clip_fraction"] += clip_fraction
                update_count += 1
        
        # Average metrics
        for key in metrics:
            metrics[key] /= update_count
        
        return metrics
    
    def save(self, path: str):
        """Save model checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'observation_dim': self.observation_dim,
            'action_dim': self.action_dim
        }, path)
    
    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.network.to(self.device)
    
    def eval_mode(self):
        """Set network to evaluation mode."""
        self.network.eval()
    
    def train_mode(self):
        """Set network to training mode."""
        self.network.train()