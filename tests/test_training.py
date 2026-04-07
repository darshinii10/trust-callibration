"""
Tests for training components.
"""

import pytest
import numpy as np
import torch
from envs.trust_env import TrustCalibrationEnv
from agents.ppo_agent import PPOAgent
from agents.replay_utils import compute_gae, compute_returns
from training.baseline import BaselineAgent

def test_ppo_agent_creation():
    """Test PPO agent can be created."""
    agent = PPOAgent(
        observation_dim=27,
        action_dim=8,
        hidden_dim=128
    )
    assert agent is not None

def test_ppo_select_action():
    """Test PPO action selection."""
    agent = PPOAgent(observation_dim=27, action_dim=8)
    obs = np.random.random(27).astype(np.float32)
    
    action = agent.select_action(obs, deterministic=True)
    assert 0 <= action < 8

def test_ppo_get_action_and_value():
    """Test PPO returns action, log_prob, and value."""
    agent = PPOAgent(observation_dim=27, action_dim=8)
    obs = np.random.random(27).astype(np.float32)
    
    action, log_prob, value = agent.get_action_and_value(obs)
    
    assert 0 <= action < 8
    assert isinstance(log_prob, float)
    assert isinstance(value, float)

def test_gae_computation():
    """Test GAE computation."""
    rewards = np.array([1.0, 0.5, -0.2, 1.5], dtype=np.float32)
    values = np.array([0.8, 0.6, 0.3, 1.2, 0.0], dtype=np.float32)
    dones = np.array([0, 0, 0, 1], dtype=np.float32)
    
    advantages, returns = compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95)
    
    assert advantages.shape == (4,)
    assert returns.shape == (4,)
    assert np.all(np.isfinite(advantages))
    assert np.all(np.isfinite(returns))

def test_returns_computation():
    """Test discounted returns computation."""
    rewards = np.array([1.0, 0.5, -0.2, 1.5], dtype=np.float32)
    dones = np.array([0, 0, 0, 1], dtype=np.float32)
    
    returns = compute_returns(rewards, dones, gamma=0.99)
    
    assert returns.shape == (4,)
    assert np.all(np.isfinite(returns))

def test_baseline_agent():
    """Test baseline agent."""
    agent = BaselineAgent()
    obs = np.random.random(27).astype(np.float32)
    
    action = agent.select_action(obs)
    assert action == 0  # Baseline always returns balanced strategy

def test_ppo_update():
    """Test PPO update step."""
    agent = PPOAgent(observation_dim=27, action_dim=8)
    
    # Generate fake data
    batch_size = 32
    observations = np.random.random((batch_size, 27)).astype(np.float32)
    actions = np.random.randint(0, 8, size=batch_size)
    old_log_probs = np.random.random(batch_size).astype(np.float32)
    returns = np.random.random(batch_size).astype(np.float32)
    advantages = np.random.randn(batch_size).astype(np.float32)
    
    metrics = agent.update(
        observations=observations,
        actions=actions,
        old_log_probs=old_log_probs,
        returns=returns,
        advantages=advantages,
        epochs=1,
        batch_size=16
    )
    
    assert "policy_loss" in metrics
    assert "value_loss" in metrics
    assert "entropy" in metrics
    assert "total_loss" in metrics

def test_model_save_load(tmp_path):
    """Test model save and load."""
    agent1 = PPOAgent(observation_dim=27, action_dim=8)
    
    # Save model
    model_path = tmp_path / "test_model.pth"
    agent1.save(str(model_path))
    
    assert model_path.exists()
    
    # Load model
    agent2 = PPOAgent(observation_dim=27, action_dim=8)
    agent2.load(str(model_path))
    
    # Test that loaded model produces same output
    obs = np.random.random(27).astype(np.float32)
    
    with torch.no_grad():
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
        logits1, value1 = agent1.network(obs_tensor)
        logits2, value2 = agent2.network(obs_tensor)
    
    assert torch.allclose(logits1, logits2)
    assert torch.allclose(value1, value2)


