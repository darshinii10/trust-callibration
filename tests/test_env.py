"""
Tests for Trust Calibration Environment.
"""

import pytest
import numpy as np
from envs.trust_env import TrustCalibrationEnv


def test_env_creation():
    """Test environment can be created."""
    env = TrustCalibrationEnv(difficulty="medium", max_steps=20)
    assert env is not None
    assert env.observation_space.shape == (27,)
    assert env.action_space.n == 8


def test_env_reset():
    """Test environment reset."""
    env = TrustCalibrationEnv(difficulty="medium", max_steps=20)
    env.seed(42)
    obs, info = env.reset()
    
    assert obs.shape == (27,)
    assert isinstance(info, dict)
    assert "scenario_type" in info
    assert "true_class" in info
    assert info["step"] == 0


def test_env_step():
    """Test environment step."""
    env = TrustCalibrationEnv(difficulty="medium", max_steps=20)
    env.seed(42)
    obs, info = env.reset()
    
    action = 0
    next_obs, reward, terminated, truncated, step_info = env.step(action)
    
    assert next_obs.shape == (27,)
    assert isinstance(reward, (int, float))
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(step_info, dict)
    assert "decision" in step_info
    assert "fused_score" in step_info


def test_all_actions():
    """Test all actions can be executed."""
    env = TrustCalibrationEnv(difficulty="medium", max_steps=20)
    env.seed(42)
    
    for action in range(8):
        obs, info = env.reset(seed=42 + action)
        next_obs, reward, terminated, truncated, step_info = env.step(action)
        
        assert next_obs.shape == (27,)
        assert step_info["action_name"] == env.ACTION_NAMES[action]


def test_episode_termination():
    """Test episode terminates at max_steps."""
    env = TrustCalibrationEnv(difficulty="medium", max_steps=5)
    env.seed(42)
    obs, info = env.reset()
    
    for step in range(6):
        next_obs, reward, terminated, truncated, step_info = env.step(0)
        if step < 4:
            assert not terminated
        else:
            assert terminated
            break


def test_observation_bounds():
    """Test observation values are within valid range."""
    env = TrustCalibrationEnv(difficulty="medium", max_steps=20)
    env.seed(42)
    obs, info = env.reset()
    
    for _ in range(10):
        action = np.random.randint(0, 8)
        obs, reward, terminated, truncated, step_info = env.step(action)
        
        assert np.all(obs >= 0.0)
        assert np.all(obs <= 1.0)
        
        if terminated:
            break


def test_reward_structure():
    """Test reward has expected structure."""
    env = TrustCalibrationEnv(difficulty="medium", max_steps=20)
    env.seed(42)
    obs, info = env.reset()
    
    next_obs, reward, terminated, truncated, step_info = env.step(0)
    
    assert "reward_breakdown" in step_info
    breakdown = step_info["reward_breakdown"]
    
    assert "decision_correct" in breakdown
    assert isinstance(breakdown["decision_correct"], (int, float))


def test_reproducibility():
    """Test environment is reproducible with same seed."""
    env1 = TrustCalibrationEnv(difficulty="medium", max_steps=20)
    env1.seed(42)
    obs1, _ = env1.reset()
    
    env2 = TrustCalibrationEnv(difficulty="medium", max_steps=20)
    env2.seed(42)
    obs2, _ = env2.reset()
    
    assert np.allclose(obs1, obs2)
    
    # Take same actions
    for _ in range(5):
        next_obs1, reward1, _, _, _ = env1.step(0)
        next_obs2, reward2, _, _, _ = env2.step(0)
        
        assert np.allclose(next_obs1, next_obs2)
        assert np.isclose(reward1, reward2)


def test_different_difficulties():
    """Test environment works with all difficulty levels."""
    for difficulty in ["easy", "medium", "hard"]:
        env = TrustCalibrationEnv(difficulty=difficulty, max_steps=20)
        env.seed(42)
        obs, info = env.reset()
        
        assert obs.shape == (27,)
        next_obs, reward, terminated, truncated, step_info = env.step(0)
        assert next_obs.shape == (27,)