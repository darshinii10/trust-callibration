"""
Utility functions for computing advantages and returns.
"""

import numpy as np
import torch


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    gae_lambda: float = 0.95
) -> tuple:
    """
    Compute Generalized Advantage Estimation.
    
    Args:
        rewards: Array of rewards [T]
        values: Array of value estimates [T+1] (includes bootstrap value)
        dones: Array of done flags [T]
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
    
    Returns:
        advantages: Array of advantages [T]
        returns: Array of returns [T]
    """
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    returns = np.zeros(T, dtype=np.float32)
    
    gae = 0.0
    for t in reversed(range(T)):
        if t == T - 1:
            next_value = values[t + 1]
        else:
            next_value = values[t + 1]
        
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
        advantages[t] = gae
        returns[t] = advantages[t] + values[t]
    
    return advantages, returns


def normalize_advantages(advantages: np.ndarray) -> np.ndarray:
    """
    Normalize advantages to have mean 0 and std 1.
    
    Args:
        advantages: Array of advantages
    
    Returns:
        normalized_advantages: Normalized advantages
    """
    return (advantages - advantages.mean()) / (advantages.std() + 1e-8)


def compute_returns(rewards: np.ndarray, dones: np.ndarray, gamma: float = 0.99) -> np.ndarray:
    """
    Compute discounted returns.
    
    Args:
        rewards: Array of rewards [T]
        dones: Array of done flags [T]
        gamma: Discount factor
    
    Returns:
        returns: Array of returns [T]
    """
    T = len(rewards)
    returns = np.zeros(T, dtype=np.float32)
    
    running_return = 0.0
    for t in reversed(range(T)):
        running_return = rewards[t] + gamma * running_return * (1 - dones[t])
        returns[t] = running_return
    
    return returns
