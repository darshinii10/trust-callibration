"""
Actor-critic neural network for PPO.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorCriticNetwork(nn.Module):
    """
    Shared feature extraction with separate actor and critic heads.
    """
    
    def __init__(self, observation_dim: int, action_dim: int, hidden_dim: int = 128):
        """
        Initialize actor-critic network.
        
        Args:
            observation_dim: Dimension of observation space
            action_dim: Number of discrete actions
            hidden_dim: Hidden layer dimension
        """
        super(ActorCriticNetwork, self).__init__()
        
        # Shared feature extraction
        self.shared_fc1 = nn.Linear(observation_dim, hidden_dim)
        self.shared_fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # Actor head (policy)
        self.actor_fc = nn.Linear(hidden_dim, action_dim)
        
        # Critic head (value)
        self.critic_fc = nn.Linear(hidden_dim, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using orthogonal initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=nn.init.calculate_gain('relu'))
                nn.init.constant_(module.bias, 0.0)
        
        # Final layers get smaller initialization
        nn.init.orthogonal_(self.actor_fc.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_fc.weight, gain=1.0)
    
    def forward(self, observation: torch.Tensor) -> tuple:
        """
        Forward pass through network.
        
        Args:
            observation: Observation tensor [batch_size, observation_dim]
        
        Returns:
            action_logits: Logits for action distribution [batch_size, action_dim]
            value: State value estimate [batch_size, 1]
        """
        # Shared feature extraction
        x = F.relu(self.shared_fc1(observation))
        x = F.relu(self.shared_fc2(x))
        
        # Actor head
        action_logits = self.actor_fc(x)
        
        # Critic head
        value = self.critic_fc(x)
        
        return action_logits, value