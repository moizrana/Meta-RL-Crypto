"""
Transformer-based networks for Actor, Judge, and Meta-judge
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model: int, max_len: int = 100):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0), :]
        return x


class ActorNetwork(nn.Module):
    """
    Transformer-based Actor network for trading decisions
    """
    
    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4, 
                 num_layers: int = 2, n_actions: int = 3):
        super(ActorNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.lookback = None  # Will be inferred from input
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, n_actions)
        )
        
        # Value head (for PPO)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: (batch_size, lookback, input_dim) or (lookback, input_dim)
        
        Returns:
            action_logits: (batch_size, n_actions)
            value: (batch_size, 1)
        """
        # Handle different input shapes
        if len(x.shape) == 2:
            x = x.unsqueeze(0)  # Add batch dimension
        
        batch_size, lookback, input_dim = x.shape
        
        # Project input
        x = self.input_proj(x)  # (batch_size, lookback, d_model)
        
        # Transpose for transformer (seq_len, batch_size, d_model)
        x = x.transpose(0, 1)
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Use last timestep for decision
        x = x[-1]  # (batch_size, d_model)
        
        # Get action logits and value
        action_logits = self.policy_head(x)
        value = self.value_head(x)
        
        return action_logits, value


class JudgeNetwork(nn.Module):
    """
    Judge network for evaluating trading performance
    """
    
    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4, 
                 num_layers: int = 2):
        super(JudgeNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Evaluation head (outputs quality score)
        self.eval_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()  # Score between 0 and 1
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: (batch_size, lookback, input_dim)
        
        Returns:
            quality_score: (batch_size, 1) - score between 0 and 1
        """
        if len(x.shape) == 2:
            x = x.unsqueeze(0)
        
        batch_size, lookback, input_dim = x.shape
        
        # Project input
        x = self.input_proj(x)
        x = x.transpose(0, 1)
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Use last timestep
        x = x[-1]
        
        # Get quality score
        score = self.eval_head(x)
        
        return score


class MetaJudgeNetwork(nn.Module):
    """
    Meta-judge network for adaptive evaluation criteria
    """
    
    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4, 
                 num_layers: int = 2):
        super(MetaJudgeNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Meta-evaluation head (outputs adjustment factor)
        self.meta_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Tanh()  # Adjustment factor between -1 and 1
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: (batch_size, lookback, input_dim)
        
        Returns:
            adjustment: (batch_size, 1) - adjustment factor
        """
        if len(x.shape) == 2:
            x = x.unsqueeze(0)
        
        batch_size, lookback, input_dim = x.shape
        
        # Project input
        x = self.input_proj(x)
        x = x.transpose(0, 1)
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Use last timestep
        x = x[-1]
        
        # Get adjustment factor
        adjustment = self.meta_head(x)
        
        return adjustment

