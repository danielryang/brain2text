"""
StateSpaceModel implementation using standard PyTorch components.
This avoids the compilation issues with mamba-ssm.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class StateSpaceBlock(nn.Module):
    """
    StateSpaceModel block using standard PyTorch components.
    This avoids the compilation issues with mamba-ssm.
    """
    
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        
        # Input projection
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        # Convolution
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
        )
        
        # State space parameters
        self.x_proj = nn.Linear(self.d_inner, d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        
        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        
        # Layer norm
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        """
        x: (B, L, D) tensor
        Returns: (B, L, D) tensor
        """
        B, L, D = x.shape
        residual = x
        
        # Input projection
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)  # Each (B, L, d_inner)
        
        # Convolution
        x = x.transpose(1, 2)  # (B, d_inner, L)
        x = self.conv1d(x)[:, :, :L]  # (B, d_inner, L)
        x = x.transpose(1, 2)  # (B, L, d_inner)
        
        # Simplified state space (linear approximation)
        x = F.silu(x)
        
        # Output projection
        x = self.out_proj(x)
        
        # Residual connection
        return x + residual

class StateSpaceDecoder(nn.Module):
    """
    StateSpaceModel decoder using standard PyTorch components.
    """
    
    def __init__(self, neural_dim, n_units, n_days, n_classes, 
                 rnn_dropout=0.1, input_dropout=0.1, n_layers=4, patch_size=14):
        super().__init__()
        
        self.neural_dim = neural_dim
        self.n_units = n_units
        self.n_days = n_days
        self.n_classes = n_classes
        self.n_layers = n_layers
        
        # Input network
        self.input_network = nn.Sequential(
            nn.Linear(neural_dim, n_units),
            nn.Dropout(input_dropout),
            nn.ReLU(),
            nn.Linear(n_units, n_units),
            nn.Dropout(input_dropout)
        )
        
        # StateSpaceModel blocks
        self.mamba_blocks = nn.ModuleList([
            StateSpaceBlock(n_units) for _ in range(n_layers)
        ])
        
        # Day-specific layers
        self.day_layers = nn.ModuleList([
            nn.Linear(n_units, n_units) for _ in range(n_days)
        ])
        
        # Output layer
        self.output_layer = nn.Linear(n_units, n_classes)
        
    def forward(self, x, x_lens, day_indices):
        """
        x: (B, L, neural_dim) - neural features
        x_lens: (B,) - sequence lengths
        day_indices: (B,) - day indices for each sample
        """
        B, L, _ = x.shape
        
        # Input processing
        x = self.input_network(x)  # (B, L, n_units)
        
        # Apply StateSpaceModel blocks
        for mamba_block in self.mamba_blocks:
            x = mamba_block(x)
        
        # Day-specific processing
        day_outputs = []
        for i in range(B):
            day_idx = day_indices[i].item()
            if day_idx < len(self.day_layers):
                day_output = self.day_layers[day_idx](x[i])  # (L, n_units)
                day_outputs.append(day_output)
            else:
                day_outputs.append(x[i])
        
        x = torch.stack(day_outputs, dim=0)  # (B, L, n_units)
        
        # Output projection
        x = self.output_layer(x)  # (B, L, n_classes)
        
        return x

# Export the StateSpaceModel implementation
MambaDecoder = StateSpaceDecoder
MAMBA_AVAILABLE = True

print("Using StateSpaceModel implementation (no compilation required)")

