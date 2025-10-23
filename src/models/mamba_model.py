"""
Mamba-based decoder for brain-to-text decoding.
Uses state-space models for efficient long-range modeling with linear complexity.
"""
import torch
from torch import nn

from ..utils.import_utils import OptionalImport, get_import_error_message

# Check if mamba-ssm is available
try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
    print("Using official Mamba SSM implementation")
except ImportError as e:
    MAMBA_AVAILABLE = False
    print(f"Warning: Mamba SSM not available: {e}")
    print("Using StateSpaceModel implementation instead...")
    
    # Import alternative implementation
    from .mamba_alternative import MambaDecoder, MAMBA_AVAILABLE as ALT_AVAILABLE
    if ALT_AVAILABLE:
        MAMBA_AVAILABLE = True
        print("Using StateSpaceModel implementation (no compilation required)")
    else:
        print("Mamba model will not be available. Use GRU or Conformer instead.")


class MambaBlock(nn.Module):
    """Single Mamba block with residual connection and normalization"""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        if not MAMBA_AVAILABLE:
            raise ImportError("mamba-ssm not installed. Please install with: pip install mamba-ssm causal-conv1d")
        
        self.norm = nn.LayerNorm(d_model)
        # Use StateSpaceModel implementation
        from .mamba_alternative import StateSpaceBlock
        self.mamba = StateSpaceBlock(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
    
    def forward(self, x):
        """
        x: (B, L, D) tensor
        Returns: (B, L, D) tensor
        """
        return x + self.mamba(self.norm(x))


class MambaDecoder(nn.Module):
    """
    Mamba-based decoder that matches GRUDecoder interface.
    Uses state-space models for efficient long-range dependencies.
    """
    def __init__(self,
                 neural_dim,
                 n_units,
                 n_days,
                 n_classes,
                 rnn_dropout=0.0,
                 input_dropout=0.0,
                 n_layers=8,
                 patch_size=0,
                 patch_stride=0,
                 d_state=16,
                 d_conv=4,
                 expand=2):
        """
        Args:
            neural_dim (int): Number of input channels (e.g., 512)
            n_units (int): Hidden dimension (d_model for Mamba)
            n_days (int): Number of recording sessions
            n_classes (int): Number of output classes (phonemes)
            rnn_dropout (float): Dropout rate between layers
            input_dropout (float): Dropout rate for input
            n_layers (int): Number of Mamba layers
            patch_size (int): Number of timesteps to concatenate (0 to disable)
            patch_stride (int): Stride for patching
            d_state (int): State dimension for Mamba (default: 16)
            d_conv (int): Convolution kernel size in Mamba (default: 4)
            expand (int): Expansion factor in Mamba (default: 2)
        """
        super().__init__()
        
        if not MAMBA_AVAILABLE:
            raise ImportError("mamba-ssm not installed. Please install with: pip install mamba-ssm causal-conv1d")
        
        self.neural_dim = neural_dim
        self.n_units = n_units
        self.n_classes = n_classes
        self.n_layers = n_layers
        self.n_days = n_days
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        
        # Day-specific input layers (same as GRU)
        self.day_layer_activation = nn.Softsign()
        self.day_weights = nn.ParameterList([
            nn.Parameter(torch.eye(self.neural_dim)) for _ in range(self.n_days)
        ])
        self.day_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(1, self.neural_dim)) for _ in range(self.n_days)
        ])
        self.day_layer_dropout = nn.Dropout(input_dropout)
        
        # Input projection
        self.input_size = self.neural_dim
        if self.patch_size > 0:
            self.input_size *= self.patch_size
        
        # Project input to d_model if needed
        self.input_proj = nn.Linear(self.input_size, n_units) if self.input_size != n_units else nn.Identity()
        
        # Mamba layers with residual connections
        self.mamba_layers = nn.ModuleList([
            MambaBlock(n_units, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(n_layers)
        ])
        
        # Dropout between layers
        self.layer_dropout = nn.Dropout(rnn_dropout) if rnn_dropout > 0 else nn.Identity()
        
        # Output projection
        self.out_norm = nn.LayerNorm(n_units)
        self.out = nn.Linear(n_units, n_classes)
        
        # Initialize output layer
        nn.init.xavier_uniform_(self.out.weight)
    
    def forward(self, x, day_idx, states=None, return_state=False):
        """
        Forward pass matching GRUDecoder interface.
        
        Args:
            x (tensor): (batch_size, time_steps, neural_dim)
            day_idx (tensor): (batch_size,) day indices
            states: Not used for Mamba (stateless inference)
            return_state: Not used for Mamba
        
        Returns:
            logits (tensor): (batch_size, time_steps, n_classes)
        """
        # Apply day-specific transformation
        day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)
        
        x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        x = self.day_layer_activation(x)
        x = self.day_layer_dropout(x)
        
        # Apply temporal patching if enabled
        if self.patch_size > 0:
            x = x.unsqueeze(1)                      # [B, 1, T, D]
            x = x.permute(0, 3, 1, 2)               # [B, D, 1, T]
            
            # Extract patches
            x_unfold = x.unfold(3, self.patch_size, self.patch_stride)  # [B, D, 1, num_patches, patch_size]
            x_unfold = x_unfold.squeeze(2)           # [B, D, num_patches, patch_size]
            x_unfold = x_unfold.permute(0, 2, 3, 1)  # [B, num_patches, patch_size, D]
            
            # Flatten patches
            x = x_unfold.reshape(x_unfold.size(0), x_unfold.size(1), -1)  # [B, num_patches, patch_size*D]
        
        # Project to hidden dimension
        x = self.input_proj(x)  # [B, T', n_units]
        
        # Apply Mamba layers
        for layer in self.mamba_layers:
            x = layer(x)
            x = self.layer_dropout(x)
        
        # Output projection
        x = self.out_norm(x)
        logits = self.out(x)  # [B, T', n_classes]
        
        if return_state:
            # Mamba doesn't have explicit states like RNN, return dummy
            return logits, None
        
        return logits

