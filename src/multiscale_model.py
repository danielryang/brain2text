"""
Multi-scale temporal hierarchy for neural decoding.
Processes signals at different temporal resolutions (fine, mid, coarse).
Matches neural coding hierarchy where information is encoded at multiple timescales.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalDownsampling(nn.Module):
    """
    Downsample temporal dimension using strided convolution.
    Preserves local temporal structure while reducing resolution.
    """
    def __init__(self, in_dim, out_dim, stride=2, kernel_size=5):
        """
        Args:
            in_dim: Input feature dimension
            out_dim: Output feature dimension
            stride: Downsampling factor
            kernel_size: Conv kernel size
        """
        super().__init__()
        self.conv = nn.Conv1d(
            in_dim, out_dim, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=kernel_size//2
        )
        self.bn = nn.BatchNorm1d(out_dim)
        self.activation = nn.ReLU()
    
    def forward(self, x):
        """
        x: (B, T, D) -> (B, T//stride, out_dim)
        """
        x = x.transpose(1, 2)  # (B, D, T)
        x = self.conv(x)  # (B, out_dim, T//stride)
        x = self.bn(x)
        x = self.activation(x)
        x = x.transpose(1, 2)  # (B, T//stride, out_dim)
        return x


class ScaleSpecificEncoder(nn.Module):
    """
    Encoder for a specific temporal scale.
    Uses either GRU or Transformer layers.
    """
    def __init__(self, input_dim, hidden_dim, num_layers=2, encoder_type='gru'):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            num_layers: Number of layers
            encoder_type: 'gru' or 'transformer'
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.encoder_type = encoder_type
        
        if encoder_type == 'gru':
            self.encoder = nn.GRU(
                input_dim, hidden_dim, 
                num_layers=num_layers,
                batch_first=True,
                dropout=0.1 if num_layers > 1 else 0
            )
        elif encoder_type == 'transformer':
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=input_dim,
                nhead=4,
                dim_feedforward=hidden_dim,
                dropout=0.1,
                batch_first=True
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")
    
    def forward(self, x):
        """
        x: (B, T, D)
        Returns: (B, T, hidden_dim)
        """
        if self.encoder_type == 'gru':
            output, _ = self.encoder(x)
            return output
        else:  # transformer
            return self.encoder(x)


class CrossScaleAttention(nn.Module):
    """
    Cross-scale attention: fuse information from multiple temporal scales.
    Fine scale attends to coarse scale and vice versa.
    """
    def __init__(self, fine_dim, mid_dim, coarse_dim, fusion_dim):
        """
        Args:
            fine_dim: Fine scale feature dimension
            mid_dim: Mid scale feature dimension
            coarse_dim: Coarse scale feature dimension
            fusion_dim: Output fusion dimension
        """
        super().__init__()
        self.fine_dim = fine_dim
        self.mid_dim = mid_dim
        self.coarse_dim = coarse_dim
        self.fusion_dim = fusion_dim
        
        # Project all scales to same dimension for attention
        self.fine_proj = nn.Linear(fine_dim, fusion_dim)
        self.mid_proj = nn.Linear(mid_dim, fusion_dim)
        self.coarse_proj = nn.Linear(coarse_dim, fusion_dim)
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            fusion_dim, num_heads=4, dropout=0.1, batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def upsample_to_match(self, x_source, target_length):
        """
        Upsample source to match target length.
        x_source: (B, T_s, D)
        Returns: (B, target_length, D)
        """
        if x_source.size(1) == target_length:
            return x_source
        
        # Interpolate along temporal dimension
        x_source = x_source.transpose(1, 2)  # (B, D, T_s)
        x_upsampled = F.interpolate(
            x_source, 
            size=target_length, 
            mode='linear', 
            align_corners=False
        )
        x_upsampled = x_upsampled.transpose(1, 2)  # (B, target_length, D)
        return x_upsampled
    
    def forward(self, fine_features, mid_features, coarse_features):
        """
        Fuse features from multiple scales using attention.
        
        Args:
            fine_features: (B, T_fine, fine_dim)
            mid_features: (B, T_mid, mid_dim)
            coarse_features: (B, T_coarse, coarse_dim)
        
        Returns:
            Fused features at fine resolution: (B, T_fine, fusion_dim)
        """
        B, T_fine, _ = fine_features.shape
        
        # Project all scales
        fine_proj = self.fine_proj(fine_features)  # (B, T_fine, fusion_dim)
        mid_proj = self.mid_proj(mid_features)  # (B, T_mid, fusion_dim)
        coarse_proj = self.coarse_proj(coarse_features)  # (B, T_coarse, fusion_dim)
        
        # Upsample mid and coarse to fine resolution
        mid_upsampled = self.upsample_to_match(mid_proj, T_fine)
        coarse_upsampled = self.upsample_to_match(coarse_proj, T_fine)
        
        # Stack all scales as key/value
        # Query: fine scale, Key/Value: all scales
        keys_values = torch.cat([fine_proj, mid_upsampled, coarse_upsampled], dim=1)  # (B, 3*T_fine, fusion_dim)
        
        # Cross-scale attention
        attn_output, _ = self.attention(fine_proj, keys_values, keys_values)
        
        # Output projection
        fused = self.output_proj(attn_output)  # (B, T_fine, fusion_dim)
        
        return fused


class MultiScaleHierarchicalModel(nn.Module):
    """
    Multi-scale hierarchical model for neural decoding.
    Processes signals at 3 temporal scales and fuses them.
    """
    def __init__(self, neural_dim=512, n_days=45, n_classes=41,
                 fine_dim=64, mid_dim=128, coarse_dim=256, fusion_dim=512,
                 input_dropout=0.2):
        """
        Args:
            neural_dim: Input channel dimension
            n_days: Number of recording days
            n_classes: Number of output classes (phonemes)
            fine_dim: Fine scale (high temporal res) feature dimension
            mid_dim: Mid scale feature dimension
            coarse_dim: Coarse scale (low temporal res) feature dimension
            fusion_dim: Fusion layer dimension
            input_dropout: Input dropout rate
        """
        super().__init__()
        self.neural_dim = neural_dim
        self.n_days = n_days
        self.n_classes = n_classes
        self.fusion_dim = fusion_dim
        
        # Day-specific input layers (shared across scales)
        self.day_layer_activation = nn.Softsign()
        self.day_weights = nn.ParameterList([
            nn.Parameter(torch.eye(neural_dim)) for _ in range(n_days)
        ])
        self.day_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(1, neural_dim)) for _ in range(n_days)
        ])
        self.day_layer_dropout = nn.Dropout(input_dropout)
        
        # Fine scale: No downsampling, high temporal resolution (~2ms)
        self.fine_proj = nn.Linear(neural_dim, fine_dim)
        self.fine_encoder = ScaleSpecificEncoder(fine_dim, fine_dim, num_layers=2, encoder_type='gru')
        
        # Mid scale: 2x downsampling (~4ms resolution)
        self.mid_downsample = TemporalDownsampling(neural_dim, mid_dim, stride=2)
        self.mid_encoder = ScaleSpecificEncoder(mid_dim, mid_dim, num_layers=2, encoder_type='gru')
        
        # Coarse scale: 4x downsampling (~8ms resolution)
        self.coarse_downsample = TemporalDownsampling(neural_dim, coarse_dim, stride=4)
        self.coarse_encoder = ScaleSpecificEncoder(coarse_dim, coarse_dim, num_layers=2, encoder_type='gru')
        
        # Cross-scale fusion
        self.cross_scale_attention = CrossScaleAttention(fine_dim, mid_dim, coarse_dim, fusion_dim)
        
        # Output head
        self.output_norm = nn.LayerNorm(fusion_dim)
        self.output_head = nn.Linear(fusion_dim, n_classes)
    
    def forward(self, x, day_idx):
        """
        Forward pass through multi-scale model.
        
        Args:
            x: (B, T, neural_dim) neural features
            day_idx: (B,) day indices
        
        Returns:
            logits: (B, T, n_classes)
        """
        # Apply day-specific transformation
        day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)
        
        x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        x = self.day_layer_activation(x)
        x = self.day_layer_dropout(x)
        
        # Process at multiple scales
        # Fine scale: Full resolution
        fine_features = self.fine_proj(x)  # (B, T, fine_dim)
        fine_encoded = self.fine_encoder(fine_features)  # (B, T, fine_dim)
        
        # Mid scale: 2x downsampled
        mid_features = self.mid_downsample(x)  # (B, T/2, mid_dim)
        mid_encoded = self.mid_encoder(mid_features)  # (B, T/2, mid_dim)
        
        # Coarse scale: 4x downsampled
        coarse_features = self.coarse_downsample(x)  # (B, T/4, coarse_dim)
        coarse_encoded = self.coarse_encoder(coarse_features)  # (B, T/4, coarse_dim)
        
        # Cross-scale fusion
        fused = self.cross_scale_attention(fine_encoded, mid_encoded, coarse_encoded)  # (B, T, fusion_dim)
        
        # Output prediction
        fused = self.output_norm(fused)
        logits = self.output_head(fused)  # (B, T, n_classes)
        
        return logits
    
    def get_scale_features(self, x, day_idx):
        """
        Get features at each scale (for visualization/analysis).
        
        Returns:
            dict of scale_name -> features
        """
        # Apply day-specific transformation
        day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)
        
        x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        x = self.day_layer_activation(x)
        
        # Encode at each scale
        fine_features = self.fine_encoder(self.fine_proj(x))
        mid_features = self.mid_encoder(self.mid_downsample(x))
        coarse_features = self.coarse_encoder(self.coarse_downsample(x))
        
        return {
            'fine': fine_features,
            'mid': mid_features,
            'coarse': coarse_features
        }

