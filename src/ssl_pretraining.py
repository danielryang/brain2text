"""
Self-Supervised Learning (SSL) pre-training for neural signals.
Implements masked prediction and contrastive learning on unlabeled data.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MaskedChannelPrediction(nn.Module):
    """
    Masked channel prediction task: predict masked electrode channels from context.
    Similar to BERT's masked language modeling but for neural signals.
    """
    def __init__(self, encoder, neural_dim=512, hidden_dim=768, mask_ratio=0.15):
        """
        Args:
            encoder: Neural encoder (e.g., GRU, Conformer) to pre-train
            neural_dim: Number of input channels
            hidden_dim: Encoder output dimension
            mask_ratio: Fraction of channels to mask (default: 0.15 = 15%)
        """
        super().__init__()
        self.encoder = encoder
        self.neural_dim = neural_dim
        self.hidden_dim = hidden_dim
        self.mask_ratio = mask_ratio
        
        # Prediction head to reconstruct masked channels
        self.prediction_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, neural_dim)
        )
    
    def create_mask(self, batch_size, device):
        """
        Create random channel mask.
        Returns mask of shape (batch_size, neural_dim) where 1=mask, 0=keep
        """
        mask = torch.rand(batch_size, self.neural_dim, device=device)
        mask = (mask < self.mask_ratio).float()
        return mask
    
    def apply_mask(self, x, mask):
        """
        Apply mask to input channels.
        Args:
            x: (B, T, C) input features
            mask: (B, C) channel mask
        Returns:
            Masked input with masked channels zeroed out
        """
        # Expand mask to match time dimension
        mask_expanded = mask.unsqueeze(1)  # (B, 1, C)
        
        # Zero out masked channels
        x_masked = x * (1 - mask_expanded)
        
        return x_masked
    
    def forward(self, x, day_idx):
        """
        Forward pass for masked channel prediction.
        Args:
            x: (B, T, C) neural features
            day_idx: (B,) day indices
        Returns:
            predictions: (B, T, C) predicted values for all channels
            mask: (B, C) channel mask (1=masked, 0=unmasked)
        """
        batch_size = x.size(0)
        device = x.device
        
        # Create random mask
        mask = self.create_mask(batch_size, device)
        
        # Apply mask
        x_masked = self.apply_mask(x, mask)
        
        # Encode masked input
        if hasattr(self.encoder, 'forward'):
            # For GRU/simple encoders
            encoded = self.encoder(x_masked, day_idx)
        else:
            raise ValueError("Encoder must have a forward method")
        
        # Predict original values for all channels
        predictions = self.prediction_head(encoded)  # (B, T, C)
        
        return predictions, mask


class TemporalPrediction(nn.Module):
    """
    Temporal prediction task: predict future neural activity from past.
    Encourages learning temporal dynamics.
    """
    def __init__(self, encoder, hidden_dim=768, neural_dim=512, future_steps=5):
        """
        Args:
            encoder: Neural encoder
            hidden_dim: Encoder output dimension
            neural_dim: Number of input channels
            future_steps: How many timesteps ahead to predict
        """
        super().__init__()
        self.encoder = encoder
        self.hidden_dim = hidden_dim
        self.neural_dim = neural_dim
        self.future_steps = future_steps
        
        # Prediction head for future timesteps
        self.prediction_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, neural_dim * future_steps)
        )
    
    def forward(self, x, day_idx):
        """
        Predict future neural activity.
        Args:
            x: (B, T, C) neural features
            day_idx: (B,) day indices
        Returns:
            predictions: (B, T-future_steps, future_steps, C)
            targets: (B, T-future_steps, future_steps, C) ground truth future
        """
        B, T, C = x.shape
        
        # Don't use last future_steps for prediction (no ground truth)
        x_context = x[:, :-self.future_steps, :]
        
        # Encode context
        encoded = self.encoder(x_context, day_idx)  # (B, T-future_steps, H)
        
        # Predict future
        predictions = self.prediction_head(encoded)  # (B, T-future_steps, C*future_steps)
        predictions = predictions.view(B, T - self.future_steps, self.future_steps, C)
        
        # Extract ground truth future
        targets = []
        for i in range(T - self.future_steps):
            future_slice = x[:, i+1:i+1+self.future_steps, :]
            targets.append(future_slice)
        targets = torch.stack(targets, dim=1)  # (B, T-future_steps, future_steps, C)
        
        return predictions, targets


class ContrastiveLearning(nn.Module):
    """
    Contrastive learning: pull together different segments from same trial,
    push apart segments from different trials.
    """
    def __init__(self, encoder, hidden_dim=768, projection_dim=256, temperature=0.07):
        """
        Args:
            encoder: Neural encoder
            hidden_dim: Encoder output dimension
            projection_dim: Dimension of projection head
            temperature: Temperature for contrastive loss
        """
        super().__init__()
        self.encoder = encoder
        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim
        self.temperature = temperature
        
        # Projection head (MLP) for contrastive learning
        self.projection_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim)
        )
    
    def extract_segment(self, x, start_ratio=0.0, end_ratio=0.5):
        """Extract a segment from each trial."""
        B, T, C = x.shape
        start_idx = int(T * start_ratio)
        end_idx = int(T * end_ratio)
        return x[:, start_idx:end_idx, :]
    
    def pool_temporal(self, x):
        """Pool over temporal dimension."""
        return x.mean(dim=1)  # (B, H)
    
    def forward(self, x, day_idx):
        """
        Contrastive learning forward pass.
        Args:
            x: (B, T, C) neural features
            day_idx: (B,) day indices
        Returns:
            loss: Contrastive loss (NT-Xent)
        """
        # Extract two random segments from each trial
        segment1 = self.extract_segment(x, start_ratio=0.0, end_ratio=0.5)
        segment2 = self.extract_segment(x, start_ratio=0.5, end_ratio=1.0)
        
        # Encode both segments
        encoded1 = self.encoder(segment1, day_idx)  # (B, T/2, H)
        encoded2 = self.encoder(segment2, day_idx)  # (B, T/2, H)
        
        # Pool over time
        pooled1 = self.pool_temporal(encoded1)  # (B, H)
        pooled2 = self.pool_temporal(encoded2)  # (B, H)
        
        # Project to lower dimension
        z1 = self.projection_head(pooled1)  # (B, projection_dim)
        z2 = self.projection_head(pooled2)  # (B, projection_dim)
        
        # Normalize
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        # Compute NT-Xent loss
        batch_size = z1.size(0)
        
        # Concatenate z1 and z2
        z = torch.cat([z1, z2], dim=0)  # (2B, projection_dim)
        
        # Compute similarity matrix
        sim_matrix = torch.mm(z, z.t()) / self.temperature  # (2B, 2B)
        
        # Create labels: each sample's positive pair is its corresponding augmentation
        labels = torch.arange(batch_size, device=z.device)
        labels = torch.cat([labels + batch_size, labels], dim=0)  # (2B,)
        
        # Mask out self-similarities
        mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
        sim_matrix = sim_matrix.masked_fill(mask, -1e9)
        
        # Compute cross-entropy loss
        loss = F.cross_entropy(sim_matrix, labels)
        
        return loss


def ssl_pretrain_step(model, ssl_task, x, day_idx, task_type='masked'):
    """
    Single SSL pre-training step.
    Args:
        model: Encoder model
        ssl_task: SSL task module (MaskedChannelPrediction, TemporalPrediction, or ContrastiveLearning)
        x: (B, T, C) neural features
        day_idx: (B,) day indices
        task_type: 'masked', 'temporal', or 'contrastive'
    Returns:
        loss: SSL loss
    """
    if task_type == 'masked':
        predictions, mask = ssl_task(x, day_idx)
        
        # Compute loss only on masked channels
        mask_expanded = mask.unsqueeze(1).expand_as(x)  # (B, T, C)
        
        # MSE loss on masked channels
        loss = F.mse_loss(predictions * mask_expanded, x * mask_expanded, reduction='sum')
        loss = loss / mask_expanded.sum()  # Normalize by number of masked elements
        
    elif task_type == 'temporal':
        predictions, targets = ssl_task(x, day_idx)
        
        # MSE loss between predictions and targets
        loss = F.mse_loss(predictions, targets)
        
    elif task_type == 'contrastive':
        loss = ssl_task(x, day_idx)
    
    else:
        raise ValueError(f"Unknown task_type: {task_type}")
    
    return loss


def create_ssl_tasks(encoder, neural_dim=512, hidden_dim=768):
    """
    Create all SSL tasks for pre-training.
    Returns dict of task_name -> task_module
    """
    tasks = {
        'masked': MaskedChannelPrediction(encoder, neural_dim, hidden_dim, mask_ratio=0.15),
        'temporal': TemporalPrediction(encoder, hidden_dim, neural_dim, future_steps=5),
        'contrastive': ContrastiveLearning(encoder, hidden_dim, projection_dim=256),
    }
    return tasks

