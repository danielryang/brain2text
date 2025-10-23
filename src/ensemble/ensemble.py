"""
Ensemble methods for combining predictions from diverse architectures.
Supports GRU, Conformer, Mamba, and other decoders.
"""
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path


class EnsembleDecoder:
    """
    Combines predictions from multiple trained models.
    Supports logit averaging, weighted fusion, and learned combination.
    """
    def __init__(self, models, weights=None, fusion_method='average'):
        """
        Args:
            models (list): List of (model, device) tuples
            weights (list): Optional weights for each model (default: equal weights)
            fusion_method (str): 'average', 'weighted', or 'learned'
        """
        self.models = models
        self.n_models = len(models)
        
        if weights is None:
            self.weights = [1.0 / self.n_models] * self.n_models
        else:
            assert len(weights) == self.n_models, "Number of weights must match number of models"
            # Normalize weights
            total = sum(weights)
            self.weights = [w / total for w in weights]
        
        self.fusion_method = fusion_method
        
        # Set all models to eval mode
        for model, _ in self.models:
            model.eval()
    
    def predict(self, x, day_idx, x_lens=None):
        """
        Get ensemble predictions.
        
        Args:
            x (tensor): Input features (B, T, D)
            day_idx (tensor): Day indices (B,)
            x_lens (tensor): Sequence lengths (B,) - optional
        
        Returns:
            tensor: Ensemble logits (B, T, n_classes)
        """
        all_logits = []
        
        with torch.no_grad():
            for (model, device), weight in zip(self.models, self.weights):
                # Move inputs to model's device
                x_device = x.to(device)
                day_idx_device = day_idx.to(device)
                
                # Get predictions (handle different model interfaces)
                if x_lens is not None:
                    x_lens_device = x_lens.to(device)
                    try:
                        # Try Conformer interface (returns logits, lens)
                        logits, _ = model(x_device, day_idx_device, x_lens_device)
                    except (TypeError, ValueError):
                        # Fall back to GRU/Mamba interface (returns only logits)
                        logits = model(x_device, day_idx_device)
                else:
                    logits = model(x_device, day_idx_device)
                
                # Weight logits
                weighted_logits = logits * weight
                
                # Move back to first model's device for combining
                all_logits.append(weighted_logits.to(self.models[0][1]))
        
        if self.fusion_method == 'average' or self.fusion_method == 'weighted':
            # Sum weighted logits (weights already applied)
            ensemble_logits = torch.stack(all_logits).sum(dim=0)
        else:
            raise NotImplementedError(f"Fusion method {self.fusion_method} not implemented")
        
        return ensemble_logits
    
    def __call__(self, x, day_idx, x_lens=None):
        """Convenience method to call predict."""
        return self.predict(x, day_idx, x_lens)


def load_model_from_checkpoint(checkpoint_path, model_class, model_config, device='cuda'):
    """
    Load a trained model from checkpoint.
    
    Args:
        checkpoint_path (str): Path to checkpoint file
        model_class: Model class (GRUDecoder, ConformerCTCDecoder, MambaDecoder)
        model_config (dict): Model configuration dict
        device (str): Device to load model on
    
    Returns:
        model: Loaded model in eval mode
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Initialize model
    model = model_class(**model_config).to(device)
    
    # Load weights
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        # Assume checkpoint is just the state dict
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model


def create_ensemble_from_checkpoints(checkpoint_paths, model_classes, model_configs, 
                                      weights=None, devices=None, fusion_method='average'):
    """
    Create ensemble from multiple checkpoint files.
    
    Args:
        checkpoint_paths (list): List of checkpoint file paths
        model_classes (list): List of model classes
        model_configs (list): List of model config dicts
        weights (list): Optional model weights
        devices (list): Optional device for each model (default: all on cuda)
        fusion_method (str): Fusion method
    
    Returns:
        EnsembleDecoder: Ensemble model
    """
    n_models = len(checkpoint_paths)
    assert len(model_classes) == n_models
    assert len(model_configs) == n_models
    
    if devices is None:
        devices = ['cuda' if torch.cuda.is_available() else 'cpu'] * n_models
    
    models = []
    for ckpt_path, model_cls, model_cfg, device in zip(checkpoint_paths, model_classes, 
                                                         model_configs, devices):
        print(f"Loading {model_cls.__name__} from {ckpt_path}...")
        model = load_model_from_checkpoint(ckpt_path, model_cls, model_cfg, device)
        models.append((model, device))
        print(f"  Loaded on {device}")
    
    ensemble = EnsembleDecoder(models, weights=weights, fusion_method=fusion_method)
    print(f"\nEnsemble created with {n_models} models using {fusion_method} fusion")
    return ensemble


def evaluate_ensemble(ensemble, dataloader, device='cuda'):
    """
    Evaluate ensemble on a dataset.
    
    Args:
        ensemble (EnsembleDecoder): Ensemble model
        dataloader: DataLoader for evaluation
        device (str): Device for computation
    
    Returns:
        dict: Evaluation metrics (PER, etc.)
    """
    from src.training.train_repro import greedy_ctc_decode, compute_per
    
    all_pers = []
    
    for x, y, x_lens, y_lens, day_idxs, _, _ in dataloader:
        x = x.to(device)
        x_lens = x_lens.to(device)
        day_idxs = day_idxs.to(device)
        
        # Get ensemble predictions
        logits = ensemble.predict(x, day_idxs, x_lens)
        
        # Decode
        decoded = greedy_ctc_decode(logits)
        
        # Compute PER
        per = compute_per(decoded, y, y_lens)
        all_pers.append(per)
    
    avg_per = np.mean(all_pers)
    return {'PER': avg_per}


def optimize_ensemble_weights(models, dataloader, device='cuda', n_iterations=100):
    """
    Optimize ensemble weights on validation set using grid search or gradient descent.
    
    Args:
        models (list): List of (model, device) tuples
        dataloader: Validation dataloader
        device (str): Device for computation
        n_iterations (int): Number of optimization iterations
    
    Returns:
        list: Optimized weights
    """
    from src.training.train_repro import greedy_ctc_decode, compute_per
    
    n_models = len(models)
    best_weights = [1.0 / n_models] * n_models
    best_per = float('inf')
    
    print(f"Optimizing ensemble weights with {n_iterations} iterations...")
    
    # Simple grid search over weight combinations
    import itertools
    
    # Generate weight combinations (coarse grid)
    weight_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    # Limit combinations to those that sum to ~1.0
    n_samples = min(n_iterations, 50)  # Limit to avoid too many combinations
    
    for _ in range(n_samples):
        # Random weights
        weights = np.random.dirichlet(np.ones(n_models))
        
        # Create temporary ensemble
        ensemble = EnsembleDecoder(models, weights=weights.tolist(), fusion_method='weighted')
        
        # Evaluate
        results = evaluate_ensemble(ensemble, dataloader, device)
        per = results['PER']
        
        if per < best_per:
            best_per = per
            best_weights = weights.tolist()
            print(f"  New best PER: {per:.4f}, weights: {[f'{w:.3f}' for w in best_weights]}")
    
    print(f"\nOptimization complete. Best PER: {best_per:.4f}")
    print(f"Optimal weights: {[f'{w:.3f}' for w in best_weights]}")
    
    return best_weights

