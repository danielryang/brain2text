"""
Script to evaluate ensemble of diverse models (GRU, Conformer, Mamba).
"""
import sys
import os
import yaml
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.phoneme_dataset import PhonemeDataset, collate_phoneme_batch, get_session_mapping
from src.models.rnn_model import GRUDecoder
from src.models.model import ConformerCTCDecoder
from src.models.mamba_model import MambaDecoder, MAMBA_AVAILABLE
from .ensemble import create_ensemble_from_checkpoints, evaluate_ensemble, optimize_ensemble_weights


def main():
    """Evaluate ensemble of trained models."""
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate ensemble of brain2text models')
    parser.add_argument('--config', type=str, default='configs/rnn_official_exact.yaml',
                        help='Path to config file')
    parser.add_argument('--gru-checkpoint', type=str, default=None,
                        help='Path to GRU checkpoint')
    parser.add_argument('--conformer-checkpoint', type=str, default=None,
                        help='Path to Conformer checkpoint')
    parser.add_argument('--mamba-checkpoint', type=str, default=None,
                        help='Path to Mamba checkpoint')
    parser.add_argument('--optimize-weights', action='store_true',
                        help='Optimize ensemble weights on validation set')
    parser.add_argument('--weights', type=str, default=None,
                        help='Comma-separated weights (e.g., "0.3,0.4,0.3")')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load validation data
    session_to_day, sessions = get_session_mapping(args.config)
    dataset_cfg = config['dataset']
    
    val_ds = PhonemeDataset(
        dataset_cfg['dataset_dir'], 'val', session_to_day, augment=False
    )
    val_dl = DataLoader(
        val_ds, batch_size=dataset_cfg['batch_size'], shuffle=False,
        num_workers=0, collate_fn=collate_phoneme_batch
    )
    print(f"Validation batches: {len(val_dl)}")
    
    # Prepare model configurations
    model_cfg = config['model']
    base_config = {
        'neural_dim': model_cfg['n_input_features'],
        'n_units': model_cfg['n_units'],
        'n_days': len(sessions),
        'n_classes': dataset_cfg['n_classes'],
        'rnn_dropout': model_cfg['rnn_dropout'],
        'input_dropout': model_cfg['input_network']['input_layer_dropout'],
        'n_layers': model_cfg['n_layers'],
        'patch_size': model_cfg['patch_size'],
        'patch_stride': model_cfg['patch_stride'],
    }
    
    # Collect models to ensemble
    checkpoint_paths = []
    model_classes = []
    model_configs = []
    
    if args.gru_checkpoint:
        checkpoint_paths.append(args.gru_checkpoint)
        model_classes.append(GRUDecoder)
        model_configs.append(base_config.copy())
        print(f"Adding GRU: {args.gru_checkpoint}")
    
    if args.conformer_checkpoint:
        checkpoint_paths.append(args.conformer_checkpoint)
        model_classes.append(ConformerCTCDecoder)
        conformer_config = base_config.copy()
        conformer_config['nhead'] = 4  # Conformer-specific
        model_configs.append(conformer_config)
        print(f"Adding Conformer: {args.conformer_checkpoint}")
    
    if args.mamba_checkpoint:
        if not MAMBA_AVAILABLE:
            print("Warning: Mamba checkpoint provided but mamba-ssm not installed. Skipping.")
        else:
            checkpoint_paths.append(args.mamba_checkpoint)
            model_classes.append(MambaDecoder)
            mamba_config = base_config.copy()
            mamba_config['d_state'] = 16  # Mamba-specific
            mamba_config['d_conv'] = 4
            mamba_config['expand'] = 2
            model_configs.append(mamba_config)
            print(f"Adding Mamba: {args.mamba_checkpoint}")
    
    if len(checkpoint_paths) == 0:
        print("ERROR: No checkpoints provided!")
        print("Use --gru-checkpoint, --conformer-checkpoint, or --mamba-checkpoint")
        return
    
    if len(checkpoint_paths) == 1:
        print("\nWarning: Only one model provided. This is not an ensemble.")
        print("Results will be for single model evaluation.")
    
    # Parse weights if provided
    weights = None
    if args.weights:
        weights = [float(w) for w in args.weights.split(',')]
        assert len(weights) == len(checkpoint_paths), \
            f"Number of weights ({len(weights)}) must match number of models ({len(checkpoint_paths)})"
        print(f"Using provided weights: {weights}")
    
    # Create ensemble
    print("\n" + "="*60)
    print("Creating ensemble...")
    print("="*60)
    ensemble = create_ensemble_from_checkpoints(
        checkpoint_paths, model_classes, model_configs,
        weights=weights, fusion_method='weighted'
    )
    
    # Optimize weights if requested
    if args.optimize_weights and len(checkpoint_paths) > 1:
        print("\n" + "="*60)
        print("Optimizing ensemble weights...")
        print("="*60)
        models = ensemble.models  # Get loaded models
        optimal_weights = optimize_ensemble_weights(models, val_dl, device, n_iterations=50)
        
        # Recreate ensemble with optimal weights
        ensemble = create_ensemble_from_checkpoints(
            checkpoint_paths, model_classes, model_configs,
            weights=optimal_weights, fusion_method='weighted'
        )
    
    # Evaluate ensemble
    print("\n" + "="*60)
    print("Evaluating ensemble on validation set...")
    print("="*60)
    results = evaluate_ensemble(ensemble, val_dl, device)
    
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Ensemble PER: {results['PER']*100:.2f}%")
    print(f"Number of models: {len(checkpoint_paths)}")
    if ensemble.weights:
        print(f"Model weights: {[f'{w:.3f}' for w in ensemble.weights]}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

