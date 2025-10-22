#!/usr/bin/env python3
"""
Quick ensemble test script to validate ensemble functionality.
Tests ensemble with available checkpoints on small validation subset.
"""
import sys
import os
import torch
import yaml
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.phoneme_dataset import PhonemeDataset, collate_phoneme_batch, get_session_mapping
from src.rnn_model import GRUDecoder
from src.model import ConformerCTCDecoder
from src.mamba_model import MambaDecoder, MAMBA_AVAILABLE
from src.ensemble import create_ensemble_from_checkpoints, evaluate_ensemble


def test_single_model(model, model_name, dataloader, device='cuda'):
    """Test a single model and return PER."""
    from src.train_repro import greedy_ctc_decode, compute_per
    
    all_pers = []
    
    model.eval()
    with torch.no_grad():
        for i, (x, y, x_lens, y_lens, day_idxs, _, _) in enumerate(dataloader):
            if i >= 10:  # Limit to 10 batches for quick test
                break
                
            x = x.to(device)
            x_lens = x_lens.to(device)
            day_idxs = day_idxs.to(device)
            
            # Get predictions
            try:
                # Try Conformer interface (returns logits, lens)
                logits, _ = model(x, day_idxs, x_lens)
            except (TypeError, ValueError):
                # Fall back to GRU/Mamba interface (returns only logits)
                logits = model(x, day_idxs)
            
            # Decode
            decoded = greedy_ctc_decode(logits)
            
            # Compute PER
            per = compute_per(decoded, y, y_lens)
            all_pers.append(per)
    
    avg_per = sum(all_pers) / len(all_pers) if all_pers else float('inf')
    return avg_per


def main():
    parser = argparse.ArgumentParser(description='Quick ensemble test')
    parser.add_argument('--config', type=str, default='configs/ensemble_config.yaml',
                        help='Ensemble config file')
    parser.add_argument('--max-batches', type=int, default=10,
                        help='Maximum batches to test (default: 10)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    args = parser.parse_args()
    
    print("=" * 80)
    print("QUICK ENSEMBLE TEST")
    print("=" * 80)
    print(f"Config: {args.config}")
    print(f"Max batches: {args.max_batches}")
    print(f"Device: {args.device}")
    print("=" * 80)
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load validation data
    session_to_day, sessions = get_session_mapping('configs/rnn_official_exact.yaml')
    dataset_cfg = config['dataset']
    
    val_ds = PhonemeDataset(
        dataset_cfg['dataset_dir'], 'val', session_to_day, augment=False
    )
    val_dl = torch.utils.data.DataLoader(
        val_ds, batch_size=dataset_cfg['batch_size'], shuffle=False,
        num_workers=0, collate_fn=collate_phoneme_batch
    )
    print(f"Validation dataset loaded: {len(val_ds)} samples")
    
    # Test individual models
    print("\nTesting individual models...")
    results = {}
    
    # Test GRU
    gru_checkpoint = config['ensemble']['checkpoints']['gru']
    if os.path.exists(gru_checkpoint):
        print(f"Testing GRU: {gru_checkpoint}")
        try:
            gru_model = GRUDecoder(**config['ensemble']['model_configs']['gru']).to(device)
            checkpoint = torch.load(gru_checkpoint, map_location=device)
            gru_model.load_state_dict(checkpoint['model_state_dict'])
            results['GRU'] = test_single_model(gru_model, 'GRU', val_dl, device)
            print(f"  GRU PER: {results['GRU']*100:.2f}%")
        except Exception as e:
            print(f"  GRU failed: {e}")
            results['GRU'] = float('inf')
    else:
        print(f"GRU checkpoint not found: {gru_checkpoint}")
        results['GRU'] = float('inf')
    
    # Test Conformer
    conformer_checkpoint = config['ensemble']['checkpoints']['conformer']
    if os.path.exists(conformer_checkpoint):
        print(f"Testing Conformer: {conformer_checkpoint}")
        try:
            conformer_model = ConformerCTCDecoder(**config['ensemble']['model_configs']['conformer']).to(device)
            checkpoint = torch.load(conformer_checkpoint, map_location=device)
            conformer_model.load_state_dict(checkpoint['model_state_dict'])
            results['Conformer'] = test_single_model(conformer_model, 'Conformer', val_dl, device)
            print(f"  Conformer PER: {results['Conformer']*100:.2f}%")
        except Exception as e:
            print(f"  Conformer failed: {e}")
            results['Conformer'] = float('inf')
    else:
        print(f"Conformer checkpoint not found: {conformer_checkpoint}")
        results['Conformer'] = float('inf')
    
    # Test Mamba
    mamba_checkpoint = config['ensemble']['checkpoints']['mamba']
    if os.path.exists(mamba_checkpoint):
        if not MAMBA_AVAILABLE:
            print("Mamba checkpoint found but mamba-ssm not available")
            results['Mamba'] = float('inf')
        else:
            print(f"Testing Mamba: {mamba_checkpoint}")
            try:
                mamba_model = MambaDecoder(**config['ensemble']['model_configs']['mamba']).to(device)
                checkpoint = torch.load(mamba_checkpoint, map_location=device)
                mamba_model.load_state_dict(checkpoint['model_state_dict'])
                results['Mamba'] = test_single_model(mamba_model, 'Mamba', val_dl, device)
                print(f"  Mamba PER: {results['Mamba']*100:.2f}%")
            except Exception as e:
                print(f"  Mamba failed: {e}")
                results['Mamba'] = float('inf')
    else:
        print(f"Mamba checkpoint not found: {mamba_checkpoint}")
        results['Mamba'] = float('inf')
    
    # Test ensemble if we have at least 2 models
    available_models = [name for name, per in results.items() if per != float('inf')]
    
    if len(available_models) >= 2:
        print(f"\nTesting ensemble with {len(available_models)} models: {', '.join(available_models)}")
        
        # Create ensemble
        checkpoint_paths = []
        model_classes = []
        model_configs = []
        
        if 'GRU' in available_models:
            checkpoint_paths.append(gru_checkpoint)
            model_classes.append(GRUDecoder)
            model_configs.append(config['ensemble']['model_configs']['gru'])
        
        if 'Conformer' in available_models:
            checkpoint_paths.append(conformer_checkpoint)
            model_classes.append(ConformerCTCDecoder)
            model_configs.append(config['ensemble']['model_configs']['conformer'])
        
        if 'Mamba' in available_models and MAMBA_AVAILABLE:
            checkpoint_paths.append(mamba_checkpoint)
            model_classes.append(MambaDecoder)
            model_configs.append(config['ensemble']['model_configs']['mamba'])
        
        try:
            ensemble = create_ensemble_from_checkpoints(
                checkpoint_paths, model_classes, model_configs,
                weights=None, fusion_method='average'
            )
            
            # Test ensemble
            ensemble_per = test_single_model(ensemble, 'Ensemble', val_dl, device)
            results['Ensemble'] = ensemble_per
            print(f"  Ensemble PER: {ensemble_per*100:.2f}%")
            
        except Exception as e:
            print(f"  Ensemble failed: {e}")
            results['Ensemble'] = float('inf')
    else:
        print(f"\nNot enough models available for ensemble (need 2+, have {len(available_models)})")
        results['Ensemble'] = float('inf')
    
    # Print summary
    print(f"\n{'='*80}")
    print("QUICK TEST RESULTS")
    print(f"{'='*80}")
    
    for model_name, per in results.items():
        if per == float('inf'):
            print(f"{model_name:12} FAILED")
        else:
            print(f"{model_name:12} {per*100:.2f}% PER")
    
    # Find best model
    valid_results = {name: per for name, per in results.items() if per != float('inf')}
    if valid_results:
        best_model = min(valid_results, key=valid_results.get)
        best_per = valid_results[best_model]
        print(f"\nBest model: {best_model} ({best_per*100:.2f}% PER)")
        
        if 'Ensemble' in valid_results:
            ensemble_per = valid_results['Ensemble']
            improvement = (best_per - ensemble_per) / best_per * 100
            print(f"Ensemble improvement: {improvement:.1f}%")
    
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
