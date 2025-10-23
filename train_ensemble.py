#!/usr/bin/env python3
"""
Ensemble training orchestrator for brain2text models.
Trains GRU, Conformer, and Mamba models sequentially or in parallel.
"""
import sys
import os
import argparse
import subprocess
import time
import yaml
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_training_command(cmd, model_name, config_path):
    """Run a training command and handle errors."""
    print(f"\n{'='*60}")
    print(f"Training {model_name.upper()}")
    print(f"Config: {config_path}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        end_time = time.time()
        duration = end_time - start_time
        print(f"\n{model_name.upper()} training completed in {duration/3600:.2f} hours")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: {model_name.upper()} training failed with exit code {e.returncode}")
        return False
    except KeyboardInterrupt:
        print(f"\n{model_name.upper()} training interrupted by user")
        return False


def train_gru(config_path, gpu=0):
    """Train GRU model."""
    cmd = [
        'python', 'src/training/train_repro.py',
        '--config', config_path,
        '--gpu', str(gpu)
    ]
    return run_training_command(cmd, 'GRU', config_path)


def train_conformer(config_path, gpu=0):
    """Train Conformer model."""
    cmd = [
        'python', 'train_conformer.py',
        '--config', config_path,
        '--gpu', str(gpu)
    ]
    return run_training_command(cmd, 'Conformer', config_path)


def train_mamba(config_path, gpu=0, use_docker=True):
    """Train Mamba model (requires Docker)."""
    if use_docker:
        cmd = [
            'docker', 'exec', '-it', 'brain2text-mamba',
            'python', 'train_mamba_entry.py',
            '--config', config_path,
            '--gpu', str(gpu)
        ]
    else:
        cmd = [
            'python', 'train_mamba_entry.py',
            '--config', config_path,
            '--gpu', str(gpu)
        ]
    return run_training_command(cmd, 'Mamba', config_path)


def check_docker_available():
    """Check if Docker is available and container is running."""
    try:
        result = subprocess.run(['docker', 'ps'], capture_output=True, text=True)
        return 'brain2text-mamba' in result.stdout
    except FileNotFoundError:
        return False


def create_ensemble_summary(results):
    """Create a summary of ensemble training results."""
    print(f"\n{'='*80}")
    print("ENSEMBLE TRAINING SUMMARY")
    print(f"{'='*80}")
    
    for model_name, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"{model_name:12} {status}")
    
    successful_models = [name for name, success in results.items() if success]
    
    if len(successful_models) >= 2:
        print(f"\nEnsemble ready with {len(successful_models)} models: {', '.join(successful_models)}")
        print("Next steps:")
        print("1. Run ensemble evaluation: python src/ensemble/eval_ensemble.py")
        print("2. Optimize ensemble weights")
        print("3. Test ensemble performance on validation set")
    else:
        print(f"\nWarning: Only {len(successful_models)} models trained successfully")
        print("Need at least 2 models for ensemble")


def main():
    parser = argparse.ArgumentParser(description='Train ensemble of brain2text models')
    parser.add_argument('--models', nargs='+', 
                        choices=['gru', 'conformer', 'mamba'],
                        default=['gru', 'conformer', 'mamba'],
                        help='Models to train (default: all)')
    parser.add_argument('--gru-config', type=str, default='configs/rnn_official_exact.yaml',
                        help='GRU config file')
    parser.add_argument('--conformer-config', type=str, default='configs/conformer_config.yaml',
                        help='Conformer config file')
    parser.add_argument('--mamba-config', type=str, default='configs/mamba_config.yaml',
                        help='Mamba config file')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU number to use')
    parser.add_argument('--no-docker', action='store_true',
                        help='Disable Docker for Mamba training (not recommended)')
    parser.add_argument('--parallel', action='store_true',
                        help='Train models in parallel (experimental)')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("BRAIN2TEXT ENSEMBLE TRAINING")
    print("=" * 80)
    print(f"Models to train: {', '.join(args.models)}")
    print(f"GPU: {args.gpu}")
    print(f"Docker for Mamba: {not args.no_docker}")
    print(f"Parallel training: {args.parallel}")
    print("=" * 80)
    
    # Check Docker availability for Mamba
    if 'mamba' in args.models and not args.no_docker:
        if not check_docker_available():
            print("ERROR: Docker container 'brain2text-mamba' not found!")
            print("Please start the container with: docker-compose up -d")
            return
        print("✓ Docker container 'brain2text-mamba' is running")
    
    # Training results
    results = {}
    
    # Train models sequentially (parallel training is complex)
    if 'gru' in args.models:
        print("\nStarting GRU training...")
        results['GRU'] = train_gru(args.gru_config, args.gpu)
    
    if 'conformer' in args.models:
        print("\nStarting Conformer training...")
        results['Conformer'] = train_conformer(args.conformer_config, args.gpu)
    
    if 'mamba' in args.models:
        print("\nStarting Mamba training...")
        use_docker = not args.no_docker
        results['Mamba'] = train_mamba(args.mamba_config, args.gpu, use_docker)
    
    # Create summary
    create_ensemble_summary(results)


if __name__ == "__main__":
    main()


