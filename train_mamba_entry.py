#!/usr/bin/env python3
"""
Entry point for Mamba-SSM training.
Adapted from train_conformer.py for Mamba model training.
"""
import sys
import os
import argparse
import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.training.train_mamba import train_mamba


def main():
    parser = argparse.ArgumentParser(description='Train Mamba-SSM model for brain2text')
    parser.add_argument('--config', type=str, default='configs/mamba_config.yaml',
                        help='Path to configuration file')
    parser.add_argument('--data-dir', type=str, default=None,
                        help='Override data directory from config')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Override output directory from config')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override batch size from config')
    parser.add_argument('--max-batches', type=int, default=None,
                        help='Override max batches from config')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU number to use')
    parser.add_argument('--resume-from', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override config with command line arguments
    if args.data_dir:
        config['dataset']['dataset_dir'] = args.data_dir
    if args.output_dir:
        config['output_dir'] = args.output_dir
    if args.batch_size:
        config['dataset']['batch_size'] = args.batch_size
    if args.max_batches:
        config['num_training_batches'] = args.max_batches
    
    # Set GPU
    config['gpu_number'] = str(args.gpu)
    
    # Print training configuration
    print("=" * 80)
    print("MAMBA-SSM TRAINING")
    print("=" * 80)
    print(f"Config: {args.config}")
    print(f"Data directory: {config['dataset']['dataset_dir']}")
    print(f"Output directory: {config['output_dir']}")
    print(f"Batch size: {config['dataset']['batch_size']}")
    print(f"Max batches: {config['num_training_batches']}")
    print(f"GPU: {args.gpu}")
    print("=" * 80)
    print("Starting Mamba-SSM training...")
    print("Expected improvement: 20-25% PER reduction over GRU baseline")
    print("Target: 30% → 20-22% PER")
    print("=" * 80)
    
    # Check if running in Docker
    if os.path.exists('/.dockerenv'):
        print("Running in Docker container - Mamba SSM available")
    else:
        print("Running locally - ensure Mamba SSM is installed")
    
    # Start training
    train_mamba(args.config, args.max_batches, args.resume_from)


if __name__ == "__main__":
    main()


