#!/usr/bin/env python3
"""
Conformer Baseline Training Script
Trains the Conformer-CTC model for brain-to-text decoding.
Expected improvement: 20-30% PER reduction over GRU baseline.
"""

import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    parser = argparse.ArgumentParser(description='Train Conformer baseline for brain-to-text')
    parser.add_argument('--config', type=str, default='configs/conformer_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data_dir', type=str, default='../brain-to-text/data/brain-to-text-25/t15_copyTask_neuralData/hdf5_data_final',
                       help='Path to dataset directory')
    parser.add_argument('--output_dir', type=str, default='trained_models/conformer_baseline',
                       help='Output directory for trained model')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size (adjust based on GPU memory)')
    parser.add_argument('--max_batches', type=int, default=120000,
                       help='Maximum number of training batches')
    parser.add_argument('--gpu', type=str, default='0',
                       help='GPU device to use')
    parser.add_argument('--resume-from', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("CONFORMER BASELINE TRAINING")
    print("=" * 80)
    print(f"Config: {args.config}")
    print(f"Data directory: {args.data_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Batch size: {args.batch_size}")
    print(f"Max batches: {args.max_batches}")
    print(f"GPU: {args.gpu}")
    print("=" * 80)
    
    # Set environment variables
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    
    # Import and run training
    from src.training.train_repro import train_repro
    
    print("Starting Conformer training...")
    print("Expected improvement: 20-30% PER reduction over GRU baseline")
    print("Target: 30% → 21-24% PER")
    print()
    
    # Run training with the Conformer config
    train_repro(args.config, args.max_batches, args.resume_from)

if __name__ == "__main__":
    main()

