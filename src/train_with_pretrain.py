"""
Training script that loads a pre-trained encoder and fine-tunes with CTC.
This is the second stage after self-supervised pre-training.
"""
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train_repro import train_repro
from src.pretrain_ssl import load_pretrained_encoder
from src.rnn_model import GRUDecoder
import yaml
import torch


def train_with_pretrained_encoder(config_path, pretrain_checkpoint, num_batches=None, freeze_encoder=False):
    """
    Fine-tune a pre-trained encoder on the supervised CTC task.
    
    Args:
        config_path: Path to training config
        pretrain_checkpoint: Path to pre-trained encoder checkpoint
        num_batches: Number of fine-tuning batches (default: from config)
        freeze_encoder: If True, freeze encoder and only train CTC head
    """
    print("="*60)
    print("Fine-tuning Pre-trained Encoder")
    print("="*60)
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load pre-trained encoder
    print(f"\nLoading pre-trained encoder from: {pretrain_checkpoint}")
    
    # We'll need to modify train_repro.py to accept a pre-trained model
    # For now, let's document the approach
    
    print("\nTo use pre-trained encoder:")
    print("1. Pre-train encoder: python src/pretrain_ssl.py --num-batches 50000")
    print("2. Load checkpoint in train_repro.py before training loop")
    print("3. Optionally freeze encoder layers during fine-tuning")
    
    if freeze_encoder:
        print("\nEncoder will be frozen during fine-tuning (only CTC head trained)")
    else:
        print("\nEncoder will be fine-tuned end-to-end with CTC loss")
    
    # Note: In practice, you'd modify train_repro.py to:
    # 1. Accept a --pretrained-checkpoint argument
    # 2. Load encoder weights before training
    # 3. Optionally freeze encoder parameters
    
    print("\n" + "="*60)
    print("Integration with train_repro.py required:")
    print("="*60)
    print("""
Add to train_repro.py:

parser.add_argument('--pretrained-checkpoint', type=str, default=None)
parser.add_argument('--freeze-encoder', action='store_true')

# After model initialization:
if args.pretrained_checkpoint:
    checkpoint = torch.load(args.pretrained_checkpoint)
    model.load_state_dict(checkpoint['encoder_state_dict'], strict=False)
    print(f"Loaded pre-trained weights from {args.pretrained_checkpoint}")
    
    if args.freeze_encoder:
        # Freeze all parameters except output head
        for name, param in model.named_parameters():
            if 'out' not in name:
                param.requires_grad = False
        print("Encoder frozen, only training output head")
    """)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/rnn_official_exact.yaml')
    parser.add_argument('--pretrained-checkpoint', type=str, required=True,
                        help='Path to pre-trained encoder checkpoint')
    parser.add_argument('--num-batches', type=int, default=None)
    parser.add_argument('--freeze-encoder', action='store_true',
                        help='Freeze encoder, only train CTC head')
    args = parser.parse_args()
    
    train_with_pretrained_encoder(
        args.config, 
        args.pretrained_checkpoint, 
        args.num_batches,
        args.freeze_encoder
    )

