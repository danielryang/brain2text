"""
Self-supervised pre-training script for neural encoders.
Pre-trains on all available neural data (train+val+test) without labels.
"""
import sys
import os
import random
import numpy as np
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.phoneme_dataset import PhonemeDataset, get_session_mapping
from src.rnn_model import GRUDecoder
from src.ssl_pretraining import create_ssl_tasks, ssl_pretrain_step


def set_seed(s=42):
    """Set all random seeds for reproducibility."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def collate_ssl_batch(batch):
    """
    Collate function for SSL (no labels needed).
    Just returns neural features, day indices, and lengths.
    """
    xs, _, day_idxs, _, _ = zip(*batch)
    
    # Pad sequences
    T_max = max(x.shape[0] for x in xs)
    B = len(batch)
    D = xs[0].shape[1]
    
    x_pad = torch.zeros(B, T_max, D, dtype=torch.float32)
    x_lens = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)
    
    for i, x in enumerate(xs):
        x_pad[i, :x.shape[0]] = x
    
    day_idxs = torch.tensor(day_idxs, dtype=torch.long)
    
    return x_pad, day_idxs, x_lens


def pretrain_ssl(config_path, num_batches=50000, task_weights=None):
    """
    Self-supervised pre-training on all neural data.
    
    Args:
        config_path: Path to config file
        num_batches: Number of pre-training batches
        task_weights: Dict of task_name -> weight (default: equal weights)
    """
    print("="*60)
    print("Self-Supervised Pre-training for Neural Encoder")
    print("="*60)
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    set_seed(config.get('seed', 10))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load ALL data (train + val) for pre-training
    session_to_day, sessions = get_session_mapping(config_path)
    dataset_cfg = config['dataset']
    model_cfg = config['model']
    
    # Combine train and val for unsupervised pre-training
    train_ds = PhonemeDataset(
        dataset_cfg['dataset_dir'].replace('../', ''), 'train', session_to_day, augment=False
    )
    val_ds = PhonemeDataset(
        dataset_cfg['dataset_dir'].replace('../', ''), 'val', session_to_day, augment=False
    )
    
    # Combine datasets
    from torch.utils.data import ConcatDataset
    combined_ds = ConcatDataset([train_ds, val_ds])
    
    print(f"Pre-training on {len(combined_ds)} trials (train + val)")
    
    pretrain_dl = DataLoader(
        combined_ds, batch_size=dataset_cfg['batch_size'], shuffle=True,
        num_workers=dataset_cfg.get('num_dataloader_workers', 4),
        collate_fn=collate_ssl_batch, pin_memory=True
    )
    
    # Initialize encoder (just the encoder part, no CTC head)
    encoder = GRUDecoder(
        neural_dim=model_cfg['n_input_features'],
        n_units=model_cfg['n_units'],
        n_days=len(sessions),
        n_classes=1,  # Dummy, not used for pre-training
        rnn_dropout=model_cfg['rnn_dropout'],
        input_dropout=model_cfg['input_network']['input_layer_dropout'],
        n_layers=model_cfg['n_layers'],
        patch_size=model_cfg['patch_size'],
        patch_stride=model_cfg['patch_stride'],
    ).to(device)
    
    print(f"Encoder created with {sum(p.numel() for p in encoder.parameters())/1e6:.2f}M params")
    
    # Create SSL tasks
    ssl_tasks = create_ssl_tasks(
        encoder, 
        neural_dim=model_cfg['n_input_features'],
        hidden_dim=model_cfg['n_units']
    )
    
    # Move tasks to device
    for task_name, task in ssl_tasks.items():
        ssl_tasks[task_name] = task.to(device)
    
    # Task weights (default: equal)
    if task_weights is None:
        task_weights = {
            'masked': 1.0,
            'temporal': 0.5,
            'contrastive': 0.3
        }
    
    print(f"SSL tasks: {list(ssl_tasks.keys())}")
    print(f"Task weights: {task_weights}")
    
    # Optimizer for all SSL task parameters
    all_params = []
    for task in ssl_tasks.values():
        all_params.extend(list(task.parameters()))
    
    optimizer = torch.optim.AdamW(
        all_params, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_batches, eta_min=1e-6
    )
    
    # Training loop
    step = 0
    pbar = tqdm(total=num_batches, desc="SSL Pre-training")
    train_iter = iter(pretrain_dl)
    
    loss_history = {task_name: [] for task_name in ssl_tasks.keys()}
    
    while step < num_batches:
        try:
            x, day_idx, x_lens = next(train_iter)
        except StopIteration:
            train_iter = iter(pretrain_dl)
            x, day_idx, x_lens = next(train_iter)
        
        x = x.to(device)
        day_idx = day_idx.to(device)
        
        # Compute loss for each SSL task
        total_loss = 0
        task_losses = {}
        
        for task_name, task in ssl_tasks.items():
            task.train()
            loss = ssl_pretrain_step(task, task, x, day_idx, task_type=task_name)
            weighted_loss = loss * task_weights.get(task_name, 1.0)
            total_loss += weighted_loss
            task_losses[task_name] = loss.item()
            loss_history[task_name].append(loss.item())
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        optimizer.step()
        scheduler.step()
        
        # Logging
        postfix = {
            'total': f"{total_loss.item():.3f}",
            'lr': f"{scheduler.get_last_lr()[0]:.2e}"
        }
        for task_name, loss_val in task_losses.items():
            postfix[task_name] = f"{loss_val:.3f}"
        
        pbar.set_postfix(postfix)
        pbar.update(1)
        step += 1
        
        # Save checkpoint every 10k steps
        if step % 10000 == 0:
            os.makedirs('trained_models/ssl_pretrain', exist_ok=True)
            torch.save({
                'step': step,
                'encoder_state_dict': encoder.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss_history': loss_history,
                'config': config
            }, f'trained_models/ssl_pretrain/checkpoint_{step}.pt')
            print(f"\nCheckpoint saved at step {step}")
    
    pbar.close()
    
    # Save final pre-trained encoder
    os.makedirs('trained_models/ssl_pretrain', exist_ok=True)
    torch.save({
        'encoder_state_dict': encoder.state_dict(),
        'config': config,
        'loss_history': loss_history,
        'num_batches': num_batches
    }, 'trained_models/ssl_pretrain/pretrained_encoder.pt')
    
    print("="*60)
    print("Pre-training complete!")
    print(f"Encoder saved to: trained_models/ssl_pretrain/pretrained_encoder.pt")
    print("="*60)
    
    # Print final losses
    print("\nFinal average losses (last 1000 batches):")
    for task_name, losses in loss_history.items():
        avg_loss = np.mean(losses[-1000:]) if len(losses) >= 1000 else np.mean(losses)
        print(f"  {task_name}: {avg_loss:.4f}")


def load_pretrained_encoder(checkpoint_path, encoder_class, encoder_config, device='cuda'):
    """
    Load pre-trained encoder for fine-tuning.
    
    Args:
        checkpoint_path: Path to pre-trained checkpoint
        encoder_class: Encoder class (e.g., GRUDecoder)
        encoder_config: Config dict for encoder initialization
        device: Device to load on
    
    Returns:
        encoder: Pre-trained encoder model
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Initialize encoder
    encoder = encoder_class(**encoder_config).to(device)
    
    # Load pre-trained weights
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    
    print(f"Loaded pre-trained encoder from {checkpoint_path}")
    if 'num_batches' in checkpoint:
        print(f"  Pre-trained for {checkpoint['num_batches']} batches")
    
    return encoder


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Self-supervised pre-training')
    parser.add_argument('--config', type=str, default='configs/rnn_official_exact.yaml')
    parser.add_argument('--num-batches', type=int, default=50000,
                        help='Number of pre-training batches')
    parser.add_argument('--masked-weight', type=float, default=1.0)
    parser.add_argument('--temporal-weight', type=float, default=0.5)
    parser.add_argument('--contrastive-weight', type=float, default=0.3)
    args = parser.parse_args()
    
    task_weights = {
        'masked': args.masked_weight,
        'temporal': args.temporal_weight,
        'contrastive': args.contrastive_weight
    }
    
    pretrain_ssl(args.config, args.num_batches, task_weights)

