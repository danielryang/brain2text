"""
Training script for Mamba-based decoder.
Adapted from train_repro.py to use MambaDecoder instead of GRUDecoder.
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
import math

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.phoneme_dataset import PhonemeDataset, collate_phoneme_batch, get_session_mapping
from src.models.mamba_model import MambaDecoder, MAMBA_AVAILABLE
from src.data.data_augmentations import gauss_smooth
from src.utils.import_utils import get_import_error_message


def set_seed(s=42):
    """Set all random seeds for reproducibility."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def greedy_ctc_decode(logits, blank_id=0):
    """Simple greedy CTC decode."""
    preds = torch.argmax(logits, dim=-1)
    decoded_seqs = []
    for pred in preds:
        unique_seq = torch.unique_consecutive(pred)
        decoded_seq = unique_seq[unique_seq != blank_id]
        decoded_seqs.append(decoded_seq.cpu().numpy())
    return decoded_seqs


def compute_per(decoded, targets, target_lens):
    """Compute Phoneme Error Rate."""
    total_errors = 0
    total_phonemes = 0
    for d, t, tl in zip(decoded, targets, target_lens):
        ref = t[:tl].cpu().numpy()
        n, m = len(ref), len(d)
        if n == 0: continue
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1): dp[i][0] = i
        for j in range(m + 1): dp[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if ref[i - 1] == d[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
        total_errors += dp[n][m]
        total_phonemes += n
    return total_errors / max(total_phonemes, 1)


def apply_augmentations_on_gpu(features, x_lens, config, device):
    """Apply augmentations on GPU."""
    # Original augmentations
    if config['white_noise_std'] > 0:
        features += torch.randn_like(features, device=device) * config['white_noise_std']
    
    if config['constant_offset_std'] > 0:
        offset = torch.randn(features.size(0), 1, features.size(2), device=device) * config['constant_offset_std']
        features += offset

    if config['random_cut'] > 0:
        cut = np.random.randint(0, config['random_cut'] + 1)
        if cut > 0:
            features = features[:, cut:, :]
            x_lens = x_lens - cut
            
    if config['smooth_data']:
        features = gauss_smooth(
            inputs=features,
            device=device,
            smooth_kernel_std=config['smooth_kernel_std'],
            smooth_kernel_size=config['smooth_kernel_size']
        )
    
    # Note: Advanced augmentations removed for compatibility
    # Can be re-added when advanced augmentation features are available
    
    return features, x_lens


def create_cosine_lr_scheduler(optimizer, config, num_batches=None):
    """Creates cosine learning rate scheduler."""
    lr_max = config['lr_max']
    lr_min = config['lr_min']
    lr_decay_steps = config['num_training_batches'] if num_batches is None else num_batches
    warmup_steps = config['lr_warmup_steps']
    min_lr_ratio = lr_min / lr_max

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        if current_step < lr_decay_steps:
            progress = float(current_step - warmup_steps) / float(max(1, lr_decay_steps - warmup_steps))
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return max(min_lr_ratio, min_lr_ratio + (1 - min_lr_ratio) * cosine_decay)
        return min_lr_ratio

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_mamba(config_path, num_batches=None, resume_from_checkpoint=None):
    print("--- Training Mamba-SSM Decoder for Brain2Text ---")
    
    if not MAMBA_AVAILABLE:
        print("ERROR: mamba-ssm not installed!")
        print(get_import_error_message('mamba_ssm', 'Mamba training'))
        return
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    set_seed(config.get('seed', 10))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Data loading
    session_to_day, sessions = get_session_mapping(config_path)
    dataset_cfg = config['dataset']
    
    train_ds = PhonemeDataset(
        dataset_cfg['dataset_dir'].replace('../', ''), 'train', session_to_day, augment=False
    )
    val_ds = PhonemeDataset(
        dataset_cfg['dataset_dir'].replace('../', ''), 'val', session_to_day, augment=False
    )
    
    train_dl = DataLoader(
        train_ds, batch_size=dataset_cfg['batch_size'], shuffle=True,
        num_workers=0,  # Disable multiprocessing to avoid shared memory issues
        collate_fn=collate_phoneme_batch, pin_memory=True
    )
    val_dl = DataLoader(
        val_ds, batch_size=dataset_cfg['batch_size'], shuffle=False,
        num_workers=0, collate_fn=collate_phoneme_batch
    )
    print(f"Train batches: {len(train_dl)}, Val batches: {len(val_dl)}")
    
    # Model initialization
    model_cfg = config['model']
    model = MambaDecoder(
        neural_dim=model_cfg['n_input_features'],
        n_units=model_cfg['n_units'],
        n_days=len(sessions),
        n_classes=dataset_cfg['n_classes'],
        rnn_dropout=model_cfg['rnn_dropout'],
        input_dropout=model_cfg['input_network']['input_layer_dropout'],
        n_layers=model_cfg['n_layers'],  # Use as n_layers for Mamba
        patch_size=model_cfg['patch_size'],
        patch_stride=model_cfg['patch_stride'],
        d_state=16,  # Mamba-specific
        d_conv=4,    # Mamba-specific
        expand=2     # Mamba-specific
    ).to(device)
    print(f"Mamba model created with {sum(p.numel() for p in model.parameters())/1e6:.2f}M params.")
    
    # Optimizer & Scheduler
    bias_params = [p for name, p in model.named_parameters() if 'bias' in name and 'day_' not in name]
    day_params = [p for name, p in model.named_parameters() if 'day_' in name]
    other_params = [p for name, p in model.named_parameters() if 'bias' not in name and 'day_' not in name]
    
    param_groups = [
        {'params': bias_params, 'weight_decay': 0},
        {'params': day_params, 'lr': config['lr_max_day'], 'weight_decay': config['weight_decay_day']},
        {'params': other_params}
    ]
    
    optimizer = torch.optim.AdamW(
        param_groups, lr=config['lr_max'], betas=(config['beta0'], config['beta1']),
        eps=config['epsilon'], weight_decay=config['weight_decay'], 
        fused=config.get('use_fused_adamw', True)
    )
    scheduler = create_cosine_lr_scheduler(optimizer, config, num_batches)
    
    # Load checkpoint if specified
    step = 0
    if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        print(f"Loading checkpoint from {resume_from_checkpoint}")
        checkpoint = torch.load(resume_from_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        step = checkpoint['step']
        print(f"Resumed from step {step}")
    
    # Loss function
    ctc_loss = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=False)
    
    # Training loop
    total_batches = config['num_training_batches'] if num_batches is None else num_batches
    pbar = tqdm(total=total_batches, desc="Training Mamba")
    train_iter = iter(train_dl)
    
    while step < total_batches:
        try:
            x, y, x_lens, y_lens, day_idxs, _, _ = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dl)
            x, y, x_lens, y_lens, day_idxs, _, _ = next(train_iter)
        
        model.train()
        
        # Move to device
        x = x.to(device)
        y = y.to(device)
        x_lens = x_lens.to(device)
        y_lens = y_lens.to(device)
        day_idxs = day_idxs.to(device)
        
        # Flatten targets for CTC
        targets_flat = []
        for i in range(y.size(0)):
            targets_flat.extend(y[i, :y_lens[i]].tolist())
        targets_flat = torch.tensor(targets_flat, dtype=torch.long, device=device)
        
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=config['use_amp']):
            # Apply augmentations
            x, x_lens_aug = apply_augmentations_on_gpu(x, x_lens, dataset_cfg['data_transforms'], device)
            
            # Forward pass
            logits = model(x, day_idxs)
            
            # Calculate output lengths after patching
            out_lens = ((x_lens_aug - model.patch_size) // model.patch_stride + 1).clamp(min=1)
            
            # Check for invalid CTC lengths
            if torch.any(y_lens > out_lens):
                print(f"Warning: Skipping batch {step} due to invalid length.")
                step += 1
                pbar.update(1)
                continue
            
            log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
            loss = ctc_loss(log_probs, targets_flat, out_lens, y_lens)
        
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"Warning: NaN/Inf loss at step {step}. Skipping.")
            optimizer.zero_grad(set_to_none=True)
            step += 1
            pbar.update(1)
            continue
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_norm_clip_value'])
        
        if not torch.isfinite(grad_norm):
            print(f"Warning: Non-finite grad norm at step {step}. Skipping.")
            optimizer.zero_grad(set_to_none=True)
            step += 1
            pbar.update(1)
            continue
        
        optimizer.step()
        scheduler.step()
        
        pbar.set_postfix({'loss': f"{loss.item():.3f}", 'grad': f"{grad_norm.item():.2f}", 'lr': f"{scheduler.get_last_lr()[0]:.6f}"})
        pbar.update(1)
        step += 1
        
        # Validation and checkpointing
        if step % config['batches_per_val_step'] == 0:
            model.eval()
            val_pers = []
            with torch.no_grad():
                for vx, vy, vx_lens, vy_lens, vday_idxs, _, _ in tqdm(val_dl, desc="Validating", leave=False):
                    vx = vx.to(device)
                    v_logits = model(vx, vday_idxs.to(device))
                    decoded = greedy_ctc_decode(v_logits)
                    per = compute_per(decoded, vy, vy_lens)
                    val_pers.append(per)
            avg_per = np.mean(val_pers)
            print(f"\n--- Validation at Step {step}: Avg PER = {avg_per*100:.2f}% ---")
            pbar.set_postfix({'loss': f"{loss.item():.3f}", 'val_per': f"{avg_per:.3f}"})
            
            # Save checkpoint every 1000 batches
            if step % 1000 == 0:
                os.makedirs('trained_models/mamba', exist_ok=True)
                checkpoint = {
                    'step': step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'config': config,
                    'loss': loss.item(),
                    'val_per': avg_per
                }
                torch.save(checkpoint, f'trained_models/mamba/checkpoint_step_{step}.pt')
                print(f"Checkpoint saved at step {step}")
    
    pbar.close()
    print("--- Mamba Training Finished ---")
    
    # Save model
    os.makedirs('trained_models/mamba', exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config
    }, 'trained_models/mamba/mamba_decoder.pt')
    print("Model saved to trained_models/mamba/mamba_decoder.pt")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/rnn_official_exact.yaml')
    parser.add_argument('--num-batches', type=int, default=None)
    parser.add_argument('--resume-from', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()
    train_mamba(args.config, args.num_batches, args.resume_from)

