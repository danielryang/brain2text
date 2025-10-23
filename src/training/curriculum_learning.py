"""
Curriculum Learning and Hard Example Mining for neural decoding.
Implements difficulty-based sample ordering and adaptive re-weighting.
"""
import torch
import numpy as np
from torch.utils.data import Sampler


class DifficultyScorer:
    """
    Scores trial difficulty based on various metrics.
    """
    @staticmethod
    def sequence_length_score(trial_data):
        """
        Longer sequences are harder.
        Returns normalized difficulty (0=easy, 1=hard).
        """
        x, y = trial_data[:2]  # Neural features, phoneme targets
        seq_len = x.shape[0] if hasattr(x, 'shape') else len(x)
        return seq_len
    
    @staticmethod
    def signal_variance_score(trial_data):
        """
        Higher variance signals are noisier/harder.
        """
        x = trial_data[0]  # Neural features
        if isinstance(x, torch.Tensor):
            variance = x.var().item()
        else:
            variance = np.var(x)
        return variance
    
    @staticmethod
    def target_length_score(trial_data):
        """
        Longer target sequences (more phonemes) are harder.
        """
        y = trial_data[1]  # Phoneme targets
        target_len = y.shape[0] if hasattr(y, 'shape') else len(y)
        return target_len
    
    @staticmethod
    def combined_score(trial_data, weights=None):
        """
        Combine multiple difficulty metrics.
        Args:
            trial_data: (x, y, ...) tuple
            weights: Dict of score_name -> weight
        """
        if weights is None:
            weights = {
                'seq_length': 0.5,
                'target_length': 0.3,
                'variance': 0.2
            }
        
        scores = {
            'seq_length': DifficultyScorer.sequence_length_score(trial_data),
            'target_length': DifficultyScorer.target_length_score(trial_data),
            'variance': DifficultyScorer.signal_variance_score(trial_data)
        }
        
        # Weighted combination
        total_score = sum(scores[k] * weights.get(k, 0) for k in scores)
        return total_score


class CurriculumSampler(Sampler):
    """
    Sampler that orders examples by difficulty for curriculum learning.
    Starts with easy examples, gradually introduces harder ones.
    """
    def __init__(self, dataset, difficulty_scores, epoch=0, total_epochs=10, 
                 initial_easy_ratio=0.3, batch_size=64):
        """
        Args:
            dataset: PyTorch dataset
            difficulty_scores: List of difficulty scores (one per sample)
            epoch: Current epoch number
            total_epochs: Total number of epochs
            initial_easy_ratio: Fraction of easiest samples to start with
            batch_size: Batch size for grouping
        """
        self.dataset = dataset
        self.difficulty_scores = np.array(difficulty_scores)
        self.epoch = epoch
        self.total_epochs = total_epochs
        self.initial_easy_ratio = initial_easy_ratio
        self.batch_size = batch_size
        self.n_samples = len(dataset)
        
        # Sort indices by difficulty (easy to hard)
        self.sorted_indices = np.argsort(self.difficulty_scores)
    
    def set_epoch(self, epoch):
        """Update epoch for progressive difficulty schedule."""
        self.epoch = epoch
    
    def __iter__(self):
        """
        Generate sample indices with curriculum schedule.
        """
        # Compute curriculum ratio: gradually increase from initial_easy_ratio to 1.0
        progress = min(self.epoch / self.total_epochs, 1.0)
        curriculum_ratio = self.initial_easy_ratio + (1.0 - self.initial_easy_ratio) * progress
        
        # Number of samples to include
        n_include = int(self.n_samples * curriculum_ratio)
        n_include = max(n_include, int(self.n_samples * self.initial_easy_ratio))  # Ensure minimum
        
        # Get subset of indices (easiest n_include samples)
        available_indices = self.sorted_indices[:n_include].tolist()
        
        # Shuffle within curriculum subset
        np.random.shuffle(available_indices)
        
        return iter(available_indices)
    
    def __len__(self):
        """Return number of samples in current curriculum."""
        progress = min(self.epoch / self.total_epochs, 1.0)
        curriculum_ratio = self.initial_easy_ratio + (1.0 - self.initial_easy_ratio) * progress
        n_include = int(self.n_samples * curriculum_ratio)
        return max(n_include, int(self.n_samples * self.initial_easy_ratio))


class HardExampleMiner:
    """
    Tracks hard examples (high loss) and increases their sampling rate.
    """
    def __init__(self, dataset_size, window_size=1000, percentile=75):
        """
        Args:
            dataset_size: Number of samples in dataset
            window_size: Number of recent losses to track per sample
            percentile: Percentile threshold for "hard" examples
        """
        self.dataset_size = dataset_size
        self.window_size = window_size
        self.percentile = percentile
        
        # Track losses for each sample
        self.sample_losses = [[] for _ in range(dataset_size)]
        self.sample_weights = np.ones(dataset_size, dtype=np.float32)
    
    def update(self, sample_indices, losses):
        """
        Update loss history for samples.
        Args:
            sample_indices: List/tensor of sample indices in batch
            losses: List/tensor of per-sample losses
        """
        if isinstance(sample_indices, torch.Tensor):
            sample_indices = sample_indices.cpu().numpy()
        if isinstance(losses, torch.Tensor):
            losses = losses.detach().cpu().numpy()
        
        for idx, loss in zip(sample_indices, losses):
            if 0 <= idx < self.dataset_size:
                self.sample_losses[idx].append(float(loss))
                # Keep only recent window
                if len(self.sample_losses[idx]) > self.window_size:
                    self.sample_losses[idx].pop(0)
    
    def compute_weights(self):
        """
        Compute sampling weights based on loss history.
        Hard examples (high average loss) get higher weight.
        """
        avg_losses = []
        for losses in self.sample_losses:
            if len(losses) > 0:
                avg_losses.append(np.mean(losses))
            else:
                avg_losses.append(0.0)  # Unseen samples
        
        avg_losses = np.array(avg_losses)
        
        # Compute threshold for "hard" examples
        if len(avg_losses) > 0 and avg_losses.max() > 0:
            threshold = np.percentile(avg_losses[avg_losses > 0], self.percentile)
            
            # Hard examples: loss > threshold, weight = 2.0
            # Easy examples: loss <= threshold, weight = 1.0
            # Unseen examples: weight = 1.0
            weights = np.where(avg_losses > threshold, 2.0, 1.0)
            weights = np.where(avg_losses == 0, 1.0, weights)  # Unseen samples
        else:
            weights = np.ones_like(avg_losses)
        
        self.sample_weights = weights
        return weights
    
    def get_weights(self):
        """Return current sample weights."""
        return self.sample_weights


class WeightedRandomSamplerWithReplacement(Sampler):
    """
    Weighted random sampler that respects sample weights for hard example mining.
    """
    def __init__(self, weights, num_samples, replacement=True):
        """
        Args:
            weights: Sample weights (higher = more likely to sample)
            num_samples: Number of samples to draw
            replacement: Whether to sample with replacement
        """
        self.weights = torch.as_tensor(weights, dtype=torch.float)
        self.num_samples = num_samples
        self.replacement = replacement
    
    def __iter__(self):
        """Sample indices according to weights."""
        indices = torch.multinomial(
            self.weights, 
            self.num_samples, 
            self.replacement
        ).tolist()
        return iter(indices)
    
    def __len__(self):
        return self.num_samples


def compute_dataset_difficulty_scores(dataset, score_fn='combined', max_samples=None):
    """
    Pre-compute difficulty scores for entire dataset.
    
    Args:
        dataset: PyTorch dataset
        score_fn: 'seq_length', 'variance', 'target_length', or 'combined'
        max_samples: Maximum samples to score (for large datasets)
    
    Returns:
        List of difficulty scores
    """
    scorer = DifficultyScorer()
    scores = []
    
    n_samples = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    
    print(f"Computing difficulty scores for {n_samples} samples...")
    
    for i in range(n_samples):
        try:
            trial_data = dataset[i]
            
            if score_fn == 'seq_length':
                score = scorer.sequence_length_score(trial_data)
            elif score_fn == 'variance':
                score = scorer.signal_variance_score(trial_data)
            elif score_fn == 'target_length':
                score = scorer.target_length_score(trial_data)
            elif score_fn == 'combined':
                score = scorer.combined_score(trial_data)
            else:
                raise ValueError(f"Unknown score_fn: {score_fn}")
            
            scores.append(score)
            
        except Exception as e:
            print(f"Warning: Failed to score sample {i}: {e}")
            scores.append(0.0)  # Default score
        
        if (i + 1) % 1000 == 0:
            print(f"  Scored {i + 1}/{n_samples} samples...")
    
    print(f"Done! Score range: [{min(scores):.2f}, {max(scores):.2f}]")
    
    return scores


def create_curriculum_dataloader(dataset, difficulty_scores, batch_size=64, 
                                 epoch=0, total_epochs=10, num_workers=4):
    """
    Create DataLoader with curriculum sampling.
    
    Args:
        dataset: PyTorch dataset
        difficulty_scores: Pre-computed difficulty scores
        batch_size: Batch size
        epoch: Current epoch
        total_epochs: Total epochs for curriculum schedule
        num_workers: Number of data loading workers
    
    Returns:
        DataLoader with curriculum sampler
    """
    from torch.utils.data import DataLoader
    
    sampler = CurriculumSampler(
        dataset, 
        difficulty_scores, 
        epoch=epoch, 
        total_epochs=total_epochs,
        batch_size=batch_size
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader

