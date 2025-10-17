"""
Domain adaptation techniques for cross-day generalization in neural decoding.
Implements DANN, CORAL, and Conditional Batch Normalization.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReversalLayer(torch.autograd.Function):
    """
    Gradient Reversal Layer for adversarial domain adaptation.
    Forward pass: identity
    Backward pass: multiply gradient by -lambda
    """
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


def gradient_reversal(x, lambda_=1.0):
    """Apply gradient reversal."""
    return GradientReversalLayer.apply(x, lambda_)


class DomainDiscriminator(nn.Module):
    """
    Domain discriminator for adversarial domain adaptation (DANN).
    Tries to classify which day/session the data comes from.
    Encoder is trained to fool this discriminator (via gradient reversal).
    """
    def __init__(self, input_dim, hidden_dim=256, n_domains=45):
        """
        Args:
            input_dim: Dimension of encoder output
            hidden_dim: Hidden layer dimension
            n_domains: Number of domains (days/sessions)
        """
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, n_domains)
        )
    
    def forward(self, x):
        """
        x: (B, T, D) encoder outputs
        Returns: (B, n_domains) domain logits
        """
        # Pool over time dimension
        x_pooled = x.mean(dim=1)  # (B, D)
        
        # Classify domain
        domain_logits = self.network(x_pooled)  # (B, n_domains)
        
        return domain_logits


class DomainAdversarialLoss(nn.Module):
    """
    Combined task loss + domain adversarial loss.
    """
    def __init__(self, discriminator, lambda_domain=0.1):
        """
        Args:
            discriminator: Domain discriminator network
            lambda_domain: Weight for domain adversarial loss
        """
        super().__init__()
        self.discriminator = discriminator
        self.lambda_domain = lambda_domain
        self.domain_criterion = nn.CrossEntropyLoss()
    
    def forward(self, features, domain_labels, task_loss, lambda_schedule=1.0):
        """
        Compute combined loss.
        
        Args:
            features: (B, T, D) encoder features
            domain_labels: (B,) domain (day) labels
            task_loss: Task loss (e.g., CTC loss)
            lambda_schedule: Scheduling factor for gradient reversal
        
        Returns:
            total_loss, task_loss, domain_loss
        """
        # Apply gradient reversal
        reversed_features = gradient_reversal(features, lambda_schedule * self.lambda_domain)
        
        # Domain classification
        domain_logits = self.discriminator(reversed_features)
        domain_loss = self.domain_criterion(domain_logits, domain_labels)
        
        # Total loss: task loss + domain adversarial loss
        total_loss = task_loss + domain_loss
        
        return total_loss, task_loss, domain_loss


class CORAL(nn.Module):
    """
    CORAL: Correlation Alignment for Domain Adaptation.
    Minimizes the difference in covariance between source and target domains.
    """
    def __init__(self):
        super().__init__()
    
    def compute_covariance(self, x):
        """
        Compute covariance matrix.
        x: (N, D) features
        Returns: (D, D) covariance matrix
        """
        n = x.size(0)
        x = x - x.mean(dim=0, keepdim=True)  # Center
        cov = (x.t() @ x) / (n - 1)  # Covariance
        return cov
    
    def forward(self, source_features, target_features):
        """
        Compute CORAL loss between source and target domain features.
        
        Args:
            source_features: (N_s, D) source domain features
            target_features: (N_t, D) target domain features
        
        Returns:
            coral_loss: Frobenius norm of covariance difference
        """
        # Compute covariances
        cov_source = self.compute_covariance(source_features)
        cov_target = self.compute_covariance(target_features)
        
        # Frobenius norm of difference
        loss = torch.norm(cov_source - cov_target, p='fro') ** 2
        
        # Normalize by feature dimension
        d = source_features.size(1)
        loss = loss / (4 * d * d)
        
        return loss


class MultiDomainCORAL(nn.Module):
    """
    CORAL loss for multiple domains (days).
    Computes pairwise CORAL losses and averages.
    """
    def __init__(self, lambda_coral=0.1):
        """
        Args:
            lambda_coral: Weight for CORAL loss
        """
        super().__init__()
        self.coral = CORAL()
        self.lambda_coral = lambda_coral
    
    def forward(self, features, domain_labels):
        """
        Compute CORAL loss across all domain pairs.
        
        Args:
            features: (B, D) pooled encoder features
            domain_labels: (B,) domain labels
        
        Returns:
            coral_loss: Average pairwise CORAL loss
        """
        unique_domains = torch.unique(domain_labels)
        n_domains = len(unique_domains)
        
        if n_domains < 2:
            # Need at least 2 domains for CORAL
            return torch.tensor(0.0, device=features.device)
        
        # Compute pairwise CORAL losses
        total_loss = 0.0
        n_pairs = 0
        
        for i in range(n_domains):
            for j in range(i + 1, n_domains):
                domain_i = unique_domains[i]
                domain_j = unique_domains[j]
                
                # Get features for each domain
                mask_i = (domain_labels == domain_i)
                mask_j = (domain_labels == domain_j)
                
                if mask_i.sum() > 1 and mask_j.sum() > 1:  # Need at least 2 samples
                    features_i = features[mask_i]
                    features_j = features[mask_j]
                    
                    loss = self.coral(features_i, features_j)
                    total_loss += loss
                    n_pairs += 1
        
        if n_pairs > 0:
            total_loss = total_loss / n_pairs * self.lambda_coral
        
        return total_loss


class ConditionalBatchNorm1d(nn.Module):
    """
    Conditional Batch Normalization: domain-specific batch statistics.
    Alternative to day-specific linear layers.
    """
    def __init__(self, num_features, n_domains, eps=1e-5, momentum=0.1):
        """
        Args:
            num_features: Number of features (channels)
            n_domains: Number of domains (days)
            eps: Small constant for numerical stability
            momentum: Momentum for running statistics
        """
        super().__init__()
        self.num_features = num_features
        self.n_domains = n_domains
        self.eps = eps
        self.momentum = momentum
        
        # Shared gamma and beta parameters
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        
        # Domain-specific scaling and shift
        self.domain_gamma = nn.Parameter(torch.ones(n_domains, num_features))
        self.domain_beta = nn.Parameter(torch.zeros(n_domains, num_features))
        
        # Running statistics (not domain-specific)
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
    
    def forward(self, x, domain_idx):
        """
        x: (B, D) or (B, T, D) features
        domain_idx: (B,) domain indices
        Returns: Normalized features
        """
        if x.dim() == 3:
            # (B, T, D) -> process each timestep
            B, T, D = x.shape
            x_reshaped = x.view(B * T, D)
            domain_idx_expanded = domain_idx.unsqueeze(1).expand(B, T).reshape(B * T)
            output = self._forward_2d(x_reshaped, domain_idx_expanded)
            return output.view(B, T, D)
        else:
            # (B, D)
            return self._forward_2d(x, domain_idx)
    
    def _forward_2d(self, x, domain_idx):
        """Forward for (B, D) input."""
        # Compute batch statistics during training
        if self.training:
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            
            # Update running statistics
            with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
                self.num_batches_tracked += 1
        else:
            # Use running statistics during evaluation
            mean = self.running_mean
            var = self.running_var
        
        # Normalize
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)
        
        # Apply shared affine transformation
        x_transformed = self.gamma * x_normalized + self.beta
        
        # Apply domain-specific affine transformation
        B, D = x.shape
        domain_gamma = self.domain_gamma[domain_idx]  # (B, D)
        domain_beta = self.domain_beta[domain_idx]    # (B, D)
        
        x_final = domain_gamma * x_transformed + domain_beta
        
        return x_final


def create_domain_adapted_model(base_encoder, adaptation_method='dann', n_domains=45, hidden_dim=768):
    """
    Wrap a base encoder with domain adaptation components.
    
    Args:
        base_encoder: Base neural encoder (GRU, Conformer, etc.)
        adaptation_method: 'dann', 'coral', or 'cbn'
        n_domains: Number of domains (days)
        hidden_dim: Encoder output dimension
    
    Returns:
        Tuple of (encoder, adaptation_module)
    """
    if adaptation_method == 'dann':
        discriminator = DomainDiscriminator(hidden_dim, hidden_dim//2, n_domains)
        adaptation_module = DomainAdversarialLoss(discriminator, lambda_domain=0.1)
    
    elif adaptation_method == 'coral':
        adaptation_module = MultiDomainCORAL(lambda_coral=0.1)
    
    elif adaptation_method == 'cbn':
        # For CBN, would need to modify encoder architecture
        # to use ConditionalBatchNorm1d layers
        raise NotImplementedError("CBN requires modifying encoder architecture")
    
    else:
        raise ValueError(f"Unknown adaptation method: {adaptation_method}")
    
    return base_encoder, adaptation_module


