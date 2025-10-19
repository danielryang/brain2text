"""
Multi-task learning for neural decoding.
Jointly predicts phonemes and articulatory features for richer supervision.
"""
import torch
import torch.nn as nn
import numpy as np


# Articulatory feature definitions for English phonemes
# Based on linguistic analysis of speech production
ARTICULATORY_FEATURES = {
    'voicing': {  # Voiced vs unvoiced
        'description': 'Whether vocal cords vibrate during production',
        'values': ['voiced', 'unvoiced']
    },
    'place': {  # Place of articulation
        'description': 'Where in vocal tract sound is produced',
        'values': ['bilabial', 'labiodental', 'dental', 'alveolar', 'postalveolar', 
                   'palatal', 'velar', 'glottal']
    },
    'manner': {  # Manner of articulation
        'description': 'How airflow is obstructed',
        'values': ['stop', 'fricative', 'affricate', 'nasal', 'liquid', 'glide', 'vowel']
    },
    'height': {  # Vowel height (for vowels)
        'description': 'Vertical tongue position for vowels',
        'values': ['high', 'mid', 'low', 'none']  # 'none' for consonants
    },
    'backness': {  # Vowel backness (for vowels)
        'description': 'Horizontal tongue position for vowels',
        'values': ['front', 'central', 'back', 'none']  # 'none' for consonants
    },
    'roundedness': {  # Lip rounding
        'description': 'Whether lips are rounded',
        'values': ['rounded', 'unrounded']
    },
}


# Phoneme to articulatory feature mapping (simplified English phoneme set)
# Based on standard IPA descriptions
PHONEME_TO_FEATURES = {
    # Consonants
    'p': {'voicing': 'unvoiced', 'place': 'bilabial', 'manner': 'stop', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    'b': {'voicing': 'voiced', 'place': 'bilabial', 'manner': 'stop', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    't': {'voicing': 'unvoiced', 'place': 'alveolar', 'manner': 'stop', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    'd': {'voicing': 'voiced', 'place': 'alveolar', 'manner': 'stop', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    'k': {'voicing': 'unvoiced', 'place': 'velar', 'manner': 'stop', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    'g': {'voicing': 'voiced', 'place': 'velar', 'manner': 'stop', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    'f': {'voicing': 'unvoiced', 'place': 'labiodental', 'manner': 'fricative', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    'v': {'voicing': 'voiced', 'place': 'labiodental', 'manner': 'fricative', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    's': {'voicing': 'unvoiced', 'place': 'alveolar', 'manner': 'fricative', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    'z': {'voicing': 'voiced', 'place': 'alveolar', 'manner': 'fricative', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    'm': {'voicing': 'voiced', 'place': 'bilabial', 'manner': 'nasal', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    'n': {'voicing': 'voiced', 'place': 'alveolar', 'manner': 'nasal', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    'l': {'voicing': 'voiced', 'place': 'alveolar', 'manner': 'liquid', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    'r': {'voicing': 'voiced', 'place': 'alveolar', 'manner': 'liquid', 'height': 'none', 'backness': 'none', 'roundedness': 'unrounded'},
    
    # Vowels
    'i': {'voicing': 'voiced', 'place': 'palatal', 'manner': 'vowel', 'height': 'high', 'backness': 'front', 'roundedness': 'unrounded'},
    'e': {'voicing': 'voiced', 'place': 'palatal', 'manner': 'vowel', 'height': 'mid', 'backness': 'front', 'roundedness': 'unrounded'},
    'a': {'voicing': 'voiced', 'place': 'palatal', 'manner': 'vowel', 'height': 'low', 'backness': 'central', 'roundedness': 'unrounded'},
    'o': {'voicing': 'voiced', 'place': 'velar', 'manner': 'vowel', 'height': 'mid', 'backness': 'back', 'roundedness': 'rounded'},
    'u': {'voicing': 'voiced', 'place': 'velar', 'manner': 'vowel', 'height': 'high', 'backness': 'back', 'roundedness': 'rounded'},
}


def create_feature_vocabulary():
    """
    Create vocabulary mappings for articulatory features.
    Returns dict of feature_name -> {value: idx}
    """
    feature_vocab = {}
    for feature_name, feature_info in ARTICULATORY_FEATURES.items():
        feature_vocab[feature_name] = {val: idx for idx, val in enumerate(feature_info['values'])}
    return feature_vocab


def phoneme_to_feature_vector(phoneme_id, phoneme_vocab, feature_vocab):
    """
    Convert phoneme ID to articulatory feature vector.
    
    Args:
        phoneme_id: Integer phoneme ID
        phoneme_vocab: Dict mapping phoneme symbol -> ID
        feature_vocab: Dict of feature_name -> {value: idx}
    
    Returns:
        Dict of feature_name -> feature_idx
    """
    # Reverse lookup: ID -> symbol
    id_to_phoneme = {v: k for k, v in phoneme_vocab.items()}
    phoneme_symbol = id_to_phoneme.get(phoneme_id, None)
    
    if phoneme_symbol is None or phoneme_symbol not in PHONEME_TO_FEATURES:
        # Return default/unknown features
        return {feat_name: 0 for feat_name in feature_vocab.keys()}
    
    features = PHONEME_TO_FEATURES[phoneme_symbol]
    feature_indices = {}
    
    for feat_name, feat_value in features.items():
        if feat_name in feature_vocab:
            feature_indices[feat_name] = feature_vocab[feat_name].get(feat_value, 0)
    
    return feature_indices


class MultiTaskHead(nn.Module):
    """
    Multi-task prediction head for phonemes + articulatory features.
    """
    def __init__(self, hidden_dim, n_phonemes, feature_vocab):
        """
        Args:
            hidden_dim: Encoder output dimension
            n_phonemes: Number of phoneme classes
            feature_vocab: Dict of feature_name -> {value: idx}
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_phonemes = n_phonemes
        self.feature_vocab = feature_vocab
        
        # Phoneme prediction head (CTC)
        self.phoneme_head = nn.Linear(hidden_dim, n_phonemes)
        
        # Articulatory feature prediction heads
        self.feature_heads = nn.ModuleDict()
        for feature_name, value_dict in feature_vocab.items():
            n_classes = len(value_dict)
            self.feature_heads[feature_name] = nn.Linear(hidden_dim, n_classes)
    
    def forward(self, encoder_output):
        """
        Predict phonemes and articulatory features.
        
        Args:
            encoder_output: (B, T, hidden_dim) encoder features
        
        Returns:
            phoneme_logits: (B, T, n_phonemes)
            feature_logits: Dict of feature_name -> (B, T, n_feature_classes)
        """
        # Phoneme prediction
        phoneme_logits = self.phoneme_head(encoder_output)
        
        # Articulatory feature predictions
        feature_logits = {}
        for feature_name, head in self.feature_heads.items():
            feature_logits[feature_name] = head(encoder_output)
        
        return phoneme_logits, feature_logits


class MultiTaskLoss(nn.Module):
    """
    Combined loss for multi-task learning.
    """
    def __init__(self, ctc_weight=1.0, feature_weights=None):
        """
        Args:
            ctc_weight: Weight for CTC phoneme loss
            feature_weights: Dict of feature_name -> weight (default: equal)
        """
        super().__init__()
        self.ctc_weight = ctc_weight
        self.feature_weights = feature_weights or {}
        
        self.ctc_loss = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=False)
    
    def forward(self, phoneme_logits, feature_logits, phoneme_targets, 
                feature_targets, input_lengths, target_lengths):
        """
        Compute combined loss.
        
        Args:
            phoneme_logits: (B, T, n_phonemes)
            feature_logits: Dict of feature_name -> (B, T, n_classes)
            phoneme_targets: Flattened phoneme target IDs
            feature_targets: Dict of feature_name -> (B, T) target indices
            input_lengths: (B,) encoder output lengths
            target_lengths: (B,) target sequence lengths
        
        Returns:
            total_loss, ctc_loss, feature_losses (dict)
        """
        # CTC loss for phonemes
        log_probs = phoneme_logits.log_softmax(dim=-1).transpose(0, 1)  # (T, B, V)
        ctc_loss = self.ctc_loss(log_probs, phoneme_targets, input_lengths, target_lengths)
        
        # Cross-entropy losses for articulatory features
        feature_losses = {}
        total_feature_loss = 0.0
        
        for feature_name, logits in feature_logits.items():
            if feature_name in feature_targets:
                targets = feature_targets[feature_name]  # (B, T)
                
                # Flatten for cross-entropy
                logits_flat = logits.view(-1, logits.size(-1))  # (B*T, n_classes)
                targets_flat = targets.view(-1)  # (B*T,)
                
                # Create mask for valid timesteps
                B, T = targets.shape
                mask = torch.arange(T, device=targets.device).unsqueeze(0).expand(B, T)
                mask = (mask < input_lengths.unsqueeze(1)).view(-1)  # (B*T,)
                
                # Compute loss only on valid timesteps
                loss = nn.functional.cross_entropy(
                    logits_flat[mask], 
                    targets_flat[mask], 
                    reduction='mean'
                )
                
                weight = self.feature_weights.get(feature_name, 0.1)
                feature_losses[feature_name] = loss
                total_feature_loss += weight * loss
        
        # Combined loss
        total_loss = self.ctc_weight * ctc_loss + total_feature_loss
        
        return total_loss, ctc_loss, feature_losses


def create_articulatory_targets(phoneme_targets, phoneme_vocab, feature_vocab, device='cuda'):
    """
    Convert phoneme targets to articulatory feature targets.
    
    Args:
        phoneme_targets: (B, max_len) phoneme IDs
        phoneme_vocab: Phoneme vocabulary dict
        feature_vocab: Feature vocabulary dict
        device: Device for tensors
    
    Returns:
        Dict of feature_name -> (B, max_len) feature indices
    """
    B, T = phoneme_targets.shape
    
    # Initialize feature target tensors
    feature_targets = {
        feat_name: torch.zeros(B, T, dtype=torch.long, device=device)
        for feat_name in feature_vocab.keys()
    }
    
    # Convert each phoneme to features
    for b in range(B):
        for t in range(T):
            phoneme_id = int(phoneme_targets[b, t].item())
            features = phoneme_to_feature_vector(phoneme_id, phoneme_vocab, feature_vocab)
            
            for feat_name, feat_idx in features.items():
                feature_targets[feat_name][b, t] = feat_idx
    
    return feature_targets


def add_multitask_to_model(base_model, n_phonemes=41):
    """
    Wrap a base model with multi-task prediction heads.
    
    Args:
        base_model: Base encoder model (GRU, Conformer, etc.)
        n_phonemes: Number of phoneme classes
    
    Returns:
        Model with multi-task heads
    """
    feature_vocab = create_feature_vocabulary()
    hidden_dim = base_model.n_units if hasattr(base_model, 'n_units') else 768
    
    multitask_head = MultiTaskHead(hidden_dim, n_phonemes, feature_vocab)
    
    return base_model, multitask_head, feature_vocab

