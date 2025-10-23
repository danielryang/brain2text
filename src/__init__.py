"""
Brain-to-text decoding project with ensemble learning capabilities.

This package provides:
- Multiple model architectures (GRU, Conformer, Mamba)
- Training scripts with checkpointing
- Data loading and augmentation
- Ensemble methods for model combination
- Evaluation and inference utilities
"""

# Import main modules
from . import models
from . import training  
from . import data
from . import ensemble
from . import evaluation
from . import utils

__version__ = "1.0.0"
__all__ = ['models', 'training', 'data', 'ensemble', 'evaluation', 'utils']


