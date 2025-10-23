"""
Ensemble methods for combining multiple models.
Includes ensemble creation, evaluation, and weight optimization.
"""

from .ensemble import EnsembleDecoder, load_model_from_checkpoint, create_ensemble_from_checkpoints, evaluate_ensemble, optimize_ensemble_weights
from .eval_ensemble import main as eval_ensemble_main

__all__ = [
    'EnsembleDecoder',
    'load_model_from_checkpoint',
    'create_ensemble_from_checkpoints', 
    'evaluate_ensemble',
    'optimize_ensemble_weights',
    'eval_ensemble_main'
]


