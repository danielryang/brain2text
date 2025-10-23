"""
Evaluation and inference utilities.
Includes model evaluation, inference, and performance metrics.
"""

from .eval import session_cv
from .inference import generate_submission, greedy_ctc_decode

__all__ = [
    'session_cv',
    'generate_submission',
    'greedy_ctc_decode'
]
