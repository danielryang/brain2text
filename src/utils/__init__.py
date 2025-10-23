"""
Utility functions and helper modules.
Includes domain adaptation, SSL pretraining, and LLM rescoring.
"""

from .utils import compute_normalization, normalize_text_for_wer, compute_wer
from .import_utils import DependencyManager

# Import other modules if they exist
try:
    from .domain_adaptation import DomainAdaptationModule
except ImportError:
    DomainAdaptationModule = None

try:
    from .llm_rescoring import LLMRescorer
except ImportError:
    LLMRescorer = None

try:
    from .pretrain_ssl import SSLPretrainer
except ImportError:
    SSLPretrainer = None

try:
    from .ssl_pretraining import SSLPretrainingModule
except ImportError:
    SSLPretrainingModule = None

__all__ = [
    'compute_normalization',
    'normalize_text_for_wer', 
    'compute_wer',
    'DependencyManager',
    'DomainAdaptationModule',
    'LLMRescorer',
    'SSLPretrainer',
    'SSLPretrainingModule'
]
