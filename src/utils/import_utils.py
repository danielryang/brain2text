"""
Robust import handling utilities for brain2text project.

This module provides utilities to handle optional dependencies gracefully,
prevent import errors, and ensure consistent behavior across different environments.
"""

import importlib
import sys
import warnings
from typing import Any, Dict, Optional, Tuple, Union


class OptionalImport:
    """
    Context manager for optional imports that may not be available.
    
    Usage:
        with OptionalImport('mamba_ssm') as mamba:
            if mamba.available:
                from mamba_ssm.modules.mamba_simple import Mamba
            else:
                print("Mamba SSM not available, using fallback")
    """
    
    def __init__(self, module_name: str, package: Optional[str] = None):
        self.module_name = module_name
        self.package = package
        self.module = None
        self.available = False
        
    def __enter__(self):
        try:
            self.module = importlib.import_module(self.module_name, self.package)
            self.available = True
        except ImportError as e:
            self.available = False
            warnings.warn(f"Optional dependency '{self.module_name}' not available: {e}")
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


def safe_import(module_name: str, package: Optional[str] = None) -> Tuple[Any, bool]:
    """
    Safely import a module and return (module, available) tuple.
    
    Args:
        module_name: Name of the module to import
        package: Package name for relative imports
        
    Returns:
        Tuple of (module_object, is_available)
    """
    try:
        module = importlib.import_module(module_name, package)
        return module, True
    except ImportError:
        return None, False


def check_dependencies(required: Dict[str, str], optional: Dict[str, str] = None) -> Dict[str, bool]:
    """
    Check availability of required and optional dependencies.
    
    Args:
        required: Dict of {module_name: description} for required dependencies
        optional: Dict of {module_name: description} for optional dependencies
        
    Returns:
        Dict of {module_name: is_available}
    """
    if optional is None:
        optional = {}
        
    results = {}
    
    # Check required dependencies
    for module_name, description in required.items():
        _, available = safe_import(module_name)
        results[module_name] = available
        if not available:
            raise ImportError(f"Required dependency '{module_name}' ({description}) not available")
    
    # Check optional dependencies
    for module_name, description in optional.items():
        _, available = safe_import(module_name)
        results[module_name] = available
        if not available:
            warnings.warn(f"Optional dependency '{module_name}' ({description}) not available")
    
    return results


def get_import_error_message(module_name: str, context: str = "") -> str:
    """
    Generate a helpful error message for import failures.
    
    Args:
        module_name: Name of the module that failed to import
        context: Additional context about where the import failed
        
    Returns:
        Formatted error message with installation instructions
    """
    install_instructions = {
        'mamba_ssm': "Install with: pip install mamba_ssm causal-conv1d",
        'causal_conv1d': "Install with: pip install causal-conv1d",
        'transformers': "Install with: pip install transformers",
        'accelerate': "Install with: pip install accelerate",
        'torch': "Install with: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121",
        'tensorflow': "Install with: pip install tensorflow",
        'sentencepiece': "Install with: pip install sentencepiece",
        'jiwer': "Install with: pip install jiwer",
    }
    
    base_msg = f"Failed to import '{module_name}'"
    if context:
        base_msg += f" in {context}"
    
    if module_name in install_instructions:
        base_msg += f"\n{install_instructions[module_name]}"
    
    return base_msg


class DependencyManager:
    """
    Centralized dependency management for the brain2text project.
    """
    
    # Define all dependencies with their requirements
    DEPENDENCIES = {
        'core': {
            'torch': 'PyTorch for deep learning',
            'numpy': 'NumPy for numerical computations',
            'pandas': 'Pandas for data manipulation',
            'h5py': 'H5Py for HDF5 file handling',
            'scipy': 'SciPy for scientific computing',
            'matplotlib': 'Matplotlib for plotting',
            'pyyaml': 'PyYAML for configuration files',
            'tqdm': 'TQDM for progress bars',
        },
        'optional_models': {
            'mamba_ssm': 'Mamba state-space models',
            'causal_conv1d': 'Causal convolution for Mamba',
            'transformers': 'Hugging Face transformers',
            'accelerate': 'Accelerate for distributed training',
        },
        'optional_utils': {
            'sentencepiece': 'SentencePiece tokenization',
            'jiwer': 'JIWER for speech recognition metrics',
            'seaborn': 'Seaborn for enhanced plotting',
        }
    }
    
    def __init__(self):
        self._availability_cache = {}
        self._check_dependencies()
    
    def _check_dependencies(self):
        """Check all dependencies and cache results."""
        # Check core dependencies (required)
        core_results = check_dependencies(self.DEPENDENCIES['core'])
        self._availability_cache.update(core_results)
        
        # Check optional dependencies
        optional_results = check_dependencies(
            {},  # No required optional deps
            {**self.DEPENDENCIES['optional_models'], **self.DEPENDENCIES['optional_utils']}
        )
        self._availability_cache.update(optional_results)
    
    def is_available(self, module_name: str) -> bool:
        """Check if a module is available."""
        return self._availability_cache.get(module_name, False)
    
    def get_available_models(self) -> list:
        """Get list of available model types."""
        available = []
        if self.is_available('torch'):
            available.append('gru')
            available.append('conformer')
        if self.is_available('mamba_ssm'):
            available.append('mamba')
        return available
    
    def print_status(self):
        """Print dependency status."""
        print("=" * 60)
        print("DEPENDENCY STATUS")
        print("=" * 60)
        
        for category, deps in self.DEPENDENCIES.items():
            print(f"\n{category.upper()}:")
            for module, description in deps.items():
                status = "✓" if self.is_available(module) else "✗"
                print(f"  {status} {module}: {description}")
        
        print(f"\nAvailable models: {', '.join(self.get_available_models())}")
        print("=" * 60)


# Global dependency manager instance
# dependency_manager = DependencyManager()  # Commented out to avoid import issues


def ensure_import(module_name: str, context: str = "") -> Any:
    """
    Ensure a module can be imported, raise helpful error if not.
    
    Args:
        module_name: Name of the module to import
        context: Context where the import is needed
        
    Returns:
        The imported module
        
    Raises:
        ImportError: If the module cannot be imported
    """
    module, available = safe_import(module_name)
    if not available:
        error_msg = get_import_error_message(module_name, context)
        raise ImportError(error_msg)
    return module


def conditional_import(module_name: str, fallback=None):
    """
    Import a module with a fallback if not available.
    
    Args:
        module_name: Name of the module to import
        fallback: Fallback value if import fails
        
    Returns:
        The imported module or fallback value
    """
    module, available = safe_import(module_name)
    return module if available else fallback


# Convenience functions for common imports
def get_torch():
    """Get PyTorch module, ensuring it's available."""
    return ensure_import('torch', 'PyTorch is required for all model training')


def get_mamba_ssm():
    """Get Mamba SSM module if available."""
    return conditional_import('mamba_ssm')


def get_transformers():
    """Get Transformers module if available."""
    return conditional_import('transformers')


# Environment detection
def is_docker_environment() -> bool:
    """Check if running in Docker container."""
    return any([
        os.path.exists('/.dockerenv'),
        os.environ.get('DOCKER_CONTAINER') == 'true',
        'docker' in os.environ.get('HOSTNAME', ''),
    ])


def is_cuda_available() -> bool:
    """Check if CUDA is available."""
    try:
        torch = get_torch()
        return torch.cuda.is_available()
    except ImportError:
        return False


def get_environment_info() -> Dict[str, Any]:
    """Get comprehensive environment information."""
    import os
    import platform
    
    info = {
        'python_version': sys.version,
        'platform': platform.platform(),
        'is_docker': is_docker_environment(),
        'cuda_available': is_cuda_available(),
        'available_models': dependency_manager.get_available_models(),
    }
    
    # Add CUDA info if available
    if info['cuda_available']:
        try:
            torch = get_torch()
            info['cuda_version'] = torch.version.cuda
            info['cuda_device_count'] = torch.cuda.device_count()
            info['cuda_device_name'] = torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else None
        except:
            pass
    
    return info


if __name__ == "__main__":
    # Print dependency status when run directly
    dependency_manager.print_status()
    print("\nEnvironment Info:")
    import json
    print(json.dumps(get_environment_info(), indent=2))

