#!/usr/bin/env python3
"""
Environment validation script for brain2text project.

This script validates that the environment is properly set up for training
and provides specific instructions for fixing any issues.
"""

import sys
import os
import subprocess
import platform

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.import_utils import dependency_manager, get_environment_info


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major == 3 and version.minor >= 10:
        return True, f"Python {version.major}.{version.minor}.{version.micro} ✓"
    else:
        return False, f"Python {version.major}.{version.minor}.{version.micro} ❌ (requires Python 3.10+)"


def check_cuda_installation():
    """Check CUDA installation."""
    try:
        result = subprocess.run(['nvcc', '--version'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            return True, "CUDA compiler available ✓"
        else:
            return False, "CUDA compiler not found ❌"
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False, "CUDA compiler not found ❌"


def check_docker_installation():
    """Check Docker installation."""
    try:
        result = subprocess.run(['docker', '--version'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            return True, f"Docker available: {result.stdout.strip()} ✓"
        else:
            return False, "Docker not found ❌"
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False, "Docker not found ❌"


def check_gpu_availability():
    """Check GPU availability."""
    try:
        import torch
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0) if device_count > 0 else "Unknown"
            return True, f"GPU available: {device_name} (CUDA {torch.version.cuda}) ✓"
        else:
            return False, "GPU not available ❌"
    except ImportError:
        return False, "PyTorch not installed ❌"


def get_installation_commands():
    """Get installation commands for missing dependencies."""
    commands = []
    
    if not dependency_manager.is_available('torch'):
        if platform.system() == "Windows":
            commands.append("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        else:
            commands.append("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    
    if not dependency_manager.is_available('mamba_ssm'):
        commands.append("pip install mamba-ssm causal-conv1d")
    
    missing_core = [name for name in dependency_manager.DEPENDENCIES['core'].keys() 
                   if not dependency_manager.is_available(name)]
    if missing_core:
        commands.append(f"pip install {' '.join(missing_core)}")
    
    return commands


def main():
    """Main validation function."""
    print("Brain2Text Environment Validation")
    print("=" * 50)
    
    # Check Python version
    py_ok, py_msg = check_python_version()
    print(f"Python Version: {py_msg}")
    
    # Check CUDA
    cuda_ok, cuda_msg = check_cuda_installation()
    print(f"CUDA Compiler: {cuda_msg}")
    
    # Check Docker
    docker_ok, docker_msg = check_docker_installation()
    print(f"Docker: {docker_msg}")
    
    # Check GPU
    gpu_ok, gpu_msg = check_gpu_availability()
    print(f"GPU: {gpu_msg}")
    
    # Check dependencies
    print("\nDependencies:")
    print("-" * 20)
    all_ok = True
    
    for category, deps in dependency_manager.DEPENDENCIES.items():
        print(f"\n{category.upper()}:")
        for module, description in deps.items():
            available = dependency_manager.is_available(module)
            status = "✓" if available else "❌"
            print(f"  {status} {module}: {description}")
            if not available:
                all_ok = False
    
    # Environment info
    print(f"\nEnvironment Info:")
    print("-" * 20)
    env_info = get_environment_info()
    for key, value in env_info.items():
        print(f"{key}: {value}")
    
    # Recommendations
    print(f"\nRecommendations:")
    print("-" * 20)
    
    if not py_ok:
        print("❌ Upgrade to Python 3.10 or higher")
    
    if not cuda_ok and not gpu_ok:
        print("💡 Install CUDA toolkit for GPU acceleration")
        print("   - Windows: Download from NVIDIA website")
        print("   - Linux: sudo apt install nvidia-cuda-toolkit")
    
    if not docker_ok:
        print("💡 Install Docker for Mamba SSM support")
        print("   - Windows: Docker Desktop")
        print("   - Linux: sudo apt install docker.io")
    
    if not dependency_manager.is_available('mamba_ssm') and not docker_ok:
        print("💡 Use Docker for Mamba SSM installation (recommended)")
        print("   docker-compose up -d")
    
    # Installation commands
    commands = get_installation_commands()
    if commands:
        print(f"\nInstallation Commands:")
        print("-" * 25)
        for i, cmd in enumerate(commands, 1):
            print(f"{i}. {cmd}")
    
    # Summary
    print(f"\nSummary:")
    print("-" * 10)
    if all_ok and py_ok:
        print("✅ Environment is ready for training!")
        available_models = dependency_manager.get_available_models()
        print(f"Available models: {', '.join(available_models)}")
    else:
        print("❌ Environment needs setup")
        print("Run the installation commands above to fix issues")
    
    return all_ok and py_ok


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
