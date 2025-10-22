#!/usr/bin/env python3
"""
Dependency checker for brain2text project.

This script checks all dependencies and provides detailed information about
the environment, available models, and any missing dependencies.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.import_utils import dependency_manager, get_environment_info
import json


def main():
    """Main dependency check function."""
    print("Brain2Text Dependency Checker")
    print("=" * 50)
    
    # Print dependency status
    dependency_manager.print_status()
    
    # Print environment info
    print("\nEnvironment Information:")
    print("-" * 30)
    env_info = get_environment_info()
    for key, value in env_info.items():
        print(f"{key}: {value}")
    
    # Check for critical issues
    print("\nCritical Issues:")
    print("-" * 20)
    issues = []
    
    if not dependency_manager.is_available('torch'):
        issues.append("❌ PyTorch not available - required for all models")
    
    if not dependency_manager.is_available('mamba_ssm'):
        issues.append("⚠️  Mamba SSM not available - Mamba model will not work")
    
    if not env_info.get('cuda_available', False):
        issues.append("⚠️  CUDA not available - training will be slow on CPU")
    
    if not env_info.get('is_docker', False) and not dependency_manager.is_available('mamba_ssm'):
        issues.append("💡 Consider using Docker for Mamba SSM installation")
    
    if issues:
        for issue in issues:
            print(issue)
    else:
        print("✅ No critical issues found!")
    
    # Recommendations
    print("\nRecommendations:")
    print("-" * 20)
    
    available_models = dependency_manager.get_available_models()
    if 'mamba' in available_models:
        print("✅ All models available - ready for ensemble training")
    elif 'conformer' in available_models:
        print("✅ GRU and Conformer available - can train these models")
    elif 'gru' in available_models:
        print("✅ GRU available - can train baseline model")
    else:
        print("❌ No models available - check PyTorch installation")
    
    if not env_info.get('is_docker', False):
        print("💡 For Mamba SSM, consider using Docker environment")
    
    if not env_info.get('cuda_available', False):
        print("💡 For faster training, install CUDA-enabled PyTorch")
    
    # Save detailed report
    report = {
        'dependencies': {name: dependency_manager.is_available(name) 
                        for category in dependency_manager.DEPENDENCIES.values() 
                        for name in category.keys()},
        'environment': env_info,
        'available_models': available_models,
        'issues': issues
    }
    
    with open('dependency_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nDetailed report saved to: dependency_report.json")
    
    return len(issues) == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
