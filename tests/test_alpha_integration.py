#!/usr/bin/env python3
"""
Alpha Integration Test Suite
Tests all integrated features work together without conflicts.
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

def test_imports():
    """Test that all modules can be imported without conflicts."""
    print("Testing imports...")
    
    try:
        # Core models
        from model import ConformerCTCDecoder
        from rnn_model import GRUDecoder
        
        # Try to import Mamba (optional dependency)
        try:
            from mamba_model import MambaDecoder
            mamba_available = True
        except ImportError:
            print("Warning: mamba-ssm not installed. Install with: pip install mamba-ssm causal-conv1d")
            mamba_available = False
            MambaDecoder = None
        
        print("✓ Core model imports successful")
        
        # Advanced models
        from multiscale_model import MultiScaleHierarchicalModel
        from ensemble import EnsembleDecoder
        print("✓ Advanced model imports successful")
        
        # Training utilities
        from curriculum_learning import CurriculumSampler, HardExampleMiner
        from domain_adaptation import DomainAdversarialLoss, CORAL
        from ssl_pretraining import SSLModel
        print("✓ Training utility imports successful")
        
        # Data processing
        from data_augmentations import gauss_smooth
        print("✓ Data processing imports successful")
        
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_model_initialization():
    """Test that all models can be initialized with consistent parameters."""
    print("\nTesting model initialization...")
    
    # Common parameters
    neural_dim = 512
    n_units = 768
    n_days = 5
    n_classes = 41
    batch_size = 8
    seq_len = 1000
    
    try:
        # Test Conformer
        from model import ConformerCTCDecoder
        conformer = ConformerCTCDecoder(
            neural_dim=neural_dim,
            n_units=n_units,
            n_days=n_days,
            n_classes=n_classes
        )
        print("✓ Conformer initialization successful")
        
        # Test Mamba (if available)
        try:
            from mamba_model import MambaDecoder
            mamba = MambaDecoder(
                neural_dim=neural_dim,
                n_units=n_units,
                n_days=n_days,
                n_classes=n_classes
            )
            print("✓ Mamba initialization successful")
        except ImportError:
            print("⚠️ Mamba not available - skipping test")
        
        # Test Multi-Scale
        from multiscale_model import MultiScaleHierarchicalModel
        multiscale = MultiScaleHierarchicalModel(
            neural_dim=neural_dim,
            n_units=n_units,
            n_days=n_days,
            n_classes=n_classes
        )
        print("✓ Multi-Scale initialization successful")
        
        # Test Ensemble (if mamba available)
        try:
            from mamba_model import MambaDecoder
            mamba = MambaDecoder(neural_dim, n_units, n_days, n_classes)
            from ensemble import EnsembleDecoder
            ensemble = EnsembleDecoder([(conformer, 'cpu'), (mamba, 'cpu')])
            print("✓ Ensemble initialization successful")
        except ImportError:
            print("⚠️ Ensemble test skipped - need multiple models")
        
        return True
    except Exception as e:
        print(f"❌ Model initialization error: {e}")
        return False

def test_forward_passes():
    """Test that all models can perform forward passes with consistent data."""
    print("\nTesting forward passes...")
    
    # Test data
    batch_size = 4
    seq_len = 500
    neural_dim = 512
    n_days = 5
    
    x = torch.randn(batch_size, seq_len, neural_dim)
    day_idxs = torch.randint(0, n_days, (batch_size,))
    x_lens = torch.full((batch_size,), seq_len)
    
    try:
        # Test Conformer
        from model import ConformerCTCDecoder
        conformer = ConformerCTCDecoder(512, 768, 5, 41)
        logits, out_lens = conformer(x, day_idxs, x_lens)
        assert logits.shape[0] == batch_size
        print("✓ Conformer forward pass successful")
        
        # Test Mamba (if available)
        try:
            from mamba_model import MambaDecoder
            mamba = MambaDecoder(512, 768, 5, 41)
            logits, out_lens = mamba(x, day_idxs, x_lens)
            assert logits.shape[0] == batch_size
            print("✓ Mamba forward pass successful")
        except ImportError:
            print("⚠️ Mamba not available - skipping forward pass test")
        
        # Test Multi-Scale
        from multiscale_model import MultiScaleHierarchicalModel
        multiscale = MultiScaleHierarchicalModel(512, 768, 5, 41)
        logits = multiscale(x, day_idxs)
        assert logits.shape[0] == batch_size
        print("✓ Multi-Scale forward pass successful")
        
        return True
    except Exception as e:
        print(f"❌ Forward pass error: {e}")
        return False

def test_training_utilities():
    """Test that training utilities work correctly."""
    print("\nTesting training utilities...")
    
    try:
        # Test Curriculum Learning
        from curriculum_learning import CurriculumSampler, DifficultyScorer
        
        # Mock dataset and difficulty scores
        class MockDataset:
            def __len__(self):
                return 1000
        
        dataset = MockDataset()
        difficulty_scores = np.random.rand(1000)
        sampler = CurriculumSampler(dataset, difficulty_scores)
        print("✓ Curriculum sampler initialization successful")
        
        # Test Domain Adaptation
        from domain_adaptation import CORAL
        loss_fn = CORAL()
        
        # Mock features
        source_features = torch.randn(32, 768)
        target_features = torch.randn(32, 768)
        loss = loss_fn(source_features, target_features)
        assert loss.item() >= 0
        print("✓ Domain adaptation loss successful")
        
        return True
    except Exception as e:
        print(f"❌ Training utility error: {e}")
        return False

def test_data_augmentations():
    """Test that data augmentations work correctly."""
    print("\nTesting data augmentations...")
    
    try:
        from data_augmentations import gauss_smooth
        
        # Test data
        x = torch.randn(4, 500, 512)
        smoothed = gauss_smooth(x, device='cpu', smooth_kernel_std=1.0)
        
        assert smoothed.shape == x.shape
        assert not torch.allclose(x, smoothed)  # Should be different
        print("✓ Data augmentation successful")
        
        return True
    except Exception as e:
        print(f"❌ Data augmentation error: {e}")
        return False

def test_cuda_availability():
    """Test CUDA availability and memory."""
    print("\nTesting CUDA availability...")
    
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.get_device_name()}")
        print(f"✓ CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        return True
    else:
        print("⚠️ CUDA not available - running on CPU")
        return False

def main():
    """Run all notebook cell tests."""
    print("=" * 80)
    print("ALPHA INTEGRATION TEST SUITE")
    print("=" * 80)
    
    tests = [
        test_imports,
        test_model_initialization,
        test_forward_passes,
        test_training_utilities,
        test_data_augmentations,
        test_cuda_availability
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} failed with exception: {e}")
    
    print("\n" + "=" * 80)
    print("INTEGRATION TEST SUMMARY")
    print("=" * 80)
    print(f"Tests Passed: {passed}/{total}")
    print(f"Success Rate: {passed/total*100:.1f}%")
    
    if passed == total:
        print("✅ All integration tests passed! Alpha integration is ready.")
        return True
    else:
        print("⚠️ Some tests failed - check implementation.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
