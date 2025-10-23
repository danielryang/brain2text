# Brain-to-Text Model Training Guide

This guide covers training StateSpaceModel and Conformer models for brain-to-text decoding with ensemble capabilities.

## **Quick Training Summary**

### **StateSpaceModel** (Linear Complexity)
```bash
python train_statespace_entry.py --config configs/statespace_config.yaml
```
- **Performance**: ~22-25% PER | **Time**: 6-8 hours

### **Conformer** (CNN + Transformer)
```bash
python train_conformer.py --config configs/conformer_config.yaml
```
- **Performance**: ~21-24% PER | **Time**: 6-8 hours

### **Ensemble** (All Models)
```bash
python train_ensemble.py --models gru conformer statespace
```
- **Performance**: ~20-22% PER | **Time**: 20-25 hours

## **Quick Start**

### **Prerequisites**
- Python 3.9+ environment
- CUDA-compatible GPU (recommended)
- At least 8GB GPU memory for training
- PyTorch with CUDA support

### **Setup Environment**
```bash
# Install dependencies
pip install -r requirements.txt

# Verify PyTorch CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## **StateSpaceModel Training**

### **Overview**
StateSpaceModel uses efficient state-space modeling for long-range sequence processing with linear complexity.

### **Training StateSpaceModel**
```bash
# Train StateSpaceModel
python train_statespace_entry.py --config configs/statespace_config.yaml

# With custom parameters
python train_statespace_entry.py \
  --config configs/mamba_config.yaml \
  --max-batches 50000 \
  --batch-size 16
```

### **StateSpaceModel Configuration**
Key parameters in `configs/statespace_config.yaml`:
```yaml
model:
  n_layers: 8              # Number of state-space layers
  n_units: 512            # Hidden dimension
  d_state: 16         # State dimension
  d_conv: 4           # Convolution kernel size
  expand: 2           # Expansion factor

dataset:
  batch_size: 32      # Batch size
  dataset_dir: /workspace/data/brain-to-text-25/t15_copyTask_neuralData/hdf5_data_final

training:
  num_training_batches: 120000
  lr_max: 0.002       # Learning rate
```

### **StateSpaceModel Features**
- **Linear complexity** - O(L) instead of O(L²) like Transformers
- **Long-range dependencies** - Efficient state-space modeling
- **No compilation** - Pure PyTorch implementation
- **Checkpointing** - Resume training from interruptions

### **Expected Performance**
- **Baseline GRU**: ~30% PER
- **StateSpaceModel**: ~22-25% PER (15-25% improvement)
- **Training time**: ~6-8 hours for full training

## **Conformer Model Training**

### **Overview**
Conformer combines CNN and Transformer architectures for robust sequence modeling.

### **Training Conformer**
```bash
# Train Conformer model
python train_conformer.py --config configs/conformer_config.yaml

# With custom parameters
python train_conformer.py \
  --config configs/conformer_config.yaml \
  --max-batches 50000 \
  --batch-size 16
```

### **Conformer Configuration**
Key parameters in `configs/conformer_config.yaml`:
```yaml
model:
  n_layers: 8              # Number of Conformer blocks
  n_units: 512            # Hidden dimension
  nhead: 4                # Number of attention heads
  patch_size: 14          # Temporal patch size
  patch_stride: 7         # Patch stride

dataset:
  batch_size: 16          # Reduced for memory efficiency
  dataset_dir: /workspace/data/brain-to-text-25/t15_copyTask_neuralData/hdf5_data_final

training:
  num_training_batches: 120000
  lr_max: 0.001           # Learning rate
```

### **Conformer Features**
- **Self-attention** - Global context modeling
- **Convolution** - Local pattern recognition
- **CTC loss** - Connectionist Temporal Classification
- **Checkpointing** - Resume training from interruptions

### **Expected Performance**
- **Baseline GRU**: ~30% PER
- **Conformer**: ~21-24% PER (20-30% improvement)
- **Training time**: ~6-8 hours for full training

## **Ensemble Training**

### **Train All Models**
```bash
# Train ensemble (GRU + Conformer + StateSpaceModel)
python train_ensemble.py --models gru conformer statespace

# Train specific models
python train_ensemble.py --models conformer statespace
```

### **Ensemble Configuration**
Key parameters in `configs/ensemble_config.yaml`:
```yaml
ensemble:
  checkpoints:
    gru: trained_models/gru/checkpoint_step_120000.pt
    conformer: trained_models/conformer/checkpoint_step_120000.pt
    statespace: trained_models/statespace/checkpoint_step_120000.pt
  
  model_configs:
    gru: {...}
    conformer: {...}
    statespace: {...}
```

## **Training Monitoring**

### **Check Training Progress**
```bash
# Monitor training logs
tail -f training.log

# Check GPU usage
nvidia-smi
```

### **Resume Training**
```bash
# Resume StateSpaceModel training from checkpoint
python train_statespace_entry.py \
  --config configs/statespace_config.yaml \
  --resume-from trained_models/statespace/checkpoint_step_50000.pt

# Resume Conformer training from checkpoint
python train_conformer.py \
  --config configs/conformer_config.yaml \
  --resume-from trained_models/conformer/checkpoint_step_50000.pt
```

## **Troubleshooting**

### **Common Issues**

#### **CUDA Out of Memory**
```yaml
# Reduce batch size in config
dataset:
  batch_size: 8  # Reduce from 16/32

# Reduce model size
model:
  n_units: 256    # Reduce from 512
  n_layers: 4     # Reduce from 8
```

#### **Training Too Slow**
```yaml
# Increase batch size if memory allows
dataset:
  batch_size: 64

# Reduce validation frequency
training:
  batches_per_val_step: 2000  # Increase from 1000
```

#### **Environment Issues**
```bash
# Check Python environment
python --version
pip list | grep torch

# Verify CUDA installation
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}, Version: {torch.version.cuda}')"
```

## **Performance Expectations**

### **Training Progress**
- **First 1000 batches**: Rapid loss decrease
- **1000-10000 batches**: Steady improvement
- **10000+ batches**: Fine-tuning phase

### **Validation Metrics**
- **PER (Phoneme Error Rate)**: Target <25%
- **WER (Word Error Rate)**: Target <30%
- **Training Loss**: Should decrease steadily

### **Checkpointing**
- **Every 1000 batches**: Automatic checkpoint saves
- **Resume capability**: Can restart from any checkpoint
- **Memory efficient**: Only saves essential state

## **Advanced Usage**

### **Custom Training**
```python
# Custom training script
from src.training.train_statespace import train_statespace
from src.training.train_repro import train_repro

# Train with custom parameters
train_statespace('configs/statespace_config.yaml', max_batches=50000)
train_repro('configs/conformer_config.yaml', max_batches=50000)
```

### **Ensemble Evaluation**
```bash
# Evaluate ensemble
python src/ensemble/eval_ensemble.py \
  --gru-checkpoint trained_models/gru/checkpoint_step_120000.pt \
  --conformer-checkpoint trained_models/conformer/checkpoint_step_120000.pt \
  --statespace-checkpoint trained_models/statespace/checkpoint_step_120000.pt
```

## **Best Practices**

### **Training Tips**
1. **Start with smaller models** - Test configuration first
2. **Monitor GPU memory** - Adjust batch size accordingly
3. **Use checkpointing** - Resume from interruptions
4. **Validate regularly** - Check PER improvements
5. **Save best models** - Keep track of best checkpoints

### **Configuration Tips**
1. **Batch size**: Start with 16, increase if memory allows
2. **Learning rate**: Start with 0.001, adjust based on convergence
3. **Model size**: Start with 4-8 layers, 256-512 units
4. **Training length**: 50k-120k batches for full training

## **Expected Results**

### **Performance Targets**
- **GRU Baseline**: ~30% PER
- **Conformer**: ~21-24% PER (20-30% improvement)
- **StateSpaceModel**: ~22-25% PER (15-25% improvement)
- **Ensemble**: ~20-22% PER (25-30% improvement)

### **Training Timeline**
- **Setup**: 5-10 minutes
- **Training**: 6-8 hours per model
- **Evaluation**: 10-15 minutes
- **Total**: ~20-25 hours for full ensemble

## **Related Files**

- `configs/statespace_config.yaml` - StateSpaceModel training configuration
- `configs/conformer_config.yaml` - Conformer training configuration
- `configs/ensemble_config.yaml` - Ensemble configuration
- `train_statespace_entry.py` - StateSpaceModel training entry point
- `train_conformer.py` - Conformer training entry point
- `train_ensemble.py` - Ensemble training orchestrator

## **Support**

If you encounter issues:
1. Check the troubleshooting section above
2. Verify Python environment and dependencies
3. Check GPU memory usage
4. Review training logs for errors
5. Ensure data paths are correct

Happy training!
