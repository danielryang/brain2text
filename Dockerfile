# Simple solution: Use PyTorch base image and install Mamba SSM properly
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /workspace

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install Mamba SSM and dependencies
RUN pip install causal-conv1d
RUN pip install mamba-ssm

# Verify Mamba SSM works
RUN python -c "import mamba_ssm; print('Mamba SSM ready')"

# Copy your project
COPY . .

# Set environment variables
ENV PYTHONPATH=/workspace
ENV CUDA_VISIBLE_DEVICES=0

# Default command
CMD ["bash"]


