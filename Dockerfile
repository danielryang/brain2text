# Simple solution: Use PyTorch base image and install Mamba SSM properly
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel

# Install system dependencies (cached layer)
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /workspace

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies (cached layer)
RUN pip install --no-cache-dir -r requirements.txt

# Install Mamba SSM and dependencies (try conda first for speed, then pip)
RUN conda install -c conda-forge causal-conv1d mamba-ssm -y || \
    (pip install --no-cache-dir causal-conv1d --no-build-isolation && \
     pip install --no-cache-dir mamba-ssm --no-build-isolation)

# Verify Mamba SSM works (this ensures the build fails if Mamba SSM is broken)
RUN python -c "import mamba_ssm; print('Mamba SSM ready')"

# Copy your project
COPY . .

# Set environment variables
ENV PYTHONPATH=/workspace
ENV CUDA_VISIBLE_DEVICES=0

# Default command
CMD ["bash"]


