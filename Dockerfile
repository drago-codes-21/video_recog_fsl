# Docker configuration for Video Action Recognition with Few-Shot Learning

# Use NVIDIA PyTorch base image with CUDA support
FROM nvcr.io/nvidia/pytorch:23.08-py3

# Set working directory
WORKDIR /workspace/video_action_fsl

# Set environment variables
ENV PYTHONPATH=/workspace/video_action_fsl:$PYTHONPATH
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    curl \
    wget \
    unzip \
    htop \
    vim \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir -r requirements-dev.txt

# Copy source code
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY config.yaml ./

# Create necessary directories
RUN mkdir -p data/raw data/processed data/splits \
    experiments/logs experiments/checkpoints experiments/results \
    tests notebooks docs

# Set up Jupyter
RUN jupyter contrib nbextension install --system
RUN jupyter nbextension enable --py widgetsnbextension --system

# Expose ports for Jupyter and TensorBoard
EXPOSE 8888 6006

# Create non-root user for security
RUN useradd -m -u 1000 researcher && \
    chown -R researcher:researcher /workspace/video_action_fsl
USER researcher

# Default command
CMD ["bash"]