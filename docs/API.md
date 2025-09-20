# API Documentation

## Overview
This document describes the API for the Video Action Recognition with Few-Shot Learning system.

## Core Classes

### BackboneModels
- `Enhanced3DResNet`: Advanced 3D CNN with temporal attention
- `SpatioTemporalTransformer`: Transformer-based video modeling

### Few-Shot Learning Models
- `PrototypicalNetworks`: Distance-based classification
- `RelationNetworks`: Learned similarity functions
- `MatchingNetworks`: Attention-based matching

## Usage Examples

```python
from src.models.backbones import Enhanced3DResNet
from src.models.fsl_models import PrototypicalNetworks

# Create backbone
backbone = Enhanced3DResNet(feature_dim=512)

# Create few-shot model
model = PrototypicalNetworks(backbone, feature_dim=512)
```

## Configuration

See `configs/` directory for example configurations.
