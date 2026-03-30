# EchoPrime: PFO-Related Anxiety Score Prediction from Echocardiograms

This repository contains the official inference code for predicting PFO-related anxiety scores from echocardiogram videos.

## Model Description

Two model variants are provided:
- **Multimodal Model**: Combines video embeddings with patient covariates
- **Unimodal Model**: Uses only video embeddings for prediction

## Project Structure

```
echo_prime/
├── model_data/               # Model weights and encoder
│   ├── echo_prime_encoder.pt # Video encoder
│   ├── multimodal/           # Multimodal model weights
│   └── unimodal/             # Unimodal model weights
├── echo_prime/
│   ├── __init__.py
│   └── echo_prime.py         # Model classes
├── utils/
│   ├── __init__.py
│   └── utils.py              # Data loading utilities
├── pyproject.toml
└── README.md
```

## Installation

```bash
pip install -e .
# or
uv sync
```

## Usage

### Load Video Data

```python
from utils import load_view

# Load echocardiogram video frames
video_data = load_view("path/to/patient/view_folder")
```

### Multimodal Prediction (Video + Covariates)

```python
from echo_prime import EchoPrimeMultimodal
import torch

# Initialize model
model = EchoPrimeMultimodal(
    device="cuda:0",
    model_weight="model_data/multimodal/Image+cov.pt"
)

# Prepare video data
video_data = load_view("path/to/video")

# Prepare covariates
covariates = torch.tensor([45, 0, 24.5, 120, 80, ...], dtype=torch.float32)

# Predict
score = model(video_data, covariates)
print(f"PFO-Related Anxiety Score: {score.item():.2f}")
```

### Unimodal Prediction (Video Only)

```python
from echo_prime import EchoPrimeUnimodal
import torch

# Initialize model
model = EchoPrimeUnimodal(
    device="cuda:0",
    model_weight="model_data/unimodal/Image.pt"
)

# Load video
video_data = load_view("path/to/video")

# Predict
score = model(video_data)
print(f"PFO-Related Anxiety Score: {score.item():.2f}")
```

## Model Input Formats

### Video Data
- Format: Folder containing video frames (PNG/JPG)
- Frames: 16 frames are sampled with stride 2
- Size: Resized to 224x224
- Normalization: Mean=27.93, Std=49.91

### Covariates
- Patient-specific clinical features
- Should be normalized to similar scale as training data

## Output

The model outputs a continuous score representing the predicted PFO-related anxiety level.

## License

This project is licensed under the terms of the BSL license.
