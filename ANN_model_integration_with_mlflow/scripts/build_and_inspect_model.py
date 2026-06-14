"""
Test Script to build and inspect the ANN model architecture.
Run This to verify the model structure and parameters before training.
"""

import sys
sys.path.insert(0, '.')

from src.models.ann import build_model, get_model_summary_string, count_parameters

model = build_model(
    input_dim=20,
    hidden_layers=[
        {"units": 64, "activation": "relu", "dropout_rate": 0.3, "batch_norm": True},
        {"units": 32, "activation": "relu", "dropout_rate": 0.3, "batch_norm": True},
        {"units": 16, "activation": "relu", "dropout_rate": 0.2, "batch_norm": False},
    ],
    learning_rate=0.001,
)

summary = get_model_summary_string(model)
print(summary)

params = count_parameters(model)

for key, value in params.items():
    print(f"{key}: {value}")
