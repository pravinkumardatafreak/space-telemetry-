"""
Satellite Telemetry Anomaly & Failure Predictor Model.
Module: src/models/lstm_predictor.py
"""

import torch
import torch.nn as nn


class SatelliteFailurePredictor(nn.Module):
    """LSTM-based binary classification network for satellite telemetry failure prediction.
    
    Accepts rolling sequence tensors of shape (batch_size, seq_len, input_dim)
    and outputs unscaled logits for training with BCEWithLogitsLoss.
    """

    def __init__(self, input_dim: int = 4, hidden_dim: int = 64, num_layers: int = 2, output_dim: int = 1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Multi-layer LSTM processing time-series sequence data
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        # Fully connected projection layer mapping hidden state to binary logit
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through LSTM network.
        
        Args:
            x (torch.Tensor): Tensor of shape (batch_size, sequence_length, input_dim)
            
        Returns:
            torch.Tensor: Unscaled logits of shape (batch_size, output_dim)
        """
        # PyTorch defaults initial hidden states (h0, c0) to zeros on the tensor device
        lstm_out, _ = self.lstm(x)

        # Decode the hidden state of the final time step: shape (batch_size, hidden_dim)
        last_time_step_out = lstm_out[:, -1, :]

        # Compute raw logits (Sigmoid applied during inference / BCEWithLogitsLoss during training)
        logits = self.fc(last_time_step_out)
        return logits
