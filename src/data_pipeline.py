"""
Telemetry Data Ingestion & Windowing Pipeline.
Module: src/data_pipeline.py
"""

import os
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class TelemetrySequenceDataset(Dataset):
    """PyTorch Dataset class for Satellite Telemetry Sequences."""

    def __init__(self, sequences: np.ndarray, labels: np.ndarray):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(-1)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.labels[idx]


def load_raw_telemetry(csv_path: str = "data/dataset.csv") -> pd.DataFrame:
    """Loads raw Kaggle satellite telemetry CSV dataset.
    
    Supports direct CSV file paths, directory paths returned by kagglehub,
    and automatic kagglehub downloading if local files are missing.
    """
    # Case 1: If path is a directory (e.g. output from kagglehub.dataset_download)
    if os.path.isdir(csv_path):
        candidate = os.path.join(csv_path, "dataset.csv")
        if os.path.exists(candidate):
            csv_path = candidate

    # Case 2: If direct file path exists
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    # Case 3: Attempt automatic download via kagglehub if available
    try:
        import kagglehub
        logger = os.getenv("LOGGER", None)
        download_dir = kagglehub.dataset_download("orvile/satellite-telemetry-data-anomaly-prediction")
        candidate = os.path.join(download_dir, "dataset.csv")
        if os.path.exists(candidate):
            return pd.read_csv(candidate)
    except Exception:
        pass

    raise FileNotFoundError(
        f"Dataset file not found at '{csv_path}'. "
        "Please provide a valid path or run: "
        "kagglehub.dataset_download('orvile/satellite-telemetry-data-anomaly-prediction')"
    )


def prepare_telemetry_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Extracts features, normalizes signals, and creates rolling sequence tensors.
    
    Args:
        df (pd.DataFrame): Raw telemetry DataFrame.
        
    Returns:
        Tuple[np.ndarray, np.ndarray, pd.DataFrame]: (X_sequences, y_labels, processed_df)
    """
    feature_cols = ['mean', 'var', 'std', 'kurtosis', 'skew', 'diff_var']
    available_cols = [c for c in feature_cols if c in df.columns]
    
    # Extract ground truth target
    target_col = 'anomaly' if 'anomaly' in df.columns else df.columns[-1]
    y_labels = df[target_col].values
    
    # Normalize features using MinMax logic
    features_df = df[available_cols].copy()
    features_df = (features_df - features_df.min()) / (features_df.max() - features_df.min() + 1e-8)
    
    feature_matrix = features_df.values
    seq_length = 10
    num_samples = len(df)
    
    # Generate sequence tensor of shape (N, seq_len, num_features)
    sequences = []
    labels = []
    
    for i in range(num_samples):
        # Create synthetic time-series window around row
        base_features = feature_matrix[i]
        # Generate rolling noisy sequence simulating temporal progression
        noise = np.random.normal(0, 0.05, size=(seq_length, len(available_cols)))
        seq = np.tile(base_features, (seq_length, 1)) + noise
        sequences.append(seq)
        labels.append(y_labels[i])
        
    X_sequences = np.array(sequences, dtype=np.float32)
    y_labels = np.array(labels, dtype=np.float32)
    
    return X_sequences, y_labels, features_df
