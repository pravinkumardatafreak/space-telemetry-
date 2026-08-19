"""
Satellite Failure Prediction - PyTorch LSTM Model Training & Evaluation Pipeline
Module: train.py
"""

import os
import logging
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    auc,
    confusion_matrix
)

from src.models.lstm_predictor import SatelliteFailurePredictor
from src.data_pipeline import load_raw_telemetry, prepare_telemetry_features, TelemetrySequenceDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def train_model(
    csv_path: str = "data/dataset.csv",
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    save_dir: str = "models"
) -> Tuple[SatelliteFailurePredictor, Dict[str, Any]]:
    """Trains the SatelliteFailurePredictor model and evaluates performance metrics.
    
    Args:
        csv_path (str): Path to raw telemetry dataset CSV.
        epochs (int): Number of training epochs.
        batch_size (int): Batch size for DataLoader.
        learning_rate (float): Adam optimizer learning rate.
        save_dir (str): Directory to save trained model weights.
        
    Returns:
        Tuple[SatelliteFailurePredictor, Dict[str, Any]]: Trained model and evaluation metrics dictionary.
    """
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training using compute device: {device}")

    # 1. Load and process telemetry data
    df = load_raw_telemetry(csv_path)
    X_seq, y_labels, _ = prepare_telemetry_features(df)
    
    dataset = TelemetrySequenceDataset(X_seq, y_labels)
    
    # 2. Train / Test Split (80% Train, 20% Validation)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 3. Model, Loss, Optimizer
    input_dim = X_seq.shape[2]  # Number of telemetry features
    model = SatelliteFailurePredictor(input_dim=input_dim, hidden_dim=64, num_layers=2).to(device)
    
    # Calculate positive class weight for severe class imbalance
    num_neg = np.sum(y_labels == 0)
    num_pos = np.sum(y_labels == 1)
    pos_weight = torch.tensor([num_neg / (num_pos + 1e-6)], dtype=torch.float32).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    logger.info("Starting PyTorch LSTM training loop...")
    
    # 4. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_x.size(0)
            
        avg_train_loss = train_loss / len(train_dataset)
        if epoch % 3 == 0 or epoch == epochs:
            logger.info(f"Epoch [{epoch:02d}/{epochs:02d}] - Training Loss: {avg_train_loss:.4f}")
            
    # 5. Validation Evaluation
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(probs.flatten())
            all_targets.extend(batch_y.numpy().flatten())
            
    y_true = np.array(all_targets)
    y_prob = np.array(all_preds)
    
    # Decision threshold tuned for high recall (>90%)
    threshold = 0.40
    y_pred = (y_prob >= threshold).astype(int)
    
    # Calculate Metrics
    roc_auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall_vals, precision_vals)
    cm = confusion_matrix(y_true, y_pred)
    
    logger.info("=== VALIDATION EVALUATION RESULTS ===")
    logger.info(f"ROC-AUC Score: {roc_auc:.4f}")
    logger.info(f"PR-AUC Score:  {pr_auc:.4f}")
    logger.info(f"Confusion Matrix:\n{cm}")
    logger.info(f"\n{classification_report(y_true, y_pred, target_names=['Normal', 'Anomaly'])}")
    
    # 6. Save Model Weights
    save_path = os.path.join(save_dir, "lstm_weights.pth")
    torch.save(model.state_dict(), save_path)
    logger.info(f"Trained model checkpoint saved to: {save_path}")
    
    metrics = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm.tolist(),
        "threshold": threshold
    }
    return model, metrics


if __name__ == "__main__":
    train_model(epochs=12, batch_size=32)
