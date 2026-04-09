"""
train.py

Training loop for the BiLSTM classifier.

Hyperparameters mirror the MATLAB trainingOptions:
    Optimizer        : Adam
    InitialLearnRate : 0.01
    MiniBatchSize    : 150
    GradientThreshold: 1  (gradient clipping)
    MaxEpochs        : 10 (Model 1) / 30 (Model 2)
"""

import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")


# ---------------------------------------------------------------------------
# DataLoader helper
# ---------------------------------------------------------------------------

def build_dataloader(X: np.ndarray, y: np.ndarray,
                     batch_size: int,
                     shuffle:    bool = True) -> DataLoader:
    """
    Wrap numpy arrays in a PyTorch DataLoader.

    Raw signal arrays (N, seq_len) are automatically expanded to
    (N, seq_len, 1) to match the BiLSTM's expected input_size=1.
    Feature arrays (N, seq_len, n_features) are passed through unchanged.

    Parameters
    ----------
    X          : float32 array, shape (N, seq_len) or (N, seq_len, F)
    y          : int64  array, shape (N,)
    batch_size : mini-batch size
    shuffle    : whether to shuffle the dataset each epoch

    Returns
    -------
    DataLoader yielding (X_batch, y_batch) tuples
    """
    if X.ndim == 2:
        # Add channel dimension: (N, seq_len) → (N, seq_len, 1)
        X = X[:, :, np.newaxis]

    X_tensor = torch.from_numpy(X.astype(np.float32))
    y_tensor = torch.from_numpy(y.astype(np.int64))

    dataset = TensorDataset(X_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size,
                      shuffle=shuffle, num_workers=0, pin_memory=False)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_model(model:      nn.Module,
                X_train:    np.ndarray,
                y_train:    np.ndarray,
                epochs:     int,
                batch_size: int,
                lr:         float,
                device:     torch.device,
                model_name: str) -> list[float]:
    """
    Train `model` using the Adam optimiser with gradient clipping.

    Parameters
    ----------
    model      : BiLSTMClassifier instance (un-trained)
    X_train    : float32 array, shape (N, seq_len) or (N, seq_len, F)
    y_train    : int64  array, shape (N,)
    epochs     : number of training epochs
    batch_size : mini-batch size (150 matches MATLAB default)
    lr         : initial learning rate (0.01 matches MATLAB default)
    device     : torch.device('cuda') or torch.device('cpu')
    model_name : string identifier used for logging and saving weights

    Returns
    -------
    loss_history : list of float — mean cross-entropy loss per epoch
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    loader    = build_dataloader(X_train, y_train, batch_size=batch_size, shuffle=True)

    print(f"[{model_name}] Parameters: {model.count_parameters():,}")
    print(f"[{model_name}] Training on {len(y_train)} samples  |  "
          f"{epochs} epochs  |  batch={batch_size}  |  lr={lr}  |  device={device}\n")

    loss_history: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses: list[float] = []

        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()

            # Gradient clipping — matches MATLAB's GradientThreshold=1
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            epoch_losses.append(loss.item())

        mean_loss = float(np.mean(epoch_losses))
        loss_history.append(mean_loss)
        print(f"[{model_name}]  Epoch {epoch:>3}/{epochs}  loss = {mean_loss:.4f}")

    # Persist weights for later evaluation or inference
    weights_path = os.path.join(RESULTS_DIR, f"{model_name}_weights.pt")
    torch.save(model.state_dict(), weights_path)
    print(f"\n[{model_name}] Weights saved → '{weights_path}'")

    return loss_history
