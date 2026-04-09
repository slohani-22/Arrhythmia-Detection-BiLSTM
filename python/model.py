"""
model.py

Bidirectional LSTM (BiLSTM) classifier for ECG arrhythmia detection.

Architecture (mirrors the MATLAB network):
    sequenceInputLayer(input_size)
    bilstmLayer(hidden_size, 'OutputMode', 'last')
    fullyConnectedLayer(num_classes)
    softmaxLayer          ← folded into nn.CrossEntropyLoss during training
    classificationLayer

Two instances are created in main.py:
    Model 1 — input_size=1 : raw ECG (1 channel per time step)
    Model 2 — input_size=2 : engineered features (instfreq + spectral entropy)
"""

import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM binary classifier.

    Parameters
    ----------
    input_size  : int  — features per time step (1 for raw ECG, 2 for features)
    hidden_size : int  — hidden units in each LSTM direction (default 100,
                         matching MATLAB's bilstmLayer(100))
    num_classes : int  — output classes (default 2: Normal / AFib)
    dropout     : float — dropout probability applied after the BiLSTM output
                          before the fully-connected layer
    """

    def __init__(self,
                 input_size:  int,
                 hidden_size: int   = 100,
                 num_classes: int   = 2,
                 dropout:     float = 0.3):
        super().__init__()

        self.bilstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = 1,
            batch_first = True,
            bidirectional = True,
        )

        self.dropout = nn.Dropout(dropout)

        # BiLSTM concatenates forward + backward hidden states → hidden_size * 2
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, seq_len, input_size)

        Returns
        -------
        logits : torch.Tensor, shape (batch, num_classes)
            Raw (pre-softmax) class scores.  Pass to nn.CrossEntropyLoss
            directly; apply softmax at inference time if probabilities needed.
        """
        # out shape: (batch, seq_len, hidden_size * 2)
        out, _ = self.bilstm(x)

        # Take the last time step — mirrors MATLAB's OutputMode='last'
        out = out[:, -1, :]          # (batch, hidden_size * 2)

        out = self.dropout(out)
        logits = self.fc(out)        # (batch, num_classes)
        return logits

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
