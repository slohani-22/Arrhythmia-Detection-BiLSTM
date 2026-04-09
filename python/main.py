"""
main.py

Entry point for the AFib BiLSTM arrhythmia detection pipeline.

Usage
-----
    # Install dependencies first:
    pip install -r requirements.txt

    # Run the full pipeline:
    python main.py

Pipeline steps
--------------
    1.  Download the MIT-BIH AFDB from PhysioNet (~800 MB, one-time).
    2.  Segment, label, split (90/10), and oversample (7× AFib).
    3.  [Model 1] Normalise raw ECG → train BiLSTM → evaluate.
    4.  [Model 2] Extract instfreq + spectral entropy → normalise →
                  train BiLSTM → evaluate.
    5.  Save confusion-matrix images and a metrics-summary text file
        to the  results/  directory.

Performance note
----------------
    Both models process long sequences (2 000 samples for Model 1;
    900 samples for Model 2).  Training on CPU is slow but functional.
    A CUDA-capable GPU is strongly recommended for Model 1 in particular.
    Set RAW_SEQ_LEN to a smaller value (e.g. 500) for a quicker CPU test.
"""

import os
import torch

from data_loader import (
    download_data, load_dataset,
    DATA_DIR, FS,
)
from features import (
    extract_features_batch, standardize,
    FEATURE_SEQ_LEN,
)
from model   import BiLSTMClassifier
from train   import train_model
from evaluate import evaluate, save_metrics_summary

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CACHE_DIR   = os.path.join(BASE_DIR, "data", "cache")

# ---------------------------------------------------------------------------
# Hyperparameters  (edit to experiment; defaults match the MATLAB script)
# ---------------------------------------------------------------------------

# Model 1 — raw ECG
# Truncate sequences to RAW_SEQ_LEN for tractable CPU training.
# MATLAB uses SequenceLength=1000 in trainingOptions for the same reason.
RAW_SEQ_LEN = 2000

MODEL1_CFG = dict(input_size=1, hidden_size=100, num_classes=2, dropout=0.3)
MODEL1_TRAIN = dict(epochs=10, batch_size=150, lr=0.01)

# Model 2 — engineered features (instfreq + spectral entropy)
MODEL2_CFG = dict(input_size=2, hidden_size=100, num_classes=2, dropout=0.3)
MODEL2_TRAIN = dict(epochs=30, batch_size=150, lr=0.01)

EVAL_BATCH_SIZE = 256


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] Device: {device}")
    if device.type == "cpu":
        print("[main] NOTE: CPU detected. Training will be slow. "
              "Consider reducing RAW_SEQ_LEN or FEATURE_SEQ_LEN.\n")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── 1. Data ──────────────────────────────────────────────────────────────
    print("=" * 60)
    print("  STEP 1 — Download & Prepare Data")
    print("=" * 60)

    download_data(DATA_DIR)
    X_train, X_test, y_train, y_test = load_dataset(DATA_DIR)

    # ── 2. Model 1 — Raw ECG BiLSTM ──────────────────────────────────────────
    print("=" * 60)
    print("  STEP 2 — Model 1: Raw ECG Signal BiLSTM")
    print("=" * 60)

    # Truncate sequences: (N, SEGMENT_LEN) → (N, RAW_SEQ_LEN)
    # This mirrors MATLAB's SequenceLength=1000 mini-batch truncation.
    X_train_raw = X_train[:, :RAW_SEQ_LEN]
    X_test_raw  = X_test[:,  :RAW_SEQ_LEN]

    # Global z-score normalisation using training statistics
    X_train_raw, X_test_raw = standardize(X_train_raw, X_test_raw)

    model1 = BiLSTMClassifier(**MODEL1_CFG)
    train_model(
        model1, X_train_raw, y_train,
        device=device, model_name="model1_raw",
        **MODEL1_TRAIN,
    )

    metrics1 = evaluate(
        model1, X_test_raw, y_test,
        batch_size=EVAL_BATCH_SIZE,
        device=device,
        model_name="Model1_Raw_ECG",
    )

    # ── 3. Model 2 — Engineered Feature BiLSTM ───────────────────────────────
    print("=" * 60)
    print("  STEP 3 — Model 2: Engineered Features BiLSTM")
    print("=" * 60)

    # Feature extraction can be slow (~1–3 s/segment on CPU).
    # Results are cached to data/cache/ so repeated runs are instant.
    os.makedirs(CACHE_DIR, exist_ok=True)
    train_cache = os.path.join(CACHE_DIR, "features_train.npy")
    test_cache  = os.path.join(CACHE_DIR, "features_test.npy")

    print("[main] Extracting features for training set …")
    X_train_feat = extract_features_batch(
        X_train, FS, target_len=FEATURE_SEQ_LEN, cache_path=train_cache
    )

    print("[main] Extracting features for test set …")
    X_test_feat = extract_features_batch(
        X_test, FS, target_len=FEATURE_SEQ_LEN, cache_path=test_cache
    )

    # Per-feature z-score normalisation (matches MATLAB's mu/sg standardisation)
    X_train_feat, X_test_feat = standardize(X_train_feat, X_test_feat)

    model2 = BiLSTMClassifier(**MODEL2_CFG)
    train_model(
        model2, X_train_feat, y_train,
        device=device, model_name="model2_features",
        **MODEL2_TRAIN,
    )

    metrics2 = evaluate(
        model2, X_test_feat, y_test,
        batch_size=EVAL_BATCH_SIZE,
        device=device,
        model_name="Model2_Features_BiLSTM",
    )

    # ── 4. Summary ────────────────────────────────────────────────────────────
    print("=" * 60)
    print("  STEP 4 — Results Summary")
    print("=" * 60)

    save_metrics_summary({
        "Model 1  —  Raw ECG BiLSTM":       metrics1,
        "Model 2  —  Features BiLSTM":      metrics2,
    })

    print("\n[main] Pipeline complete.")
    print(f"[main] Outputs saved in: '{RESULTS_DIR}'")
    print("        ├── model1_raw_weights.pt")
    print("        ├── model2_features_weights.pt")
    print("        ├── Model1_Raw_ECG_confusion_matrix.png")
    print("        ├── Model2_Features_BiLSTM_confusion_matrix.png")
    print("        └── metrics_summary.txt")


if __name__ == "__main__":
    main()
