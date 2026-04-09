"""
data_loader.py

Downloads the MIT-BIH Atrial Fibrillation Database (AFDB) from PhysioNet,
segments each long-term recording into fixed-length windows, labels each
window as Normal (0) or AFib (1), performs a stratified train/test split,
and oversamples the AFib minority class in the training set.

PhysioNet database : afdb  (250 Hz, 2-channel, ~10 h per record)
Database page      : https://physionet.org/content/afdb/1.0.0/
"""

import os
import numpy as np
import wfdb
from pathlib import Path
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Paths (all relative to this file's directory)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "afdb")

# ---------------------------------------------------------------------------
# Dataset constants  (edit here to experiment)
# ---------------------------------------------------------------------------
FS            = 250     # AFDB sampling rate (Hz)
SEGMENT_LEN   = 9000   # samples per window  (36 s at 250 Hz — matches MATLAB)
AFIB_OVERSAMPLE = 7    # replicate minority class N times in training set
TEST_SIZE     = 0.10   # fraction of windows held out for testing
RANDOM_SEED   = 42

# AFDB record identifiers available on PhysioNet
AFDB_RECORDS = [
    "04015", "04043", "04048", "04126", "04746", "04908", "04936",
    "05091", "05121", "05261", "06426", "06453", "06995", "07162",
    "07859", "07879", "07910", "08215", "08219", "08378", "08405",
    "08434", "08455",
]

# Rhythm annotation strings → integer label
# Only pure-AFib and pure-Normal windows are kept; all other rhythms are
# marked -1 and discarded at segmentation time.
RHYTHM_MAP = {
    "(AFIB": 1,   # Atrial Fibrillation
    "(N":    0,   # Normal sinus rhythm
    "(NSR":  0,   # Normal sinus rhythm (alternate annotation)
    "(SBR":  0,   # Sinus bradycardia  (treated as Normal for binary task)
    "(B":    0,   # Bigeminy-normal — treated as Normal
}


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_data(data_dir: str = DATA_DIR) -> None:
    """
    Download all AFDB records from PhysioNet into `data_dir`.
    Skips the download if the first record's .dat file already exists.

    Note: the full database is ~800 MB; the first download may take several
    minutes depending on connection speed.
    """
    Path(data_dir).mkdir(parents=True, exist_ok=True)

    sentinel = os.path.join(data_dir, AFDB_RECORDS[0] + ".dat")
    if os.path.exists(sentinel):
        print(f"[data_loader] Data already present in '{data_dir}'. Skipping download.")
        return

    print(f"[data_loader] Downloading AFDB (~800 MB) to '{data_dir}' …")
    wfdb.dl_database("afdb", dl_dir=data_dir)
    print("[data_loader] Download complete.")


# ---------------------------------------------------------------------------
# Annotation parsing
# ---------------------------------------------------------------------------

def _build_label_array(annotation, signal_len: int) -> np.ndarray:
    """
    Convert WFDB rhythm annotations into a per-sample integer label array.

    Rhythm-change annotations carry a non-empty `aux_note` (e.g. "(AFIB",
    "(N").  Beat annotations (N, A, V …) have an empty `aux_note` and are
    ignored here.  Samples before the first known rhythm annotation, and
    samples belonging to unlisted rhythms, are marked -1 and later excluded.

    Returns
    -------
    labels : np.ndarray, shape (signal_len,), dtype int8
        0 = Normal, 1 = AFib, -1 = unknown / excluded
    """
    labels = np.full(signal_len, -1, dtype=np.int8)

    # Collect only rhythm-change annotations
    r_samples, r_labels = [], []
    for sample, note in zip(annotation.sample, annotation.aux_note):
        note = note.strip("\x00").strip()
        if not note:
            continue  # beat annotation — skip

        # Match against known rhythm strings
        matched = -1
        for key, val in RHYTHM_MAP.items():
            if note.startswith(key):
                matched = val
                break

        r_samples.append(sample)
        r_labels.append(matched)

    # Fill label array: each rhythm runs from its start to the next boundary
    for i, (start, lbl) in enumerate(zip(r_samples, r_labels)):
        end = r_samples[i + 1] if i + 1 < len(r_samples) else signal_len
        labels[start:end] = lbl

    return labels


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def _segment_record(record_name: str, data_dir: str):
    """
    Load one AFDB record (ECG lead 1) and slice it into SEGMENT_LEN windows.

    A window is kept only if every sample carries the same known label
    (pure AFib or pure Normal).  Mixed or unlabeled windows are discarded.

    Returns
    -------
    segments  : list of np.ndarray, shape (SEGMENT_LEN,)
    seg_labels: list of int  (0 = Normal, 1 = AFib)
    """
    record_path = os.path.join(data_dir, record_name)

    try:
        record     = wfdb.rdrecord(record_path, channels=[0])
        annotation = wfdb.rdann(record_path, "atr")
    except Exception as exc:
        print(f"[data_loader]   WARNING: could not load '{record_name}': {exc}")
        return [], []

    # p_signal shape: (n_samples, n_channels) — we use channel 0 only
    signal = record.p_signal[:, 0].astype(np.float32)
    per_sample_labels = _build_label_array(annotation, len(signal))

    segments, seg_labels = [], []
    n_windows = len(signal) // SEGMENT_LEN

    for k in range(n_windows):
        start = k * SEGMENT_LEN
        end   = start + SEGMENT_LEN
        window_labels = per_sample_labels[start:end]

        # Reject windows with any unknown label or mixed rhythms
        if np.any(window_labels == -1):
            continue
        unique = np.unique(window_labels)
        if len(unique) > 1:
            continue  # window straddles a rhythm change — discard

        segments.append(signal[start:end])
        seg_labels.append(int(unique[0]))

    return segments, seg_labels


# ---------------------------------------------------------------------------
# Oversampling
# ---------------------------------------------------------------------------

def _oversample(X: np.ndarray, y: np.ndarray,
                label: int, factor: int,
                rng: np.random.Generator) -> tuple:
    """
    Replicate all samples whose label == `label` by `factor` times, then
    shuffle the combined array.  Mirrors MATLAB's repmat oversampling:

        XTrain = [repmat(XTrainA, 7, 1); XTrainN];
    """
    mask       = y == label
    X_minority = np.repeat(X[mask],  factor, axis=0)
    y_minority = np.repeat(y[mask],  factor, axis=0)
    X_out = np.concatenate([X[~mask], X_minority], axis=0)
    y_out = np.concatenate([y[~mask], y_minority], axis=0)

    idx = rng.permutation(len(y_out))
    return X_out[idx], y_out[idx]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_dataset(data_dir: str = DATA_DIR):
    """
    Load and prepare the AFDB dataset.

    Pipeline
    --------
    1. Load each record, extract pure-rhythm segments.
    2. Stack into arrays X (N, SEGMENT_LEN) and y (N,).
    3. Stratified 90/10 train/test split.
    4. Oversample AFib (label=1) 7× in the training set to match the
       class-balance strategy used in the MATLAB implementation.

    Returns
    -------
    X_train : np.ndarray, shape (N_train, SEGMENT_LEN), float32
    X_test  : np.ndarray, shape (N_test,  SEGMENT_LEN), float32
    y_train : np.ndarray, shape (N_train,), int64
    y_test  : np.ndarray, shape (N_test,),  int64
    """
    all_segments, all_labels = [], []

    for rec in AFDB_RECORDS:
        rec_path = os.path.join(data_dir, rec + ".dat")
        if not os.path.exists(rec_path):
            print(f"[data_loader] Skipping '{rec}' — file not found.")
            continue

        segs, labs = _segment_record(rec, data_dir)
        all_segments.extend(segs)
        all_labels.extend(labs)

        n_afib   = sum(l == 1 for l in labs)
        n_normal = sum(l == 0 for l in labs)
        print(f"[data_loader]  {rec}: {len(segs):>5} segments  "
              f"(AFib: {n_afib}, Normal: {n_normal})")

    if not all_segments:
        raise RuntimeError(
            "No segments found.  Run download_data() first, or check DATA_DIR."
        )

    X = np.array(all_segments, dtype=np.float32)   # (N, SEGMENT_LEN)
    y = np.array(all_labels,   dtype=np.int64)

    n_afib   = int((y == 1).sum())
    n_normal = int((y == 0).sum())
    print(f"\n[data_loader] Total: {len(y)} segments  "
          f"| AFib: {n_afib}  | Normal: {n_normal}\n")

    # Stratified train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    # Oversample minority class in training set only
    rng = np.random.default_rng(RANDOM_SEED)
    X_train, y_train = _oversample(
        X_train, y_train, label=1, factor=AFIB_OVERSAMPLE, rng=rng
    )

    n_train_afib   = int((y_train == 1).sum())
    n_train_normal = int((y_train == 0).sum())
    print(f"[data_loader] Train (after {AFIB_OVERSAMPLE}× AFib oversampling): "
          f"{len(y_train)} total  "
          f"(AFib: {n_train_afib}, Normal: {n_train_normal})")
    print(f"[data_loader] Test  (no oversampling):  {len(y_test)} total  "
          f"(AFib: {int((y_test==1).sum())}, Normal: {int((y_test==0).sum())})\n")

    return X_train, X_test, y_train, y_test
